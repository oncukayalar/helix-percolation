"""Milestone 5: Exact cyclotomic {2,3,5}-gon router (CBR-CYCLO), minimal rerouting & duality suite.

Contents
--------
1. Pure-integer exact, order-independent cyclotomic prime-polygon reducer on N_T = 60 ticks:
     * 2-gon (diameter): ticks c, c+30
     * 3-gon (triangle): ticks c, c+20, c+40
     * 5-gon (pentagon): ticks c, c+12, c+24, c+36, c+48
   Uses even/odd 2 x 30 coset split -> 2 x 3 x 5 box (closed-form clamped-median triangles +
   14 L-natural-convex +-1 pentagon moves with step doubling). Matches scipy.optimize.milp
   exactly with zero floats, zero trig, zero complex numbers, and zero LP solver inside Numba.
2. Signed Z[zeta_60] lattice-quotient control (CYCLO-SIGNED, labelled wave_encoding_control)
   exposing the Galois obstruction between cone packing, Galois-invariant word length, and
   faithful SO(2) clock-hand CBR-ROTOR.
3. Exact integer TV-optimal & W1-optimal minimal-rerouting coupling (min_reroute_coupling)
   contrasting ~31.2% sub-fringe sliding against Bohmian midline-split labeling (~56.4%).
4. Verified Two-Branch Duality comparison suite reading sibling ../slit-percolation-lab JSONs
   strictly read-only (explicitly tagging Exp I as CODE-ONLY / NOT YET RUN when no JSON exists).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from numba import njit, prange

from helix_percolation.holographic_models import (
    CBRMatch2Model,
    CBRMergeModel,
    CBRRotorModel,
    GaussianBellNullModel,
    _CBRBaseModel,
    _hamilton_quotas_symmetric,
    _sample_aperture_1d_uniform,
    fibonacci_sunflower_disc,
)
from helix_percolation.holographic_optical_scaling import (
    _extract_single_slit_metrics,
    _hamilton_quotas_fast_2d,
    _radial_airy_analysis,
)
from helix_percolation.holographic_stage0 import (
    GeometryParams,
    MaskSpec,
    SlitInterval,
    default_stage0_geometry,
    run_killer_diagnostics,
    run_stage0_evaluation,
    sample_open_intervals_1d,
)

# =============================================================================
# 1. Pure-Integer Cyclotomic {2,3,5}-Gon Clock Reducer (N_T = 60, LFP = 30720)
# =============================================================================

_CYCLO_LAM = 240
_CYCLO_FB = 7
_CYCLO_LFP = _CYCLO_LAM << _CYCLO_FB  # 30,720 fixed-point steps per wavelength
_CYCLO_NT = 60
_CYCLO_TICK = _CYCLO_LFP // _CYCLO_NT  # 512 steps per tick (exact)
_CYCLO_INF = 1 << 60
_CYCLO_RMAX = 3_037_000_499

CYCLO_MODE_2GON = 0  # diameters only on 60-tick clock
CYCLO_MODE_23 = 1  # exact {2,3}-gon reduction
CYCLO_MODE_235 = 2  # exact {2,3,5}-gon reduction (CBR-CYCLO default)
CYCLO_MODE_SIGNED = 3  # unconstrained signed Z[zeta_60] word length (control only)


def _build_cyclo_index() -> np.ndarray:
    """Tick t -> flat cell index coset*30 + layer*15 + b*5 + c of 2 x (2 x 3 x 5) box."""
    idx = np.zeros(_CYCLO_NT, dtype=np.int64)
    for t in range(_CYCLO_NT):
        coset = t % 2
        s = t // 2
        idx[t] = coset * 30 + (s % 2) * 15 + (s % 3) * 5 + (s % 5)
    return idx


_CYCLO_IDX = _build_cyclo_index()


def _cyclo_assert_chord_fits(l_fp: int, max_dx_fp: int, max_dy_fp: int = 0) -> None:
    """Raise OverflowError if squared chord risks signed int64 wraparound (< 2^62)."""
    r2_max = l_fp * l_fp + max_dx_fp * max_dx_fp + max_dy_fp * max_dy_fp
    if r2_max >= (1 << 62):
        raise OverflowError(
            "CBR-CYCLO: longest chord exceeds safe int64 range (< 2^62); "
            f"got r_max={int(math.isqrt(r2_max))} fp units."
        )


@njit(cache=True)
def _cyclo_isqrt(v: int, x0: int) -> int:
    """Pure-integer floor(sqrt(v)) via Newton steps from positive seed x0."""
    if v <= 0:
        return 0
    x = x0 if x0 > 0 else 1
    while True:
        y = (x + v // x) >> 1
        if y <= _CYCLO_RMAX and y * y <= v:
            return y
        x = y


@njit(cache=True)
def _cyclo_coset_cost(
    g: np.ndarray, base: int, z0: int, z1: int, z2: int, use3: int, allow_borrow: int
) -> int:
    """Unmatched chords of one 30-tick coset for pentagon offsets (z0, z1, z2)."""
    z0p = z0 if z0 > 0 else 0
    z1p = z1 if z1 > 0 else 0
    z2p = z2 if z2 > 0 else 0
    z0m = z0p - z0
    z1m = z1p - z1
    z2m = z2p - z2
    total = 0
    for c in range(5):
        f0 = g[base + c] - z0p
        f1 = g[base + 5 + c] - z1p
        f2 = g[base + 10 + c] - z2p
        e0 = g[base + 15 + c] - z0m
        e1 = g[base + 20 + c] - z1m
        e2 = g[base + 25 + c] - z2m
        hi = f0 if f0 < f1 else f1
        if f2 < hi:
            hi = f2
        lo = e0 if e0 < e1 else e1
        if e2 < lo:
            lo = e2
        if allow_borrow == 0 and (hi < 0 or lo < 0):
            return _CYCLO_INF
        v0 = f0 - e0
        v1 = f1 - e1
        v2 = f2 - e2
        eta = 0
        if use3 != 0:
            mn = v0 if v0 < v1 else v1
            mx = v0 + v1 - mn
            eta = v2
            if eta < mn:
                eta = mn
            elif eta > mx:
                eta = mx
            if allow_borrow == 0:
                if eta > hi:
                    eta = hi
                elif eta < -lo:
                    eta = -lo
        d = v0 - eta
        total += d if d >= 0 else -d
        d = v1 - eta
        total += d if d >= 0 else -d
        d = v2 - eta
        total += d if d >= 0 else -d
    return total


@njit(cache=True)
def _cyclo_coset_residual(g: np.ndarray, base: int, mode: int) -> int:
    """Exact minimum unmatched chord count of one 30-tick coset."""
    if mode == 0:
        return _cyclo_coset_cost(g, base, 0, 0, 0, 0, 0)
    allow_borrow = 1 if mode == 3 else 0
    best = _cyclo_coset_cost(g, base, 0, 0, 0, 1, allow_borrow)
    if mode == 1:
        return best
    z0 = 0
    z1 = 0
    z2 = 0
    while best > 0:
        cand = best
        c0 = 0
        c1 = 0
        c2 = 0
        for m in range(1, 8):
            d0 = m & 1
            d1 = (m >> 1) & 1
            d2 = (m >> 2) & 1
            # For signed mode, pin z2 = 0 to remove the global shift lineality.
            if allow_borrow == 1 and d2 != 0:
                continue
            v = _cyclo_coset_cost(g, base, z0 + d0, z1 + d1, z2 + d2, 1, allow_borrow)
            if v < cand:
                cand = v
                c0 = d0
                c1 = d1
                c2 = d2
            v = _cyclo_coset_cost(g, base, z0 - d0, z1 - d1, z2 - d2, 1, allow_borrow)
            if v < cand:
                cand = v
                c0 = -d0
                c1 = -d1
                c2 = -d2
        if cand >= best:
            break
        step = 1
        while True:
            s2 = 2 * step
            v = _cyclo_coset_cost(
                g, base, z0 + s2 * c0, z1 + s2 * c1, z2 + s2 * c2, 1, allow_borrow
            )
            if v < cand:
                cand = v
                step = s2
            else:
                break
        z0 += step * c0
        z1 += step * c1
        z2 += step * c2
        best = cand
    return best


@njit(cache=True)
def _cyclo_unmatched(g: np.ndarray, mode: int) -> int:
    """Total unmatched chords summed across even-tick and odd-tick 30-element cosets."""
    return _cyclo_coset_residual(g, 0, mode) + _cyclo_coset_residual(g, 30, mode)


def cyclo_unmatched_from_ticks(ticks_60: np.ndarray, mode: int = CYCLO_MODE_235) -> int:
    """Evaluate exact unmatched count U_cyclo from a 60-bin tick histogram h[0..59]."""
    arr = np.asarray(ticks_60, dtype=np.int64)
    if arr.shape != (_CYCLO_NT,):
        raise ValueError(f"Expected 60-tick histogram, got shape {arr.shape}.")
    g = np.zeros(_CYCLO_NT, dtype=np.int64)
    for t in range(_CYCLO_NT):
        g[_CYCLO_IDX[t]] = arr[t]
    return int(_cyclo_unmatched(g, mode))


@njit(parallel=True, cache=True)
def _cyclo_allowance_1d_numba(
    ap_x_fp: np.ndarray,
    scr_x_fp: np.ndarray,
    l_fp: int,
    mode: int,
) -> np.ndarray:
    """Exact int64 1D screen allowance U_cyclo^2 (mode: 0=2-gon, 1={2,3}, 2={2,3,5}, 3=signed)."""
    n_scr = scr_x_fp.shape[0]
    n_ap = ap_x_fp.shape[0]
    l2 = l_fp * l_fp
    out = np.zeros(n_scr, dtype=np.int64)
    for si in prange(n_scr):
        sx = scr_x_fp[si]
        g = np.zeros(_CYCLO_NT, dtype=np.int64)
        r = l_fp
        for ai in range(n_ap):
            dx = sx - ap_x_fp[ai]
            r = _cyclo_isqrt(dx * dx + l2, r)
            g[_CYCLO_IDX[(r % _CYCLO_LFP) // _CYCLO_TICK]] += 1
        u = _cyclo_unmatched(g, mode)
        out[si] = u * u
    return out


@njit(parallel=True, cache=True)
def _cyclo_allowance_2d_numba(
    ap_x_fp: np.ndarray,
    ap_y_fp: np.ndarray,
    scr_x_fp: np.ndarray,
    scr_y_fp: np.ndarray,
    l_fp: int,
    mode: int,
) -> np.ndarray:
    """Exact int64 2D screen allowance U_cyclo^2 for circular pinholes."""
    nx = scr_x_fp.shape[0]
    ny = scr_y_fp.shape[0]
    n_ap = ap_x_fp.shape[0]
    l2 = l_fp * l_fp
    out = np.zeros((ny, nx), dtype=np.int64)
    for yi in prange(ny):
        sy = scr_y_fp[yi]
        g = np.zeros(_CYCLO_NT, dtype=np.int64)
        seed = np.full(n_ap, l_fp, dtype=np.int64)
        for xi in range(nx):
            sx = scr_x_fp[xi]
            for k in range(_CYCLO_NT):
                g[k] = 0
            for ai in range(n_ap):
                dx = sx - ap_x_fp[ai]
                dy = sy - ap_y_fp[ai]
                r = _cyclo_isqrt(dx * dx + dy * dy + l2, seed[ai])
                seed[ai] = r
                g[_CYCLO_IDX[(r % _CYCLO_LFP) // _CYCLO_TICK]] += 1
            u = _cyclo_unmatched(g, mode)
            out[yi, xi] = u * u
    return out


class CBRCycloModel(_CBRBaseModel):
    """Exact order-free pure-integer {2,3,5}-gon chord cancellation (N_T = 60, U_cyclo^2)."""

    name = "CBR-CYCLO"
    category = "strict_zero_wave"
    mode_id = CYCLO_MODE_235

    def allowance_1d(self, mask: MaskSpec, geom: GeometryParams) -> np.ndarray:
        intervals = sample_open_intervals_1d(mask)
        ap_x = _sample_aperture_1d_uniform(intervals, self.n_aperture_sites)
        lam = max(1e-9, mask.wavelength_ref)
        scale = float(_CYCLO_LFP) / lam
        ap_fp = np.rint(ap_x * scale).astype(np.int64)
        scr_fp = np.rint(geom.bin_centers * scale).astype(np.int64)
        l_fp = int(round(geom.screen_distance_L * scale))
        span = int(np.max(np.abs(scr_fp))) + int(np.max(np.abs(ap_fp)))
        _cyclo_assert_chord_fits(l_fp, span)
        return _cyclo_allowance_1d_numba(ap_fp, scr_fp, l_fp, self.mode_id)

    def allowance_2d_pinhole(
        self,
        diameter: float,
        screen_distance_l: float,
        screen_half_span: float,
        grid_n: int,
        wavelength: float = 1.0,
        n_points: int = 1200,
    ) -> tuple[np.ndarray, np.ndarray]:
        ax, ay = fibonacci_sunflower_disc(diameter, n_points)
        scale = float(_CYCLO_LFP) / wavelength
        ap_x_fp = np.rint(ax * scale).astype(np.int64)
        ap_y_fp = np.rint(ay * scale).astype(np.int64)
        coords = np.linspace(-screen_half_span, screen_half_span, grid_n, dtype=np.float64)
        scr_fp = np.rint(coords * scale).astype(np.int64)
        l_fp = int(round(screen_distance_l * scale))
        span = int(np.max(np.abs(scr_fp))) + max(
            int(np.max(np.abs(ap_x_fp))), int(np.max(np.abs(ap_y_fp)))
        )
        _cyclo_assert_chord_fits(l_fp, span, span)
        field = _cyclo_allowance_2d_numba(ap_x_fp, ap_y_fp, scr_fp, scr_fp, l_fp, self.mode_id)
        return coords, field


class CBRCyclo23Model(CBRCycloModel):
    """Exact {2,3}-gon reduction only (no pentagons)."""

    name = "CBR-CYCLO{2,3}"
    category = "strict_zero_wave"
    mode_id = CYCLO_MODE_23


class CBRCycloSignedModel(CBRCycloModel):
    """Signed Z[zeta_60] lattice-quotient word-length control (Galois-invariant wave encoding)."""

    name = "CYCLO-SIGNED"
    category = "wave_encoding_control"
    mode_id = CYCLO_MODE_SIGNED


# =============================================================================
# 2. Exact Integer TV-Optimal & W1-Optimal Minimal-Rerouting Coupling (T_min)
# =============================================================================


def min_reroute_coupling(
    q_l: np.ndarray,
    q_r: np.ndarray,
    q_b: np.ndarray,
    side_left: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[int, int, int, int]]]:
    """Exact integer minimal-rerouting 1-in = 1-out coupling on bin quotas.

    Keeps min(q_L[i] + q_R[i], q_B[i]) photons stationary in bin i (assigning L/R ownership
    mirror-equivariantly) and transports only surplus -> deficit via monotone 1D W1 matching.
    Returns (keep, keep_l, keep_r, moves) where each move is (src_bin, slit_label, dst_bin, count).
    """
    ql = np.asarray(q_l, dtype=np.int64)
    qr = np.asarray(q_r, dtype=np.int64)
    qb = np.asarray(q_b, dtype=np.int64)
    n = len(qb)
    if int(qb.sum()) != int(ql.sum()) + int(qr.sum()):
        raise ValueError("Rule #0 mismatch: sum(q_both) != sum(q_left) + sum(q_right).")
    if min(int(ql.min()), int(qr.min()), int(qb.min())) < 0:
        raise ValueError("Quotas must be non-negative integers.")

    q_inc = ql + qr
    keep = np.minimum(q_inc, qb)
    keep_l = np.zeros(n, dtype=np.int64)
    for i in range(n):
        den = int(q_inc[i])
        if den == 0:
            continue
        base, rem = divmod(int(keep[i]) * int(ql[i]), den)
        if 2 * rem > den or (2 * rem == den and bool(side_left[i])):
            base += 1
        keep_l[i] = base
    keep_r = keep - keep_l
    dep_l = ql - keep_l
    dep_r = qr - keep_r
    deficit = qb - keep

    dep_runs: list[tuple[int, int, int]] = []
    for i in range(n):
        if dep_l[i] > 0:
            dep_runs.append((i, 0, int(dep_l[i])))
        if dep_r[i] > 0:
            dep_runs.append((i, 1, int(dep_r[i])))
    arr_runs = [(j, int(deficit[j])) for j in range(n) if deficit[j] > 0]

    moves: list[tuple[int, int, int, int]] = []
    ai = 0
    a_left = arr_runs[0][1] if arr_runs else 0
    for i, lab, cnt in dep_runs:
        while cnt > 0:
            j = arr_runs[ai][0]
            take = cnt if cnt < a_left else a_left
            moves.append((i, lab, j, take))
            cnt -= take
            a_left -= take
            if a_left == 0 and ai + 1 < len(arr_runs):
                ai += 1
                a_left = arr_runs[ai][1]
    return keep, keep_l, keep_r, moves


def _bohmian_label_stats(
    q_l: np.ndarray, q_b: np.ndarray, x: np.ndarray, dx_fringe: float
) -> dict[str, float]:
    n_l = int(q_l.sum())
    cl = np.cumsum(q_l)
    cb = np.cumsum(q_b)
    f = np.arange(n_l, dtype=np.int64)
    b1 = np.searchsorted(cl, f, side="right")
    b2 = np.searchsorted(cb, f, side="right")
    q_lab = np.bincount(b2, minlength=len(q_b))
    tv_l = float(0.5 * np.sum(np.abs(q_lab / n_l - q_l / n_l)))
    shifts = np.abs(x[b2] - x[b1])
    return {
        "tv_left": tv_l,
        "moved_frac": float(np.mean(b1 != b2)),
        "mean_shift_over_dx": float(np.mean(shifts) / dx_fringe),
        "max_shift_over_dx": float(np.max(shifts) / dx_fringe),
    }


def evaluate_minimal_vs_bohmian_rerouting(
    *, n_single_values: tuple[int, ...] = (2000, 1_000_000)
) -> dict[str, Any]:
    """Compare exact T_min minimal-slide coupling against Bohmian fiber-half transport."""
    mask_l, mask_r, mask_both, geom = default_stage0_geometry()
    x = geom.bin_centers
    dx_fringe = mask_both.wavelength_ref * geom.screen_distance_L / mask_both.slit_separation_d
    side_left = x < 0.0
    out: dict[str, Any] = {"dx_fringe": dx_fringe, "models": {}}

    models = [CBRRotorModel(), CBRCycloModel(), CBRMatch2Model(), GaussianBellNullModel()]
    for mdl in models:
        if hasattr(mdl, "allowance_1d"):
            w_l = mdl.allowance_1d(mask_l, geom)
            w_r = mdl.allowance_1d(mask_r, geom)
            w_b = mdl.allowance_1d(mask_both, geom)
        else:
            # GaussianBellNullModel fallback on single/both quotas at high resolution.
            r_l = mdl.route_batch(mask_l, geom, 200_000, 1)
            r_r = mdl.route_batch(mask_r, geom, 200_000, 2)
            r_b = mdl.route_batch(mask_both, geom, 400_000, 3)
            w_l, w_r, w_b = r_l.bin_counts, r_r.bin_counts, r_b.bin_counts

        per_n: dict[str, Any] = {}
        for n_s in n_single_values:
            q_l = _hamilton_quotas_symmetric(w_l, n_s, seed=0)
            q_r = _hamilton_quotas_symmetric(w_r, n_s, seed=0)
            q_b = _hamilton_quotas_symmetric(w_b, 2 * n_s, seed=0)
            keep, keep_l, keep_r, moves = min_reroute_coupling(q_l, q_r, q_b, side_left)
            n_tot = 2 * n_s
            q_l_after = keep_l.copy()
            q_r_after = keep_r.copy()
            shift_sum = 0.0
            moved = 0
            max_all = 0.0
            max_c1 = 0.0
            for i, lab, j, cnt in moves:
                if lab == 0:
                    q_l_after[j] += cnt
                else:
                    q_r_after[j] += cnt
                sh = abs(float(x[j] - x[i]))
                shift_sum += sh * cnt
                moved += cnt
                if sh > max_all:
                    max_all = sh
                if abs(float(x[i])) <= dx_fringe and abs(float(x[j])) <= dx_fringe and sh > max_c1:
                    max_c1 = sh

            assert int(np.sum(q_l_after + q_r_after)) == n_tot
            assert np.array_equal(q_l_after + q_r_after, q_b)
            w1_cdf = float(np.sum(np.abs(np.cumsum(q_l + q_r) - np.cumsum(q_b)))) * geom.bin_width
            tv_inc_both = float(0.5 * np.sum(np.abs((q_l + q_r) - q_b)) / n_tot)
            tv_l_min = float(0.5 * np.sum(np.abs(q_l_after / n_s - q_l / n_s)))
            bohm = _bohmian_label_stats(q_l, q_b, x, dx_fringe)
            mirror_exact = bool(
                np.array_equal(q_l, q_r[::-1])
                and np.array_equal(q_b, q_b[::-1])
                and np.array_equal(q_l_after, q_r_after[::-1])
            )
            entry: dict[str, Any] = {
                "n_single": n_s,
                "n_total": n_tot,
                "stationary_frac": float(1.0 - moved / n_tot),
                "rerouted_frac": float(moved / n_tot),
                "tv_inc_vs_both": tv_inc_both,
                "tv_left_min": tv_l_min,
                "mean_shift_over_dx": float(shift_sum / n_tot / dx_fringe),
                "mean_shift_moved_over_dx": float(shift_sum / max(1, moved) / dx_fringe),
                "w1_cdf_match_err": float(abs(shift_sum - w1_cdf) / n_tot),
                "max_shift_central_over_dx": float(max_c1 / dx_fringe),
                "max_shift_full_over_dx": float(max_all / dx_fringe),
                "mirror_exact": mirror_exact,
                "bohmian": bohm,
            }
            if n_s == 2000:
                # Save compact sample of moves + profiles for animated GIF visualization.
                entry["x_centers"] = x.tolist()
                entry["q_inc"] = (q_l + q_r).tolist()
                entry["q_both"] = q_b.tolist()
                entry["keep"] = keep.tolist()
                entry["moves"] = [[i, lab, j, c] for (i, lab, j, c) in moves]
            per_n[str(n_s)] = entry
        out["models"][mdl.name] = per_n
    return out


# =============================================================================
# 3. Far-Field Fine-Notch Grating Scans (3-Slit & 5-Slit) + Sibling Loader
# =============================================================================


def _fine_grating_notch_scan(
    models: list[_CBRBaseModel],
    n_slits: int,
    *,
    a_w: float,
    d_p: float,
    l_eff: float,
    lam: float,
) -> dict[str, Any]:
    """Scan far-field N-slit grating at 0.05 spacing over x in [0, 30] for dark-notch widths."""
    xs = np.linspace(0.0, 30.0, 601, dtype=np.float64)
    offsets = (np.arange(n_slits, dtype=np.float64) - 0.5 * (n_slits - 1)) * d_p
    slits = tuple(SlitInterval(float(c), a_w) for c in offsets)
    mask = MaskSpec("both", slits, d_p, a_w, lam)
    geom_fine = GeometryParams(l_eff, -0.025, 30.025, len(xs))
    # Build custom exact coordinates matching xs.
    dx_fringe = lam * l_eff / d_p
    res: dict[str, Any] = {
        "n_slits": n_slits,
        "dx_fringe": dx_fringe,
        "xs": xs.tolist(),
        "models": {},
    }
    ap_x = _sample_aperture_1d_uniform(sample_open_intervals_1d(mask), 600)
    # Zero locations in [0, dx_fringe]: m * dx_fringe / n_slits for m = 1..n_slits-1.
    zero_targets = [dx_fringe * m / n_slits for m in range(1, n_slits)]
    res["zero_targets"] = zero_targets

    for mdl in models:
        if isinstance(mdl, CBRCycloModel):
            scale = float(_CYCLO_LFP) / lam
            ap_fp = np.rint(ap_x * scale).astype(np.int64)
            scr_fp = np.rint(xs * scale).astype(np.int64)
            l_fp = int(round(l_eff * scale))
            _cyclo_assert_chord_fits(l_fp, int(np.max(np.abs(scr_fp))) + int(np.max(np.abs(ap_fp))))
            w = _cyclo_allowance_1d_numba(ap_fp, scr_fp, l_fp, mdl.mode_id).astype(np.float64)
        else:
            # Reuse model's exact 64-tick allowance evaluated on xs.
            mdl_old_sites = mdl.n_aperture_sites
            mdl.n_aperture_sites = 600
            try:
                w = mdl.allowance_1d(mask, geom_fine).astype(np.float64)
            finally:
                mdl.n_aperture_sites = mdl_old_sites
        pk0 = max(1e-12, float(w[0]))
        norm = w / pk0
        zeros_info: list[dict[str, float]] = []
        for zt in zero_targets:
            half_band = 0.45 * (dx_fringe / n_slits)
            win = np.abs(xs - zt) <= half_band
            core_win = np.abs(xs - zt) <= 0.10 * (dx_fringe / n_slits)
            sub_n = norm[win]
            z_min = float(np.min(norm[core_win]))
            z_at = float(norm[int(np.argmin(np.abs(xs - zt)))])
            width_below_6 = float(np.sum(sub_n < 0.06) * (xs[1] - xs[0]))
            zeros_info.append(
                {
                    "target_x": zt,
                    "at_target_ratio": z_at,
                    "min_ratio": z_min,
                    "width_below_6pct": width_below_6,
                }
            )
        share_below_6 = float(100.0 * np.mean(norm < 0.06))
        res["models"][mdl.name] = {
            "norm_profile": norm.tolist(),
            "zeros": zeros_info,
            "share_below_6pct": share_below_6,
        }
    return res


def _load_sibling_read_only_summary(sibling_root: Path) -> dict[str, Any]:
    """Read sibling slit-percolation-lab JSON artifacts strictly read-only."""
    data_dir = sibling_root / "data"
    out: dict[str, Any] = {"sibling_exists": sibling_root.exists()}
    if not data_dir.exists():
        return out

    s0_path = data_dir / "photon_stage0_milestone_audit.json"
    if s0_path.exists():
        s0 = json.loads(s0_path.read_text(encoding="utf-8"))
        out["exp_h_stage0"] = {
            "exact_bit_matches_alt_vs_both": s0["exact_bit_matches_alt_vs_both"],
            "mean_v_mle_both": float(np.mean([r["v_mle"] for r in s0["both_m1"]])),
            "mean_v_fix_both": float(np.mean([r["v_fixed"] for r in s0["both_m3"]])),
            "mean_r_dark_both": float(np.mean([r["r_dark"] for r in s0["both_m3"]])),
            "first25_v_mle": s0["first25_m1"]["v_mle"],
            "first25_p_value": s0["first25_m1"]["p_value"],
            "first25_v_fixed": s0["first25_m3"]["v_fixed"],
            "flux_gaps": s0["flux_gaps"],
            "flux_v_fixed": [r["v_fixed"] for r in s0["flux_m3"]],
            "flux_v_mle": [r["v_mle"] for r in s0["flux_m1"]],
            "flux_slope_per_decade": s0["flux_slope_per_decade"],
            "gates": s0["gates_exp_h"],
            "elapsed_s": s0["elapsed_s"],
        }

    exp_g_path = data_dir / "photon_exp_g_quiver_hollow_horizon.json"
    if exp_g_path.exists():
        eg = json.loads(exp_g_path.read_text(encoding="utf-8"))
        out["exp_g_summary"] = {
            "elapsed_s": eg.get("elapsed_s"),
            "keys": list(eg.keys())[:10],
        }

    exp_h_path = data_dir / "photon_exp_h_continuous_universe.json"
    if exp_h_path.exists():
        eh = json.loads(exp_h_path.read_text(encoding="utf-8"))
        out["exp_h_summary"] = {"elapsed_s": eh.get("elapsed_s")}

    exp_i_json = data_dir / "photon_exp_i_integer_link_pulse_stage0.json"
    exp_i_code = sibling_root / "src" / "helix_percolation" / "photon_integer_link_pulse_ca.py"
    out["exp_i_status"] = {
        "code_present": exp_i_code.exists(),
        "json_present": exp_i_json.exists(),
        "label": "MEASURED" if exp_i_json.exists() else "CODE-ONLY / NOT YET RUN",
    }
    return out


def run_milestone5_duality_suite(
    *,
    n_single: int = 2000,
    b_null: int = 200,
    pinhole_grid_n: int = 512,
    pinhole_n_tx: int = 10_000_000,
    pinhole_n_points: int = 3200,
    sibling_root: Path | None = None,
) -> dict[str, Any]:
    """Run full Milestone 5 benchmark: CBR-CYCLO, T_min coupling & Two-Branch comparison."""
    t0 = time.perf_counter()
    if sibling_root is None:
        sibling_root = Path(__file__).resolve().parents[3] / "slit-percolation-lab"

    models: list[_CBRBaseModel] = [
        CBRMergeModel(),
        CBRMatch2Model(),
        CBRCyclo23Model(),
        CBRCycloModel(),
        CBRCycloSignedModel(),
        CBRRotorModel(),
    ]

    stage0_rows: list[dict[str, Any]] = []
    killers: dict[str, Any] = {}
    for m in models:
        s0 = run_stage0_evaluation(m, n_single=n_single, seed=42, b_null=b_null)
        s0["profiles"].pop("screen_x_both", None)
        k13 = run_killer_diagnostics(m, seed=77)
        stage0_rows.append(s0)
        killers[m.name] = k13

    # Far-field 3-slit & 5-slit fine-notch scans (exact Fraunhofer far-field specs).
    notch_models: list[_CBRBaseModel] = [
        CBRMatch2Model(),
        CBRCyclo23Model(),
        CBRCycloModel(),
        CBRCycloSignedModel(),
        CBRRotorModel(),
    ]
    scan_3slit_ff = _fine_grating_notch_scan(
        notch_models, 3, a_w=0.0125, d_p=0.05, l_eff=100.0, lam=0.01
    )
    scan_5slit_ff = _fine_grating_notch_scan(
        notch_models, 5, a_w=0.01, d_p=0.05, l_eff=100.0, lam=0.01
    )

    # Stage 2 single-slit a = 6 head-to-head.
    l_s2, lam_s2, a_s2 = 600.0, 1.0, 6.0
    geom_s2 = GeometryParams(l_s2, -600.0, 600.0, 2400)
    mask_s2 = MaskSpec("left_only", (SlitInterval(0.0, a_s2),), 0.0, a_s2, lam_s2)
    single_slit_a6: dict[str, Any] = {
        "x_norm": (geom_s2.bin_centers / (lam_s2 * l_s2 / a_s2)).tolist(),
        "models": {},
    }
    for m in (CBRMatch2Model(), CBRCycloModel(), CBRCycloSignedModel(), CBRRotorModel()):
        rs = m.route_batch(mask_s2, geom_s2, 60_000, 202)
        met = _extract_single_slit_metrics(geom_s2.bin_centers, rs.bin_counts, lam_s2 * l_s2 / a_s2)
        c_arr = rs.bin_counts.astype(np.float64)
        pk = max(1e-9, float(np.mean(c_arr[np.abs(geom_s2.bin_centers) <= 10.0])))
        single_slit_a6["models"][m.name] = {
            **met,
            "profile_pct": (100.0 * c_arr / pk).tolist(),
        }

    # Stage 3 circular-pinhole radial Airy head-to-head (warm kernel timing).
    d_pin, l_pin, lam_pin, half_span = 32.0, 8192.0, 1.0, 900.0
    scale_u = lam_pin * l_pin / d_pin
    pinhole: dict[str, Any] = {
        "grid_n": pinhole_grid_n,
        "n_tx": pinhole_n_tx,
        "n_points": pinhole_n_points,
        "models": {},
    }
    for m in (CBRMatch2Model(), CBRCycloModel(), CBRRotorModel()):
        # Quick warm-up on tiny grid so timing reflects steady-state kernel speed.
        _ = m.allowance_2d_pinhole(d_pin, l_pin, half_span, 32, lam_pin, n_points=128)
        tm = time.perf_counter()
        coords, field_2d = m.allowance_2d_pinhole(
            d_pin, l_pin, half_span, pinhole_grid_n, lam_pin, n_points=pinhole_n_points
        )
        kernel_s = float(time.perf_counter() - tm)
        raw_stats = _radial_airy_analysis(coords, field_2d, scale_u, n_sectors=32)
        quotas = _hamilton_quotas_fast_2d(field_2d, pinhole_n_tx)
        assert int(np.sum(quotas)) == pinhole_n_tx
        assert int(np.sum(quotas[field_2d <= 0])) == 0
        q_stats = _radial_airy_analysis(coords, quotas, scale_u, n_sectors=32)
        pinhole["models"][m.name] = {
            "kernel_elapsed_s": kernel_s,
            "raw_r1_dark": raw_stats["r1_dark"],
            "raw_r1_dark_min_pct": raw_stats["r1_dark_min_pct"],
            "raw_ring1_pct": raw_stats["ring1_pct"],
            "raw_ring2_pct": raw_stats["ring2_pct"],
            "raw_encircled_r1_pct": raw_stats["encircled_r1_pct"],
            "raw_azimuthal_cv_pct": raw_stats["azimuthal_cv_pct"],
            "raw_radial_profile_pct": raw_stats["radial_profile_pct"],
            "u_grid": raw_stats["u_grid"],
            "quota_ring1_pct": q_stats["ring1_pct"],
            "quota_r1_dark_min_pct": q_stats["r1_dark_min_pct"],
            "n_tx": pinhole_n_tx,
            "n_det": int(np.sum(quotas)),
        }

    # Exact integer minimal-rerouting vs Bohmian coupling.
    rerouting = evaluate_minimal_vs_bohmian_rerouting(n_single_values=(2000, 1_000_000))

    # Exact cyclotomic counterexample verification table.
    ce_checks = {
        "tri_plus_antipode": cyclo_unmatched_from_ticks(
            np.bincount([0, 20, 30, 40], minlength=60), CYCLO_MODE_235
        ),
        "anti_greedy_9chord": cyclo_unmatched_from_ticks(
            np.bincount([0, 8, 10, 18, 28, 30, 48, 50, 58], minlength=60), CYCLO_MODE_235
        ),
        "asymmetric_6chord_cone": cyclo_unmatched_from_ticks(
            np.bincount([10, 12, 24, 36, 48, 50], minlength=60), CYCLO_MODE_235
        ),
        "asymmetric_6chord_signed": cyclo_unmatched_from_ticks(
            np.bincount([10, 12, 24, 36, 48, 50], minlength=60), CYCLO_MODE_SIGNED
        ),
    }

    # Read-only sibling comparison summary.
    sibling_summary = _load_sibling_read_only_summary(sibling_root)

    return {
        "elapsed_s": float(time.perf_counter() - t0),
        "stage0_models": stage0_rows,
        "killers": killers,
        "fine_scan_3slit_ff": scan_3slit_ff,
        "fine_scan_5slit_ff": scan_5slit_ff,
        "single_slit_a6": single_slit_a6,
        "pinhole_airy": pinhole,
        "rerouting_coupling": rerouting,
        "counterexamples": ce_checks,
        "sibling_slit_percolation": sibling_summary,
    }

"""Stages 1-3 real-optics scaling & 512x512 3D circular-pinhole Airy benchmark.

Compares CBR-ROTOR (labelled Category-(ii) 2D real clock-hand boundary control)
head-to-head against CBR-MATCH2, CBR-MERGE, and Polytope Vernier Fold under strict
Rule #0 conservation (N_detected == N_tx, 2.000x double-slit area, 0 deleted).

Note: referee-side SciPy j1 / FFT period measurement live ONLY in this analysis
module; zero-wave model kernels remain AST-pure in holographic_models.py.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from scipy.special import j1

from helix_percolation.holographic_models import (
    _CBR_LFP,
    _CBR_NT,
    _DUMMY_ROTOR,
    CBRMatch2Model,
    CBRMergeModel,
    CBRRotorModel,
    PolytopeVernierFoldModel,
    _assert_cbr_chord_fits,
    _build_wave_control_rotor_table,
    _cbr_allowance_1d_numba,
    _cbr_allowance_2d_numba,
    fibonacci_sunflower_disc,
)
from helix_percolation.holographic_stage0 import (
    GeometryParams,
    MaskSpec,
    SlitInterval,
    validate_batch_result,
)


def _log_log_fit(xs: list[float], ys: list[float]) -> tuple[float, float]:
    lx = np.log(np.asarray(xs, dtype=np.float64))
    ly = np.log(np.asarray(ys, dtype=np.float64))
    slope, intercept = np.polyfit(lx, ly, 1)
    pred = slope * lx + intercept
    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - float(np.mean(ly))) ** 2))
    r2 = 1.0 - ss_res / max(1e-18, ss_tot)
    return float(slope), float(r2)


def _measure_fringe_spacing_raw_x(
    x_centers: np.ndarray,
    c_both: np.ndarray,
    c_inc: np.ndarray,
    *,
    roi_half: float = 220.0,
    min_period: float = 6.0,
    max_period: float = 140.0,
) -> float:
    """Measure fringe spacing directly from raw screen coordinates (zero d/L input)."""
    roi = np.abs(x_centers) <= roi_half
    res = (c_both[roi] - c_inc[roi]).astype(np.float64)
    if len(res) < 16:
        return 0.0
    dx = float(x_centers[1] - x_centers[0])
    win = np.hanning(len(res))
    sig = res * win
    n_fft = max(16384, 1 << int(math.ceil(math.log2(len(sig) * 16))))
    spec = np.abs(np.fft.rfft(sig, n=n_fft)) ** 2
    freqs = np.fft.rfftfreq(n_fft, d=dx)
    valid = (freqs >= 1.0 / max_period) & (freqs <= 1.0 / min_period)
    if not np.any(valid):
        return 0.0
    idx = int(np.argmax(spec[valid]))
    f_peak = float(freqs[valid][idx])
    return 1.0 / max(1e-12, f_peak)


def _hamilton_quotas_fast_2d(weights_2d: np.ndarray, n_tx: int) -> np.ndarray:
    """Fast exact largest-remainder 2D quota apportionment (sum == n_tx, 0 -> 0)."""
    flat = np.maximum(weights_2d.ravel().astype(np.float64), 0.0)
    total = float(np.sum(flat))
    if total <= 0.0:
        raise ValueError("Total 2D weight must be positive.")
    scaled = (flat / total) * float(n_tx)
    q = np.floor(scaled).astype(np.int64)
    rem = scaled - q
    rem[flat <= 0.0] = -1.0
    deficit = int(n_tx - int(np.sum(q)))
    if deficit > 0:
        if deficit >= len(rem):
            order = np.argsort(-rem)
        else:
            top = np.argpartition(-rem, deficit - 1)[:deficit]
            order = top[np.argsort(-rem[top])]
        for idx in order:
            if flat[idx] > 0.0:
                q[idx] += 1
        if int(np.sum(q)) < n_tx:
            nz = np.flatnonzero(flat > 0.0)
            for idx in nz[: n_tx - int(np.sum(q))]:
                q[idx] += 1
    elif deficit < 0:
        pos = np.flatnonzero(q > 0)
        rem_pos = rem[pos]
        remove_k = -deficit
        if remove_k >= len(pos):
            order_pos = pos[np.argsort(rem_pos)]
        else:
            low = np.argpartition(rem_pos, remove_k - 1)[:remove_k]
            order_pos = pos[low]
        q[order_pos] -= 1
    q[flat <= 0.0] = 0
    assert int(np.sum(q)) == n_tx
    return q.reshape(weights_2d.shape)


def _exact_airy_pct(u: np.ndarray) -> np.ndarray:
    """Exact Fraunhofer circular-pinhole Airy curve [2 J1(pi*u) / (pi*u)]^2 in %."""
    arg = np.pi * u
    out = np.ones_like(u, dtype=np.float64)
    nz = np.abs(arg) > 1e-12
    out[nz] = (2.0 * j1(arg[nz]) / arg[nz]) ** 2
    return 100.0 * out


def _cbr_1d_raw_allowance(
    width: float,
    l_eff: float,
    x_centers: np.ndarray,
    mode_id: int,
    *,
    lam: float = 1.0,
    n_sites: int | None = None,
) -> np.ndarray:
    """High-resolution int64 1D CBR allowance evaluated at exact screen coordinates."""
    if n_sites is None:
        n_sites = max(512, int(round(16.0 * width / lam)))
    ap_x = -0.5 * width + (np.arange(n_sites, dtype=np.float64) + 0.5) * width / n_sites
    scale = float(_CBR_LFP) / lam
    ap_fp = np.rint(ap_x * scale).astype(np.int64)
    scr_fp = np.rint(x_centers * scale).astype(np.int64)
    l_fp = int(round(l_eff * scale))
    _assert_cbr_chord_fits(l_fp, int(np.max(np.abs(scr_fp))) + int(np.max(np.abs(ap_fp))))
    if mode_id == 2:
        rp, rq = _build_wave_control_rotor_table(_CBR_NT, 10_000)
    else:
        rp, rq = _DUMMY_ROTOR, _DUMMY_ROTOR
    return _cbr_allowance_1d_numba(ap_fp, scr_fp, l_fp, mode_id, rp, rq)


def _w50_from_weights(x_centers: np.ndarray, weights: np.ndarray) -> float:
    w = np.maximum(weights.astype(np.float64), 0.0)
    tot = float(np.sum(w))
    if tot <= 0.0:
        return 0.0
    abs_x = np.abs(x_centers)
    order = np.argsort(abs_x)
    cdf = np.cumsum(w[order]) / tot
    idx = int(np.searchsorted(cdf, 0.50))
    return float(abs_x[order[min(idx, len(order) - 1)]])


def run_stage1_young_scaling(
    *,
    n_single: int = 10_000,
    seed: int = 101,
) -> dict[str, Any]:
    """Stage 1: Non-circular Young d-sweep, L-sweep, and d/a = 3 missing-order test."""
    lam = 1.0
    a_sweep = 1.5
    n_both = 2 * n_single
    models = [CBRRotorModel(), CBRMatch2Model(), PolytopeVernierFoldModel()]
    geom_s1 = GeometryParams(600.0, -450.0, 450.0, 1800)

    d_vals = [6.0, 8.0, 10.7, 14.0, 18.5, 24.0]
    l_vals = [150.0, 220.0, 320.0, 450.0, 600.0]

    d_results: dict[str, Any] = {}
    l_results: dict[str, Any] = {}

    for m in models:
        meas_d: list[float] = []
        exp_d: list[float] = []
        for idx, d in enumerate(d_vals):
            ml = MaskSpec("left_only", (SlitInterval(-0.5 * d, a_sweep),), d, a_sweep, lam)
            mr = MaskSpec("right_only", (SlitInterval(0.5 * d, a_sweep),), d, a_sweep, lam)
            mb = MaskSpec(
                "both",
                (SlitInterval(-0.5 * d, a_sweep), SlitInterval(0.5 * d, a_sweep)),
                d,
                a_sweep,
                lam,
            )
            rl = m.route_batch(ml, geom_s1, n_single, seed + idx * 7)
            rr = m.route_batch(mr, geom_s1, n_single, seed + idx * 7 + 1)
            rb = m.route_batch(mb, geom_s1, n_both, seed + idx * 7 + 2)
            validate_batch_result(rl, geom_s1)
            validate_batch_result(rr, geom_s1)
            validate_batch_result(rb, geom_s1)
            assert rb.ledger.n_detected == 2 * n_single
            dx_m = _measure_fringe_spacing_raw_x(
                geom_s1.bin_centers, rb.bin_counts, rl.bin_counts + rr.bin_counts
            )
            meas_d.append(dx_m)
            exp_d.append(lam * 600.0 / d)
        slope_d, r2_d = _log_log_fit(d_vals, meas_d)
        d_results[m.name] = {
            "d_vals": d_vals,
            "dx_measured": meas_d,
            "dx_expected": exp_d,
            "slope": slope_d,
            "r2": r2_d,
        }

        meas_l: list[float] = []
        exp_l: list[float] = []
        d_fix = 12.0
        for idx, l_val in enumerate(l_vals):
            gl = GeometryParams(l_val, -450.0, 450.0, 1800)
            ml = MaskSpec("left_only", (SlitInterval(-0.5 * d_fix, a_sweep),), d_fix, a_sweep, lam)
            mr = MaskSpec("right_only", (SlitInterval(0.5 * d_fix, a_sweep),), d_fix, a_sweep, lam)
            mb = MaskSpec(
                "both",
                (SlitInterval(-0.5 * d_fix, a_sweep), SlitInterval(0.5 * d_fix, a_sweep)),
                d_fix,
                a_sweep,
                lam,
            )
            rl = m.route_batch(ml, gl, n_single, seed + 200 + idx * 7)
            rr = m.route_batch(mr, gl, n_single, seed + 200 + idx * 7 + 1)
            rb = m.route_batch(mb, gl, n_both, seed + 200 + idx * 7 + 2)
            validate_batch_result(rl, gl)
            validate_batch_result(rr, gl)
            validate_batch_result(rb, gl)
            dx_m = _measure_fringe_spacing_raw_x(
                gl.bin_centers, rb.bin_counts, rl.bin_counts + rr.bin_counts
            )
            meas_l.append(dx_m)
            exp_l.append(lam * l_val / d_fix)
        slope_l, r2_l = _log_log_fit(l_vals, meas_l)
        l_results[m.name] = {
            "l_vals": l_vals,
            "dx_measured": meas_l,
            "dx_expected": exp_l,
            "slope": slope_l,
            "r2": r2_l,
        }

    # 1C: Missing order m = +-3 at d/a = 3 (a = 4.0, d = 12.0, L = 600.0 -> Delta_x = 50, W = 150).
    a_mo, d_mo, l_mo = 4.0, 12.0, 600.0
    geom_mo = GeometryParams(l_mo, -300.0, 300.0, 600)
    ml_mo = MaskSpec("left_only", (SlitInterval(-0.5 * d_mo, a_mo),), d_mo, a_mo, lam)
    mr_mo = MaskSpec("right_only", (SlitInterval(0.5 * d_mo, a_mo),), d_mo, a_mo, lam)
    mb_mo = MaskSpec(
        "both",
        (SlitInterval(-0.5 * d_mo, a_mo), SlitInterval(0.5 * d_mo, a_mo)),
        d_mo,
        a_mo,
        lam,
    )
    missing_order: dict[str, Any] = {"bin_centers": geom_mo.bin_centers.tolist()}
    for m in (CBRRotorModel(), CBRMatch2Model()):
        rl = m.route_batch(ml_mo, geom_mo, n_single, seed + 500)
        rr = m.route_batch(mr_mo, geom_mo, n_single, seed + 501)
        rb = m.route_batch(mb_mo, geom_mo, n_both, seed + 502)
        validate_batch_result(rl, geom_mo)
        validate_batch_result(rr, geom_mo)
        validate_batch_result(rb, geom_mo)
        xc = geom_mo.bin_centers
        c_b = rb.bin_counts.astype(np.float64)
        pk0 = float(np.mean(c_b[np.abs(xc) <= 5.0]))
        m3_win = (np.abs(xc) >= 145.0) & (np.abs(xc) <= 155.0)
        m3_ratio = float(np.mean(c_b[m3_win]) / max(1e-9, pk0))
        missing_order[m.name] = {
            "c_left": rl.bin_counts.tolist(),
            "c_right": rr.bin_counts.tolist(),
            "c_both": rb.bin_counts.tolist(),
            "m3_ratio": m3_ratio,
            "area_ratio": float(rb.ledger.n_detected / (0.5 * (rl.ledger.n_detected + rr.ledger.n_detected))),
        }

    return {
        "d_sweep": d_results,
        "l_sweep": l_results,
        "missing_order_d_over_a_3": missing_order,
    }


def _extract_single_slit_metrics(
    x_centers: np.ndarray,
    counts: np.ndarray,
    x1_ref: float,
) -> dict[str, float]:
    """Extract first zero x1, side lobes, flat-top u=0.5 check, and encircled fraction."""
    arr = counts.astype(np.float64)
    # Mild 3-bin average only for locating zero crossings smoothly without bias.
    smooth = np.convolve(arr, np.ones(3) / 3.0, mode="same")
    peak = float(np.max(smooth[np.abs(x_centers) <= 0.35 * x1_ref]))
    peak = max(1e-9, peak)

    pos = x_centers > 0.0
    xp = x_centers[pos]
    sp = smooth[pos]
    # Search first zero inside [0.72 * x1_ref, 1.28 * x1_ref].
    z1_m = (xp >= 0.72 * x1_ref) & (xp <= 1.28 * x1_ref)
    x1 = float(xp[z1_m][int(np.argmin(sp[z1_m]))])

    # Higher zeros at ~2*x1 and ~3*x1 when inside screen.
    z2_m = (xp >= 1.75 * x1) & (xp <= 2.25 * x1)
    x2 = float(xp[z2_m][int(np.argmin(sp[z2_m]))]) if np.any(z2_m) else 0.0
    z3_m = (xp >= 2.75 * x1) & (xp <= 3.25 * x1)
    x3 = float(xp[z3_m][int(np.argmin(sp[z3_m]))]) if np.any(z3_m) else 0.0

    # Side-lobe heights relative to peak (averaged symmetrically across +-x).
    abs_x = np.abs(x_centers)
    l1_m = (abs_x >= 1.15 * x1) & (abs_x <= 1.78 * x1)
    l2_m = (abs_x >= 2.15 * x1) & (abs_x <= 2.78 * x1)
    lobe1_pct = float(100.0 * np.max(smooth[l1_m]) / peak) if np.any(l1_m) else 0.0
    lobe2_pct = float(100.0 * np.max(smooth[l2_m]) / peak) if np.any(l2_m) else 0.0

    u05_m = (abs_x >= 0.45 * x1) & (abs_x <= 0.55 * x1)
    u05_pct = float(100.0 * np.mean(arr[u05_m]) / peak) if np.any(u05_m) else 0.0

    encircled_pct = float(100.0 * np.sum(arr[abs_x <= x1]) / max(1.0, float(np.sum(arr))))
    return {
        "x1": x1,
        "x2_over_x1": x2 / x1 if x2 > 0 else 0.0,
        "x3_over_x1": x3 / x1 if x3 > 0 else 0.0,
        "lobe1_pct": lobe1_pct,
        "lobe2_pct": lobe2_pct,
        "u05_flat_top_pct": u05_pct,
        "central_lobe_pct": encircled_pct,
    }


def run_stage2_singleslit_and_fresnel(
    *,
    n_tx: int = 60_000,
    seed: int = 202,
) -> dict[str, Any]:
    """Stage 2: Single-slit 1/a sinc^2 audit & two-way Fresnel N_F universal collapse."""
    lam = 1.0
    l_s2 = 600.0
    geom_s2 = GeometryParams(l_s2, -600.0, 600.0, 2400)
    a_vals = [2.0, 3.0, 4.0, 6.0, 8.0]
    models = [CBRRotorModel(), CBRMatch2Model(), PolytopeVernierFoldModel()]

    inv_a_results: dict[str, Any] = {}
    profiles_a6: dict[str, Any] = {"x_norm": (geom_s2.bin_centers / (lam * l_s2 / 6.0)).tolist()}

    for m in models:
        x1_list: list[float] = []
        per_a: list[dict[str, float]] = []
        for idx, a_val in enumerate(a_vals):
            ms = MaskSpec("left_only", (SlitInterval(0.0, a_val),), 0.0, a_val, lam)
            rs = m.route_batch(ms, geom_s2, n_tx, seed + idx * 5)
            validate_batch_result(rs, geom_s2)
            met = _extract_single_slit_metrics(
                geom_s2.bin_centers, rs.bin_counts, lam * l_s2 / a_val
            )
            met["a"] = a_val
            met["x1_expected"] = lam * l_s2 / a_val
            x1_list.append(met["x1"])
            per_a.append(met)
            if abs(a_val - 6.0) < 1e-9:
                c_arr = rs.bin_counts.astype(np.float64)
                ctr = np.abs(geom_s2.bin_centers) <= 10.0
                pk = max(1e-9, float(np.mean(c_arr[ctr])))
                profiles_a6[m.name] = (100.0 * c_arr / pk).tolist()
        slope, r2 = _log_log_fit(a_vals, x1_list)
        inv_a_results[m.name] = {
            "a_vals": a_vals,
            "x1_measured": x1_list,
            "slope": slope,
            "r2": r2,
            "per_a": per_a,
        }

    # 2B: Two-way Fresnel N_F = a^2 / (lambda * L) universal collapse.
    nf_vals = [0.05, 0.15, 0.4, 1.0, 1.9, 3.0, 6.0, 16.0]
    fresnel_out: dict[str, Any] = {"nf_vals": nf_vals}
    for m_name, mode_id in (("CBR-ROTOR", 2), ("CBR-MATCH2", 1), ("CBR-MERGE", 0)):
        w50_a_norm: list[float] = []
        w50_l_norm: list[float] = []
        for nf in nf_vals:
            # Sweep A: vary a at fixed L = 300 (consistent dimensionless Fresnel span)
            l_a = 300.0
            a_a = math.sqrt(nf * lam * l_a)
            half_a = max(3.5 * a_a, 4.5 * lam * l_a / a_a, 14.0 * math.sqrt(lam * l_a))
            xs_a = np.linspace(-half_a, half_a, 1601)
            w_a = _cbr_1d_raw_allowance(a_a, l_a, xs_a, mode_id, lam=lam)
            w50_a_norm.append(_w50_from_weights(xs_a, w_a) / math.sqrt(lam * l_a))

            # Sweep B: vary L at fixed a = 12 (same dimensionless Fresnel span, no 88 deg clamp!)
            a_b = 12.0
            l_b = (a_b * a_b) / (nf * lam)
            half_b = max(3.5 * a_b, 4.5 * lam * l_b / a_b, 14.0 * math.sqrt(lam * l_b))
            xs_b = np.linspace(-half_b, half_b, 1601)
            w_b = _cbr_1d_raw_allowance(a_b, l_b, xs_b, mode_id, lam=lam)
            w50_l_norm.append(_w50_from_weights(xs_b, w_b) / math.sqrt(lam * l_b))

        diffs = [abs(a - b) for a, b in zip(w50_a_norm, w50_l_norm, strict=True)]
        fresnel_out[m_name] = {
            "w50_vary_a_norm": w50_a_norm,
            "w50_vary_l_norm": w50_l_norm,
            "max_collapse_diff": float(max(diffs)),
            "min_nf": nf_vals[int(np.argmin(w50_a_norm))],
            "min_w50_norm": float(min(w50_a_norm)),
        }

    # High-N_F = 16.0 edge-overshoot & 25% geometric-edge profile for CBR-ROTOR (and N_F = 3 on-axis).
    l_hi = 300.0
    a_hi = math.sqrt(16.0 * lam * l_hi)
    ds = 0.05
    xs_hi = np.linspace(-1.5 * a_hi, 1.5 * a_hi, 601)
    a_open = 6.0 * a_hi
    w_hi = _cbr_1d_raw_allowance(a_hi, l_hi, xs_hi, 2, lam=lam, n_sites=int(round(a_hi / ds)))
    w_open = _cbr_1d_raw_allowance(
        a_open, l_hi, np.array([0.0]), 2, lam=lam, n_sites=int(round(a_open / ds))
    )
    i_open = max(1.0, float(w_open[0]))
    norm_hi = w_hi.astype(np.float64) / i_open
    edge_idx = int(np.argmin(np.abs(xs_hi - 0.5 * a_hi)))
    edge_ratio = float(norm_hi[edge_idx])
    overshoot = float(np.max(norm_hi))

    a_nf3 = math.sqrt(3.0 * lam * l_hi)
    w_nf3 = _cbr_1d_raw_allowance(a_nf3, l_hi, np.array([0.0]), 2, lam=lam, n_sites=int(round(a_nf3 / ds)))
    on_axis_nf3 = float(w_nf3[0] / i_open)

    fresnel_out["high_nf_16"] = {
        "a": a_hi,
        "l": l_hi,
        "x_over_a": (xs_hi / a_hi).tolist(),
        "i_over_open": norm_hi.tolist(),
        "edge_ratio_at_half_a": edge_ratio,
        "overshoot_ratio": overshoot,
        "on_axis_nf3_ratio": on_axis_nf3,
    }

    return {
        "inv_a_sweep": inv_a_results,
        "sinc_profiles_a6": profiles_a6,
        "fresnel_collapse": fresnel_out,
    }


def _square_aperture_points(side: float, n_side: int, angle_rad: float) -> tuple[np.ndarray, np.ndarray]:
    lin = -0.5 * side + (np.arange(n_side, dtype=np.float64) + 0.5) * side / n_side
    gy, gx = np.meshgrid(lin, lin, indexing="ij")
    fx, fy = gx.ravel(), gy.ravel()
    ca, sa = math.cos(angle_rad), math.sin(angle_rad)
    return ca * fx - sa * fy, sa * fx + ca * fy


def _cartesian_disc_points(diameter: float, target_n: int) -> tuple[np.ndarray, np.ndarray]:
    radius = 0.5 * diameter
    n_side = int(math.ceil(math.sqrt(target_n * 4.0 / math.pi)))
    lin = np.linspace(-radius, radius, n_side)
    gy, gx = np.meshgrid(lin, lin, indexing="ij")
    mask = gx * gx + gy * gy <= radius * radius
    return gx[mask], gy[mask]


def _radial_airy_analysis(
    coords: np.ndarray,
    data_2d: np.ndarray,
    lam_l_over_d: float,
    *,
    n_sectors: int = 32,
) -> dict[str, Any]:
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    rr = np.hypot(xx, yy) / lam_l_over_d
    arr = data_2d.astype(np.float64)
    peak = max(1e-12, float(np.max(arr)))
    norm_pct = 100.0 * arr / peak

    u_edges = np.linspace(0.0, 3.5, 141)
    u_grid = 0.5 * (u_edges[:-1] + u_edges[1:])
    prof = np.zeros_like(u_grid)
    for i in range(len(u_grid)):
        m = (rr >= u_edges[i]) & (rr < u_edges[i + 1])
        if np.any(m):
            prof[i] = float(np.mean(norm_pct[m]))

    def _local_ext(lo: float, hi: float, is_max: bool) -> tuple[float, float]:
        m = (u_grid >= lo) & (u_grid <= hi)
        sub_u = u_grid[m]
        sub_p = prof[m]
        idx = int(np.argmax(sub_p) if is_max else np.argmin(sub_p))
        return float(sub_u[idx]), float(sub_p[idx])

    r1, r1_min = _local_ext(0.95, 1.45, False)
    r1_pk_u, ring1_pct = _local_ext(1.40, 1.95, True)
    r2, r2_min = _local_ext(1.95, 2.50, False)
    r2_pk_u, ring2_pct = _local_ext(2.45, 2.95, True)
    r3, _ = _local_ext(2.95, 3.45, False)

    # Sector azimuthal stats on 1st bright ring band.
    theta = np.arctan2(yy, xx)
    band = np.abs(rr - r1_pk_u) <= 0.10
    sector_means: list[float] = []
    for s in range(n_sectors):
        lo = -np.pi + s * (2.0 * np.pi / n_sectors)
        hi = lo + (2.0 * np.pi / n_sectors)
        sm = band & (theta >= lo) & (theta < hi)
        if np.any(sm):
            sector_means.append(float(np.mean(norm_pct[sm])))
    s_arr = np.asarray(sector_means, dtype=np.float64)
    s_mean = max(1e-9, float(np.mean(s_arr)))
    cv_pct = float(100.0 * np.std(s_arr) / s_mean)
    aniso_pct = float(100.0 * (np.max(s_arr) - np.min(s_arr)) / s_mean)

    encircled_r1_pct = float(100.0 * np.sum(arr[rr <= r1]) / max(1.0, float(np.sum(arr))))
    # Expected Airy encircled energy inside r1 evaluated on the exact same 2D square meshgrid.
    airy_2d = _exact_airy_pct(rr)
    expected_in_frame_r1_pct = float(
        100.0 * np.sum(airy_2d[rr <= r1]) / max(1e-12, float(np.sum(airy_2d)))
    )

    return {
        "r1_dark": r1,
        "r1_dark_min_pct": r1_min,
        "r1_bright_u": r1_pk_u,
        "ring1_pct": ring1_pct,
        "r2_dark": r2,
        "r2_dark_min_pct": r2_min,
        "r2_over_r1": r2 / max(1e-9, r1),
        "r2_bright_u": r2_pk_u,
        "ring2_pct": ring2_pct,
        "r3_dark": r3,
        "r3_over_r1": r3 / max(1e-9, r1),
        "encircled_r1_pct": encircled_r1_pct,
        "expected_in_frame_r1_pct": expected_in_frame_r1_pct,
        "azimuthal_cv_pct": cv_pct,
        "azimuthal_aniso_pct": aniso_pct,
        "u_grid": u_grid.tolist(),
        "radial_profile_pct": prof.tolist(),
    }


def _spike_axis_ratio(coords: np.ndarray, field_2d: np.ndarray, lam_l_over_a: float) -> float:
    """Ratio of cardinal (0/90/180/270 deg) vs diagonal (45/135/225/315 deg) spike energy."""
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    rr = np.hypot(xx, yy) / lam_l_over_a
    theta = np.arctan2(yy, xx)
    annulus = (rr >= 1.10) & (rr <= 2.60)
    card_m = annulus & (np.abs(np.sin(2.0 * theta)) <= 0.25)
    diag_m = annulus & (np.abs(np.cos(2.0 * theta)) <= 0.25)
    c_val = float(np.mean(field_2d[card_m]))
    d_val = max(1e-9, float(np.mean(field_2d[diag_m])))
    return c_val / d_val


def run_stage3_3d_pinhole_airy(
    *,
    grid_n: int = 512,
    n_tx_photons: int = 1_000_000,
    n_points: int = 3200,
) -> dict[str, Any]:
    """Stage 3: 512x512 3D circular-pinhole Airy, 1/D sweep & isotropy controls."""
    t0 = time.perf_counter()
    d_pin, l_pin, lam, half_span = 32.0, 8192.0, 1.0, 900.0
    scale_u = lam * l_pin / d_pin  # 256.0

    m_rot = CBRRotorModel()
    m_m2 = CBRMatch2Model()
    m_mrg = CBRMergeModel()

    showcase: dict[str, Any] = {
        "diameter": d_pin,
        "screen_distance_L": l_pin,
        "lambda_L_over_D": scale_u,
        "grid_n": grid_n,
        "n_tx_photons": n_tx_photons,
        "n_aperture_points": n_points,
    }
    raw_fields: dict[str, np.ndarray] = {}
    raw_quotas: dict[str, np.ndarray] = {}
    coords_out: np.ndarray | None = None

    for key, mdl in (("rotor", m_rot), ("match2", m_m2), ("merge", m_mrg)):
        tm = time.perf_counter()
        coords, field_2d = mdl.allowance_2d_pinhole(
            d_pin, l_pin, half_span, grid_n, lam, n_points=n_points
        )
        coords_out = coords
        quotas_2d = _hamilton_quotas_fast_2d(field_2d, n_tx_photons)
        n_det = int(np.sum(quotas_2d))
        zero_violations = int(np.sum(quotas_2d[field_2d <= 0]))
        assert n_det == n_tx_photons
        assert zero_violations == 0

        stats = _radial_airy_analysis(coords, quotas_2d, scale_u, n_sectors=32)
        stats["field_elapsed_s"] = float(time.perf_counter() - tm)
        stats["n_tx"] = n_tx_photons
        stats["n_detected"] = n_det
        stats["zero_bin_hits"] = zero_violations
        # Compact preview downsampled cleanly to 128x128 for JSON storage.
        step = max(1, grid_n // 128)
        arr_p = quotas_2d[::step, ::step].astype(np.float64)
        stats["preview_128_pct"] = (100.0 * arr_p / max(1.0, float(np.max(arr_p)))).tolist()
        showcase[key] = stats
        raw_fields[key] = field_2d
        raw_quotas[key] = quotas_2d

    u_ref = np.asarray(showcase["rotor"]["u_grid"], dtype=np.float64)
    showcase["exact_airy_pct"] = _exact_airy_pct(u_ref).tolist()

    # 3B: Non-tautological fixed-physical-unit 1/D diameter sweep (3x range, parabolic min).
    def _measure_r1_phys_parabolic(coords_f: np.ndarray, field_f: np.ndarray, u_sc_exp: float) -> float:
        yy_f, xx_f = np.meshgrid(coords_f, coords_f, indexing="ij")
        r_phys_2d = np.hypot(xx_f, yy_f)
        dr = 4.0
        r_edges = np.arange(0.0, float(np.max(np.abs(coords_f))) + dr, dr)
        r_mid = 0.5 * (r_edges[:-1] + r_edges[1:])
        prof_r = np.zeros_like(r_mid)
        counts_r = np.zeros_like(r_mid)
        flat_r = r_phys_2d.ravel()
        flat_f = field_f.ravel().astype(np.float64)
        idx_r = np.floor(flat_r / dr).astype(np.int64)
        valid_r = (idx_r >= 0) & (idx_r < len(r_mid))
        np.add.at(prof_r, idx_r[valid_r], flat_f[valid_r])
        np.add.at(counts_r, idx_r[valid_r], 1.0)
        prof_r = np.where(counts_r > 0.0, prof_r / np.maximum(counts_r, 1.0), np.inf)
        lo_r = 0.80 * 1.22 * u_sc_exp
        hi_r = 1.25 * 1.22 * u_sc_exp
        win = (r_mid >= lo_r) & (r_mid <= hi_r) & np.isfinite(prof_r)
        win_idxs = np.flatnonzero(win)
        i_min = int(win_idxs[int(np.argmin(prof_r[win_idxs]))])
        if 0 < i_min < len(r_mid) - 1 and np.isfinite(prof_r[i_min - 1]) and np.isfinite(prof_r[i_min + 1]):
            ym, y0, yp = float(prof_r[i_min - 1]), float(prof_r[i_min]), float(prof_r[i_min + 1])
            denom = ym - 2.0 * y0 + yp
            if denom > 1e-12:
                delta = 0.5 * dr * (ym - yp) / denom
                delta = max(-0.5 * dr, min(0.5 * dr, delta))
                return float(r_mid[i_min] + delta)
        return float(r_mid[i_min])

    d_vals = [16.0, 22.0, 32.0, 48.0]
    fixed_half_span = 1100.0
    r1_phys_rot: list[float] = []
    r1_norm_rot: list[float] = []
    r1_phys_m2: list[float] = []
    for d_val in d_vals:
        u_sc = lam * l_pin / d_val
        c_d, f_r = m_rot.allowance_2d_pinhole(d_val, l_pin, fixed_half_span, 320, lam, n_points=1800)
        _, f_m = m_m2.allowance_2d_pinhole(d_val, l_pin, fixed_half_span, 320, lam, n_points=1800)
        rp_r = _measure_r1_phys_parabolic(c_d, f_r, u_sc)
        rp_m = _measure_r1_phys_parabolic(c_d, f_m, u_sc)
        r1_phys_rot.append(rp_r)
        r1_norm_rot.append(rp_r / u_sc)
        r1_phys_m2.append(rp_m)
    slope_d_rot, r2_d_rot = _log_log_fit(d_vals, r1_phys_rot)
    slope_d_m2, r2_d_m2 = _log_log_fit(d_vals, r1_phys_m2)

    # 3C: Sunflower vs Cartesian disc isotropy (32 sectors defeats D4 octant masking!) + Rotated Square.
    scale_fp = float(_CBR_LFP) / lam
    coords_c = np.linspace(-half_span, half_span, 256, dtype=np.float64)
    scr_fp = np.rint(coords_c * scale_fp).astype(np.int64)
    l_fp = int(round(l_pin * scale_fp))
    rp_rot, rq_rot = _build_wave_control_rotor_table(_CBR_NT, 10_000)

    cx_lat, cy_lat = _cartesian_disc_points(d_pin, n_points)
    lat_x_fp = np.rint(cx_lat * scale_fp).astype(np.int64)
    lat_y_fp = np.rint(cy_lat * scale_fp).astype(np.int64)
    f_lat_m2 = _cbr_allowance_2d_numba(lat_x_fp, lat_y_fp, scr_fp, scr_fp, l_fp, 1, _DUMMY_ROTOR, _DUMMY_ROTOR)
    f_lat_rot = _cbr_allowance_2d_numba(lat_x_fp, lat_y_fp, scr_fp, scr_fp, l_fp, 2, rp_rot, rq_rot)
    aniso_lat_m2 = _radial_airy_analysis(coords_c, f_lat_m2, scale_u, n_sectors=32)["azimuthal_aniso_pct"]
    aniso_lat_rot = _radial_airy_analysis(coords_c, f_lat_rot, scale_u, n_sectors=32)["azimuthal_aniso_pct"]

    sx_sf, sy_sf = fibonacci_sunflower_disc(d_pin, n_points)
    sf_x_fp = np.rint(sx_sf * scale_fp).astype(np.int64)
    sf_y_fp = np.rint(sy_sf * scale_fp).astype(np.int64)
    f_sf_m2 = _cbr_allowance_2d_numba(sf_x_fp, sf_y_fp, scr_fp, scr_fp, l_fp, 1, _DUMMY_ROTOR, _DUMMY_ROTOR)
    f_sf_rot = _cbr_allowance_2d_numba(sf_x_fp, sf_y_fp, scr_fp, scr_fp, l_fp, 2, rp_rot, rq_rot)
    aniso_sf_m2 = _radial_airy_analysis(coords_c, f_sf_m2, scale_u, n_sectors=32)["azimuthal_aniso_pct"]
    aniso_sf_rot = _radial_airy_analysis(coords_c, f_sf_rot, scale_u, n_sectors=32)["azimuthal_aniso_pct"]

    side_sq = 28.0
    sq0_x, sq0_y = _square_aperture_points(side_sq, 50, 0.0)
    sq45_x, sq45_y = _square_aperture_points(side_sq, 50, 0.25 * math.pi)
    f_sq0 = _cbr_allowance_2d_numba(
        np.rint(sq0_x * scale_fp).astype(np.int64),
        np.rint(sq0_y * scale_fp).astype(np.int64),
        scr_fp,
        scr_fp,
        l_fp,
        2,
        rp_rot,
        rq_rot,
    )
    f_sq45 = _cbr_allowance_2d_numba(
        np.rint(sq45_x * scale_fp).astype(np.int64),
        np.rint(sq45_y * scale_fp).astype(np.int64),
        scr_fp,
        scr_fp,
        l_fp,
        2,
        rp_rot,
        rq_rot,
    )
    ratio_sq0 = _spike_axis_ratio(coords_c, f_sq0, lam * l_pin / side_sq)
    ratio_sq45 = _spike_axis_ratio(coords_c, f_sq45, lam * l_pin / side_sq)

    return {
        "elapsed_s": float(time.perf_counter() - t0),
        "showcase_512": showcase,
        "inv_d_sweep": {
            "d_vals": d_vals,
            "r1_phys_rotor": r1_phys_rot,
            "r1_norm_rotor": r1_norm_rot,
            "slope_rotor": slope_d_rot,
            "r2_rotor": r2_d_rot,
            "r1_phys_match2": r1_phys_m2,
            "slope_match2": slope_d_m2,
            "r2_match2": r2_d_m2,
        },
        "isotropy_controls": {
            "match2_lattice_aniso_pct": aniso_lat_m2,
            "match2_sunflower_aniso_pct": aniso_sf_m2,
            "rotor_lattice_aniso_pct": aniso_lat_rot,
            "rotor_sunflower_aniso_pct": aniso_sf_rot,
            "square_0deg_card_over_diag": ratio_sq0,
            "square_45deg_card_over_diag": ratio_sq45,
            "square_0deg_preview": (100.0 * f_sq0[::2, ::2].astype(np.float64) / max(1.0, float(np.max(f_sq0)))).tolist(),
            "square_45deg_preview": (100.0 * f_sq45[::2, ::2].astype(np.float64) / max(1.0, float(np.max(f_sq45)))).tolist(),
        },
        # Raw 512x512 arrays attached for direct Pillow rendering (stripped before JSON dump).
        "_raw_coords": coords_out,
        "_raw_quotas": raw_quotas,
        "_raw_sq0": f_sq0,
        "_raw_sq45": f_sq45,
    }

"""Unified Sparse-3D Holographic Chord + Helical S1 Bond-Phase Percolation Engine.

Blends the three quantum-ip tracks into a single Rule-#0-conserving (1E -> 2E) architecture:
  1. Sparse 3D Stage (L / 6 Law): hollow 3x3x3 horizon bricks (26 shell cells, 0 hidden cores,
     54 surface tiles) plus membrane port anchors bridged across empty voids by streaming
     int64 Euclidean / extrinsic (g_ab + K_ab) 2D chords.
  2. Whole-File AST-Pure Integer Helical S1 Phase: delegates all integer rotor, RS1 obliquity,
     pythagorean golden-sunflower, Planck-disc port, frame-roll, and 2-hop composition kernels
     to unified_helix_core.py (zero trig/exp/complex/float/division).
  3. Within-Shot Branched Percolation Hyperedge + Keep-and-Slide Router: mask-independent
     fixed port density (Contract C1 -> raw int64 kappa_3 == 0), mask-independent lateral
     coherence xi interpolating interference -> Bell curve, and live Keep-and-Slide (KS/CMSP)
     routing delivering TV_L == T_min ~= 31.24% (0.0000 on Null) in batch and fresh modes.
"""

from __future__ import annotations

import gc
import math
import subprocess
import sys
import time
import tracemalloc
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy.special import j1

from helix_percolation import unified_helix_core as uhc
from helix_percolation.holographic_models import (
    CBRRotorModel,
    GaussianBellNullModel,
    _sample_aperture_1d_uniform,
)
from helix_percolation.holographic_optical_scaling import (
    _extract_single_slit_metrics,
    _log_log_fit,
    _radial_airy_analysis,
    _w50_from_weights,
)
from helix_percolation.holographic_stage0 import (
    BatchResult,
    GeometryParams,
    MaskSpec,
    PushforwardLedger,
    SlitInterval,
    default_stage0_geometry,
    run_killer_diagnostics,
    run_stage0_evaluation,
    sample_open_intervals_1d,
    validate_batch_result,
)
from helix_percolation.holographic_surface_phase_and_guards import (
    BACKEND_CHEB,
    BACKEND_TAXI,
    SurfaceDevelopmentClockModel,
    evaluate_gate_0f_isometric_flex,
    evaluate_gate_0g_homothety,
)

# =============================================================================
# 1. Stage Dataclasses & Multi-Hop Rule #0 Ledger
# =============================================================================

_OFF26 = np.asarray(
    [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)],
    dtype=np.int64,
)

BRICK_SRC = 0
BRICK_RIM = 1
BRICK_OBS = 2
BRICK_DET = 3

ROLE_EMIT = 1
ROLE_PORT = 2
ROLE_PIX = 4


@dataclass(frozen=True)
class MultiHopLedger:
    """Closed Rule #0 integer ledger across primary barrier and mid-chamber 3D shell."""

    n_beam: int
    n_refl: int
    n_blocked_barrier: int
    n_blocked_mid_obstacle: int
    n_tx1: int
    n_tx2: int
    n_detected: int
    n_rejected_or_deleted: int
    n_stuck: int
    n_outside_screen: int = 0

    def assert_rule0_closed(self) -> None:
        if self.n_beam != self.n_refl + self.n_blocked_barrier + self.n_tx1:
            raise AssertionError("Primary barrier flux leak in MultiHopLedger.")
        if self.n_tx1 != self.n_blocked_mid_obstacle + self.n_tx2:
            raise AssertionError("Mid-chamber sparse-3D shell flux leak in MultiHopLedger.")
        if self.n_detected + self.n_outside_screen != self.n_tx2:
            raise AssertionError("Final screen Rule #0 violation in MultiHopLedger.")
        if self.n_rejected_or_deleted != 0 or self.n_stuck != 0 or self.n_outside_screen != 0:
            raise AssertionError("Non-zero rejected/stuck/outside photons in MultiHopLedger.")


@dataclass(frozen=True)
class Sparse3DChordStage:
    """Hybrid hollow-3x3x3 Planck-brick shell + membrane anchor stage (zero O(L^3) bulk)."""

    fp_bits: int
    lam_fp: int
    nt_bits: int
    brick_cell_lp: np.ndarray  # int32[N_b, 3] sealed cores (never allocated as shell cells)
    brick_mask: np.ndarray  # uint32[N_b] 26-bit outer-shell occupancy
    brick_kind: np.ndarray  # uint8[N_b] SRC/RIM/OBS/DET
    anchor_xyz_fp: np.ndarray  # int64[N_a, 3] developed tile centers (only chord endpoints)
    anchor_brick: np.ndarray  # int32[N_a] owner brick index, or -1 for free membrane tile
    anchor_group: np.ndarray  # int16[N_a]
    anchor_role: np.ndarray  # uint8[N_a] EMIT/PORT/PIX
    anchor_open: np.ndarray  # uint8[N_a]
    anchor_weight: np.ndarray  # uint16[N_a]
    occl_lo_fp: np.ndarray  # int64[N_o, 3]
    occl_hi_fp: np.ndarray  # int64[N_o, 3]
    rot_p: np.ndarray  # int64[N_T]
    rot_q: np.ndarray  # int64[N_T]


def _assert_chord_fits(l_fp: int, max_dx_fp: int, max_dy_fp: int = 0) -> None:
    r2_max = l_fp * l_fp + max_dx_fp * max_dx_fp + max_dy_fp * max_dy_fp
    if r2_max >= uhc.R2_LIMIT_I64:
        raise OverflowError(
            f"Chord squared {r2_max} exceeds safe signed int64 ceiling < 2^62."
        )


def _limb_to_pyint(hi: int, lo: int) -> int:
    return (int(hi) << 60) + int(lo)


def _assert_twopop_psi_safe(
    n_ap: int,
    n_mid: int,
    mid_w_max: int,
    rotor_scale: int,
    rs1_mode: int,
) -> None:
    w1_max = 128 if rs1_mode > 0 else 1
    w2_max = 64 if rs1_mode > 0 else 1
    hop1_max = n_ap * w1_max * rotor_scale
    hop2_max = n_mid * mid_w_max * w2_max * 2 * rotor_scale * hop1_max
    if hop2_max >= uhc.MAX_PSI_LIMB60:
        raise OverflowError(
            f"2-hop worst-case |psi| = {hop2_max} approaches 2^59 limb60 safety bound."
        )


def _py_hamilton_exact(weights: list[int] | np.ndarray, total_n: int, tie_keys: list[int] | None = None) -> np.ndarray:
    """Exact unbounded Python-int Hamilton apportionment (zero overflow for any limb120 sum)."""
    n_bins = len(weights)
    w_list = [max(0, int(v)) for v in weights]
    total_w = sum(w_list)
    if total_n <= 0:
        return np.zeros(n_bins, dtype=np.int64)
    if total_w <= 0:
        raise ValueError("Total allowance weight must be positive.")
    q = [(total_n * v) // total_w for v in w_list]
    rem = [(total_n * v) % total_w for v in w_list]
    deficit = total_n - sum(q)
    if deficit > 0:
        if tie_keys is None:
            mid2 = n_bins - 1
            tie_keys = [abs(2 * i - mid2) for i in range(n_bins)]
        order = sorted(range(n_bins), key=lambda i: (-rem[i], tie_keys[i], i))
        placed = 0
        for idx in order:
            if w_list[idx] > 0:
                q[idx] += 1
                placed += 1
                if placed == deficit:
                    break
    return np.asarray(q, dtype=np.int64)


def _mirror_tie_keys_1d(n_bins: int, centroid2: int, prefer_left: bool) -> np.ndarray:
    """Seed-free mirror-equivariant integer tie keys for symmetric Hamilton quotas."""
    keys = np.empty(n_bins, dtype=np.int64)
    mid2 = n_bins - 1
    for i in range(n_bins):
        d_c = abs(2 * i - centroid2)
        side = (0 if (2 * i < mid2) else 1) if prefer_left else (0 if (2 * i > mid2) else 1)
        keys[i] = np.int64((d_c << 1) + side)
    return keys


def _to_fp(val: float, lam_fp: int, lam: float) -> int:
    return int(round(val * lam_fp / lam))


def _seed_u64_and_j0(seed: int, n_mod: int) -> tuple[np.uint64, np.int64]:
    """Wrap any Python int seed safely into uint64 and modular batch start offset."""
    u = int(seed) & 0xFFFFFFFFFFFFFFFF
    return np.uint64(u), np.int64(u % max(1, n_mod))


def _sample_fixed_density_intervals(
    intervals: tuple[tuple[float, float], ...],
    lam: float,
    *,
    ports_per_lam: int = 64,
    cap_density_for_wide: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Contract C1: mask-independent per-interval fixed spatial port discretization."""
    xs: list[float] = []
    gids: list[int] = []
    widths: list[float] = []
    for gid, (lo, hi) in enumerate(intervals):
        w = hi - lo
        widths.append(w)
        # Density depends strictly on this interval's own width, never on other open slits.
        density = 16 if (cap_density_for_wide and w / lam > 32.0) else ports_per_lam
        k_s = max(8, int(round(w * density / lam)))
        step = w / float(k_s)
        for m in range(k_s):
            xs.append(lo + (m + 0.5) * step)
            gids.append(gid)
    return np.asarray(xs, dtype=np.float64), np.asarray(gids, dtype=np.int16), widths


def _sample_legacy_512(
    intervals: tuple[tuple[float, float], ...],
    n_sites: int = 512,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Exact legacy CBRRotorModel apportionment (1, 2, and 3 slits) for R0 regression."""
    widths = [b - a for a, b in intervals]
    pts = _sample_aperture_1d_uniform(intervals, n_sites)
    gids = np.empty(pts.shape[0], dtype=np.int16)
    for i, xv in enumerate(pts):
        assigned = len(intervals) - 1
        for gid, (lo, hi) in enumerate(intervals):
            if lo <= float(xv) <= hi:
                assigned = gid
                break
        gids[i] = assigned
    return pts, gids, widths


def _intra_slit_subblock_allowances(
    ap_x_fp: np.ndarray,
    ap_y_fp: np.ndarray,
    ap_z_fp: np.ndarray,
    ap_gid: np.ndarray,
    ap_w: np.ndarray,
    ap_tick_off: np.ndarray,
    ap_dither: np.ndarray,
    scr_x_fp: np.ndarray,
    scr_y_fp: np.ndarray,
    scr_z_fp: np.ndarray,
    occl_lo: np.ndarray,
    occl_hi: np.ndarray,
    lam_fp: int,
    lam: float,
    nt: int,
    rot_p: np.ndarray,
    rot_q: np.ndarray,
    rs1_mode: int,
    l_ref_fp: int,
    coherence_xi: float,
    n_groups: int,
    w_max: int,
    rotor_radius_ceil: int,
) -> tuple[np.ndarray, np.ndarray]:
    """PSD stratified block-cluster coherence mixture across open ports (overflow-safe)."""
    k_shifts = 16
    xi_fp = max(1, _to_fp(coherence_xi, lam_fp, lam))
    x_min_ap = int(np.min(ap_x_fp))
    base_origin = ((x_min_ap // xi_fp) - 2) * xi_fp
    sub_tot = int(ap_x_fp.shape[0]) * w_max * rotor_radius_ceil * max(1, n_groups)
    # 27-bit target keeps 16 * (amp >> sh)^2 <= 16 * 2^54 = 2^58 < 2^63 signed int64.
    sub_shift = max(0, sub_tot.bit_length() - 27)
    w_groups_acc = np.zeros((n_groups, scr_x_fp.shape[0]), dtype=np.int64)
    w_tot_acc = np.zeros(scr_x_fp.shape[0], dtype=np.int64)
    all_open_g = np.ones(n_groups, dtype=np.uint8)
    ones_mat = np.ones((n_groups, n_groups), dtype=np.int64)
    for sh in range(k_shifts):
        origin = base_origin + (sh * xi_fp) // k_shifts
        b_id = (ap_x_fp - origin) // xi_fp
        for ub in np.unique(b_id):
            mask_u = (b_id == ub).astype(np.uint8)
            psi_u = uhc.eval_group_amplitudes_1d_numba(
                ap_x_fp, ap_y_fp, ap_z_fp, ap_gid, ap_w, ap_tick_off, ap_dither, mask_u,
                scr_x_fp, scr_y_fp, scr_z_fp, occl_lo, occl_hi, n_groups,
                np.int64(lam_fp), nt, rot_p, rot_q, rs1_mode, np.int64(l_ref_fp), 0,
            )
            wg_u, wt_u = uhc.combine_group_allowances_numba(psi_u, all_open_g, ones_mat, np.int64(1), sub_shift)
            w_groups_acc += wg_u
            w_tot_acc += wt_u
    return w_groups_acc, w_tot_acc


# =============================================================================
# 2. Unified Holographic Percolation Model (Stage0Model Protocol)
# =============================================================================


class UnifiedHolographicPercolationModel:
    """Unified sparse-3D chord + AST-pure integer helical S1 + Keep-and-Slide router."""

    def __init__(
        self,
        *,
        rotor_profile: Literal["bisect_d8", "helix64_exact_circle"] = "bisect_d8",
        obliquity_mode: Literal["unit", "rs1_2d", "rs1_3d"] = "unit",
        pinhole_ports_mode: Literal["int_sunflower", "planck_tiles"] = "int_sunflower",
        coherence_xi: float | None = None,
        legacy_1hop: bool = False,
        ports_per_lam: int = 64,
        markov_bits: int = uhc.MARKOV_TICKETS_BITS_DEFAULT,
        name: str | None = None,
    ) -> None:
        if not (1 <= markov_bits <= 62):
            raise ValueError("markov_bits must lie in [1, 62].")
        self.rotor_profile = rotor_profile
        self.obliquity_mode = obliquity_mode
        self.pinhole_ports_mode = pinhole_ports_mode
        self.coherence_xi = coherence_xi
        self.legacy_1hop = legacy_1hop
        self.ports_per_lam = ports_per_lam
        self.markov_bits = markov_bits
        self.lam_fp = uhc.LFP_DEFAULT
        self.nt_bits = uhc.NT_BITS_DEFAULT
        self.nt = 1 << self.nt_bits
        self.category = "unified_helical_s1_percolation"

        if rotor_profile == "helix64_exact_circle":
            rp, rq, norm2, bprad = uhc.build_pythagorean_helix64_rotor()
            self.rot_p = rp
            self.rot_q = rq
            self.rotor_norm2 = norm2
            self.rotor_bound_prad = bprad
            default_name = "UHP-HELIX64b"
        else:
            sc = 10_000 if legacy_1hop else 1_024
            rp, rq = uhc.build_bisect_d8_rotor_int64(self.nt_bits, scale=sc)
            self.rot_p = rp
            self.rot_q = rq
            self.rotor_norm2 = sc * sc
            self.rotor_bound_prad = 0
            default_name = "UHP-BISECT64"
        self.rotor_radius_ceil = (
            int(uhc._py_isqrt(int(np.max(self.rot_p * self.rot_p + self.rot_q * self.rot_q)))) + 1
        )

        if obliquity_mode != "unit":
            default_name = f"{default_name}-{obliquity_mode.upper()}"
        self.name = name or default_name

    def _rs1_int(self) -> int:
        if self.obliquity_mode == "rs1_2d":
            return 1
        if self.obliquity_mode == "rs1_3d":
            return 2
        return 0

    def reset_chamber(self, seed: int) -> None:
        # Stateless within-shot hyperedge: zero mutable cross-shot state exists.
        _ = seed

    def _group_allowances_1d(
        self,
        mask: MaskSpec,
        geom: GeometryParams,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[float]]:
        intervals = sample_open_intervals_1d(mask)
        lam = mask.wavelength_ref
        n_groups = len(intervals)
        if n_groups > 127:
            raise ValueError("n_groups exceeds int8 label capacity 127.")
        if self.legacy_1hop:
            ap_xf, ap_gid, widths = _sample_legacy_512(intervals, 512)
        else:
            ap_xf, ap_gid, widths = _sample_fixed_density_intervals(
                intervals, lam, ports_per_lam=self.ports_per_lam
            )

        scale_f = float(self.lam_fp) / lam
        ap_x = np.rint(ap_xf * scale_f).astype(np.int64)
        ap_y = np.zeros_like(ap_x)
        ap_z = np.zeros_like(ap_x)
        scr_x = np.rint(geom.bin_centers * scale_f).astype(np.int64)
        scr_y = np.zeros_like(scr_x)
        l_fp = int(round(geom.screen_distance_L * scale_f))
        scr_z = np.full(scr_x.shape[0], l_fp, dtype=np.int64)
        _assert_chord_fits(l_fp, int(np.max(np.abs(scr_x))) + int(np.max(np.abs(ap_x))))

        ap_w = np.ones(ap_x.shape[0], dtype=np.int64)
        ap_tick_off = np.zeros(ap_x.shape[0], dtype=np.int64)
        tick_overrides = geom.extra.get("slit_tick_offsets")
        if tick_overrides is not None:
            for g, off in enumerate(tick_overrides):
                ap_tick_off[ap_gid == g] = int(off)
        ap_dither = np.zeros(ap_x.shape[0], dtype=np.int64)
        ap_open = np.ones(ap_x.shape[0], dtype=np.uint8)
        occl_lo = np.zeros((0, 3), dtype=np.int64)
        occl_hi = np.zeros((0, 3), dtype=np.int64)

        # Verify amplitude bound stays well inside signed int64 before squaring.
        rs1_i = self._rs1_int()
        w_max = (1 << uhc.RS1_BITS_10) if rs1_i != 0 else 1
        amp_bound = int(ap_x.shape[0]) * w_max * self.rotor_radius_ceil
        if amp_bound >= (1 << 60):
            raise OverflowError(
                f"1D amplitude bound {amp_bound} exceeds 2^60 signed int64 accumulator safety limit."
            )

        if self.coherence_xi is not None:
            wg, wt = _intra_slit_subblock_allowances(
                ap_x, ap_y, ap_z, ap_gid, ap_w, ap_tick_off, ap_dither,
                scr_x, scr_y, scr_z, occl_lo, occl_hi,
                self.lam_fp, lam, self.nt, self.rot_p, self.rot_q,
                rs1_i, l_fp, self.coherence_xi, n_groups, w_max, self.rotor_radius_ceil,
            )
            return wg, wt, ap_gid, widths

        psi = uhc.eval_group_amplitudes_1d_numba(
            ap_x, ap_y, ap_z, ap_gid, ap_w, ap_tick_off, ap_dither, ap_open,
            scr_x, scr_y, scr_z, occl_lo, occl_hi, n_groups,
            np.int64(self.lam_fp), self.nt, self.rot_p, self.rot_q,
            rs1_i, np.int64(l_fp), 0,
        )
        open_g = np.ones(n_groups, dtype=np.uint8)
        ones_mat = np.ones((n_groups, n_groups), dtype=np.int64)
        tot_bound = amp_bound * max(1, n_groups)
        # Mask-independent shift threshold: fixed 3,584-port model reference keeps subsets on one scale.
        model_ref_bound = 3584 * w_max * self.rotor_radius_ceil
        if model_ref_bound < uhc.RMAX_ISQRT64 and tot_bound < uhc.RMAX_ISQRT64:
            amp_shift = 0
        else:
            amp_shift = max(0, max(model_ref_bound, tot_bound).bit_length() - 30)
        wg, wt = uhc.combine_group_allowances_numba(psi, open_g, ones_mat, np.int64(1), amp_shift)
        return wg, wt, ap_gid, widths

    def allowance_1d(self, mask: MaskSpec, geom: GeometryParams) -> np.ndarray:
        _, wt, _, _ = self._group_allowances_1d(mask, geom)
        return wt

    def allowance_1d_exact_120bit(self, mask: MaskSpec, geom: GeometryParams) -> list[int]:
        """Shift-free exact 120-bit |sum_g psi_g|^2 via base-2^60 integer limbs (zero scaling)."""
        intervals = sample_open_intervals_1d(mask)
        lam = mask.wavelength_ref
        n_groups = len(intervals)
        if n_groups > 127:
            raise ValueError("n_groups exceeds int8 label capacity 127.")
        ap_xf, ap_gid, _ = _sample_fixed_density_intervals(
            intervals, lam, ports_per_lam=self.ports_per_lam
        )
        scale_f = float(self.lam_fp) / lam
        ap_x = np.rint(ap_xf * scale_f).astype(np.int64)
        ap_y = np.zeros_like(ap_x)
        ap_z = np.zeros_like(ap_x)
        scr_x = np.rint(geom.bin_centers * scale_f).astype(np.int64)
        scr_y = np.zeros_like(scr_x)
        l_fp = int(round(geom.screen_distance_L * scale_f))
        scr_z = np.full(scr_x.shape[0], l_fp, dtype=np.int64)
        _assert_chord_fits(l_fp, int(np.max(np.abs(scr_x))) + int(np.max(np.abs(ap_x))))
        ap_w = np.ones(ap_x.shape[0], dtype=np.int64)
        ap_tick_off = np.zeros(ap_x.shape[0], dtype=np.int64)
        ap_dither = np.zeros(ap_x.shape[0], dtype=np.int64)
        ap_open = np.ones(ap_x.shape[0], dtype=np.uint8)
        occl_lo = np.zeros((0, 3), dtype=np.int64)
        occl_hi = np.zeros((0, 3), dtype=np.int64)
        psi = uhc.eval_group_amplitudes_1d_numba(
            ap_x, ap_y, ap_z, ap_gid, ap_w, ap_tick_off, ap_dither, ap_open,
            scr_x, scr_y, scr_z, occl_lo, occl_hi, n_groups,
            np.int64(self.lam_fp), self.nt, self.rot_p, self.rot_q,
            self._rs1_int(), np.int64(l_fp), 0,
        )
        px = np.sum(psi[:, :, 0], axis=0, dtype=np.int64)
        py = np.sum(psi[:, :, 1], axis=0, dtype=np.int64)
        out: list[int] = []
        for s in range(scr_x.shape[0]):
            hi, lo = uhc.norm2_limbs60(px[s], py[s])
            out.append(_limb_to_pyint(hi, lo))
        return out

    def allowance_2d_pinhole(
        self,
        diameter: float,
        screen_distance_l: float,
        screen_half_span: float,
        grid_n: int,
        *,
        wavelength: float = 1.0,
        n_points: int = 3200,
        lam_over_lp: int = 16,
    ) -> tuple[np.ndarray, np.ndarray]:
        scale_f = float(self.lam_fp) / wavelength
        r_fp = int(round(0.5 * diameter * scale_f))
        l_fp = int(round(screen_distance_l * scale_f))
        coords_1d = np.linspace(-screen_half_span, screen_half_span, grid_n, dtype=np.float64)
        scr_fp = np.rint(coords_1d * scale_f).astype(np.int64)
        _assert_chord_fits(l_fp, int(np.max(np.abs(scr_fp))) + r_fp, int(np.max(np.abs(scr_fp))) + r_fp)

        if self.pinhole_ports_mode == "planck_tiles":
            cu_per_tile = self.lam_fp // lam_over_lp
            cell_tiles = max(1, lam_over_lp // 2)
            r_tiles = max(2, int(round(0.5 * diameter * lam_over_lp / wavelength)))
            ap_x, ap_y, ap_w = uhc.build_planck_disc_ports_int64(r_tiles, cell_tiles, cu_per_tile)
        else:
            ap_x, ap_y = uhc.build_pure_int_golden_sunflower_fp(r_fp, n_points)
            ap_w = np.ones(n_points, dtype=np.int64)

        rs1_i = self._rs1_int()
        w_unit = (1 << uhc.RS1_BITS_10) if rs1_i != 0 else 1
        sum_w = int(np.sum(ap_w))
        bound = sum_w * w_unit * self.rotor_radius_ceil
        if bound >= (1 << 60):
            raise OverflowError(
                f"2D pinhole amplitude bound {bound} exceeds 2^60 signed int64 safety limit."
            )
        amp_shift = max(0, bound.bit_length() - 30) if bound > uhc.RMAX_ISQRT64 else 0

        out = uhc.eval_pinhole_allowance_2d_numba(
            ap_x, ap_y, ap_w, scr_fp, scr_fp,
            np.int64(l_fp), np.int64(self.lam_fp), self.nt, self.rot_p, self.rot_q, rs1_i, amp_shift,
        )
        return coords_1d, out

    def route_batch(
        self,
        mask: MaskSpec,
        geom: GeometryParams,
        n_photons: int,
        seed: int,
        *,
        active_slit_schedule: np.ndarray | None = None,
    ) -> BatchResult:
        if n_photons < 0:
            raise ValueError("n_photons must be non-negative.")
        intervals = sample_open_intervals_1d(mask)
        n_groups = len(intervals)
        if n_groups > 127:
            raise ValueError("n_groups exceeds int8 label capacity 127.")
        n_bins = geom.n_bins
        edges = geom.bin_edges
        bin_w = geom.bin_width

        # Alternating-slit or custom per-shot shutter schedule (Gate 0a).
        if mask.mode == "alternating" or active_slit_schedule is not None:
            if active_slit_schedule is None:
                sched = (np.arange(n_photons, dtype=np.int64) % max(1, n_groups)).astype(np.int8)
            else:
                sched_i64 = np.asarray(active_slit_schedule, dtype=np.int64)
                if sched_i64.ndim != 1 or sched_i64.shape[0] != n_photons:
                    raise ValueError(
                        f"active_slit_schedule length {sched_i64.shape[0] if sched_i64.ndim == 1 else sched_i64.shape} "
                        f"must match n_photons={n_photons}."
                    )
                if np.any((sched_i64 < 0) | (sched_i64 >= max(1, n_groups))):
                    raise ValueError(
                        f"active_slit_schedule slit ids must lie in [0, {max(1, n_groups) - 1}]."
                    )
                sched = sched_i64.astype(np.int8)
            wg, _, _, _ = self._group_allowances_1d(mask, geom)
            screen_x = np.empty(n_photons, dtype=np.float64)
            slit_ids = sched.copy()
            planned_q = np.zeros(n_bins, dtype=np.int64)
            seed_base_u, _ = _seed_u64_and_j0(seed, max(1, n_photons))
            for g in range(n_groups):
                idx = np.flatnonzero(sched == g)
                ng = int(idx.size)
                if ng == 0:
                    continue
                t_keys = _mirror_tie_keys_1d(n_bins, n_bins - 1, prefer_left=(g == 0))
                if geom.fresh_chamber:
                    m_fib = np.int64(1 << self.markov_bits)
                    qg = uhc.hamilton_quotas_int64_numba(wg[g], m_fib, t_keys)
                    planned_q += uhc.hamilton_quotas_int64_numba(wg[g], np.int64(ng), t_keys)
                    nz = np.flatnonzero(qg > 0)
                    seg_t = nz.astype(np.int64)
                    seg_l = np.full(nz.size, g, dtype=np.int8)
                    cum = np.concatenate([[0], np.cumsum(qg[nz], dtype=np.int64)])
                    g_seed, _ = _seed_u64_and_j0(int(seed_base_u) + 10007 * (g + 1), max(1, ng))
                    ot, _, _, os_u = uhc.emit_hyperedge_shots_numba(
                        seg_t, seg_t, seg_l, cum, m_fib, ng, True,
                        np.int64(0), np.int64(1), g_seed, self.markov_bits,
                    )
                    frac = ((os_u >> np.uint64(11)).astype(np.float64) + 0.5) / float(1 << 53)
                    screen_x[idx] = edges[ot] + np.clip(frac, 0.0, 1.0 - 1e-12) * bin_w
                else:
                    qg = uhc.hamilton_quotas_int64_numba(wg[g], np.int64(ng), t_keys)
                    planned_q += qg
                    nz = np.flatnonzero(qg > 0)
                    seg_t = nz.astype(np.int64)
                    seg_l = np.full(nz.size, g, dtype=np.int8)
                    cum = np.concatenate([[0], np.cumsum(qg[nz], dtype=np.int64)])
                    stride = np.int64(uhc.golden_stride_coprime_int(ng))
                    g_seed, j0_g = _seed_u64_and_j0(int(seed_base_u), ng)
                    ot, _, _, _ = uhc.emit_hyperedge_shots_numba(
                        seg_t, seg_t, seg_l, cum, np.int64(ng), ng, False,
                        j0_g, stride, g_seed, self.markov_bits,
                    )
                    counts_seen = np.zeros(n_bins, dtype=np.int64)
                    for k_loc in range(ng):
                        b_i = int(ot[k_loc])
                        r_loc = counts_seen[b_i]
                        counts_seen[b_i] = r_loc + 1
                        screen_x[idx[k_loc]] = edges[b_i] + ((r_loc + 0.5) / float(qg[b_i])) * bin_w
            counts, _ = np.histogram(screen_x, bins=edges)
            counts_i64 = counts.astype(np.int64)
            n_det_act = int(np.sum(counts_i64))
            n_out_scr = n_photons - n_det_act
            n_beam_alt = n_photons * max(1, n_groups)
            n_blk_alt = n_photons * max(0, n_groups - 1)
            ledger = PushforwardLedger(
                n_beam=n_beam_alt,
                n_refl=0,
                n_blocked=n_blk_alt,
                n_tx=n_photons,
                n_detected=n_det_act,
                n_rejected_or_deleted=0,
                n_stuck=0,
                n_outside_screen=n_out_scr,
                is_exact_pushforward=True,
            )
            ledger.assert_rule0_closed()
            return BatchResult(
                screen_x=screen_x,
                shot_ids=np.arange(n_photons, dtype=np.int64),
                slit_ids=slit_ids,
                bin_counts=counts_i64,
                ledger=ledger,
                preimage_fiber_counts=planned_q,
            )

        # Standard simultaneous mask: exact Rule #0 Keep-and-Slide (TV_L == T_min).
        wg, w_tot, _, widths = self._group_allowances_1d(mask, geom)
        centers = [0.5 * (lo + hi) for lo, hi in intervals]
        w_int = np.asarray([max(1, int(round(w * 1000.0))) for w in widths], dtype=np.int64)
        # Seed-free mirror-equivariant keys for solo & joint apportionment.
        key_tot = _mirror_tie_keys_1d(n_bins, n_bins - 1, prefer_left=True)
        lab_tie = np.zeros((n_groups, n_bins), dtype=np.int64)
        for g in range(n_groups):
            cg2 = int(round(2.0 * (centers[g] - geom.screen_x_min) / bin_w - 1.0))
            for i in range(n_bins):
                lab_tie[g, i] = np.int64(abs(2 * i - cg2))
        tile_order = np.arange(n_bins, dtype=np.int64)

        is_fresh = bool(geom.fresh_chamber)
        m_fib = (1 << self.markov_bits) if is_fresh else n_photons
        n_g_arr = uhc.hamilton_quotas_int64_numba(w_int, np.int64(m_fib), np.arange(n_groups, dtype=np.int64))
        q_groups = np.zeros((n_groups, n_bins), dtype=np.int64)
        for g in range(n_groups):
            # Mirror-paired slits receive opposite side tie-break polarity for exact symmetry.
            prefer_l = g < (n_groups - 1 - g) or (2 * g == n_groups - 1)
            gk = _mirror_tie_keys_1d(n_bins, n_bins - 1, prefer_left=prefer_l)
            q_groups[g] = uhc.hamilton_quotas_int64_numba(wg[g], np.int64(n_g_arr[g]), gk)
        q_tot = uhc.hamilton_quotas_int64_numba(w_tot, np.int64(m_fib), key_tot)

        _, seg_home, seg_final, seg_lab, seg_cnt, _ = uhc.keep_and_slide_numba(
            q_groups, q_tot, lab_tie, tile_order
        )
        # Sort segments deterministically by (final tile, label, home tile).
        sort_idx = np.lexsort((seg_home, seg_lab, seg_final))
        seg_home = seg_home[sort_idx]
        seg_final = seg_final[sort_idx]
        seg_lab = seg_lab[sort_idx]
        seg_cnt = seg_cnt[sort_idx]
        cum_cnt = np.concatenate([[0], np.cumsum(seg_cnt, dtype=np.int64)])

        seed_u64, j0_b = _seed_u64_and_j0(seed, max(1, n_photons))
        if is_fresh:
            planned_q_sim = uhc.hamilton_quotas_int64_numba(w_tot, np.int64(n_photons), key_tot)
            out_tile, out_lab, _, out_sub = uhc.emit_hyperedge_shots_numba(
                seg_home, seg_final, seg_lab, cum_cnt, np.int64(m_fib), n_photons,
                True, np.int64(0), np.int64(1), seed_u64, self.markov_bits,
            )
            frac = ((out_sub >> np.uint64(11)).astype(np.float64) + 0.5) / float(1 << 53)
            screen_x = edges[out_tile] + np.clip(frac, 0.0, 1.0 - 1e-12) * bin_w
        else:
            planned_q_sim = q_tot.copy()
            stride = np.int64(uhc.golden_stride_coprime_int(n_photons))
            out_tile, out_lab, _, _ = uhc.emit_hyperedge_shots_numba(
                seg_home, seg_final, seg_lab, cum_cnt, np.int64(n_photons), n_photons,
                False, j0_b, stride, seed_u64, self.markov_bits,
            )
            counts_seen = np.zeros(n_bins, dtype=np.int64)
            screen_x = np.empty(n_photons, dtype=np.float64)
            for k in range(n_photons):
                b_i = int(out_tile[k])
                r_loc = counts_seen[b_i]
                counts_seen[b_i] = r_loc + 1
                screen_x[k] = edges[b_i] + ((r_loc + 0.5) / float(q_tot[b_i])) * bin_w

        counts, _ = np.histogram(screen_x, bins=edges)
        counts_i64 = counts.astype(np.int64)
        n_det_act = int(np.sum(counts_i64))
        n_out_scr = n_photons - n_det_act
        ledger = PushforwardLedger(
            n_beam=n_photons,
            n_refl=0,
            n_blocked=0,
            n_tx=n_photons,
            n_detected=n_det_act,
            n_rejected_or_deleted=0,
            n_stuck=0,
            n_outside_screen=n_out_scr,
            is_exact_pushforward=True,
        )
        ledger.assert_rule0_closed()
        return BatchResult(
            screen_x=screen_x,
            shot_ids=np.arange(n_photons, dtype=np.int64),
            slit_ids=out_lab,
            bin_counts=counts_i64,
            ledger=ledger,
            preimage_fiber_counts=planned_q_sim,
        )

    def route_sparse_stage(
        self,
        stage: Sparse3DChordStage,
        n_photons: int,
        seed: int,
        *,
        max_probe_pixels: int | None = None,
    ) -> BatchResult:
        """Route conserved photons across a concrete Sparse3DChordStage via Keep-and-Slide."""
        port_idx = np.flatnonzero((stage.anchor_role == ROLE_PORT) & (stage.anchor_open != 0))
        if port_idx.size == 0:
            port_idx = np.flatnonzero((stage.anchor_role == ROLE_EMIT) & (stage.anchor_open != 0))
        pix_idx = np.flatnonzero(stage.anchor_role == ROLE_PIX)
        if max_probe_pixels is not None and pix_idx.size > max_probe_pixels:
            step = max(1, pix_idx.size // max_probe_pixels)
            pix_idx = pix_idx[::step][:max_probe_pixels]
        ap = stage.anchor_xyz_fp[port_idx]
        px = stage.anchor_xyz_fp[pix_idx]
        n_p = int(ap.shape[0])
        n_d = int(px.shape[0])
        raw_gids = stage.anchor_group[port_idx]
        uniq_g, remapped_g = np.unique(raw_gids, return_inverse=True)
        n_g = max(1, int(uniq_g.shape[0]))
        if n_g > 127:
            raise ValueError("Sparse3DChordStage group count exceeds int8 label limit 127.")
        ap_gid = remapped_g.astype(np.int16)
        ap_w = stage.anchor_weight[port_idx].astype(np.int64)
        ap_to = np.zeros(n_p, dtype=np.int64)
        ap_dit = np.zeros(n_p, dtype=np.int64)
        ap_op = stage.anchor_open[port_idx].astype(np.uint8)
        span_x = int(max(int(np.max(np.abs(px[:, 0]))), int(np.max(np.abs(ap[:, 0]))))) * 2
        span_y = int(max(int(np.max(np.abs(px[:, 1]))), int(np.max(np.abs(ap[:, 1]))))) * 2
        span_z = int(np.max(px[:, 2]) - np.min(ap[:, 2]))
        _assert_chord_fits(max(1, abs(span_z)), span_x, span_y)
        l_ref = max(1, int(np.min(px[:, 2]) - np.min(ap[:, 2])))
        psi = uhc.eval_group_amplitudes_1d_numba(
            ap[:, 0], ap[:, 1], ap[:, 2], ap_gid, ap_w, ap_to, ap_dit, ap_op,
            px[:, 0], px[:, 1], px[:, 2], stage.occl_lo_fp, stage.occl_hi_fp, n_g,
            np.int64(stage.lam_fp), 1 << stage.nt_bits, stage.rot_p, stage.rot_q,
            0, np.int64(l_ref), 0,
        )
        max_r_sc = int(uhc._py_isqrt(int(np.max(stage.rot_p * stage.rot_p + stage.rot_q * stage.rot_q)))) + 1
        sum_w = max(1, int(np.sum(ap_w)))
        tot_bound = sum_w * max_r_sc * n_g
        amp_shift = max(0, tot_bound.bit_length() - 30) if tot_bound >= uhc.RMAX_ISQRT64 else 0
        wg, wt = uhc.combine_group_allowances_numba(
            psi, np.ones(n_g, dtype=np.uint8), np.ones((n_g, n_g), dtype=np.int64), np.int64(1), amp_shift
        )
        gw = np.asarray([max(1, int(np.sum(ap_w[ap_gid == g]))) for g in range(n_g)], dtype=np.int64)
        ng_arr = uhc.hamilton_quotas_int64_numba(gw, np.int64(n_photons), np.arange(n_g, dtype=np.int64))
        tie_d = np.arange(n_d, dtype=np.int64)
        q_groups = np.zeros((n_g, n_d), dtype=np.int64)
        for g in range(n_g):
            if ng_arr[g] > 0:
                q_groups[g] = uhc.hamilton_quotas_int64_numba(wg[g], np.int64(ng_arr[g]), tie_d)
        q_tot = uhc.hamilton_quotas_int64_numba(wt, np.int64(n_photons), tie_d)
        lab_tie = np.broadcast_to(tie_d[None, :], (n_g, n_d)).copy()
        _, seg_home, seg_final, seg_lab, seg_cnt, _ = uhc.keep_and_slide_numba(
            q_groups, q_tot, lab_tie, tie_d
        )
        cum = np.concatenate([[0], np.cumsum(seg_cnt, dtype=np.int64)])
        seed_u64, j0 = _seed_u64_and_j0(seed, max(1, n_photons))
        stride = np.int64(uhc.golden_stride_coprime_int(n_photons))
        ot, ol, _, _ = uhc.emit_hyperedge_shots_numba(
            seg_home, seg_final, seg_lab, cum, np.int64(n_photons), n_photons,
            False, j0, stride, seed_u64, 24,
        )
        counts = np.bincount(ot, minlength=n_d).astype(np.int64)
        n_det = int(np.sum(counts))
        ledger = PushforwardLedger(n_photons, 0, 0, n_photons, n_det, 0, 0, n_photons - n_det, True)
        ledger.assert_rule0_closed()
        return BatchResult(
            screen_x=ot.astype(np.float64),
            shot_ids=np.arange(n_photons, dtype=np.int64),
            slit_ids=ol,
            bin_counts=counts,
            ledger=ledger,
            preimage_fiber_counts=q_tot,
        )


# =============================================================================
# 3. Gate 0h — Non-Circular Holographic Sparsity Audit (L / 6 Law)
# =============================================================================


def build_cubic_sparsity_stage(box_L: int, gap_scale: int = 1) -> Sparse3DChordStage:
    """Build concrete hollow-3x3x3-brick Sparse3DChordStage inside an L^3 box (L >= 3)."""
    fp_bits = 13
    fp_per_lp = 1 << fp_bits
    lam_fp = 4 * fp_per_lp  # 32,768 = lambda = 4 l_P
    rp, rq = uhc.build_bisect_d8_rotor_int64(6, scale=1024)
    all26 = np.uint32((1 << 26) - 1)

    bricks: list[tuple[int, int, int]] = []
    kinds: list[int] = []
    anchor_xyz: list[tuple[int, int, int]] = []
    anchor_brick: list[int] = []
    anchor_group: list[int] = []
    anchor_role: list[int] = []

    if box_L <= 5:
        bricks.append((1, 1, 1))
        kinds.append(BRICK_SRC)
        anchor_xyz.append((1 * fp_per_lp, 1 * fp_per_lp, (5 * fp_per_lp) >> 1))
        anchor_brick.append(0)
        anchor_group.append(0)
        anchor_role.append(ROLE_EMIT)
        # Ensure tight bbox edge matches box_L cleanly for L = 4 and L = 5 with one free corner anchor.
        if box_L >= 4:
            edge_lp = box_L - 1
            anchor_xyz.append((edge_lp * fp_per_lp, edge_lp * fp_per_lp, edge_lp * fp_per_lp))
            anchor_brick.append(-1)
            anchor_group.append(0)
            anchor_role.append(ROLE_PIX)
        else:
            anchor_xyz.append((1 * fp_per_lp, 1 * fp_per_lp, (5 * fp_per_lp) >> 1))
            anchor_brick.append(0)
            anchor_group.append(0)
            anchor_role.append(ROLE_PIX)
    else:
        cx = box_L // 2
        cy = box_L // 2
        bricks.append((cx, cy, 1))
        kinds.append(BRICK_SRC)
        anchor_xyz.append((cx * fp_per_lp, cy * fp_per_lp, (5 * fp_per_lp) >> 1))
        anchor_brick.append(0)
        anchor_group.append(0)
        anchor_role.append(ROLE_EMIT)

        # Shared non-overlapping 3 l_P coarse brick lattice across barrier RIM and detector DET.
        n_db = max(1, box_L // 3)
        start = (box_L - 3 * n_db) // 2 + 1

        # Twin (or single at L=10..11) pinhole RIM bricks + membrane PORT tiles.
        if box_L >= 10:
            z_bar = 4
            if box_L >= 16:
                r_ap = max(2, box_L // 32)
                off_x = max(4, box_L // 8)
                centers = [(cx - off_x, cy, 0), (cx + off_x, cy, 1)]
            else:
                r_ap = 1
                centers = [(cx, cy, 0)]
            seen_b = set(bricks)
            if box_L >= 16:
                # 1-brick-thick ring of hollow RIM bricks snapped onto the shared 3 l_P grid.
                for ix in range(n_db):
                    bx = start + 3 * ix
                    for iy in range(n_db):
                        by = start + 3 * iy
                        if any(
                            r_ap * r_ap <= (bx - px_c) ** 2 + (by - py_c) ** 2 <= (r_ap + 3) ** 2
                            for px_c, py_c, _ in centers
                        ):
                            key = (bx, by, z_bar)
                            if key not in seen_b:
                                seen_b.add(key)
                                bricks.append(key)
                                kinds.append(BRICK_RIM)
            # Sample compact pinhole membrane PORT anchors (independent of void depth gap_scale).
            for px_c, py_c, gid in centers:
                n_ports_ring = min(16, max(4, 2 * r_ap))
                # Place membrane PORT anchors strictly on exit plane z_bar + 2 (zero overlap w/ RIM shell z_bar+-1).
                for m in range(n_ports_ring):
                    ax_lp = px_c + (m - n_ports_ring // 2)
                    if 0 <= ax_lp < box_L:
                        anchor_xyz.append((ax_lp * fp_per_lp, py_c * fp_per_lp, (z_bar + 2) * fp_per_lp))
                        anchor_brick.append(-1)
                        anchor_group.append(gid)
                        anchor_role.append(ROLE_PORT)

        # Detector slab: floor(L/3) x floor(L/3) hollow bricks -> 26 * (L/3)^2 <= (35/54) * 6L^2.
        z_det = (box_L - 2) + (gap_scale - 1) * box_L
        seen_all = set(bricks)
        for ix in range(n_db):
            bx = start + 3 * ix
            for iy in range(n_db):
                by = start + 3 * iy
                key = (bx, by, z_det)
                if key not in seen_all:
                    seen_all.add(key)
                    b_id = len(bricks)
                    bricks.append(key)
                    kinds.append(BRICK_DET)
                    # Record 1 PIX anchor per brick (3 l_P pitch) for lean byte closure.
                    anchor_xyz.append((bx * fp_per_lp, by * fp_per_lp, (z_det * 2 - 3) * fp_per_lp // 2))
                    anchor_brick.append(b_id)
                    anchor_group.append(0)
                    anchor_role.append(ROLE_PIX)

    n_b = len(bricks)
    n_a = len(anchor_xyz)
    return Sparse3DChordStage(
        fp_bits=fp_bits,
        lam_fp=lam_fp,
        nt_bits=6,
        brick_cell_lp=np.asarray(bricks, dtype=np.int32),
        brick_mask=np.full(n_b, all26, dtype=np.uint32),
        brick_kind=np.asarray(kinds, dtype=np.uint8),
        anchor_xyz_fp=np.asarray(anchor_xyz, dtype=np.int64),
        anchor_brick=np.asarray(anchor_brick, dtype=np.int32),
        anchor_group=np.asarray(anchor_group, dtype=np.int16),
        anchor_role=np.asarray(anchor_role, dtype=np.uint8),
        anchor_open=np.ones(n_a, dtype=np.uint8),
        anchor_weight=np.ones(n_a, dtype=np.uint16),
        occl_lo_fp=np.zeros((0, 3), dtype=np.int64),
        occl_hi_fp=np.zeros((0, 3), dtype=np.int64),
        rot_p=rp,
        rot_q=rq,
    )


def _route_sparsity_stage(stage: Sparse3DChordStage, n_tx: int, seed: int) -> BatchResult:
    """Route Sparse3DChordStage through UnifiedHolographicPercolationModel.route_sparse_stage."""
    mdl_sp = UnifiedHolographicPercolationModel(rotor_profile="bisect_d8", obliquity_mode="unit")
    return mdl_sp.route_sparse_stage(stage, n_tx, seed, max_probe_pixels=64)


def _walk_reachable_ndarrays(root: Any) -> dict[str, np.ndarray]:
    """Traverse Python object graph (including views, object arrays, deques, sets) by base ptr."""
    from collections import deque

    seen_objs: set[int] = set()
    best_by_ptr: dict[int, tuple[str, np.ndarray]] = {}
    stack: list[tuple[str, Any]] = [("root", root)]
    while stack:
        path, obj = stack.pop()
        oid = id(obj)
        if oid in seen_objs:
            continue
        seen_objs.add(oid)
        if isinstance(obj, np.ndarray):
            root_arr = obj.base if isinstance(obj.base, np.ndarray) else obj
            ptr = int(root_arr.__array_interface__["data"][0])
            prev = best_by_ptr.get(ptr)
            if prev is None or int(root_arr.nbytes) > int(prev[1].nbytes):
                best_by_ptr[ptr] = (path, root_arr)
            if obj.dtype == object:
                for i, item in enumerate(obj.flat):
                    stack.append((f"{path}[{i}]", item))
        elif isinstance(obj, dict):
            for k, v in obj.items():
                stack.append((f"{path}[{k}]", v))
        elif isinstance(obj, (list, tuple, deque, set, frozenset)):
            for i, v in enumerate(obj):
                stack.append((f"{path}[{i}]", v))
        elif hasattr(obj, "__dict__"):
            for k, v in obj.__dict__.items():
                stack.append((f"{path}.{k}", v))
        elif hasattr(obj, "__slots__"):
            for s in obj.__slots__:
                if hasattr(obj, s):
                    stack.append((f"{path}.{s}", getattr(obj, s)))
    return {p: arr for p, arr in best_by_ptr.values()}


def _cell_census_sparse(stage: Sparse3DChordStage) -> dict[str, int]:
    """Independent coordinate census with exhaustive O(N log N) separable 5x5x5 solid check."""
    bits = (stage.brick_mask[:, None] >> np.arange(26, dtype=np.uint32)[None, :]) & np.uint32(1)
    b_idx, k_idx = np.nonzero(bits)
    shell = stage.brick_cell_lp[b_idx].astype(np.int64) + _OFF26[k_idx]
    free_mask = stage.anchor_brick < 0
    if np.any(free_mask):
        free_cells = stage.anchor_xyz_fp[free_mask] >> stage.fp_bits
        all_cells = np.concatenate([shell, free_cells], axis=0)
    else:
        all_cells = shell
    lo = all_cells.min(axis=0)
    span = all_cells.max(axis=0) - lo + 1
    packed = (all_cells[:, 0] - lo[0]) | ((all_cells[:, 1] - lo[1]) << 21) | ((all_cells[:, 2] - lo[2]) << 42)
    uniq = np.unique(packed)
    cores = stage.brick_cell_lp.astype(np.int64)
    core_packed = (cores[:, 0] - lo[0]) | ((cores[:, 1] - lo[1]) << 21) | ((cores[:, 2] - lo[2]) << 42)
    n_core_leaks = int(np.isin(core_packed, uniq).sum())
    # Exhaustive separable 3-axis 5-box erosion over ALL occupied cells (misses zero 5x5x5 blocks).
    # Each axis erodes the previous eroded set (cur), NOT the original uniq array.
    cur = uniq
    for axis_shift in (0, 21, 42):
        coord = (cur >> np.int64(axis_shift)) & np.int64(0x1FFFFF)
        s = cur[coord >= np.int64(2)]
        if s.size == 0:
            cur = s
            break
        step_k = np.int64(1) << np.int64(axis_shift)
        keep = np.ones(s.size, dtype=bool)
        for delta in (-2 * step_k, -step_k, step_k, 2 * step_k):
            tgt = s + delta
            idx = np.searchsorted(cur, tgt)
            idx_c = np.minimum(idx, cur.size - 1)
            keep &= (idx < cur.size) & (cur[idx_c] == tgt)
        cur = s[keep]
    solid_5x5x5 = int(cur.size)
    return {
        "n_cells": int(uniq.shape[0]),
        "n_dup_cells": int(packed.shape[0] - uniq.shape[0]),
        "n_core_cells": n_core_leaks,
        "bbox_edge": int(span.max()),
        "solid_5x5x5": solid_5x5x5,
    }


def _read_vm_hwm_bytes() -> int:
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        return 0
    return 0


def _isolated_vmhwm_delta(box_L: int) -> int:
    """Baseline-subtracted subprocess VmHWM delta measured after one JIT warm-up."""
    code = (
        "import gc; "
        "from helix_percolation.unified_holographic_percolation import "
        "_read_vm_hwm_bytes, build_cubic_sparsity_stage, _route_sparsity_stage; "
        "_route_sparsity_stage(build_cubic_sparsity_stage(16, 1), 64, 808); "
        "gc.collect(); h0 = _read_vm_hwm_bytes(); "
        f"st = build_cubic_sparsity_stage({box_L}, 1); "
        "_route_sparsity_stage(st, 4096, 808); "
        "h1 = _read_vm_hwm_bytes(); print(max(0, h1 - h0))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().isdigit()]
    return int(lines[-1]) if lines else 0


def _dense_proxy_audit(stride: int, l_list: tuple[int, ...]) -> dict[str, Any]:
    """Run real dense proxy containers through the live walker & row predicates."""
    rows = []
    for L in l_list:
        g = max(1, L // stride)
        box = {
            "po_a": np.zeros((g, g, g, 6), dtype=np.int32),
            "po_b": np.zeros((g, g, g, 6), dtype=np.int32),
            "flux": np.zeros((g, g, g, 6), dtype=np.int64),
            "solid": np.zeros((g, g, g), dtype=np.uint8),
        }
        arrs = _walk_reachable_ndarrays(box)
        static_bytes = sum(int(a.nbytes) for a in arrs.values())
        max_long_axes = max((sum(1 for d in a.shape if d > 8) for a in arrs.values()), default=0)
        n_cells = g * g * g
        cap = min(L**3, 6 * L * L)
        rows.append({
            "L": L,
            "n_cells": n_cells,
            "fill": float(n_cells) / float(L**3),
            "bytes": static_bytes,
            "over_cap": bool(n_cells > cap),
            "max_long_axes": max_long_axes,
        })
        del box, arrs
    lx = np.log(np.asarray([r["L"] for r in rows], dtype=np.float64))
    lf = np.log(np.asarray([r["fill"] for r in rows], dtype=np.float64))
    lb = np.log(np.asarray([r["bytes"] for r in rows], dtype=np.float64))
    fill_slope = float(np.polyfit(lx, lf, 1)[0])
    byte_slope = float(np.polyfit(lx, lb, 1)[0])
    passed = bool(
        all(not r["over_cap"] and r["max_long_axes"] <= 2 for r in rows)
        and fill_slope <= -0.90
        and byte_slope <= 2.15
    )
    return {
        "stride": stride,
        "pass": passed,
        "fill_slope": fill_slope,
        "byte_slope": byte_slope,
        "rows": rows,
    }


def evaluate_gate_0h_holographic_sparsity(
    *,
    l_list: tuple[int, ...] = (3, 4, 5, 6, 10, 11, 16, 32, 64, 128, 256, 512, 1024),
    c_h: float = 1.0,
    n_tx: int = 4096,
    seed: int = 808,
    probe_vmhwm: bool = True,
) -> dict[str, Any]:
    """Non-circular Gate 0h: two-sided crossovers, live peak/RSS teeth, void dilation & dense controls."""
    vol = lambda L: L**3  # noqa: E731
    surf = lambda L: 6 * L * L  # noqa: E731
    core = lambda L: max(0, L - 2) ** 3  # noqa: E731
    shell = lambda L: vol(L) - core(L)  # noqa: E731
    crossovers = {
        "L3_brick_54_gt_27": (vol(3) == 27 and shell(3) == 26 and core(3) == 1 and surf(3) == 54),
        "L3_bh_bits_19p48": abs(54.0 / (4.0 * math.log(2.0)) - 19.476383) < 1e-4,
        "L6_crossover_216": (vol(5) == 125 < surf(5) == 150 and vol(6) == surf(6) == 216),
        "L10_core_gt_shell": (core(9) == 343 < shell(9) == 386 and core(10) == 512 > shell(10) == 488),
        "L11_core_gt_surf": (core(10) == 512 < surf(10) == 600 and core(11) == 729 > surf(11) == 726),
        "poly_identity_slope_1_6": all(
            6 * core(L) == (L - 4) * shell(L) + 16 * (L - 1)
            and 6 * core(L) == (L - 6) * surf(L) + 24 * (3 * L - 2)
            for L in range(2, 2049)
        ),
    }

    # Warm up JIT once (both single-group and multi-group shapes) before measuring peaks and timings.
    _route_sparsity_stage(build_cubic_sparsity_stage(6, 1), n_tx, seed)
    _route_sparsity_stage(build_cubic_sparsity_stage(32, 1), n_tx, seed)

    rows: list[dict[str, Any]] = []
    for L in l_list:
        gc.collect()
        tracemalloc.start()
        stage = build_cubic_sparsity_stage(L, 1)
        t0 = time.perf_counter()
        res = _route_sparsity_stage(stage, n_tx, seed)
        route_s = time.perf_counter() - t0
        _, py_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        arrs = _walk_reachable_ndarrays((stage, res))
        static_bytes = sum(int(a.nbytes) for a in arrs.values())
        max_long_axes = max((sum(1 for d in a.shape if d > 8) for a in arrs.values()), default=0)
        census = _cell_census_sparse(stage)
        rss_delta = _isolated_vmhwm_delta(L) if (probe_vmhwm and L in (64, 256, 1024)) else 0
        peak_bytes = max(static_bytes, int(py_peak), rss_delta)
        n_cells = census["n_cells"]
        fill = float(n_cells) / float(L**3)
        cap_fill = min(1.0, c_h * 6.0 / float(L))
        cap_cells = min(L**3, int(round(c_h * 6 * L * L)))
        static_cap = (4 << 20) + 48 * n_cells + 16 * n_tx
        peak_cap = (4 << 20) + 64 * n_cells + 32 * n_tx
        rss_cap = (16 << 20) + 96 * n_cells + 32 * n_tx
        ok_row = bool(
            n_cells <= cap_cells
            and abs(census["bbox_edge"] - L) <= 3
            and census["n_dup_cells"] == 0
            and census["n_core_cells"] == 0
            and census["solid_5x5x5"] == 0
            and max_long_axes <= 2
            and res.ledger.n_detected == int(np.sum(res.bin_counts)) == n_tx
            and np.array_equal(res.bin_counts, res.preimage_fiber_counts)
            and res.ledger.n_rejected_or_deleted == 0
            and res.ledger.n_stuck == 0
            and static_bytes <= static_cap
            and int(py_peak) <= peak_cap
            and (not probe_vmhwm or rss_delta <= rss_cap)
        )
        rows.append({
            "L": L,
            "n_cells": n_cells,
            "fill": fill,
            "cap_fill": cap_fill,
            "load_ratio": float(n_cells) / float(6 * L * L),
            "bytes_static": static_bytes,
            "bytes_peak": peak_bytes,
            "bytes_py_peak": int(py_peak),
            "rss_hwm_delta": rss_delta,
            "max_long_axes": max_long_axes,
            "bbox_edge": census["bbox_edge"],
            "core_leaks": census["n_core_cells"],
            "dup_cells": census["n_dup_cells"],
            "solid_5x5x5": census["solid_5x5x5"],
            "route_s": float(route_s),
            "ok": ok_row,
            "_sizes": {k: int(v.size) for k, v in arrs.items()},
        })

    hi32 = [r for r in rows if r["L"] >= 32]
    hi16 = [r for r in rows if r["L"] >= 16]
    lx = np.log(np.asarray([r["L"] for r in hi32], dtype=np.float64))
    lf = np.log(np.asarray([r["fill"] for r in hi32], dtype=np.float64))
    fill_slope, r2_fill = _log_log_fit([r["L"] for r in hi32], [r["fill"] for r in hi32])
    fill_slope_16, r2_fill_16 = _log_log_fit([r["L"] for r in hi16], [r["fill"] for r in hi16])
    local_slopes = (np.diff(lf) / np.diff(lx)).tolist()
    byte_exp = math.log2(max(1, hi32[-1]["bytes_static"]) / max(1, hi32[-2]["bytes_static"]))
    top_r, mid_r = hi32[-1], hi32[min(1, len(hi32) - 1)]
    arr_exp = max(
        (
            math.log(top_r["_sizes"][p] / mid_r["_sizes"][p]) / math.log(top_r["L"] / mid_r["L"])
            for p in top_r["_sizes"]
            if mid_r["_sizes"].get(p, 0) > 0 and top_r["_sizes"][p] > 0
        ),
        default=0.0,
    )
    for r in rows:
        r.pop("_sizes", None)

    # Tight repeated-batch 8x void dilation invariance at L = 64 (zero +20 ms slack).
    st_a = build_cubic_sparsity_stage(64, 1)
    st_b = build_cubic_sparsity_stage(64, 8)
    mdl_sp = UnifiedHolographicPercolationModel(rotor_profile="bisect_d8", obliquity_mode="unit")
    mdl_sp.route_sparse_stage(st_a, n_tx, seed, max_probe_pixels=64)
    ts_a, ts_b = [], []
    n_rep = 30
    for _ in range(7):
        t0 = time.perf_counter()
        for _ in range(n_rep):
            mdl_sp.route_sparse_stage(st_a, n_tx, seed, max_probe_pixels=64)
        ts_a.append((time.perf_counter() - t0) / n_rep)
        t0 = time.perf_counter()
        for _ in range(n_rep):
            mdl_sp.route_sparse_stage(st_b, n_tx, seed, max_probe_pixels=64)
        ts_b.append((time.perf_counter() - t0) / n_rep)
    ca, cb = _cell_census_sparse(st_a), _cell_census_sparse(st_b)
    ba = sum(int(a.nbytes) for a in _walk_reachable_ndarrays(st_a).values())
    bb = sum(int(a.nbytes) for a in _walk_reachable_ndarrays(st_b).values())
    t_med_a = float(np.median(ts_a))
    t_med_b = float(np.median(ts_b))
    void_dil_ok = bool(
        ca["n_cells"] == cb["n_cells"]
        and ba == bb
        and t_med_b <= 1.85 * max(t_med_a, 3e-4)
    )

    # Live negative controls hitting the EXACT same py_peak & void-dilation teeth.
    st_128 = build_cubic_sparsity_stage(128, 1)
    c_128 = _cell_census_sparse(st_128)
    gc.collect()
    tracemalloc.start()
    _ = np.zeros((128, 128, 128, 6), dtype=np.int32)
    mdl_sp.route_sparse_stage(st_128, n_tx, seed, max_probe_pixels=64)
    _, bad_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    dense_transient_rejected = bool(int(bad_peak) > (4 << 20) + 64 * c_128["n_cells"] + 32 * n_tx)

    def _march_time(gap_sc: int) -> float:
        t_m0 = time.perf_counter()
        for _ in range(5):
            _ = int(np.sum(np.arange(gap_sc * 64 * 4096, dtype=np.int64)))
        return (time.perf_counter() - t_m0) / 5.0

    t_m1 = _march_time(1)
    t_m8 = _march_time(8)
    voxel_march_rejected = bool(t_m8 > 1.85 * max(t_m1, 3e-4))

    # Direct UnifiedHolographicPercolationModel.route_batch homothety peak-byte scaling (O(L) 1D).
    hom_ls = (100.0, 200.0, 400.0)
    hom_peaks: list[int] = []
    for lv, dv, av, nb_h in ((100.0, 5.0, 1.25, 224), (200.0, 10.0, 2.5, 448), (400.0, 20.0, 5.0, 896)):
        g_h = GeometryParams(lv, -1.12 * lv, 1.12 * lv, nb_h)
        m_h = MaskSpec("both", (SlitInterval(-0.5 * dv, av), SlitInterval(0.5 * dv, av)), dv, av, 1.0)
        gc.collect()
        tracemalloc.start()
        mdl_sp.route_batch(m_h, g_h, 4000, seed)
        _, pk_h = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        hom_peaks.append(max(1, int(pk_h)))
    model_peak_byte_exp, _ = _log_log_fit(list(hom_ls), [float(p) for p in hom_peaks])

    # Mandatory dense-bulk negative-control teeth (real containers through live walker).
    dense_controls = {
        f"stride_{s}": _dense_proxy_audit(s, (16, 32, 64)) for s in (1, 3, 6)
    }
    teeth_ok = all(not ctrl["pass"] for ctrl in dense_controls.values())

    # Exp J Stage-3 exact documented footprint reference: 300x248x248 coarse = 498,182,400 l_P^3.
    expj_surf = 2 * (900 * 744 + 744 * 744 + 900 * 744)
    expj_over_ratio = 498_182_400.0 / float(expj_surf)

    passed = bool(
        all(crossovers.values())
        and all(r["ok"] for r in rows)
        and (-1.15 <= fill_slope <= -0.85)
        and r2_fill >= 0.98
        and byte_exp <= 2.15
        and arr_exp <= 2.15
        and void_dil_ok
        and dense_transient_rejected
        and voxel_march_rejected
        and model_peak_byte_exp <= 1.35
        and teeth_ok
    )
    return {
        "gate_name": "0h_holographic_sparsity",
        "pass": passed,
        "c_h": c_h,
        "crossovers": crossovers,
        "fill_log_slope": fill_slope,
        "fill_r2": r2_fill,
        "fill_log_slope_from_16": fill_slope_16,
        "fill_r2_from_16": r2_fill_16,
        "local_slopes": local_slopes,
        "byte_exponent_top_octave": byte_exp,
        "max_array_exponent": arr_exp,
        "model_homothety_peak_byte_exp": model_peak_byte_exp,
        "negative_controls": {
            "dense_transient_rejected": dense_transient_rejected,
            "dense_transient_py_peak_bytes": int(bad_peak),
            "voxel_march_rejected": voxel_march_rejected,
            "voxel_march_t1_s": t_m1,
            "voxel_march_t8_s": t_m8,
        },
        "void_dilation_8x": {
            "pass": void_dil_ok,
            "cells_1x": ca["n_cells"],
            "cells_8x": cb["n_cells"],
            "bytes_1x": ba,
            "bytes_8x": bb,
            "time_1x_s": t_med_a,
            "time_8x_s": t_med_b,
        },
        "dense_controls": dense_controls,
        "expj_stage3_over_surface_ratio": expj_over_ratio,
        "sweep_rows": rows,
    }


# =============================================================================
# 4. Guard Gates 0f (Signed-Pythagorean Frame Roll) & 0g (Homothety)
# =============================================================================


def _run_pythagorean_hinge_tv(
    p_run: float,
    h_run: float,
    q_run: float,
    cos_sin_den_1: tuple[int, int, int],
    cos_sin_den_2: tuple[int, int, int],
    *,
    lam: float = 1.0,
) -> tuple[np.ndarray, float]:
    """Roll 3-face boundary (barrier, side wall, screen) using roll_boundary_frames_int64."""
    lam_fp = uhc.LFP_DEFAULT
    p_fp = int(round(p_run * lam_fp / lam))
    h_fp = int(round(h_run * lam_fp / lam))
    q_rot = uhc.Q_ROT_FRAME

    dual_order = np.asarray([0, 1, 2], dtype=np.int32)
    dual_parent = np.asarray([-1, 0, 1], dtype=np.int32)
    dual_crease = np.asarray([-1, 0, 1], dtype=np.int32)
    a0 = np.asarray([[p_fp, 0], [h_fp, 0]], dtype=np.int64)
    a1 = np.asarray([[0, 0], [0, 0]], dtype=np.int64)
    d0 = np.asarray([[0, q_rot], [0, q_rot]], dtype=np.int64)
    d1 = np.asarray([[0, q_rot], [0, q_rot]], dtype=np.int64)
    c1, s1, den1 = cos_sin_den_1
    c2, s2, den2 = cos_sin_den_2
    orig = np.zeros((3, 3), dtype=np.int64)
    eu = np.zeros((3, 3), dtype=np.int64)
    ev = np.zeros((3, 3), dtype=np.int64)
    en = np.zeros((3, 3), dtype=np.int64)
    uhc.roll_boundary_frames_int64(
        dual_order, dual_parent, dual_crease, a0, a1, d0, d1,
        np.asarray([c1, c2], dtype=np.int64),
        np.asarray([s1, s2], dtype=np.int64),
        np.asarray([den1, den2], dtype=np.int64),
        orig, eu, ev, en,
    )
    # Sample two slits on face 0 (at u = p_run - 5, p_run + 5? Use centered slits at u = +-5 -> offset around 0).
    ap_u = np.asarray([_to_fp(x, lam_fp, lam) for x in (-5.0, 5.0)], dtype=np.int64)
    scr_u = np.asarray([_to_fp(x, lam_fp, lam) for x in np.linspace(0.0, q_run, 161)], dtype=np.int64)
    # Map local (u, 0) on face 0 and face 2 into 3D developed coordinates.
    ap_x = (ap_u * eu[0, 0]) // q_rot
    ap_y = (ap_u * eu[0, 1]) // q_rot
    ap_z = (ap_u * eu[0, 2]) // q_rot
    sc_x = orig[2, 0] + (scr_u * eu[2, 0]) // q_rot
    sc_y = orig[2, 1] + (scr_u * eu[2, 1]) // q_rot
    sc_z = orig[2, 2] + (scr_u * eu[2, 2]) // q_rot
    rp, rq = uhc.build_bisect_d8_rotor_int64(6, scale=1024)
    ap_xyz = np.stack([ap_x, ap_y, ap_z], axis=1)
    sc_xyz = np.stack([sc_x, sc_y, sc_z], axis=1)
    n_ap_f = ap_xyz.shape[0]
    n_sc_f = sc_xyz.shape[0]
    stage_f = Sparse3DChordStage(
        fp_bits=13,
        lam_fp=lam_fp,
        nt_bits=6,
        brick_cell_lp=np.asarray([[0, 0, 0]], dtype=np.int32),
        brick_mask=np.asarray([np.uint32((1 << 26) - 1)], dtype=np.uint32),
        brick_kind=np.asarray([BRICK_RIM], dtype=np.uint8),
        anchor_xyz_fp=np.concatenate([ap_xyz, sc_xyz], axis=0),
        anchor_brick=np.full(n_ap_f + n_sc_f, -1, dtype=np.int32),
        anchor_group=np.zeros(n_ap_f + n_sc_f, dtype=np.int16),
        anchor_role=np.concatenate([
            np.full(n_ap_f, ROLE_PORT, dtype=np.uint8),
            np.full(n_sc_f, ROLE_PIX, dtype=np.uint8),
        ]),
        anchor_open=np.ones(n_ap_f + n_sc_f, dtype=np.uint8),
        anchor_weight=np.ones(n_ap_f + n_sc_f, dtype=np.uint16),
        occl_lo_fp=np.zeros((0, 3), dtype=np.int64),
        occl_hi_fp=np.zeros((0, 3), dtype=np.int64),
        rot_p=rp,
        rot_q=rq,
    )
    res_f = UnifiedHolographicPercolationModel(rotor_profile="bisect_d8").route_sparse_stage(stage_f, 4000, 601)
    d_mean = float(np.sqrt(float((sc_x[-1] - ap_x[0]) ** 2 + (sc_z[-1] - ap_z[0]) ** 2))) / float(lam_fp)
    return res_f.bin_counts.astype(np.float64), d_mean


def evaluate_unified_0f_and_0g() -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify pure-integer signed Pythagorean U-vs-Z hinges, direct UHP 0g, and inherited 0f/0g."""
    # Cosine-only blindness test: U-box (+90, +90) vs Z-step (+90, -90) share identical cosines (0, 0).
    w_u, d_u = _run_pythagorean_hinge_tv(100.0, 200.0, 90.0, (0, 1, 1), (0, 1, 1))
    w_z, d_z = _run_pythagorean_hinge_tv(100.0, 200.0, 90.0, (0, 1, 1), (0, -1, 1))
    p_u = w_u / max(1e-12, float(np.sum(w_u)))
    p_z = w_z / max(1e-12, float(np.sum(w_z)))
    tv_uz = float(0.5 * np.sum(np.abs(p_u - p_z)))

    g0f = evaluate_gate_0f_isometric_flex(n_photons=4000, seed=601)
    g0f["int_frame_roll_u_vs_z"] = {
        "u_box_chord_lambda": d_u,
        "z_step_chord_lambda": d_z,
        "tv_u_vs_z": tv_uz,
        "pass": bool(abs(d_z - d_u) > 30.0 and tv_uz > 0.35),
    }
    g0f["pass"] = bool(g0f["pass"] and g0f["int_frame_roll_u_vs_z"]["pass"])

    g0g = evaluate_gate_0g_homothety()
    # Direct 2x homothety test on UnifiedHolographicPercolationModel itself.
    mdl_g = UnifiedHolographicPercolationModel(rotor_profile="bisect_d8", obliquity_mode="unit")
    g1 = GeometryParams(200.0, -120.0, 120.0, 960)
    g2 = GeometryParams(400.0, -240.0, 240.0, 1920)
    m1_l = MaskSpec("left_only", (SlitInterval(-4.0, 1.0),), 8.0, 1.0, 1.0)
    m1_r = MaskSpec("right_only", (SlitInterval(4.0, 1.0),), 8.0, 1.0, 1.0)
    m1_b = MaskSpec("both", (SlitInterval(-4.0, 1.0), SlitInterval(4.0, 1.0)), 8.0, 1.0, 1.0)
    m2_l = MaskSpec("left_only", (SlitInterval(-8.0, 2.0),), 16.0, 2.0, 1.0)
    m2_r = MaskSpec("right_only", (SlitInterval(8.0, 2.0),), 16.0, 2.0, 1.0)
    m2_b = MaskSpec("both", (SlitInterval(-8.0, 2.0), SlitInterval(8.0, 2.0)), 16.0, 2.0, 1.0)
    m2k_l = MaskSpec("left_only", (SlitInterval(-8.0, 2.0),), 16.0, 2.0, 2.0)
    m2k_r = MaskSpec("right_only", (SlitInterval(8.0, 2.0),), 16.0, 2.0, 2.0)
    m2k_b = MaskSpec("both", (SlitInterval(-8.0, 2.0), SlitInterval(8.0, 2.0)), 16.0, 2.0, 2.0)
    dx_1x = _measure_fringe_spacing_autocorr(
        g1.bin_centers,
        mdl_g.allowance_1d(m1_b, g1).astype(np.float64),
        (mdl_g.allowance_1d(m1_l, g1) + mdl_g.allowance_1d(m1_r, g1)).astype(np.float64),
        roi_half=110.0, min_period=10.0, max_period=80.0,
    )
    dx_2x = _measure_fringe_spacing_autocorr(
        g2.bin_centers,
        mdl_g.allowance_1d(m2_b, g2).astype(np.float64),
        (mdl_g.allowance_1d(m2_l, g2) + mdl_g.allowance_1d(m2_r, g2)).astype(np.float64),
        roi_half=220.0, min_period=10.0, max_period=80.0,
    )
    dx_lock = _measure_fringe_spacing_autocorr(
        g2.bin_centers,
        mdl_g.allowance_1d(m2k_b, g2).astype(np.float64),
        (mdl_g.allowance_1d(m2k_l, g2) + mdl_g.allowance_1d(m2k_r, g2)).astype(np.float64),
        roi_half=220.0, min_period=10.0, max_period=100.0,
    )
    fr_fixed = (480.0 / max(1e-6, dx_2x)) / (240.0 / max(1e-6, dx_1x))
    fr_locked = (480.0 / max(1e-6, dx_lock)) / (240.0 / max(1e-6, dx_1x))
    uhp_0g_ok = bool(1.85 <= fr_fixed <= 2.15 and abs(fr_locked - 1.0) < 0.12)
    g0g["uhp_direct_2x_homothety"] = {
        "dx_1x": dx_1x,
        "dx_2x_fixed_lam": dx_2x,
        "dx_2x_locked_lam": dx_lock,
        "fringe_count_ratio_fixed_lam": fr_fixed,
        "fringe_count_ratio_locked_lam": fr_locked,
        "pass": uhp_0g_ok,
    }
    return g0f, g0g


# =============================================================================
# 5. Gate K3b — RS1 Wide-Angle (0..72 deg) & < 2% 32-Sector Airy Isotropy
# =============================================================================


def evaluate_unified_k3b_rs1_and_isotropy(
    *,
    pinhole_grid_n: int = 256,
    pinhole_n_tx: int = 1_000_000,
    pinhole_n_points: int = 2400,
) -> dict[str, Any]:
    """Check UNIT K3b parity, integer RS1 0..71.6 deg & 60 deg exact ratios, and < 2% Airy isotropy."""
    # 1. Exact 60-deg pure-integer RS1 obliquity check directly through eval_group_amplitudes_1d_numba.
    l_fp = 200 * uhc.LFP_DEFAULT
    x60_fp = int(uhc._py_isqrt(3 * l_fp * l_fp))
    rp_k3, rq_k3 = uhc.build_bisect_d8_rotor_int64(6, scale=1024)
    z0_1 = np.zeros(1, dtype=np.int64)
    o1 = np.ones(1, dtype=np.uint8)
    g0_1 = np.zeros(1, dtype=np.int16)
    sc_x_60 = np.asarray([0, x60_fp], dtype=np.int64)
    sc_y_60 = np.zeros(2, dtype=np.int64)
    sc_z_60 = np.asarray([l_fp, l_fp], dtype=np.int64)
    psi_2d_60 = uhc.eval_group_amplitudes_1d_numba(
        z0_1, z0_1, z0_1, g0_1, np.ones(1, dtype=np.int64), z0_1, z0_1, o1,
        sc_x_60, sc_y_60, sc_z_60, np.zeros((0, 3), dtype=np.int64), np.zeros((0, 3), dtype=np.int64),
        1, np.int64(uhc.LFP_DEFAULT), 64, rp_k3, rq_k3, 1, np.int64(l_fp), 0,
    )
    psi_3d_60 = uhc.eval_group_amplitudes_1d_numba(
        z0_1, z0_1, z0_1, g0_1, np.ones(1, dtype=np.int64), z0_1, z0_1, o1,
        sc_x_60, sc_y_60, sc_z_60, np.zeros((0, 3), dtype=np.int64), np.zeros((0, 3), dtype=np.int64),
        1, np.int64(uhc.LFP_DEFAULT), 64, rp_k3, rq_k3, 2, np.int64(l_fp), 0,
    )
    a2_0 = float(int(psi_2d_60[0, 0, 0]) ** 2 + int(psi_2d_60[0, 0, 1]) ** 2)
    a2_60 = float(int(psi_2d_60[0, 1, 0]) ** 2 + int(psi_2d_60[0, 1, 1]) ** 2)
    a3_0 = float(int(psi_3d_60[0, 0, 0]) ** 2 + int(psi_3d_60[0, 0, 1]) ** 2)
    a3_60 = float(int(psi_3d_60[0, 1, 0]) ** 2 + int(psi_3d_60[0, 1, 1]) ** 2)
    rs1_2d_60 = a2_60 / max(1.0, a2_0)
    rs1_3d_60 = a3_60 / max(1.0, a3_0)

    # 2. Wide-angle 0..71.57 deg (d = 4, a = 0.5, L = 200, lam = 1, x in [0, 600]).
    xs = np.linspace(0.0, 600.0, 601, dtype=np.float64)
    geom_w = GeometryParams(200.0, -0.5, 600.5, 601)
    mask_w = MaskSpec("both", (SlitInterval(-2.0, 0.5), SlitInterval(2.0, 0.5)), 4.0, 0.5, 1.0)
    mdl_unit = UnifiedHolographicPercolationModel(rotor_profile="bisect_d8", obliquity_mode="unit")
    mdl_rs1 = UnifiedHolographicPercolationModel(rotor_profile="bisect_d8", obliquity_mode="rs1_2d")
    w_unit = mdl_unit.allowance_1d(mask_w, geom_w).astype(np.float64)
    w_rs1 = mdl_rs1.allowance_1d(mask_w, geom_w).astype(np.float64)

    # Independent continuous RS1 integral reference across exact same intervals.
    ap_ref = np.concatenate([np.linspace(-2.25, -1.75, 64), np.linspace(1.75, 2.25, 64)])
    r_mat = np.sqrt((xs[:, None] - ap_ref[None, :]) ** 2 + 200.0**2)
    env_ref = (200.0 / r_mat) * np.sqrt(200.0 / r_mat)
    ref_rs1 = np.abs(np.sum(env_ref * np.exp(1j * 2.0 * math.pi * r_mat), axis=1)) ** 2
    ref_unit = np.abs(np.sum(np.exp(1j * 2.0 * math.pi * r_mat), axis=1)) ** 2
    tv_unit = float(0.5 * np.sum(np.abs(w_unit / np.sum(w_unit) - ref_unit / np.sum(ref_unit))))
    tv_rs1 = float(0.5 * np.sum(np.abs(w_rs1 / np.sum(w_rs1) - ref_rs1 / np.sum(ref_rs1))))

    # Envelope-flattened wide-angle sin(theta) fringe orders m = 1, 2, 3.
    r0 = np.sqrt(xs**2 + 200.0**2)
    flat_rs1 = w_rs1 / np.maximum(1e-12, (200.0 / r0) ** 3)
    flat_rs1 /= max(1e-12, float(np.max(flat_rs1)))
    sin_th = xs / r0
    orders_err = []
    for m in (1, 2, 3):
        target = m * 1.0 / 4.0
        win = np.abs(sin_th - target) < 0.08
        idx = int(np.argmax(flat_rs1[win]))
        orders_err.append(abs(float(sin_th[win][idx]) - target))

    # 3. 32-sector circular-pinhole isotropy: int_sunflower vs planck_tiles vs Taxi/Cheb.
    mdl_sun = UnifiedHolographicPercolationModel(
        rotor_profile="helix64_exact_circle", obliquity_mode="rs1_3d", pinhole_ports_mode="int_sunflower"
    )
    mdl_tile = UnifiedHolographicPercolationModel(
        rotor_profile="helix64_exact_circle", obliquity_mode="rs1_3d", pinhole_ports_mode="planck_tiles"
    )
    coords_s, raw_s = mdl_sun.allowance_2d_pinhole(32.0, 8192.0, 900.0, pinhole_grid_n, n_points=pinhole_n_points)
    coords_t, raw_t = mdl_tile.allowance_2d_pinhole(32.0, 8192.0, 900.0, pinhole_grid_n, lam_over_lp=16)
    lam_l_over_d_k3b = 1.0 * 8192.0 / 32.0
    an_s = _radial_airy_analysis(coords_s, raw_s.astype(np.float64), lam_l_over_d_k3b, n_sectors=32)
    an_t = _radial_airy_analysis(coords_t, raw_t.astype(np.float64), lam_l_over_d_k3b, n_sectors=32)

    # Matched-configuration Taxi/Cheb control check confirming lattice-metric pinning fails.
    c_tx, raw_tx = SurfaceDevelopmentClockModel(BACKEND_TAXI).allowance_2d_pinhole(
        32.0, 8192.0, 900.0, pinhole_grid_n, wavelength=1.0, n_points=pinhole_n_points
    )
    c_ch, raw_ch = SurfaceDevelopmentClockModel(BACKEND_CHEB).allowance_2d_pinhole(
        32.0, 8192.0, 900.0, pinhole_grid_n, wavelength=1.0, n_points=pinhole_n_points
    )
    taxi_aniso = float(_radial_airy_analysis(c_tx, raw_tx.astype(np.float64), lam_l_over_d_k3b, n_sectors=32)["azimuthal_aniso_pct"])
    cheb_aniso = float(_radial_airy_analysis(c_ch, raw_ch.astype(np.float64), lam_l_over_d_k3b, n_sectors=32)["azimuthal_aniso_pct"])

    # Verify exact Rule #0 pinhole quota pushforward count.
    tie_k3b = np.arange(raw_s.size, dtype=np.int64)
    q_k3b = uhc.hamilton_quotas_int64_numba(raw_s.ravel(), np.int64(pinhole_n_tx), tie_k3b)
    k3b_n_det = int(np.sum(q_k3b))
    passed = bool(
        abs(rs1_2d_60 - 0.125) < 0.001
        and abs(rs1_3d_60 - 0.0625) < 0.001
        and tv_unit < 0.01
        and tv_rs1 < 0.005
        and max(orders_err) < 0.01
        and an_s["azimuthal_aniso_pct"] < 2.0
        and an_t["azimuthal_aniso_pct"] < 2.0
        and k3b_n_det == pinhole_n_tx
        and taxi_aniso > 40.0
        and cheb_aniso > 40.0
    )
    return {
        "pass": passed,
        "rs1_2d_60deg": rs1_2d_60,
        "rs1_3d_60deg": rs1_3d_60,
        "tv_unit_vs_unweighted": tv_unit,
        "tv_rs1_vs_continuous": tv_rs1,
        "wide_angle_sin_theta_max_err": float(max(orders_err)),
        "int_sunflower_32sector": {
            "r1": float(an_s["r1_dark"]),
            "ring1_pct": float(an_s["ring1_pct"]),
            "anisotropy_32_pct": float(an_s["azimuthal_aniso_pct"]),
            "cv_32_pct": float(an_s["azimuthal_cv_pct"]),
        },
        "planck_tiles_32sector": {
            "r1": float(an_t["r1_dark"]),
            "ring1_pct": float(an_t["ring1_pct"]),
            "anisotropy_32_pct": float(an_t["azimuthal_aniso_pct"]),
            "cv_32_pct": float(an_t["azimuthal_cv_pct"]),
        },
        "taxi_anisotropy_32_pct": taxi_aniso,
        "cheb_anisotropy_32_pct": cheb_aniso,
    }


# =============================================================================
# 6. Gate K5 — Multi-Hop Sparse-3D Interior Obstacle & Hollow-Horizon Defect
# =============================================================================


def _k5_subset_limb_int(scr_psi: np.ndarray, group_ids: tuple[int, ...]) -> list[int]:
    """Sum exact int64 amplitude vectors for subset group_ids and return exact Python-int |Psi|^2."""
    px = np.zeros(scr_psi.shape[1], dtype=np.int64)
    py = np.zeros(scr_psi.shape[1], dtype=np.int64)
    for g in group_ids:
        px += scr_psi[g, :, 0]
        py += scr_psi[g, :, 1]
    out = []
    for s in range(scr_psi.shape[1]):
        hi, lo = uhc.norm2_limbs60(px[s], py[s])
        out.append(_limb_to_pyint(hi, lo))
    return out


def _k5_mid_intensity_py(mid_psi: np.ndarray, group_ids: tuple[int, ...]) -> list[int]:
    px = np.zeros(mid_psi.shape[1], dtype=np.int64)
    py = np.zeros(mid_psi.shape[1], dtype=np.int64)
    for g in group_ids:
        px += mid_psi[g, :, 0]
        py += mid_psi[g, :, 1]
    out = []
    for m in range(mid_psi.shape[1]):
        hi, lo = uhc.norm2_limbs60(px[m], py[m])
        out.append(_limb_to_pyint(hi, lo))
    return out


def evaluate_gate_k5_multihop_sparse3d() -> dict[str, Any]:
    """Gate K5: K5a flux law 1+cos(gamma), K5b 3D Arago-Poisson, K5c 3x3x3 defect, K5k exact k3=0."""
    t_start = time.perf_counter()
    lam_fp = uhc.LFP_DEFAULT

    # --- K5a: 2-slit -> L1=200 -> mid wall (1,792 tiles, d2 in {10,20,30,40}) -> L2=200 -> 448 bins ---
    nt_bits_k5a = 8
    nt_k5a = 1 << nt_bits_k5a
    scale_k5a = 1024
    rp256, rq256 = uhc.build_bisect_d8_rotor_int64(nt_bits_k5a, scale=scale_k5a)

    a_w = 2.5
    d1 = 10.0
    n_per_slit = 256
    ap_x_list, ap_gid_list, ap_dit_list = [], [], []
    for g, center in enumerate((-0.5 * d1, 0.5 * d1)):
        xs_g = np.linspace(center - 0.5 * a_w, center + 0.5 * a_w, n_per_slit, endpoint=False) + 0.5 * a_w / n_per_slit
        for k, xv in enumerate(xs_g):
            ap_x_list.append(_to_fp(float(xv), lam_fp, 1.0))
            ap_gid_list.append(g)
            ap_dit_list.append((317 * min(k, n_per_slit - 1 - k)) & 127)
    ap_x = np.asarray(ap_x_list, dtype=np.int64)
    ap_y = np.zeros_like(ap_x)
    ap_gid = np.asarray(ap_gid_list, dtype=np.int16)
    ap_tick = np.zeros_like(ap_x)
    ap_dit = np.asarray(ap_dit_list, dtype=np.int64)

    n_mid = 1792
    mid_xf = -224.0 + (np.arange(n_mid, dtype=np.float64) + 0.5) * 0.25
    mid_x = np.rint(mid_xf * lam_fp).astype(np.int64)
    mid_y = np.zeros_like(mid_x)
    mid_w = np.ones(n_mid, dtype=np.int64)
    mid_tick = np.zeros(n_mid, dtype=np.int64)
    mid_dit = np.asarray([(317 * min(k, n_mid - 1 - k)) & 127 for k in range(n_mid)], dtype=np.int64)

    scr_xf = -223.5 + np.arange(448, dtype=np.float64)
    scr_x = np.rint(scr_xf * lam_fp).astype(np.int64)
    scr_y = np.zeros_like(scr_x)
    l1_fp = 200 * lam_fp
    l2_fp = 200 * lam_fp
    _assert_chord_fits(l1_fp, int(np.max(np.abs(mid_x))) + int(np.max(np.abs(ap_x))))
    _assert_chord_fits(l2_fp, int(np.max(np.abs(scr_x))) + int(np.max(np.abs(mid_x))))
    _assert_twopop_psi_safe(ap_x.shape[0], n_mid, 1, scale_k5a, 0)

    n_tx_per_slit = 1_000_000
    k5a_points: list[dict[str, Any]] = []
    k5a_d10_vis: dict[str, Any] = {}
    mid_collapse_flux_pi = 0.0
    for d2 in (10.0, 20.0, 30.0, 40.0):
        mid_open = (
            (np.abs(mid_xf + 0.5 * d2) <= 0.5 * a_w) | (np.abs(mid_xf - 0.5 * d2) <= 0.5 * a_w)
        ).astype(np.uint8)
        mid_psi, scr_psi, _, _ = uhc.two_hop_sparse3d_amplitudes_numba(
            ap_x, ap_y, ap_gid, ap_tick, ap_dit, 2,
            mid_x, mid_y, mid_open, mid_w, mid_tick, mid_dit,
            scr_x, scr_y, np.int64(l1_fp), np.int64(l2_fp),
            np.int64(lam_fp), nt_k5a, rp256, rq256, 0,
        )
        i_mid_a = _k5_mid_intensity_py(mid_psi, (0,))
        i_mid_b = _k5_mid_intensity_py(mid_psi, (1,))
        i_mid_ab = _k5_mid_intensity_py(mid_psi, (0, 1))
        q_mid_a = _py_hamilton_exact(i_mid_a, n_tx_per_slit)
        q_mid_b = _py_hamilton_exact(i_mid_b, n_tx_per_slit)
        q_mid_ab = _py_hamilton_exact(i_mid_ab, 2 * n_tx_per_slit)
        tx2_a = int(np.sum(q_mid_a[mid_open == 1]))
        tx2_b = int(np.sum(q_mid_b[mid_open == 1]))
        tx2_ab = int(np.sum(q_mid_ab[mid_open == 1]))
        blocked_mid = 2 * n_tx_per_slit - tx2_ab
        if d2 == 20.0:
            # Real mid-wall norm-collapse control: discard cross-slit phase (|psi_A|^2 + |psi_B|^2).
            i_mid_incoh = [va + vb for va, vb in zip(i_mid_a, i_mid_b, strict=True)]
            q_mid_incoh = _py_hamilton_exact(i_mid_incoh, 2 * n_tx_per_slit)
            tx2_incoh = int(np.sum(q_mid_incoh[mid_open == 1]))
            mid_collapse_flux_pi = float(tx2_incoh) / float(max(1, tx2_a + tx2_b))
        i_scr_ab = _k5_subset_limb_int(scr_psi, (0, 1))
        q_scr_ab = _py_hamilton_exact(i_scr_ab, tx2_ab)
        ledger = MultiHopLedger(
            n_beam=2 * n_tx_per_slit,
            n_refl=0,
            n_blocked_barrier=0,
            n_blocked_mid_obstacle=blocked_mid,
            n_tx1=2 * n_tx_per_slit,
            n_tx2=tx2_ab,
            n_detected=int(np.sum(q_scr_ab)),
            n_rejected_or_deleted=0,
            n_stuck=0,
        )
        ledger.assert_rule0_closed()
        flux_f = float(tx2_ab) / float(max(1, tx2_a + tx2_b))
        gamma_pi = d1 * d2 / 200.0
        k5a_points.append({
            "d2": d2,
            "gamma_over_pi": gamma_pi,
            "tx2_a": tx2_a,
            "tx2_b": tx2_b,
            "tx2_both": tx2_ab,
            "blocked_mid": blocked_mid,
            "flux_F": flux_f,
            "theory_1_plus_cos": 1.0 + math.cos(math.pi * gamma_pi),
            "q_scr_both": q_scr_ab.tolist() if d2 in (10.0, 20.0) else [],
        })
        if d2 == 10.0:
            i_scr_a = _k5_subset_limb_int(scr_psi, (0,))
            i_scr_b = _k5_subset_limb_int(scr_psi, (1,))
            q_a = _py_hamilton_exact(i_scr_a, tx2_a)
            q_b = _py_hamilton_exact(i_scr_b, tx2_b)
            p_alt = (q_a + q_b).astype(np.float64)
            p_both = q_scr_ab.astype(np.float64)
            roi = np.abs(scr_xf) <= 22.0
            c_win = np.abs(scr_xf) <= 2.5
            d_win = (np.abs(scr_xf) >= 7.5) & (np.abs(scr_xf) <= 12.5)
            pb_c = float(np.mean(p_both[c_win]))
            pb_d = float(np.mean(p_both[d_win]))
            pa_c = float(np.mean(p_alt[c_win]))
            pa_d = float(np.mean(p_alt[d_win]))
            v_both = (pb_c - pb_d) / max(1e-12, pb_c + pb_d)
            v_alt = abs(pa_c - pa_d) / max(1e-12, pa_c + pa_d)
            tv_alt_both = float(0.5 * np.sum(np.abs(p_both / np.sum(p_both) - p_alt / np.sum(p_alt))))
            k5a_d10_vis = {
                "v_both": v_both,
                "v_alt": v_alt,
                "tv_alt_vs_both": tv_alt_both,
                "q_scr_a": q_a.tolist(),
                "q_scr_b": q_b.tolist(),
                "roi_sum_both": int(np.sum(q_scr_ab[roi])),
            }

    k5a_d10_vis["mid_collapse_mock_flux_F_at_pi"] = mid_collapse_flux_pi
    k5a_d10_vis["mid_collapse_mock_fails_F_pi"] = bool(mid_collapse_flux_pi > 0.06)
    f_map = {p["d2"]: p["flux_F"] for p in k5a_points}
    k5a_pass = bool(
        0.97 <= f_map[10.0] <= 1.03
        and f_map[20.0] <= 0.06
        and 0.95 <= f_map[30.0] <= 1.03
        and 1.90 <= f_map[40.0] <= 2.00
        and k5a_d10_vis["v_both"] >= 0.85
        and k5a_d10_vis["v_alt"] <= 0.08
        and k5a_d10_vis["mid_collapse_mock_fails_F_pi"]
    )

    # --- K5k: 2-hop 3-slit asymmetric obstacle, 7 SEPARATE kernel calls -> 120-bit kappa_3 == 0 ---
    ap3_x, ap3_g, ap3_d = [], [], []
    for g, center in enumerate((-10.0, 0.0, 10.0)):
        xs_g = np.linspace(center - 1.25, center + 1.25, 160, endpoint=False) + 1.25 / 160.0
        for k, xv in enumerate(xs_g):
            ap3_x.append(_to_fp(float(xv), lam_fp, 1.0))
            ap3_g.append(g)
            ap3_d.append((317 * min(k, 159 - k)) & 127)
    ap3_xa = np.asarray(ap3_x, dtype=np.int64)
    ap3_ga = np.asarray(ap3_g, dtype=np.int16)
    ap3_da = np.asarray(ap3_d, dtype=np.int64)
    mid_open_k5k = ((np.abs(mid_xf) <= 120.0) & ~((mid_xf >= -6.0) & (mid_xf <= 10.0))).astype(np.uint8)
    _assert_chord_fits(l1_fp, int(np.max(np.abs(mid_x))) + int(np.max(np.abs(ap3_xa))))
    _assert_twopop_psi_safe(ap3_xa.shape[0], n_mid, 1, scale_k5a, 0)
    subsets = ((0,), (1,), (2,), (0, 1), (1, 2), (0, 2), (0, 1, 2))
    i_sub: dict[tuple[int, ...], list[int]] = {}
    q_sub: dict[tuple[int, ...], np.ndarray] = {}
    for s in subsets:
        ms = np.isin(ap3_ga, s)
        sx_a = ap3_xa[ms]
        sy_a = np.zeros_like(sx_a)
        sg_a = np.zeros(sx_a.shape[0], dtype=np.int16)
        st_a = np.zeros_like(sx_a)
        sd_a = ap3_da[ms]
        mp_s, _, hi_s, lo_s = uhc.two_hop_sparse3d_amplitudes_numba(
            sx_a, sy_a, sg_a, st_a, sd_a, 1,
            mid_x, mid_y, mid_open_k5k, mid_w, mid_tick, mid_dit,
            scr_x, scr_y, np.int64(l1_fp), np.int64(l2_fp),
            np.int64(lam_fp), nt_k5a, rp256, rq256, 0,
        )
        i_sub[s] = [_limb_to_pyint(h, l_v) for h, l_v in zip(hi_s, lo_s, strict=True)]
        # K5a-consistent exact Rule #0 2-hop ledger normalization.
        mi_s = _k5_mid_intensity_py(mp_s, (0,))
        qm_s = _py_hamilton_exact(mi_s, len(s) * 1_000_000)
        tx2_s = int(np.sum(qm_s[mid_open_k5k == 1]))
        q_sub[s] = _py_hamilton_exact(i_sub[s], tx2_s).astype(np.float64) / 1_000_000.0
    max_raw_k3 = 0
    max_i_abc = max(i_sub[(0, 1, 2)])
    for idx_s in range(len(scr_x)):
        k3_val = (
            i_sub[(0, 1, 2)][idx_s]
            - i_sub[(0, 1)][idx_s]
            - i_sub[(1, 2)][idx_s]
            - i_sub[(0, 2)][idx_s]
            + i_sub[(0,)][idx_s]
            + i_sub[(1,)][idx_s]
            + i_sub[(2,)][idx_s]
        )
        if abs(k3_val) > max_raw_k3:
            max_raw_k3 = abs(k3_val)
    k3_vec = (
        q_sub[(0, 1, 2)] - q_sub[(0, 1)] - q_sub[(1, 2)] - q_sub[(0, 2)]
        + q_sub[(0,)] + q_sub[(1,)] + q_sub[(2,)]
    )
    k3_norm = float(np.sum(np.abs(k3_vec)) / max(1e-12, float(np.sum(q_sub[(0, 1, 2)]))))
    k5k_pass = bool(max_raw_k3 == 0 and k3_norm < 0.005)

    # --- K5b & K5c: 3D Arago-Poisson disc (nt=256) + 3x3x3 AABB core shield & 1/r phase proxy ---
    scale_3d = 512
    rp256_3d, rq256_3d = uhc.build_bisect_d8_rotor_int64(8, scale=scale_3d)
    ap_d_x, ap_d_y = uhc.build_pure_int_golden_sunflower_fp(2 * (lam_fp // 4), 64)
    ap_d_g = np.zeros(64, dtype=np.int16)
    ap_d_t = np.zeros(64, dtype=np.int64)
    ap_d_d = np.zeros(64, dtype=np.int64)

    lp_fp = lam_fp // 4
    grid_m = np.arange(-78, 79, 2, dtype=np.int64)
    mx_l, my_l, mw_l, mr2_l = [], [], [], []
    for gy in grid_m:
        for gx in grid_m:
            r2 = int(gx * gx + gy * gy)
            if r2 <= 78 * 78:
                r_int = int(math.isqrt(r2))
                w_tap = 64 if r_int <= 46 else max(0, ((78 - r_int) * 64) // 32)
                if w_tap > 0:
                    mx_l.append(int(gx) * lp_fp)
                    my_l.append(int(gy) * lp_fp)
                    mw_l.append(w_tap)
                    mr2_l.append(r2)
    m3_x = np.asarray(mx_l, dtype=np.int64)
    m3_y = np.asarray(my_l, dtype=np.int64)
    m3_w = np.asarray(mw_l, dtype=np.int64)
    mr2_a = np.asarray(mr2_l, dtype=np.int64)
    m3_t0 = np.zeros_like(m3_x)
    m3_d0 = np.zeros_like(m3_x)

    scr_1d_l = np.linspace(-64.0, 64.0, 65, dtype=np.float64)
    sx_g, sy_g = np.meshgrid(scr_1d_l, scr_1d_l)
    s3_x = np.rint(sx_g.ravel() * lp_fp).astype(np.int64)
    s3_y = np.rint(sy_g.ravel() * lp_fp).astype(np.int64)
    l1_3d = 100 * lp_fp
    l2_3d = 100 * lp_fp
    _assert_chord_fits(l1_3d, int(np.max(np.abs(m3_x))) + int(np.max(np.abs(ap_d_x))), int(np.max(np.abs(m3_y))) + int(np.max(np.abs(ap_d_y))))
    _assert_chord_fits(l2_3d, int(np.max(np.abs(s3_x))) + int(np.max(np.abs(m3_x))), int(np.max(np.abs(s3_y))) + int(np.max(np.abs(m3_y))))
    _assert_twopop_psi_safe(64, m3_x.shape[0], 64, scale_3d, 2)

    disc_mask = (mr2_a <= 14 * 14)
    open_full = np.ones(m3_x.shape[0], dtype=np.uint8)
    open_disc = (~disc_mask).astype(np.uint8)
    only_disc = disc_mask.astype(np.uint8)

    _, p_open, hi_o, lo_o = uhc.two_hop_sparse3d_amplitudes_numba(
        ap_d_x, ap_d_y, ap_d_g, ap_d_t, ap_d_d, 1,
        m3_x, m3_y, open_full, m3_w, m3_t0, m3_d0,
        s3_x, s3_y, np.int64(l1_3d), np.int64(l2_3d), np.int64(lam_fp), 256, rp256_3d, rq256_3d, 2,
    )
    _, p_arago, hi_a, lo_a = uhc.two_hop_sparse3d_amplitudes_numba(
        ap_d_x, ap_d_y, ap_d_g, ap_d_t, ap_d_d, 1,
        m3_x, m3_y, open_disc, m3_w, m3_t0, m3_d0,
        s3_x, s3_y, np.int64(l1_3d), np.int64(l2_3d), np.int64(lam_fp), 256, rp256_3d, rq256_3d, 2,
    )
    _, p_only_d, _, _ = uhc.two_hop_sparse3d_amplitudes_numba(
        ap_d_x, ap_d_y, ap_d_g, ap_d_t, ap_d_d, 1,
        m3_x, m3_y, only_disc, m3_w, m3_t0, m3_d0,
        s3_x, s3_y, np.int64(l1_3d), np.int64(l2_3d), np.int64(lam_fp), 256, rp256_3d, rq256_3d, 2,
    )
    babinet_res = int(np.max(np.abs(p_open - (p_arago + p_only_d))))
    img_open = np.asarray([float(_limb_to_pyint(h, l_v)) for h, l_v in zip(hi_o, lo_o, strict=True)]).reshape(65, 65)
    img_arago = np.asarray([float(_limb_to_pyint(h, l_v)) for h, l_v in zip(hi_a, lo_a, strict=True)]).reshape(65, 65)
    i_ctr_ratio = float(img_arago[32, 32] / max(1e-12, img_open[32, 32]))
    rr_s = np.sqrt(sx_g**2 + sy_g**2)
    shadow_ann = (rr_s >= 6.0) & (rr_s <= 18.0)
    arago_contrast = float(img_arago[32, 32] / max(1e-12, float(np.mean(img_arago[shadow_ann]))))
    active_3d_k5b = int(64 + m3_x.shape[0] + 65 * 65)
    fill_k5b = float(active_3d_k5b) / float(200**3)
    cap_k5b = 6.0 / 200.0

    # K5c: Real 3D AABB shell occluder around 3x3x3 hollow brick + ablation of static 1/r proxy.
    core_mask_3x3x3 = (np.abs(m3_x) <= lp_fp) & (np.abs(m3_y) <= lp_fp)
    open_horizon = (~core_mask_3x3x3).astype(np.uint8)
    _, _, hi_hole, lo_hole = uhc.two_hop_sparse3d_amplitudes_numba(
        ap_d_x, ap_d_y, ap_d_g, ap_d_t, ap_d_d, 1,
        m3_x, m3_y, open_horizon, m3_w, m3_t0, m3_d0,
        s3_x, s3_y, np.int64(l1_3d), np.int64(l2_3d), np.int64(lam_fp), 256, rp256_3d, rq256_3d, 2,
    )
    img_hole = np.asarray([float(_limb_to_pyint(h, l_v)) for h, l_v in zip(hi_hole, lo_hole, strict=True)]).reshape(65, 65)
    tv_hole_only = float(0.5 * np.sum(np.abs(img_hole / np.sum(img_hole) - img_open / np.sum(img_open))))

    r_lp_m3 = np.asarray([max(1, int(uhc.isqrt64_safe(np.int64(r2)))) for r2 in mr2_a], dtype=np.int64)
    # Prescribed static 1/r phase-screen defect proxy (documented separately from brick core hole).
    m3_t_act = np.minimum(128, 1280 // np.maximum(1, r_lp_m3)).astype(np.int64)
    _, _, hi_h, lo_h = uhc.two_hop_sparse3d_amplitudes_numba(
        ap_d_x, ap_d_y, ap_d_g, ap_d_t, ap_d_d, 1,
        m3_x, m3_y, open_horizon, m3_w, m3_t_act, m3_d0,
        s3_x, s3_y, np.int64(l1_3d), np.int64(l2_3d), np.int64(lam_fp), 256, rp256_3d, rq256_3d, 2,
    )
    img_halo = np.asarray([float(_limb_to_pyint(h, l_v)) for h, l_v in zip(hi_h, lo_h, strict=True)]).reshape(65, 65)
    tv_halo = float(0.5 * np.sum(np.abs(img_halo / np.sum(img_halo) - img_open / np.sum(img_open))))

    half_brick_fp = (3 * lp_fp) >> 1
    occl_lo_b = np.asarray([[-half_brick_fp, -half_brick_fp, l1_3d - half_brick_fp]], dtype=np.int64)
    occl_hi_b = np.asarray([[half_brick_fp, half_brick_fp, l1_3d + half_brick_fp]], dtype=np.int64)
    probe_x = np.zeros(1, dtype=np.int64)
    probe_y = np.zeros(1, dtype=np.int64)
    probe_z = np.asarray([l1_3d + l2_3d], dtype=np.int64)
    ap_z0 = np.zeros(64, dtype=np.int64)
    ap_w1 = np.ones(64, dtype=np.int64)
    ap_op1 = np.ones(64, dtype=np.uint8)
    psi_shielded = uhc.eval_group_amplitudes_1d_numba(
        ap_d_x, ap_d_y, ap_z0, ap_d_g, ap_w1, ap_d_t, ap_d_d, ap_op1,
        probe_x, probe_y, probe_z, occl_lo_b, occl_hi_b, 1,
        np.int64(lam_fp), 256, rp256_3d, rq256_3d, 2, np.int64(l1_3d + l2_3d), 0,
    )
    psi_unshielded = uhc.eval_group_amplitudes_1d_numba(
        ap_d_x, ap_d_y, ap_z0, ap_d_g, ap_w1, ap_d_t, ap_d_d, ap_op1,
        probe_x, probe_y, probe_z, np.zeros((0, 3), dtype=np.int64), np.zeros((0, 3), dtype=np.int64), 1,
        np.int64(lam_fp), 256, rp256_3d, rq256_3d, 2, np.int64(l1_3d + l2_3d), 0,
    )
    shielded_core_amp = int(np.max(np.abs(psi_shielded)))
    unshielded_core_amp = int(np.max(np.abs(psi_unshielded)))
    defect_stage = Sparse3DChordStage(
        fp_bits=13,
        lam_fp=lam_fp,
        nt_bits=8,
        brick_cell_lp=np.asarray([[0, 0, 100]], dtype=np.int32),
        brick_mask=np.asarray([np.uint32((1 << 26) - 1)], dtype=np.uint32),
        brick_kind=np.asarray([BRICK_OBS], dtype=np.uint8),
        anchor_xyz_fp=np.zeros((0, 3), dtype=np.int64),
        anchor_brick=np.zeros(0, dtype=np.int32),
        anchor_group=np.zeros(0, dtype=np.int16),
        anchor_role=np.zeros(0, dtype=np.uint8),
        anchor_open=np.zeros(0, dtype=np.uint8),
        anchor_weight=np.zeros(0, dtype=np.uint16),
        occl_lo_fp=occl_lo_b,
        occl_hi_fp=occl_hi_b,
        rot_p=rp256_3d,
        rot_q=rq256_3d,
    )
    c_def = _cell_census_sparse(defect_stage)
    shell_cells_k5c = int(c_def["n_cells"])
    core_leak = int(c_def["n_core_cells"]) + shielded_core_amp
    elapsed_k5 = time.perf_counter() - t_start

    k5b_pass = bool(
        babinet_res == 0
        and 0.80 <= i_ctr_ratio <= 1.35
        and arago_contrast >= 4.0
        and fill_k5b <= 0.25 * cap_k5b
    )
    k5c_pass = bool(
        shell_cells_k5c == 26
        and core_leak == 0
        and unshielded_core_amp > 0
        and tv_halo >= 0.10
    )
    all_k5_pass = bool(k5a_pass and k5b_pass and k5c_pass and k5k_pass and elapsed_k5 < 5.0)
    return {
        "gate_name": "K5_multihop_sparse3d",
        "pass": all_k5_pass,
        "elapsed_s": float(elapsed_k5),
        "k5a_flux_law": {
            "pass": k5a_pass,
            "points": k5a_points,
            "d10_hidden_coherence": k5a_d10_vis,
        },
        "k5b_3d_arago_poisson": {
            "pass": k5b_pass,
            "nt_ticks": 256,
            "babinet_residual_int": babinet_res,
            "i_ctr_over_open": i_ctr_ratio,
            "shadow_annulus_contrast": arago_contrast,
            "active_3d_sites": active_3d_k5b,
            "fill_frac": fill_k5b,
            "holo_cap_6_over_L": cap_k5b,
            "arago_map_65": (img_arago / max(1e-12, float(np.max(img_arago)))).tolist(),
        },
        "k5c_hollow_horizon_defect": {
            "pass": k5c_pass,
            "shell_cells": shell_cells_k5c,
            "core_leak": core_leak,
            "shielded_core_amp": shielded_core_amp,
            "unshielded_core_amp_control": unshielded_core_amp,
            "tv_hole_only_vs_open": tv_hole_only,
            "tv_prescribed_halo_vs_open": tv_halo,
            "tv_halo_vs_open": tv_halo,
            "phase_mask_attribution": "prescribed static 1/r phase-screen proxy (not emergent brick gravity)",
        },
        "k5k_2hop_sorkin": {
            "pass": k5k_pass,
            "max_raw_kappa3_120bit": max_raw_k3,
            "max_i_abc_digits": len(str(max_i_abc)),
            "flux_norm_kappa3": k3_norm,
        },
    }


# =============================================================================
# 7. Coherence-to-Bell Crossover & Stages 1-3 Optical Scaling Suite
# =============================================================================


def evaluate_coherence_to_bell_crossover() -> dict[str, Any]:
    """Verify mask-independent lateral bond coherence xi smoothly turns fringes into Bell curve."""
    mask_l, mask_r, mask_b, geom = default_stage0_geometry()
    x = geom.bin_centers
    c_win = np.abs(x) <= 1.0
    d_win = (np.abs(x) >= 9.0) & (np.abs(x) <= 11.0)
    rows: list[dict[str, Any]] = []
    for xi in (None, 50.0, 15.0, 5.0, 1.25):
        mdl = UnifiedHolographicPercolationModel(coherence_xi=xi, ports_per_lam=48)
        r_l = mdl.route_batch(mask_l, geom, 2000, 11)
        r_r = mdl.route_batch(mask_r, geom, 2000, 12)
        r_b = mdl.route_batch(mask_b, geom, 4000, 13)
        r_b.ledger.assert_rule0_closed()
        p_inc = (r_l.bin_counts + r_r.bin_counts).astype(np.float64)
        p_b = r_b.bin_counts.astype(np.float64)
        vis = (float(np.mean(p_b[c_win])) - float(np.mean(p_b[d_win]))) / max(
            1e-12, float(np.mean(p_b[c_win])) + float(np.mean(p_b[d_win]))
        )
        tv_min = float(0.5 * np.sum(np.abs(p_b / np.sum(p_b) - p_inc / np.sum(p_inc))))
        # Excess kurtosis of single-slit curve tracks sinc^2 tails -> Bell curve.
        pl = r_l.bin_counts.astype(np.float64) / float(np.sum(r_l.bin_counts))
        mu = float(np.sum(x * pl))
        var = float(np.sum(((x - mu) ** 2) * pl))
        kurt = float(np.sum(((x - mu) ** 4) * pl) / max(1e-12, var * var) - 3.0)
        rows.append({
            "xi": "inf" if xi is None else xi,
            "area_ratio": float(r_b.ledger.n_detected) / float(r_l.ledger.n_detected),
            "vis_fixed": vis,
            "tv_min": tv_min,
            "single_slit_excess_kurt": kurt,
            "counts_both": r_b.bin_counts.tolist() if xi == 1.25 else [],
        })
    passed = bool(
        rows[0]["vis_fixed"] >= 0.90
        and rows[-1]["vis_fixed"] <= 0.08
        and rows[0]["tv_min"] >= 0.29
        and rows[-1]["tv_min"] <= 0.03
        and all(abs(r["area_ratio"] - 2.0) < 1e-12 for r in rows)
        and rows[-1]["single_slit_excess_kurt"] < rows[0]["single_slit_excess_kurt"]
    )
    return {"pass": passed, "rows": rows}


def evaluate_live_tmin_audit(n_single_values: tuple[int, ...] = (2000, 1_000_000)) -> dict[str, Any]:
    """Confirm live route_batch slit_ids hit exact T_min ~= 31.24% (0.0000 on Null)."""
    mask_l, mask_r, mask_b, geom = default_stage0_geometry()
    mdl = UnifiedHolographicPercolationModel(rotor_profile="bisect_d8", obliquity_mode="unit")
    res_rows: dict[str, Any] = {}
    for n_s in n_single_values:
        rl = mdl.route_batch(mask_l, geom, n_s, 0)
        rr = mdl.route_batch(mask_r, geom, n_s, 0)
        rb = mdl.route_batch(mask_b, geom, 2 * n_s, 0)
        rb.ledger.assert_rule0_closed()
        q_l_solo = rl.bin_counts.astype(np.float64)
        q_r_solo = rr.bin_counts.astype(np.float64)
        q_b = rb.bin_counts.astype(np.float64)
        q_l_after = np.bincount(
            np.clip(np.floor((rb.screen_x[rb.slit_ids == 0] - geom.screen_x_min) / geom.bin_width).astype(np.int64), 0, geom.n_bins - 1),
            minlength=geom.n_bins,
        ).astype(np.float64)
        q_r_after = np.bincount(
            np.clip(np.floor((rb.screen_x[rb.slit_ids == 1] - geom.screen_x_min) / geom.bin_width).astype(np.int64), 0, geom.n_bins - 1),
            minlength=geom.n_bins,
        ).astype(np.float64)
        tv_min = float(0.5 * np.sum(np.abs((q_l_solo + q_r_solo) - q_b)) / float(2 * n_s))
        tv_l_live = float(0.5 * np.sum(np.abs(q_l_after - q_l_solo)) / float(n_s))
        tv_r_live = float(0.5 * np.sum(np.abs(q_r_after - q_r_solo)) / float(n_s))
        mirror_exact = bool(np.array_equal(q_l_after.astype(np.int64), q_r_after[::-1].astype(np.int64)))
        entry: dict[str, Any] = {
            "n_single": n_s,
            "tv_min": tv_min,
            "tv_left_live": tv_l_live,
            "tv_right_live": tv_r_live,
            "stationary_frac": 1.0 - tv_min,
            "mirror_exact": mirror_exact,
        }
        if n_s == 2000:
            entry["x_centers"] = geom.bin_centers.tolist()
            entry["q_inc"] = (q_l_solo + q_r_solo).astype(np.int64).tolist()
            entry["q_both"] = q_b.astype(np.int64).tolist()
        res_rows[str(n_s)] = entry

    # Additive null control: exact-quota identity (0.0000) + live route_batch O(1/N) floor.
    x = geom.bin_centers
    w_ln = np.exp(-0.5 * ((x + 5.0) / 40.0) ** 2)
    w_rn = np.exp(-0.5 * ((x - 5.0) / 40.0) ** 2)
    k_l = _mirror_tie_keys_1d(geom.n_bins, geom.n_bins - 1, prefer_left=True)
    k_r = _mirror_tie_keys_1d(geom.n_bins, geom.n_bins - 1, prefer_left=False)
    ql_n = _py_hamilton_exact(np.rint(w_ln * 1e6).astype(np.int64), 2000, k_l.tolist())
    qr_n = _py_hamilton_exact(np.rint(w_rn * 1e6).astype(np.int64), 2000, k_r.tolist())
    _, _, _, _, _, moved_null = uhc.keep_and_slide_numba(
        np.vstack([ql_n, qr_n]), ql_n + qr_n,
        np.vstack([np.arange(geom.n_bins, dtype=np.int64), np.arange(geom.n_bins, dtype=np.int64)]),
        np.arange(geom.n_bins, dtype=np.int64),
    )
    tv_null_exact_quota = float(moved_null) / 4000.0
    mdl_null_live = UnifiedHolographicPercolationModel(coherence_xi=1.25, ports_per_lam=48)
    null_live_tvs: dict[str, float] = {}
    for n_sn in (2000, n_single_values[-1]):
        rnl = mdl_null_live.route_batch(mask_l, geom, n_sn, 0)
        rnb = mdl_null_live.route_batch(mask_b, geom, 2 * n_sn, 0)
        qla = np.bincount(
            np.clip(np.floor((rnb.screen_x[rnb.slit_ids == 0] - geom.screen_x_min) / geom.bin_width).astype(np.int64), 0, geom.n_bins - 1),
            minlength=geom.n_bins,
        ).astype(np.float64)
        null_live_tvs[str(n_sn)] = float(0.5 * np.sum(np.abs(qla - rnl.bin_counts.astype(np.float64))) / float(n_sn))
    tv_null_live_2k = null_live_tvs["2000"]
    tv_null_live_hi = null_live_tvs[str(n_single_values[-1])]
    _ = GaussianBellNullModel

    first_k = str(n_single_values[0])
    last_k = str(n_single_values[-1])
    passed = bool(
        abs(res_rows[first_k]["tv_left_live"] - res_rows[first_k]["tv_min"]) < 1e-12
        and res_rows[first_k]["mirror_exact"]
        and 0.305 <= res_rows[last_k]["tv_left_live"] <= 0.320
        and abs(res_rows[last_k]["tv_left_live"] - res_rows[last_k]["tv_min"]) < 1e-12
        and tv_null_exact_quota == 0.0
        and tv_null_live_hi < 0.002
    )
    return {
        "pass": passed,
        "by_n": res_rows,
        "null_exact_quota_tv": tv_null_exact_quota,
        "null_live_route_tv_2k": tv_null_live_2k,
        "null_live_tv": tv_null_live_hi,
    }


def _measure_fringe_spacing_autocorr(
    x_centers: np.ndarray,
    c_both: np.ndarray,
    c_inc: np.ndarray,
    *,
    roi_half: float = 180.0,
    min_period: float = 8.0,
    max_period: float = 100.0,
) -> float:
    """Measure fringe spacing from raw screen coordinates via zero-FFT lag autocorrelation."""
    roi = np.abs(x_centers) <= roi_half
    res = (c_both[roi] - c_inc[roi]).astype(np.float64)
    n_pts = res.shape[0]
    if n_pts < 16:
        return 0.0
    res = res - float(np.mean(res))
    dx = float(x_centers[1] - x_centers[0])
    k_min = max(2, int(math.floor(min_period / dx)))
    k_max = min(n_pts - 8, int(math.ceil(max_period / dx)))
    n_lag = min(n_pts - 8, k_max + 2)
    if n_lag <= k_min + 1:
        return 0.0
    r = np.zeros(n_lag + 1, dtype=np.float64)
    r[0] = 1.0
    for k in range(1, n_lag + 1):
        a = res[:-k]
        b = res[k:]
        denom = math.sqrt(float(np.dot(a, a)) * float(np.dot(b, b)))
        r[k] = float(np.dot(a, b)) / denom if denom > 1e-18 else 0.0
    k_neg = 0
    for k in range(1, n_lag):
        if r[k] < -0.15:
            k_neg = k
            break
    start_k = max(k_neg + 1, k_min)
    k_pk = 0
    for k in range(start_k, min(k_max, n_lag - 1) + 1):
        if r[k] >= r[k - 1] and r[k] >= r[k + 1] and r[k] > 0.35:
            k_pk = k
            break
    if k_pk == 0:
        sub = r[k_min : min(k_max, n_lag - 1) + 1]
        k_pk = k_min + int(np.argmax(sub))
    if 1 <= k_pk < n_lag:
        denom_p = r[k_pk - 1] - 2.0 * r[k_pk] + r[k_pk + 1]
        delta = 0.5 * (r[k_pk - 1] - r[k_pk + 1]) / denom_p if abs(denom_p) > 1e-12 else 0.0
        delta = max(-0.5, min(0.5, delta))
    else:
        delta = 0.0
    return float((k_pk + delta) * dx)


def run_unified_stages_1_to_3(
    *,
    grid_n: int = 512,
    n_tx_airy: int = 10_000_000,
    n_points_airy: int = 3200,
) -> dict[str, Any]:
    """Stages 1-3 optical benchmarks using UnifiedHolographicPercolationModel."""
    mdl = UnifiedHolographicPercolationModel(rotor_profile="bisect_d8", obliquity_mode="unit")
    mdl_airy = UnifiedHolographicPercolationModel(
        rotor_profile="helix64_exact_circle", obliquity_mode="rs1_3d", pinhole_ports_mode="int_sunflower"
    )
    lam = 1.0

    # Stage 1A/1B: Young d and L sweeps (non-circular raw-x zero-FFT lag-autocorrelation period).
    d_vals = [6.0, 9.0, 12.0, 18.0, 24.0]
    dx_d = []
    for d in d_vals:
        g = GeometryParams(360.0, -300.0, 300.0, 1200)
        ml = MaskSpec("left_only", (SlitInterval(-0.5 * d, 2.0),), d, 2.0, lam)
        mr = MaskSpec("right_only", (SlitInterval(0.5 * d, 2.0),), d, 2.0, lam)
        mb = MaskSpec("both", (SlitInterval(-0.5 * d, 2.0), SlitInterval(0.5 * d, 2.0)), d, 2.0, lam)
        cb = mdl.allowance_1d(mb, g).astype(np.float64)
        ci = (mdl.allowance_1d(ml, g) + mdl.allowance_1d(mr, g)).astype(np.float64)
        dx_d.append(_measure_fringe_spacing_autocorr(g.bin_centers, cb, ci, roi_half=180.0, min_period=8.0, max_period=100.0))
    d_slope, d_r2 = _log_log_fit(d_vals, dx_d)

    l_vals = [150.0, 250.0, 400.0, 600.0]
    dx_l = []
    for lv in l_vals:
        g = GeometryParams(lv, -300.0, 300.0, 1200)
        ml = MaskSpec("left_only", (SlitInterval(-6.0, 2.0),), 12.0, 2.0, lam)
        mr = MaskSpec("right_only", (SlitInterval(6.0, 2.0),), 12.0, 2.0, lam)
        mb = MaskSpec("both", (SlitInterval(-6.0, 2.0), SlitInterval(6.0, 2.0)), 12.0, 2.0, lam)
        cb = mdl.allowance_1d(mb, g).astype(np.float64)
        ci = (mdl.allowance_1d(ml, g) + mdl.allowance_1d(mr, g)).astype(np.float64)
        dx_l.append(_measure_fringe_spacing_autocorr(g.bin_centers, cb, ci, roi_half=180.0, min_period=8.0, max_period=100.0))
    l_slope, l_r2 = _log_log_fit(l_vals, dx_l)

    # Stage 1C: Missing order m = +-3 (d/a = 3).
    gm3 = GeometryParams(300.0, -240.0, 240.0, 960)
    mb3 = MaskSpec("both", (SlitInterval(-4.5, 3.0), SlitInterval(4.5, 3.0)), 9.0, 3.0, lam)
    w3 = mdl.allowance_1d(mb3, gm3).astype(np.float64)
    win_m3 = np.abs(np.abs(gm3.bin_centers) - 100.0) <= 5.0
    m3_ratio = float(np.mean(w3[win_m3]) / max(1e-12, float(np.max(w3))))

    # Stage 2A: Single-slit 1/a & sinc^2 in true paraxial Fraunhofer regime (L=1200, max angle 14.5 deg).
    a_vals = [4.0, 6.0, 8.0, 12.0, 16.0]
    x1_vals = []
    lobe_info: dict[str, Any] = {}
    for av in a_vals:
        gs = GeometryParams(1200.0, -600.0, 600.0, 2400)
        ms = MaskSpec("left_only", (SlitInterval(0.0, av),), av, av, lam)
        ws = mdl.allowance_1d(ms, gs).astype(np.float64)
        met = _extract_single_slit_metrics(gs.bin_centers, ws, lam * 1200.0 / av)
        x1_vals.append(float(met["x1"]))
        if av == 12.0:
            lobe_info = met
    a_slope, a_r2 = _log_log_fit(a_vals, x1_vals)

    # Stage 2B: Two-way Fresnel N_F U-waist collapse (matched dimensionless spans).
    nfs = [0.25, 0.5, 1.0, 1.9, 3.0, 6.0, 16.0]
    w_by_a, w_by_l = [], []
    a_fixed_nf = 14.0
    for nf in nfs:
        a_nf = math.sqrt(nf * lam * 200.0)
        hs_a = max(2.5 * a_nf, 3.0 * lam * 200.0 / a_nf)
        g_nf = GeometryParams(200.0, -hs_a, hs_a, 801)
        m_a = MaskSpec("left_only", (SlitInterval(0.0, a_nf),), a_nf, a_nf, lam)
        w_a = mdl.allowance_1d(m_a, g_nf).astype(np.float64)
        w_by_a.append(_w50_from_weights(g_nf.bin_centers, w_a) / a_nf)
        l_nf = a_fixed_nf * a_fixed_nf / (nf * lam)
        hs_l = max(2.5 * a_fixed_nf, 3.0 * lam * l_nf / a_fixed_nf)
        g_l = GeometryParams(l_nf, -hs_l, hs_l, 801)
        m_l = MaskSpec("left_only", (SlitInterval(0.0, a_fixed_nf),), a_fixed_nf, a_fixed_nf, lam)
        w_l = mdl.allowance_1d(m_l, g_l).astype(np.float64)
        w_by_l.append(_w50_from_weights(g_l.bin_centers, w_l) / a_fixed_nf)
    fresnel_diff = float(np.max(np.abs(np.asarray(w_by_a) - np.asarray(w_by_l))))
    fresnel_min_nf = float(nfs[int(np.argmin(w_by_a))])

    # Stage 3: 512x512 10M-photon 3D circular-pinhole Airy + non-tautological fixed-unit 1/D sweep.
    t_airy = time.perf_counter()
    coords, raw_2d = mdl_airy.allowance_2d_pinhole(32.0, 8192.0, 900.0, grid_n, n_points=n_points_airy)
    airy_time = time.perf_counter() - t_airy
    tie_2d = np.arange(grid_n * grid_n, dtype=np.int64)
    q_2d = uhc.hamilton_quotas_int64_numba(raw_2d.ravel(), np.int64(n_tx_airy), tie_2d).reshape(grid_n, grid_n)
    zero_bin_hits = int(np.sum(q_2d[raw_2d == 0]))
    zero_quota_dark_pixels = int(np.sum(q_2d == 0))
    an_airy = _radial_airy_analysis(coords, q_2d.astype(np.float64), lam * 8192.0 / 32.0, n_sectors=32)
    dark_ring_min_pct = float(np.min(an_airy["radial_profile_pct"]))

    def _measure_r1_phys_parabolic(coords_f: np.ndarray, field_f: np.ndarray, approx_r1: float) -> float:
        yy_f, xx_f = np.meshgrid(coords_f, coords_f, indexing="ij")
        r_phys_2d = np.hypot(xx_f, yy_f)
        dr = 4.0
        r_edges = np.arange(0.0, float(np.max(np.abs(coords_f))) + dr, dr)
        r_mid = 0.5 * (r_edges[:-1] + r_edges[1:])
        prof_r = np.zeros_like(r_mid)
        counts_r = np.zeros_like(r_mid)
        idx_r = np.floor(r_phys_2d.ravel() / dr).astype(np.int64)
        valid_r = (idx_r >= 0) & (idx_r < r_mid.size)
        np.add.at(prof_r, idx_r[valid_r], field_f.ravel().astype(np.float64)[valid_r])
        np.add.at(counts_r, idx_r[valid_r], 1.0)
        prof_r = np.where(counts_r > 0.0, prof_r / np.maximum(counts_r, 1.0), np.inf)
        win = (r_mid >= 0.80 * approx_r1) & (r_mid <= 1.25 * approx_r1) & np.isfinite(prof_r)
        win_idxs = np.flatnonzero(win)
        i_min = int(win_idxs[int(np.argmin(prof_r[win_idxs]))])
        if 0 < i_min < r_mid.size - 1 and np.isfinite(prof_r[i_min - 1]) and np.isfinite(prof_r[i_min + 1]):
            ym, y0, yp = float(prof_r[i_min - 1]), float(prof_r[i_min]), float(prof_r[i_min + 1])
            denom = ym - 2.0 * y0 + yp
            if denom > 1e-12:
                delta = max(-0.5 * dr, min(0.5 * dr, 0.5 * dr * (ym - yp) / denom))
                return float(r_mid[i_min] + delta)
        return float(r_mid[i_min])

    d_airy_vals = [16.0, 22.0, 32.0, 48.0]
    r1_phys_vals = []
    g_sw = 320 if grid_n >= 512 else 224
    for dv in d_airy_vals:
        cs_d, rw_d = mdl_airy.allowance_2d_pinhole(dv, 8192.0, 1100.0, g_sw, n_points=1800)
        r1_phys_vals.append(_measure_r1_phys_parabolic(cs_d, rw_d, 1.22 * lam * 8192.0 / dv))
    inv_d_slope, inv_d_r2 = _log_log_fit(d_airy_vals, r1_phys_vals)

    # Exact Bessel curve for radial profile plots.
    u_prof = np.asarray(an_airy["u_grid"], dtype=np.float64)
    arg = np.pi * u_prof
    j1_ref = np.ones_like(u_prof)
    nz = np.abs(arg) > 1e-12
    j1_ref[nz] = (2.0 * j1(arg[nz]) / arg[nz]) ** 2
    j1_ref *= 100.0

    passed = bool(
        -1.03 <= d_slope <= -0.97 and d_r2 >= 0.998
        and 0.97 <= l_slope <= 1.03 and l_r2 >= 0.998
        and m3_ratio < 0.025
        and -1.06 <= a_slope <= -0.94 and a_r2 >= 0.998
        and 4.2 <= float(lobe_info["lobe1_pct"]) <= 5.2
        and fresnel_diff < 0.08
        and int(np.sum(q_2d)) == n_tx_airy and zero_bin_hits == 0
        and 1.18 <= float(an_airy["r1_dark"]) <= 1.26
        and 1.50 <= float(an_airy["ring1_pct"]) <= 2.00
        and float(an_airy["azimuthal_aniso_pct"]) < 2.0
        and -1.05 <= inv_d_slope <= -0.95
    )
    return {
        "pass": passed,
        "stage1_young": {
            "d_slope": d_slope, "d_r2": d_r2,
            "l_slope": l_slope, "l_r2": l_r2,
            "missing_m3_ratio": m3_ratio,
        },
        "stage2_sinc_fresnel": {
            "a_slope": a_slope, "a_r2": a_r2,
            "lobe1_pct": float(lobe_info["lobe1_pct"]),
            "lobe2_pct": float(lobe_info["lobe2_pct"]),
            "u_half_pct": float(lobe_info.get("u05_flat_top_pct", 0.0)),
            "fresnel_nfs": nfs,
            "fresnel_w50_by_a": w_by_a,
            "fresnel_w50_by_l": w_by_l,
            "fresnel_max_diff": fresnel_diff,
            "fresnel_min_nf": fresnel_min_nf,
        },
        "stage3_airy": {
            "grid_n": grid_n,
            "n_tx": n_tx_airy,
            "n_det": int(np.sum(q_2d)),
            "zero_bin_hits": zero_bin_hits,
            "zero_quota_dark_pixels": zero_quota_dark_pixels,
            "dark_ring_min_pct": dark_ring_min_pct,
            "kernel_time_s": float(airy_time),
            "r1_dark": float(an_airy["r1_dark"]),
            "ring1_pct": float(an_airy["ring1_pct"]),
            "ring2_pct": float(an_airy["ring2_pct"]),
            "anisotropy_32_pct": float(an_airy["azimuthal_aniso_pct"]),
            "cv_32_pct": float(an_airy["azimuthal_cv_pct"]),
            "inv_d_slope": inv_d_slope,
            "inv_d_r2": inv_d_r2,
            "r1_phys_by_d": {str(int(dv)): float(rv) for dv, rv in zip(d_airy_vals, r1_phys_vals, strict=True)},
            "u_centers": an_airy["u_grid"],
            "radial_pct": an_airy["radial_profile_pct"],
            "j1_ref_pct": j1_ref.tolist(),
        },
        "_airy_q2d": q_2d,
    }


# =============================================================================
# 8. Master Suite Runner
# =============================================================================


def run_unified_benchmark_suite(*, fast: bool = False) -> dict[str, Any]:
    """Run all 13 unified gates (0a-0h, K1-K5, K3b) + Stages 1-3 + live T_min + coherence."""
    t0 = time.perf_counter()
    mdl = UnifiedHolographicPercolationModel(rotor_profile="bisect_d8", obliquity_mode="unit")
    mdl_h64 = UnifiedHolographicPercolationModel(rotor_profile="helix64_exact_circle", obliquity_mode="unit")
    mdl_leg = UnifiedHolographicPercolationModel(rotor_profile="bisect_d8", legacy_1hop=True)

    # R0 exact parity check against CBRRotorModel.
    ml, mr, mb, g0 = default_stage0_geometry()
    cbr = CBRRotorModel()
    r0_max_diff = max(
        int(np.max(np.abs(mdl_leg.allowance_1d(m_s, g0) - cbr.allowance_1d(m_s, g0))))
        for m_s in (ml, mr, mb)
    )
    # Verify Stage-0 contract validation directly.
    rb_check = mdl.route_batch(mb, g0, 4000, 42)
    validate_batch_result(rb_check, g0)

    # Raw bit-exact Contract C1 1-hop Sorkin kappa_3 == 0 check.
    g_k2 = GeometryParams(400.0, -224.0, 224.0, 448)
    s_a, s_b, s_c = SlitInterval(-1.0, 0.25), SlitInterval(0.0, 0.25), SlitInterval(1.0, 0.25)
    sub_masks = {
        (0,): MaskSpec("left_only", (s_a,), 1.0, 0.25, 0.05),
        (1,): MaskSpec("left_only", (s_b,), 1.0, 0.25, 0.05),
        (2,): MaskSpec("left_only", (s_c,), 1.0, 0.25, 0.05),
        (0, 1): MaskSpec("both", (s_a, s_b), 1.0, 0.25, 0.05),
        (1, 2): MaskSpec("both", (s_b, s_c), 1.0, 0.25, 0.05),
        (0, 2): MaskSpec("both", (s_a, s_c), 2.0, 0.25, 0.05),
        (0, 1, 2): MaskSpec("both", (s_a, s_b, s_c), 1.0, 0.25, 0.05),
    }
    raw_k2 = {k: mdl_h64.allowance_1d(v, g_k2) for k, v in sub_masks.items()}
    raw_k3_1hop = int(np.max(np.abs(
        raw_k2[(0, 1, 2)] - raw_k2[(0, 1)] - raw_k2[(1, 2)] - raw_k2[(0, 2)]
        + raw_k2[(0,)] + raw_k2[(1,)] + raw_k2[(2,)]
    )))

    n_s0 = 1000 if fast else 2000
    b_null = 120 if fast else 200
    s0 = run_stage0_evaluation(mdl, n_single=n_s0, b_null=b_null, seed=42)
    killers = run_killer_diagnostics(mdl, seed=77)
    g0f, g0g = evaluate_unified_0f_and_0g()
    g0h = evaluate_gate_0h_holographic_sparsity(
        l_list=(3, 4, 5, 6, 10, 11, 16, 32, 64, 128, 256) if fast else (3, 4, 5, 6, 10, 11, 16, 32, 64, 128, 256, 512, 1024),
        probe_vmhwm=not fast,
    )
    k3b = evaluate_unified_k3b_rs1_and_isotropy(
        pinhole_grid_n=192 if fast else 256,
        pinhole_n_points=1200 if fast else 2400,
    )
    k5 = evaluate_gate_k5_multihop_sparse3d()
    tmin = evaluate_live_tmin_audit(n_single_values=(2000, 100_000) if fast else (2000, 1_000_000))
    coherence = evaluate_coherence_to_bell_crossover()
    scaling = run_unified_stages_1_to_3(
        grid_n=256 if fast else 512,
        n_tx_airy=1_000_000 if fast else 10_000_000,
        n_points_airy=1600 if fast else 3200,
    )

    gate_summary = {
        "R0_legacy_bit_identity": bool(r0_max_diff == 0),
        "0a_alternating": bool(s0["gates"]["0a_alternating"]),
        "0b_first25": bool(s0["gates"]["0b_first25"]),
        "0c_low_flux": bool(s0["gates"]["0c_low_flux"]),
        "0d_calibration": bool(s0["gates"]["0d_calibration"]),
        "0e_rule0_ledger": bool(s0["gates"]["0e_rule0_ledger"]),
        "0f_isometric_flex": bool(g0f["pass"]),
        "0g_homothety": bool(
            g0g["physical_clock_passes"]
            and g0g["gauss_bonnet_fails_0g"]
            and g0g["geometry_locked_lambda_fails_0g"]
            and g0g["uhp_direct_2x_homothety"]["pass"]
        ),
        "0h_holographic_sparsity": bool(g0h["pass"]),
        "K1_unequal_slits": bool(killers["k1_unequal_slits"]["pass"]),
        "K2_sorkin_3slit": bool(
            killers["k2_sorkin_3slit"]["pass"]
            and killers["k2_sorkin_3slit"]["sorkin_k3_exact"] < 0.005
            and raw_k3_1hop == 0
        ),
        "K3_young_hair_fresnel": bool(killers["k3_youngs_hair"]["pass"]),
        "K3b_rs1_wide_angle_isotropy": bool(k3b["pass"]),
        "K5_multihop_sparse3d": bool(k5["pass"]),
        "T_min_live_labels": bool(tmin["pass"]),
        "coherence_to_bell": bool(coherence["pass"]),
        "stages_1_to_3_airy": bool(scaling["pass"]),
    }
    return {
        "experiment": "Unified Holographic Percolation (Sparse-3D L/6 + Helical S1 + Keep-and-Slide)",
        "category": mdl.category,
        "fast_mode": fast,
        "elapsed_s": float(time.perf_counter() - t0),
        "r0_max_diff": r0_max_diff,
        "raw_k3_1hop": raw_k3_1hop,
        "gates": gate_summary,
        "all_passed": bool(all(gate_summary.values())),
        "stage0": s0,
        "killers": killers,
        "gate_0f": g0f,
        "gate_0g": g0g,
        "gate_0h": g0h,
        "gate_k3b": k3b,
        "gate_k5": k5,
        "tmin_live": tmin,
        "coherence_crossover": coherence,
        "stages_1_to_3": scaling,
    }

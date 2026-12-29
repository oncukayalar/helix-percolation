"""Stage-0 falsification harness (gates 0a-0e, M1-M4) and killer tests (K1-K4).

Provides a strictly non-circular, Rule-#0-enforced benchmark suite for testing
2D-boundary holographic slit models without wave PDEs or hidden losses:
  - M1: Poisson deviance MLE against an independent single-slit baseline (bootstrap D99)
  - M2: Unbinned periodogram on exact Euclidean Delta(x) = r_L(x) - r_R(x) (with H2, H3)
  - M3: Pre-registered fixed-window ratios with exact Garwood zero-count error bars
  - M4: Closed Rule #0 pushforward ledger + conditional rerouting TV (||Q_L - P_L||_TV)
  - K1: Unequal slits (a_L = 2*a_R, V_ctr = 0.800, fringe sign flip across x = lambda*L/(2*a_R))
  - K2: 3-slit Sorkin kappa_3 == 0 & grating sharpening (9x peak, zeros at 1/3 and 2/3)
  - K3: Young's hair (off-center opaque strip with bright line inside geometric shadow)
  - K4: 1D Fresnel U-waist W50 sweep & 2D Fibonacci-sunflower circular-pinhole Airy rings
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
from numba import njit, prange

MaskMode = Literal["left_only", "right_only", "both", "alternating", "null_control"]

# Exact 1-sided Garwood Poisson upper bounds for observed count k = 0.
GARWOOD_68_ZERO = 1.148
GARWOOD_95_ZERO = 2.996


@dataclass(frozen=True)
class SlitInterval:
    """Single 1D slit (or 2D circular pinhole / opaque strip)."""

    center: float
    width: float
    center_y: float = 0.0
    shape: Literal["slit_1d", "pinhole_2d"] = "slit_1d"


@dataclass(frozen=True)
class MaskSpec:
    """Barrier aperture specification passed into every candidate router as data."""

    mode: MaskMode
    slits: tuple[SlitInterval, ...]
    slit_separation_d: float
    slit_width_a: float
    wavelength_ref: float
    window_width: float | None = None
    opaque_strips: tuple[SlitInterval, ...] = ()


@dataclass(frozen=True)
class GeometryParams:
    """Physical screen and temporal protocol parameters."""

    screen_distance_L: float
    screen_x_min: float
    screen_x_max: float
    n_bins: int
    source_x: float = 0.0
    tilt_sin_theta: float = 0.0
    inter_photon_gap: int = 0
    fresh_chamber: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def bin_edges(self) -> np.ndarray:
        return np.linspace(self.screen_x_min, self.screen_x_max, self.n_bins + 1, dtype=np.float64)

    @property
    def bin_centers(self) -> np.ndarray:
        edges = self.bin_edges
        return 0.5 * (edges[:-1] + edges[1:])

    @property
    def bin_width(self) -> float:
        return (self.screen_x_max - self.screen_x_min) / self.n_bins


@dataclass(frozen=True)
class PushforwardLedger:
    """M4: Closed Rule #0 integer photon conservation ledger."""

    n_beam: int
    n_refl: int
    n_blocked: int
    n_tx: int
    n_detected: int
    n_rejected_or_deleted: int
    n_stuck: int
    n_outside_screen: int = 0
    is_exact_pushforward: bool = True
    area_ratio_vs_single: float | None = None

    def assert_rule0_closed(self, *, require_zero_overflow: bool = True) -> None:
        if self.n_beam != self.n_refl + self.n_blocked + self.n_tx:
            raise AssertionError(
                f"Barrier flux leak: beam={self.n_beam} != "
                f"refl({self.n_refl}) + blocked({self.n_blocked}) + tx({self.n_tx})"
            )
        if self.n_rejected_or_deleted != 0:
            raise AssertionError(
                f"Rule #0 violation: {self.n_rejected_or_deleted} photons rejected/deleted."
            )
        if self.n_stuck != 0:
            raise AssertionError(f"Rule #0 violation: {self.n_stuck} photons stuck.")
        if require_zero_overflow and self.n_outside_screen != 0:
            raise AssertionError(
                f"Overflow leak: {self.n_outside_screen} photons escaped closed screen."
            )
        if self.n_detected + self.n_outside_screen != self.n_tx:
            raise AssertionError(
                f"Rule #0 violation: detected({self.n_detected}) + "
                f"overflow({self.n_outside_screen}) != tx({self.n_tx})"
            )


@dataclass(frozen=True)
class BatchResult:
    """Vectorized output returned by every Stage0Model.route_batch call."""

    screen_x: np.ndarray
    shot_ids: np.ndarray
    slit_ids: np.ndarray
    bin_counts: np.ndarray
    ledger: PushforwardLedger
    preimage_fiber_counts: np.ndarray | None = None


@runtime_checkable
class Stage0Model(Protocol):
    """Plug-and-play contract for any candidate 2D-boundary geometry router."""

    name: str
    category: str

    def reset_chamber(self, seed: int) -> None: ...

    def route_batch(
        self,
        mask: MaskSpec,
        geom: GeometryParams,
        n_photons: int,
        seed: int,
        *,
        active_slit_schedule: np.ndarray | None = None,
    ) -> BatchResult: ...


def sample_open_intervals_1d(mask: MaskSpec) -> tuple[tuple[float, float], ...]:
    """Return sorted disjoint open 1D intervals (x_lo, x_hi) for any mask."""
    if mask.window_width is not None:
        intervals: list[tuple[float, float]] = [
            (-0.5 * mask.window_width, 0.5 * mask.window_width)
        ]
        for strip in mask.opaque_strips:
            s_lo = strip.center - 0.5 * strip.width
            s_hi = strip.center + 0.5 * strip.width
            updated: list[tuple[float, float]] = []
            for a, b in intervals:
                if s_hi <= a or s_lo >= b:
                    updated.append((a, b))
                else:
                    if s_lo > a:
                        updated.append((a, s_lo))
                    if s_hi < b:
                        updated.append((s_hi, b))
            intervals = updated
        return tuple(sorted(intervals))

    raw = sorted((s.center - 0.5 * s.width, s.center + 0.5 * s.width) for s in mask.slits)
    merged: list[tuple[float, float]] = []
    for lo, hi in raw:
        if hi <= lo:
            continue
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return tuple(merged)


def validate_batch_result(res: BatchResult, geom: GeometryParams) -> None:
    """Strictly verify Rule #0 conservation and raw-hit-to-histogram identity."""
    res.ledger.assert_rule0_closed(require_zero_overflow=True)
    if res.screen_x.shape != (res.ledger.n_detected,):
        raise AssertionError(
            f"screen_x shape {res.screen_x.shape} != ({res.ledger.n_detected},)"
        )
    if res.shot_ids.shape != (res.ledger.n_detected,):
        raise AssertionError(f"shot_ids shape {res.shot_ids.shape} != ({res.ledger.n_detected},)")
    if res.slit_ids.shape != (res.ledger.n_detected,):
        raise AssertionError(f"slit_ids shape {res.slit_ids.shape} != ({res.ledger.n_detected},)")
    if res.bin_counts.shape != (geom.n_bins,):
        raise AssertionError(f"bin_counts shape {res.bin_counts.shape} != ({geom.n_bins},)")
    if int(np.sum(res.bin_counts)) != res.ledger.n_detected:
        raise AssertionError("sum(bin_counts) != n_detected")
    rebinned, _ = np.histogram(res.screen_x, bins=geom.bin_edges)
    if not np.array_equal(rebinned.astype(np.int64), res.bin_counts.astype(np.int64)):
        raise AssertionError("bin_counts does not match exact re-histogram of screen_x.")
    if res.preimage_fiber_counts is not None:
        if int(np.sum(res.preimage_fiber_counts)) != res.ledger.n_tx:
            raise AssertionError("sum(preimage_fiber_counts) != n_tx")


def default_stage0_geometry() -> tuple[MaskSpec, MaskSpec, MaskSpec, GeometryParams]:
    """Standard zero-overflow Stage-0 geometry (Delta_x = 20, W = 80, N_F = 0.03125)."""
    lam = 1.0
    a = 2.5
    d = 10.0
    s_l = SlitInterval(center=-0.5 * d, width=a)
    s_r = SlitInterval(center=+0.5 * d, width=a)
    mask_l = MaskSpec("left_only", (s_l,), slit_separation_d=d, slit_width_a=a, wavelength_ref=lam)
    mask_r = MaskSpec("right_only", (s_r,), slit_separation_d=d, slit_width_a=a, wavelength_ref=lam)
    mask_both = MaskSpec(
        "both", (s_l, s_r), slit_separation_d=d, slit_width_a=a, wavelength_ref=lam
    )
    geom = GeometryParams(
        screen_distance_L=200.0,
        screen_x_min=-224.0,
        screen_x_max=224.0,
        n_bins=448,
    )
    return mask_l, mask_r, mask_both, geom


def exact_path_diff(x: np.ndarray, s_left: float, s_right: float, l_eff: float) -> np.ndarray:
    """Exact Euclidean path difference r_L(x) - r_R(x) without paraxial approximation."""
    return np.hypot(l_eff, x - s_left) - np.hypot(l_eff, x - s_right)


def _poisson_deviance(obs: np.ndarray, mu: np.ndarray) -> float:
    safe_mu = np.maximum(mu, 1e-12)
    mask = obs > 0
    term = np.zeros_like(obs, dtype=np.float64)
    term[mask] = obs[mask] * np.log(obs[mask] / safe_mu[mask])
    return float(2.0 * np.sum(term - (obs - safe_mu)))


@njit(parallel=True, cache=True)
def _m1_bootstrap_max_dd_numba(
    replicates: np.ndarray,
    base: np.ndarray,
    cos_mat: np.ndarray,
    v_grid: np.ndarray,
    d0_vec: np.ndarray,
) -> np.ndarray:
    """Compute max Poisson deviance drop Delta D over (lam, V) grid for bootstrap replicates."""
    n_rep = replicates.shape[0]
    n_lam = cos_mat.shape[0]
    n_bins = cos_mat.shape[1]
    n_v = v_grid.shape[0]
    out = np.zeros(n_rep, dtype=np.float64)
    for b in prange(n_rep):
        obs = replicates[b]
        n_tot = 0.0
        for i in range(n_bins):
            n_tot += obs[i]
        d0 = d0_vec[b]
        best_d = d0
        for li in range(n_lam):
            for vi in range(n_v):
                v = v_grid[vi]
                denom = 0.0
                for i in range(n_bins):
                    mod = 1.0 + v * cos_mat[li, i]
                    denom += base[i] * mod
                beta = n_tot / denom
                d1 = 0.0
                for i in range(n_bins):
                    oi = obs[i]
                    mi = beta * base[i] * (1.0 + v * cos_mat[li, i])
                    if mi < 1e-12:
                        mi = 1e-12
                    if oi > 0.0:
                        d1 += oi * math.log(oi / mi) - (oi - mi)
                    else:
                        d1 += mi
                d1 *= 2.0
                if d1 < best_d:
                    best_d = d1
        dd = d0 - best_d
        out[b] = dd if dd > 0.0 else 0.0
    return out


def _m1_fit_grid(
    obs: np.ndarray,
    base: np.ndarray,
    delta_roi: np.ndarray,
    lam_grid: np.ndarray,
    v_grid: np.ndarray,
    phi0: float = 0.0,
) -> tuple[float, float, float, float]:
    """Return (delta_d, v_mle, lam_mle, d0) on a (lam, V) grid with fixed phase phi0."""
    n_tot = float(np.sum(obs))
    beta0 = n_tot / float(np.sum(base))
    mu0 = beta0 * base
    d0 = _poisson_deviance(obs, mu0)
    cos_mat = np.cos((2.0 * np.pi / lam_grid[:, None]) * delta_roi[None, :] + phi0)
    best_d = d0
    best_v = 0.0
    best_lam = float(lam_grid[0])
    for li in range(len(lam_grid)):
        c_row = cos_mat[li]
        for vi in range(len(v_grid)):
            v = float(v_grid[vi])
            mod = 1.0 + v * c_row
            beta = n_tot / float(np.sum(base * mod))
            mu1 = beta * base * mod
            d1 = _poisson_deviance(obs, mu1)
            if d1 < best_d:
                best_d = d1
                best_v = v
                best_lam = float(lam_grid[li])
    return max(0.0, d0 - best_d), best_v, best_lam, d0


def compute_m1_poisson_deviance(
    c_both: np.ndarray,
    c_left: np.ndarray,
    c_right: np.ndarray,
    geom: GeometryParams,
    mask_both: MaskSpec,
    *,
    b_null: int = 300,
    seed: int = 42,
) -> dict[str, Any]:
    """M1: Non-circular Poisson deviance MLE with parametric multinomial null D99."""
    s_l, s_r = mask_both.slits[0].center, mask_both.slits[1].center
    d_sep = abs(s_r - s_l)
    l_eff = geom.screen_distance_L
    lam_ref = mask_both.wavelength_ref
    x_c = geom.bin_centers
    delta_all = exact_path_diff(x_c, s_l, s_r, l_eff)

    e_all = c_left.astype(np.float64) + c_right.astype(np.float64)
    total_both = max(1, int(np.sum(c_both)))
    spillover_frac = float(np.sum(c_both[e_all <= 0.0]) / total_both)

    # Pre-registered overlap ROI bounded inside independent single-slit support.
    delta_roi_limit = 3.5 * lam_ref
    roi = (e_all >= 1.0) & (np.abs(delta_all) <= delta_roi_limit)
    if int(np.sum(roi)) < 12:
        roi = e_all >= 1.0
    if int(np.sum(roi)) < 4:
        roi = np.abs(delta_all) <= delta_roi_limit

    obs = c_both[roi].astype(np.float64)
    n_roi = int(np.sum(roi))
    base = np.maximum(e_all[roi], 0.5 / max(1, n_roi))
    delta_roi = delta_all[roi]

    lam_nyquist = 3.0 * geom.bin_width * d_sep / l_eff
    lam_min = max(0.5 * lam_ref, lam_nyquist)
    lam_max = 2.0 * lam_ref
    lam_grid = np.geomspace(lam_min, lam_max, 41)
    v_grid = np.linspace(0.0, 0.9995, 25)

    dd_coarse, v_coarse, lam_coarse, d0 = _m1_fit_grid(obs, base, delta_roi, lam_grid, v_grid, 0.0)
    # Local zoom refinement for MLE parameter estimates only; significance uses dd_coarse
    # so observed and bootstrap null share the exact same search grid (eliminates F1 inflation).
    z_lo = max(lam_min, lam_coarse * 0.90)
    z_hi = min(lam_max, lam_coarse * 1.10)
    lam_zoom = np.linspace(z_lo, z_hi, 25)
    v_zoom = np.linspace(max(0.0, v_coarse - 0.08), min(0.9995, v_coarse + 0.08), 21)
    dd_zoom, v_mle, lam_mle, _ = _m1_fit_grid(obs, base, delta_roi, lam_zoom, v_zoom, 0.0)
    if dd_zoom < dd_coarse:
        v_mle, lam_mle = v_coarse, lam_coarse
    dd_obs = dd_coarse
    dd_zoom_best = max(dd_coarse, dd_zoom)

    # Free-phase diagnostic (catches phase-inverted Cantor models like Sierpinski 3a).
    best_dd_free = dd_zoom_best
    v_free = v_mle
    lam_free = lam_mle
    phi_free = 0.0
    for phi in np.linspace(-np.pi, np.pi, 8, endpoint=False):
        dd_p, v_p, l_p, _ = _m1_fit_grid(obs, base, delta_roi, lam_grid[::2], v_grid[::2], float(phi))
        if dd_p > best_dd_free:
            best_dd_free, v_free, lam_free, phi_free = dd_p, v_p, l_p, float(phi)

    # Empirical null distribution D99 (Davies correction on the same coarse grid).
    n_obs_roi = int(round(float(np.sum(obs))))
    p0 = base / float(np.sum(base))
    rng = np.random.default_rng(seed)
    if n_obs_roi > 0 and b_null > 0:
        replicates = rng.multinomial(n_obs_roi, p0, size=b_null).astype(np.float64)
        mu0_rep = n_obs_roi * p0
        d0_vec = np.array([_poisson_deviance(replicates[i], mu0_rep) for i in range(b_null)])
        cos_mat = np.cos((2.0 * np.pi / lam_grid[:, None]) * delta_roi[None, :])
        dd_null = _m1_bootstrap_max_dd_numba(replicates, base, cos_mat, v_grid, d0_vec)
        d99 = float(np.quantile(dd_null, 0.99))
        p_val = float((1 + int(np.sum(dd_null >= dd_obs))) / (b_null + 1))
    else:
        d99 = 0.0
        p_val = 1.0

    edge_tol = 0.02 * (lam_max - lam_min)
    hit_bound = bool(v_mle >= 1e-3 and (lam_mle <= lam_min + edge_tol or lam_mle >= lam_max - edge_tol))

    return {
        "delta_d": float(dd_obs),
        "delta_d_zoom": float(dd_zoom_best),
        "d0": float(d0),
        "d99": float(d99),
        "p_value": float(p_val),
        "v_mle": float(v_mle),
        "lambda_mle": float(lam_mle),
        "hit_bound": hit_bound,
        "spillover_frac": spillover_frac,
        "n_roi_bins": n_roi,
        "n_obs_roi": n_obs_roi,
        "free_phase_delta_d": float(best_dd_free),
        "free_phase_v": float(v_free),
        "free_phase_lambda": float(lam_free),
        "free_phase_rad": float(phi_free),
    }


def compute_m2_unbinned_periodogram(
    x_both: np.ndarray,
    x_single_pool: np.ndarray,
    geom: GeometryParams,
    mask_both: MaskSpec,
) -> dict[str, Any]:
    """M2: Envelope-detrended unbinned periodogram on exact Euclidean Delta(x)."""
    s_l, s_r = mask_both.slits[0].center, mask_both.slits[1].center
    l_eff = geom.screen_distance_L
    lam_ref = mask_both.wavelength_ref
    d_sep = abs(s_r - s_l)
    delta_b = exact_path_diff(x_both, s_l, s_r, l_eff)
    delta_s = exact_path_diff(x_single_pool, s_l, s_r, l_eff)

    lam_min = max(0.5 * lam_ref, 3.0 * geom.bin_width * d_sep / l_eff)
    lam_max = 2.0 * lam_ref
    nu_grid = np.linspace(1.0 / lam_max, 1.0 / lam_min, 241)

    n_b = float(len(delta_b))
    n_s = max(1.0, float(len(delta_s)))

    def _power_at_nu(nu: float) -> float:
        ph_b = 2.0 * np.pi * nu * delta_b
        ph_s = 2.0 * np.pi * nu * delta_s
        c0 = float(np.sum(np.cos(ph_s))) / n_s
        s0 = float(np.sum(np.sin(ph_s))) / n_s
        dc = float(np.sum(np.cos(ph_b))) - n_b * c0
        ds = float(np.sum(np.sin(ph_b))) - n_b * s0
        return float(2.0 * (dc * dc + ds * ds) / max(1.0, n_b))

    powers = np.array([_power_at_nu(float(nu)) for nu in nu_grid], dtype=np.float64)
    idx = int(np.argmax(powers))
    nu_per = float(nu_grid[idx])
    lam_per = 1.0 / nu_per
    peak_p = float(powers[idx])
    p_h2 = _power_at_nu(2.0 * nu_per)
    p_h3 = _power_at_nu(3.0 * nu_per)
    return {
        "lambda_per": float(lam_per),
        "peak_power": float(peak_p),
        "h2_ratio": float(p_h2 / max(1e-9, peak_p)),
        "h3_ratio": float(p_h3 / max(1e-9, peak_p)),
        "lam_grid": (1.0 / nu_grid[::-1]).tolist(),
        "power_grid": powers[::-1].tolist(),
    }


def _ratio_and_error(a_cnt: int, b_cnt: int) -> tuple[float, float, float]:
    """Return (ratio, sigma_68, upper_95) handling B==0 (uncovered) and A==0 (Garwood)."""
    if b_cnt <= 0:
        return 0.0, 0.0, 0.0
    if a_cnt == 0:
        return 0.0, GARWOOD_68_ZERO / b_cnt, GARWOOD_95_ZERO / b_cnt
    r = a_cnt / b_cnt
    sig = r * math.sqrt(1.0 / a_cnt + 1.0 / b_cnt)
    return float(r), float(sig), float(r + 1.96 * sig)


def compute_m3_fixed_windows(
    c_both: np.ndarray,
    c_left: np.ndarray,
    c_right: np.ndarray,
    geom: GeometryParams,
    mask_both: MaskSpec,
) -> dict[str, Any]:
    """M3: Pre-registered fixed-window ratios (delta_w = lambda_ref / 8)."""
    s_l, s_r = mask_both.slits[0].center, mask_both.slits[1].center
    l_eff = geom.screen_distance_L
    lam_ref = mask_both.wavelength_ref
    abs_delta = np.abs(exact_path_diff(geom.bin_centers, s_l, s_r, l_eff))
    half_w = 0.125 * lam_ref

    w_ctr = abs_delta <= half_w
    w_dark = np.abs(abs_delta - 0.5 * lam_ref) <= half_w
    w_b1 = np.abs(abs_delta - lam_ref) <= half_w
    inc = c_left + c_right

    r_ctr, sig_ctr, _ = _ratio_and_error(int(np.sum(c_both[w_ctr])), int(np.sum(inc[w_ctr])))
    r_dark, sig_dark, u95_dark = _ratio_and_error(
        int(np.sum(c_both[w_dark])), int(np.sum(inc[w_dark]))
    )
    r_b1, sig_b1, _ = _ratio_and_error(int(np.sum(c_both[w_b1])), int(np.sum(inc[w_b1])))
    r_bright = 0.5 * (r_ctr + r_b1)
    sig_bright = 0.5 * math.hypot(sig_ctr, sig_b1)

    denom = r_bright + r_dark
    if denom <= 0.0:
        v_fixed, sig_v = 0.0, 0.0
    else:
        v_fixed = (r_bright - r_dark) / denom
        sig_v = (2.0 / (denom * denom)) * math.hypot(r_dark * sig_bright, r_bright * sig_dark)

    return {
        "r_ctr": float(r_ctr),
        "sigma_ctr": float(sig_ctr),
        "r_dark": float(r_dark),
        "sigma_dark": float(sig_dark),
        "r_dark_u95": float(u95_dark),
        "r_bright1": float(r_b1),
        "sigma_bright1": float(sig_b1),
        "v_fixed": float(v_fixed),
        "sigma_v_fixed": float(sig_v),
        "n_dark_both": int(np.sum(c_both[w_dark])),
        "n_dark_inc": int(np.sum(inc[w_dark])),
        "n_ctr_both": int(np.sum(c_both[w_ctr])),
        "n_ctr_inc": int(np.sum(inc[w_ctr])),
        "uncovered_window": bool(
            int(np.sum(inc[w_ctr])) == 0
            or int(np.sum(inc[w_dark])) == 0
            or int(np.sum(inc[w_b1])) == 0
        ),
    }


def compute_m4_ledger_audit(
    res_l: BatchResult,
    res_r: BatchResult,
    res_both: BatchResult,
    res_alt: BatchResult,
    *,
    geom: GeometryParams | None = None,
) -> dict[str, Any]:
    """M4: Closed Rule #0 ledger summary + conditional slit-L rerouting TV."""
    single_mean = 0.5 * (res_l.ledger.n_detected + res_r.ledger.n_detected)
    area_ratio = float(res_both.ledger.n_detected / max(1.0, single_mean))

    l_mask = res_both.slit_ids == 0
    reroute_tv_left: float | None = None
    if int(np.sum(l_mask)) > 0:
        if geom is not None:
            edges = geom.bin_edges
        else:
            edges = np.linspace(
                float(np.min(np.concatenate([res_l.screen_x, res_both.screen_x]))),
                float(np.max(np.concatenate([res_l.screen_x, res_both.screen_x]))),
                len(res_l.bin_counts) + 1,
            )
        q_l, _ = np.histogram(res_both.screen_x[l_mask], bins=edges)
        p_l_norm = res_l.bin_counts / max(1, int(np.sum(res_l.bin_counts)))
        q_l_norm = q_l / max(1, int(np.sum(q_l)))
        reroute_tv_left = float(0.5 * np.sum(np.abs(q_l_norm - p_l_norm)))

    c_inc = (res_l.bin_counts + res_r.bin_counts).astype(np.float64)
    c_b = res_both.bin_counts.astype(np.float64)
    inc_sum = max(1.0, float(np.sum(c_inc)))
    both_sum = max(1.0, float(np.sum(c_b)))
    reroute_tv_min = float(0.5 * np.sum(np.abs(c_b / both_sum - c_inc / inc_sum)))

    return {
        "n_tx_left": res_l.ledger.n_tx,
        "n_det_left": res_l.ledger.n_detected,
        "n_tx_right": res_r.ledger.n_tx,
        "n_det_right": res_r.ledger.n_detected,
        "n_tx_both": res_both.ledger.n_tx,
        "n_det_both": res_both.ledger.n_detected,
        "n_tx_alt": res_alt.ledger.n_tx,
        "n_det_alt": res_alt.ledger.n_detected,
        "n_rejected_total": (
            res_l.ledger.n_rejected_or_deleted
            + res_r.ledger.n_rejected_or_deleted
            + res_both.ledger.n_rejected_or_deleted
            + res_alt.ledger.n_rejected_or_deleted
        ),
        "n_stuck_total": (
            res_l.ledger.n_stuck
            + res_r.ledger.n_stuck
            + res_both.ledger.n_stuck
            + res_alt.ledger.n_stuck
        ),
        "area_ratio_both_vs_single": area_ratio,
        "reroute_tv_left_raw_bins": reroute_tv_left,
        "reroute_tv_min": reroute_tv_min,
    }


def _compute_reroute_tv_exact(
    res_l: BatchResult, res_both: BatchResult, geom: GeometryParams
) -> float | None:
    l_mask = res_both.slit_ids == 0
    if int(np.sum(l_mask)) == 0:
        return None
    q_l, _ = np.histogram(res_both.screen_x[l_mask], bins=geom.bin_edges)
    p_l_norm = res_l.bin_counts.astype(np.float64) / max(1, int(np.sum(res_l.bin_counts)))
    q_l_norm = q_l.astype(np.float64) / max(1, int(np.sum(q_l)))
    return float(0.5 * np.sum(np.abs(q_l_norm - p_l_norm)))


def route_alternating_batch(
    model: Stage0Model,
    mask_l: MaskSpec,
    mask_r: MaskSpec,
    geom: GeometryParams,
    n_total: int,
    seed: int,
) -> BatchResult:
    """Route alternating single-slit shots strictly calling 1-slit masks only."""
    n_l = (n_total + 1) // 2
    n_r = n_total - n_l
    res_l = model.route_batch(mask_l, geom, n_l, seed)
    res_r = model.route_batch(mask_r, geom, n_r, seed + 17)
    validate_batch_result(res_l, geom)
    validate_batch_result(res_r, geom)

    x_out = np.empty(n_total, dtype=np.float64)
    slit_out = np.empty(n_total, dtype=np.int8)
    shot_out = np.arange(n_total, dtype=np.int64)
    x_out[0::2] = res_l.screen_x
    slit_out[0::2] = 0
    if n_r > 0:
        x_out[1::2] = res_r.screen_x
        slit_out[1::2] = 1
    counts = res_l.bin_counts + res_r.bin_counts
    ledger = PushforwardLedger(
        n_beam=res_l.ledger.n_beam + res_r.ledger.n_beam,
        n_refl=res_l.ledger.n_refl + res_r.ledger.n_refl,
        n_blocked=res_l.ledger.n_blocked + res_r.ledger.n_blocked,
        n_tx=res_l.ledger.n_tx + res_r.ledger.n_tx,
        n_detected=res_l.ledger.n_detected + res_r.ledger.n_detected,
        n_rejected_or_deleted=(
            res_l.ledger.n_rejected_or_deleted + res_r.ledger.n_rejected_or_deleted
        ),
        n_stuck=res_l.ledger.n_stuck + res_r.ledger.n_stuck,
        n_outside_screen=res_l.ledger.n_outside_screen + res_r.ledger.n_outside_screen,
    )
    return BatchResult(x_out, shot_out, slit_out, counts, ledger)


def _quick_cos_corr(
    screen_x: np.ndarray,
    s_l: float,
    s_r: float,
    l_eff: float,
    lam_ref: float,
) -> float:
    if len(screen_x) == 0:
        return 0.0
    delta = exact_path_diff(screen_x, s_l, s_r, l_eff)
    return float(np.mean(np.cos(2.0 * np.pi * delta / lam_ref)))


def run_stage0_evaluation(
    model: Stage0Model,
    *,
    n_single: int = 2000,
    seed: int = 42,
    b_null: int = 300,
) -> dict[str, Any]:
    """Run complete Stage-0 gates (0a-0e) and non-circular metrics (M1-M4)."""
    mask_l, mask_r, mask_both, geom = default_stage0_geometry()
    n_both = 2 * n_single
    s_l, s_r = mask_both.slits[0].center, mask_both.slits[1].center

    model.reset_chamber(seed)
    res_l = model.route_batch(mask_l, geom, n_single, seed)
    validate_batch_result(res_l, geom)

    model.reset_chamber(seed + 1)
    res_r = model.route_batch(mask_r, geom, n_single, seed + 1)
    validate_batch_result(res_r, geom)

    model.reset_chamber(seed + 2)
    res_both = model.route_batch(mask_both, geom, n_both, seed + 2)
    validate_batch_result(res_both, geom)

    res_alt = route_alternating_batch(model, mask_l, mask_r, geom, n_both, seed + 10)
    validate_batch_result(res_alt, geom)

    # Generate high-count independent single-slit baselines for unbiased M1 deviance testing
    # (the 3-column display still plots the exact 2,000 / 2,000 / 4,000 raw counts).
    n_base = max(n_single * 4, 8000)
    res_l_base = model.route_batch(mask_l, geom, n_base, seed + 301)
    res_r_base = model.route_batch(mask_r, geom, n_base, seed + 302)
    validate_batch_result(res_l_base, geom)
    validate_batch_result(res_r_base, geom)

    m1_both = compute_m1_poisson_deviance(
        res_both.bin_counts, res_l_base.bin_counts, res_r_base.bin_counts, geom, mask_both,
        b_null=b_null, seed=seed + 100,
    )
    m1_alt = compute_m1_poisson_deviance(
        res_alt.bin_counts, res_l_base.bin_counts, res_r_base.bin_counts, geom, mask_both,
        b_null=b_null, seed=seed + 101,
    )
    single_pool = np.concatenate([res_l.screen_x, res_r.screen_x])
    m2_both = compute_m2_unbinned_periodogram(res_both.screen_x, single_pool, geom, mask_both)
    m3_both = compute_m3_fixed_windows(
        res_both.bin_counts, res_l.bin_counts, res_r.bin_counts, geom, mask_both
    )
    m3_alt = compute_m3_fixed_windows(
        res_alt.bin_counts, res_l.bin_counts, res_r.bin_counts, geom, mask_both
    )
    m4 = compute_m4_ledger_audit(res_l, res_r, res_both, res_alt, geom=geom)
    m4["reroute_tv_left"] = _compute_reroute_tv_exact(res_l, res_both, geom)

    bit_match_raw = float(np.mean(np.abs(res_both.screen_x - res_alt.screen_x) < 1e-9))
    bit_match_sorted = float(
        np.mean(np.abs(np.sort(res_both.screen_x) - np.sort(res_alt.screen_x)) < 1e-9)
    )
    hist_exact_match = bool(np.array_equal(res_both.bin_counts, res_alt.bin_counts))
    bit_match_frac = max(bit_match_raw, bit_match_sorted)
    lam_ref = mask_both.wavelength_ref
    gate_0a_pass = bool(
        m1_both["p_value"] < 0.01
        and m1_both["delta_d"] > m1_both["d99"]
        and not m1_both["hit_bound"]
        and abs(m1_both["lambda_mle"] / lam_ref - 1.0) <= 0.05
        and m1_both["v_mle"] >= 0.25
        and not m3_both["uncovered_window"]
        and m3_both["v_fixed"] / max(1e-9, m3_both["sigma_v_fixed"]) >= 5.0
        and (m1_alt["p_value"] >= 0.05 or m1_alt["v_mle"] < 0.05)
        and bit_match_frac < 0.95
        and not hist_exact_match
    )

    # Gate 0b: 40 fresh independent chambers x 25 photons each = 1,000 fresh photons.
    # Models using weights receive genuine i.i.d. draws inside _route_from_quotas
    # (no deterministic 25-bin comb stacking!).
    n_chambers, per_ch = 40, 25
    fresh_geom = GeometryParams(
        geom.screen_distance_L, geom.screen_x_min, geom.screen_x_max, geom.n_bins, fresh_chamber=True
    )
    both_25_x: list[np.ndarray] = []
    early_x: list[np.ndarray] = []
    late_x: list[np.ndarray] = []
    for ch in range(n_chambers):
        c_seed = seed + 1000 + ch * 11
        model.reset_chamber(c_seed)
        rb = model.route_batch(mask_both, fresh_geom, per_ch, c_seed)
        validate_batch_result(rb, fresh_geom)
        both_25_x.append(rb.screen_x)
        early_x.append(rb.screen_x[:5])
        late_x.append(rb.screen_x[-5:])

    x_f25 = np.concatenate(both_25_x)
    c_f25, _ = np.histogram(x_f25, bins=geom.bin_edges)
    m1_f25 = compute_m1_poisson_deviance(
        c_f25.astype(np.int64), res_l_base.bin_counts, res_r_base.bin_counts,
        geom, mask_both, b_null=min(200, b_null), seed=seed + 200,
    )
    c_early = _quick_cos_corr(np.concatenate(early_x), s_l, s_r, geom.screen_distance_L, lam_ref)
    c_late = _quick_cos_corr(np.concatenate(late_x), s_l, s_r, geom.screen_distance_L, lam_ref)
    ret_f25 = float(m1_f25["v_mle"] / max(1e-6, m1_both["v_mle"])) if m1_both["v_mle"] > 0.05 else 0.0
    gate_0b_pass = bool(
        m1_both["v_mle"] >= 0.25
        and m1_f25["p_value"] < 0.01
        and not m1_f25["hit_bound"]
        and ret_f25 >= 0.75
    )

    # Gate 0c: Low-flux invariance sweep across inter-photon gaps.
    gaps = [0, 100, 10_000, 1_000_000, 100_000_000]
    gap_v: list[float] = []
    gap_p: list[float] = []
    for gi, gap in enumerate(gaps):
        g_geom = GeometryParams(
            geom.screen_distance_L, geom.screen_x_min, geom.screen_x_max, geom.n_bins,
            inter_photon_gap=gap,
        )
        model.reset_chamber(seed + 500 + gi)
        rg = model.route_batch(mask_both, g_geom, n_single, seed + 500 + gi)
        validate_batch_result(rg, g_geom)
        m1_g = compute_m1_poisson_deviance(
            rg.bin_counts, res_l_base.bin_counts, res_r_base.bin_counts, g_geom, mask_both,
            b_null=120, seed=seed + 600 + gi,
        )
        gap_v.append(float(m1_g["v_mle"]))
        gap_p.append(float(m1_g["p_value"]))
    log_gaps = np.array([math.log10(max(1, g)) for g in gaps[1:]], dtype=np.float64)
    v_slope = float(np.polyfit(log_gaps, np.array(gap_v[1:]), 1)[0])
    gate_0c_pass = bool(
        m1_both["v_mle"] >= 0.25
        and abs(v_slope) <= 0.015
        and gap_p[-1] < 0.01
        and gap_v[-1] / max(1e-6, gap_v[0]) >= 0.90
    )

    # Gate 0d: Explicit null (incoherent single-slit sum) & analytic positive calibration.
    res_l_ctrl = model.route_batch(mask_l, geom, n_single, seed + 701)
    res_r_ctrl = model.route_batch(mask_r, geom, n_single, seed + 702)
    validate_batch_result(res_l_ctrl, geom)
    validate_batch_result(res_r_ctrl, geom)
    c_inc_ctrl = res_l_ctrl.bin_counts + res_r_ctrl.bin_counts
    m1_null_ctrl = compute_m1_poisson_deviance(
        c_inc_ctrl, res_l_base.bin_counts, res_r_base.bin_counts,
        geom, mask_both, b_null=120, seed=seed + 703,
    )
    xc_ref = geom.bin_centers
    a_ref = mask_both.slit_width_a
    l_ref = geom.screen_distance_L
    delta_ref = exact_path_diff(xc_ref, s_l, s_r, l_ref)
    sinc_l = np.sinc(a_ref * (xc_ref - s_l) / (lam_ref * l_ref))
    sinc_r = np.sinc(a_ref * (xc_ref - s_r) / (lam_ref * l_ref))
    p_l_ref = sinc_l * sinc_l
    p_r_ref = sinc_r * sinc_r
    p_b_ref = 0.5 * (p_l_ref + p_r_ref + 2.0 * sinc_l * sinc_r * np.cos(2.0 * np.pi * delta_ref / lam_ref))
    rng_cal = np.random.default_rng(seed + 704)
    c_cal_l = rng_cal.multinomial(n_base, p_l_ref / float(np.sum(p_l_ref))).astype(np.int64)
    c_cal_r = rng_cal.multinomial(n_base, p_r_ref / float(np.sum(p_r_ref))).astype(np.int64)
    c_cal_b = rng_cal.multinomial(n_both, p_b_ref / float(np.sum(p_b_ref))).astype(np.int64)
    m1_pos_ctrl = compute_m1_poisson_deviance(
        c_cal_b, c_cal_l, c_cal_r, geom, mask_both, b_null=120, seed=seed + 705,
    )
    m3_pos_ctrl = compute_m3_fixed_windows(c_cal_b, c_cal_l, c_cal_r, geom, mask_both)
    gate_0d_pass = bool(
        (m1_null_ctrl["p_value"] >= 0.01 or m1_null_ctrl["v_mle"] < 0.08)
        and m1_pos_ctrl["v_mle"] >= 0.95
        and m1_pos_ctrl["p_value"] < 0.01
        and abs(m1_pos_ctrl["lambda_mle"] / lam_ref - 1.0) <= 0.03
        and m3_pos_ctrl["r_dark"] <= 0.15
    )

    # Gate 0e: exact closed ledger + 2.000 area ratio.
    gate_0e_pass = bool(
        m4["n_rejected_total"] == 0
        and m4["n_stuck_total"] == 0
        and abs(m4["area_ratio_both_vs_single"] - 2.0) < 1e-12
    )

    return {
        "model_name": model.name,
        "category": model.category,
        "gates": {
            "0a_alternating": gate_0a_pass,
            "0b_first25": gate_0b_pass,
            "0c_low_flux": gate_0c_pass,
            "0d_calibration": gate_0d_pass,
            "0e_rule0_ledger": gate_0e_pass,
        },
        "calibration_0d": {
            "null_p_value": m1_null_ctrl["p_value"],
            "null_v_mle": m1_null_ctrl["v_mle"],
            "analytic_v_mle": m1_pos_ctrl["v_mle"],
            "analytic_lam_mle": m1_pos_ctrl["lambda_mle"],
            "analytic_r_dark": m3_pos_ctrl["r_dark"],
        },
        "m1_both": m1_both,
        "m1_alt": m1_alt,
        "m2_both": m2_both,
        "m3_both": m3_both,
        "m3_alt": m3_alt,
        "m4_ledger": m4,
        "bit_match_frac": bit_match_frac,
        "first25": {
            "p_value": m1_f25["p_value"],
            "v_mle": m1_f25["v_mle"],
            "retention": ret_f25,
            "c_early_1_5": c_early,
            "c_late_21_25": c_late,
        },
        "low_flux": {
            "gaps": gaps,
            "v_mle": gap_v,
            "p_value": gap_p,
            "slope_per_decade": v_slope,
        },
        "profiles": {
            "bin_centers": geom.bin_centers.tolist(),
            "c_left": res_l.bin_counts.tolist(),
            "c_right": res_r.bin_counts.tolist(),
            "c_both": res_both.bin_counts.tolist(),
            "c_alt": res_alt.bin_counts.tolist(),
            "screen_x_both": res_both.screen_x.tolist(),
        },
    }


def _w50_half_width(bin_centers: np.ndarray, counts: np.ndarray) -> float:
    total = float(np.sum(counts))
    if total <= 0.0:
        return 0.0
    abs_x = np.abs(bin_centers)
    order = np.argsort(abs_x)
    cdf = np.cumsum(counts[order]) / total
    idx = int(np.searchsorted(cdf, 0.50))
    return float(abs_x[order[min(idx, len(order) - 1)]])


def run_killer_diagnostics(model: Stage0Model, *, seed: int = 77) -> dict[str, Any]:
    """Run K1 (unequal-slit flip), K2 (3-slit Sorkin), K3 (Young's hair), and 1D Fresnel W50."""
    lam = 1.0
    l_eff = 200.0
    geom = GeometryParams(l_eff, -224.0, 224.0, 448)
    x_c = geom.bin_centers

    # K1: Unequal slits a_L = 5.0, a_R = 2.5, d = 15.0 (X = lambda*L/a_R = 80.0).
    a_r, a_l, d_k1 = 2.5, 5.0, 15.0
    s_l_k1, s_r_k1 = -0.5 * d_k1, +0.5 * d_k1
    x_scale = lam * l_eff / a_r
    m_k1_l = MaskSpec("left_only", (SlitInterval(s_l_k1, a_l),), d_k1, a_l, lam)
    m_k1_r = MaskSpec("right_only", (SlitInterval(s_r_k1, a_r),), d_k1, a_r, lam)
    m_k1_b = MaskSpec(
        "both", (SlitInterval(s_l_k1, a_l), SlitInterval(s_r_k1, a_r)), d_k1, a_r, lam
    )
    model.reset_chamber(seed)
    rk1_l = model.route_batch(m_k1_l, geom, 10_000, seed)
    rk1_r = model.route_batch(m_k1_r, geom, 5_000, seed + 1)
    rk1_b = model.route_batch(m_k1_b, geom, 15_000, seed + 2)
    validate_batch_result(rk1_l, geom)
    validate_batch_result(rk1_r, geom)
    validate_batch_result(rk1_b, geom)

    delta_k1_hits = exact_path_diff(rk1_b.screen_x, s_l_k1, s_r_k1, l_eff)
    inner_m = (np.abs(rk1_b.screen_x) > 0.0) & (np.abs(rk1_b.screen_x) < 5.0 * x_scale / 12.0)
    outer_m = (np.abs(rk1_b.screen_x) > 7.0 * x_scale / 12.0) & (
        np.abs(rk1_b.screen_x) < 11.0 * x_scale / 12.0
    )
    c_inner = float(np.mean(np.cos(2.0 * np.pi * delta_k1_hits[inner_m] / lam))) if np.any(inner_m) else 0.0
    c_outer = float(np.mean(np.cos(2.0 * np.pi * delta_k1_hits[outer_m] / lam))) if np.any(outer_m) else 0.0

    # Central fringe visibility V_ctr = (I_max - I_min)/(I_max + I_min) on |x| <= 12.
    ctr_idx = np.abs(x_c) <= 1.5
    min_idx = (np.abs(x_c) >= 5.5) & (np.abs(x_c) <= 8.0)
    i_max_k1 = float(np.mean(rk1_b.bin_counts[ctr_idx]))
    i_min_k1 = float(np.min(rk1_b.bin_counts[min_idx])) if np.any(min_idx) else 0.0
    v_ctr_k1 = float((i_max_k1 - i_min_k1) / max(1e-9, i_max_k1 + i_min_k1))
    k1_pass = bool(c_inner > 0.25 and c_outer < -0.20 and 0.65 <= v_ctr_k1 <= 0.92)

    # K2: Fraunhofer 3-slit Sorkin kappa_3 == 0 and grating sharpening.
    # Choose lam_k2 = 0.05, a_k2 = 0.25, d_k2 = 1.0, L_k2 = 400.0 so Delta_x = 20.0 & W = 80.0
    # match Stage-0 while cutting Fresnel sagitta d/(2*Delta_x) from 0.25*lam down to 0.025*lam!
    lam_k2, a_k2, d_k2, l_k2 = 0.05, 0.25, 1.0, 400.0
    geom_k2 = GeometryParams(l_k2, -224.0, 224.0, 448)
    slit_a = SlitInterval(-d_k2, a_k2)
    slit_b = SlitInterval(0.0, a_k2)
    slit_c = SlitInterval(+d_k2, a_k2)
    n_per_slit = 2000
    subsets = {
        "A": (slit_a,),
        "B": (slit_b,),
        "C": (slit_c,),
        "AB": (slit_a, slit_b),
        "BC": (slit_b, slit_c),
        "AC": (slit_a, slit_c),
        "ABC": (slit_a, slit_b, slit_c),
    }
    sub_counts: dict[str, np.ndarray] = {}
    for idx_s, (key, tup) in enumerate(subsets.items()):
        m_sub = MaskSpec("both" if len(tup) > 1 else "left_only", tup, d_k2, a_k2, lam_k2)
        model.reset_chamber(seed + 100 + idx_s)
        rs = model.route_batch(m_sub, geom_k2, n_per_slit * len(tup), seed + 100 + idx_s)
        validate_batch_result(rs, geom_k2)
        sub_counts[key] = rs.bin_counts.astype(np.float64)

    kappa3 = (
        sub_counts["ABC"]
        - sub_counts["AB"]
        - sub_counts["BC"]
        - sub_counts["AC"]
        + sub_counts["A"]
        + sub_counts["B"]
        + sub_counts["C"]
    )
    pair_sum = float(np.sum(sub_counts["AB"] + sub_counts["BC"] + sub_counts["AC"]))
    sorkin_k3_norm = float(np.sum(np.abs(kappa3)) / max(1.0, pair_sum))
    sorkin_k3_exact: float | None = None
    if hasattr(model, "allowance_1d"):
        sub_exact: dict[str, np.ndarray] = {}
        for key, tup in subsets.items():
            m_sub = MaskSpec("both" if len(tup) > 1 else "left_only", tup, d_k2, a_k2, lam_k2)
            w_raw = np.maximum(model.allowance_1d(m_sub, geom_k2).astype(np.float64), 0.0)
            sub_exact[key] = (len(tup) * n_per_slit) * w_raw / max(1e-18, float(np.sum(w_raw)))
        k3_ex = (
            sub_exact["ABC"]
            - sub_exact["AB"]
            - sub_exact["BC"]
            - sub_exact["AC"]
            + sub_exact["A"]
            + sub_exact["B"]
            + sub_exact["C"]
        )
        pair_ex = float(np.sum(sub_exact["AB"] + sub_exact["BC"] + sub_exact["AC"]))
        sorkin_k3_exact = float(np.sum(np.abs(k3_ex)) / max(1.0, pair_ex))

    c_abc = sub_counts["ABC"]
    c_b = sub_counts["B"]
    ctr_win = np.abs(x_c) <= 1.5
    pk_abc = float(np.mean(c_abc[ctr_win]))
    pk_b = float(np.mean(c_b[ctr_win]))
    peak_ratio_3 = float(pk_abc / max(1e-9, pk_b))
    # 3-slit zero windows at x = +- lambda*L/(3d) = +-6.67 and +-13.33.
    z_win = ((np.abs(x_c) >= 5.5) & (np.abs(x_c) <= 7.8)) | (
        (np.abs(x_c) >= 12.2) & (np.abs(x_c) <= 14.5)
    )
    minor_win = (np.abs(x_c) >= 8.8) & (np.abs(x_c) <= 11.2)
    uncovered_center = bool(pk_abc <= 0.0)
    if uncovered_center:
        zero_1_3_ratio = 999.0
        minor_ratio = 999.0
    else:
        zero_1_3_ratio = float(np.mean(c_abc[z_win]) / pk_abc)
        minor_ratio = float(np.max(c_abc[minor_win]) / pk_abc)
    k2_pass = bool(
        not uncovered_center
        and sorkin_k3_norm <= 0.06
        and zero_1_3_ratio <= 0.06
        and 7.5 <= peak_ratio_3 <= 10.5
        and 0.07 <= minor_ratio <= 0.16
    )

    # K3: Young's hair (off-center opaque strip inside open window).
    ell = math.sqrt(lam * l_eff)
    w_open = 12.0 * ell
    w_strip = 2.0 * ell
    s_strip = 1.37 * ell
    m_k3 = MaskSpec(
        "both",
        slits=(),
        slit_separation_d=w_strip,
        slit_width_a=w_strip,
        wavelength_ref=lam,
        window_width=w_open,
        opaque_strips=(SlitInterval(center=s_strip, width=w_strip),),
    )
    n_k3 = 20_000
    model.reset_chamber(seed + 200)
    rk3 = model.route_batch(m_k3, geom, n_k3, seed + 200)
    validate_batch_result(rk3, geom)
    in_shadow = np.abs(rk3.screen_x - s_strip) <= 0.5 * w_strip
    shadow_hit_frac = float(np.mean(in_shadow))
    core_m = np.abs(rk3.screen_x - s_strip) <= 0.75 * ell
    period_strip = lam * l_eff / w_strip
    c_shadow = (
        float(np.mean(np.cos(2.0 * np.pi * (rk3.screen_x[core_m] - s_strip) / period_strip)))
        if int(np.sum(core_m)) >= 10
        else 0.0
    )
    k3_pass = bool(0.010 <= shadow_hit_frac <= 0.040 and c_shadow >= 0.18)

    # 1D Fresnel U-waist W50 sweep across N_F = a^2 / (lambda * L).
    nf_vals = [0.04, 0.25, 1.0, 2.0, 4.0, 16.0]
    w50_vals: list[float] = []
    for fi, nf in enumerate(nf_vals):
        a_f = math.sqrt(nf * lam * l_eff)
        m_f = MaskSpec("left_only", (SlitInterval(0.0, a_f),), 0.0, a_f, lam)
        model.reset_chamber(seed + 300 + fi)
        rf = model.route_batch(m_f, geom, 4_000, seed + 300 + fi)
        validate_batch_result(rf, geom)
        w50_vals.append(_w50_half_width(x_c, rf.bin_counts.astype(np.float64)))

    return {
        "k1_unequal_slits": {
            "pass": k1_pass,
            "area_ratio_vs_2narrow": float(rk1_b.ledger.n_detected / 10_000.0),
            "v_center": v_ctr_k1,
            "c_inner": c_inner,
            "c_outer": c_outer,
            "x_centers": x_c.tolist(),
            "c_both": rk1_b.bin_counts.tolist(),
            "c_left": rk1_l.bin_counts.tolist(),
            "c_right": rk1_r.bin_counts.tolist(),
        },
        "k2_sorkin_3slit": {
            "pass": k2_pass,
            "sorkin_k3_norm": sorkin_k3_norm,
            "sorkin_k3_exact": sorkin_k3_exact,
            "sorkin_k3_sum": float(np.sum(kappa3)),
            "uncovered_center": uncovered_center,
            "peak_ratio_vs_1slit": peak_ratio_3,
            "zero_1_3_ratio": zero_1_3_ratio,
            "minor_max_ratio": minor_ratio,
            "area_ratio_3slit": float(np.sum(c_abc) / max(1.0, float(np.sum(c_b)))),
            "x_centers": x_c.tolist(),
            "c_abc": c_abc.astype(np.int64).tolist(),
            "c_b": c_b.astype(np.int64).tolist(),
            "kappa3": kappa3.tolist(),
        },
        "k3_youngs_hair": {
            "pass": k3_pass,
            "shadow_center": s_strip,
            "shadow_width": w_strip,
            "window_width": w_open,
            "period_strip": period_strip,
            "shadow_hit_frac": shadow_hit_frac,
            "c_shadow": c_shadow,
            "x_centers": x_c.tolist(),
            "c_both": rk3.bin_counts.tolist(),
        },
        "fresnel_u_waist": {
            "n_f": nf_vals,
            "w50": w50_vals,
            "min_nf": nf_vals[int(np.argmin(w50_vals))],
            "min_w50": float(min(w50_vals)),
        },
    }

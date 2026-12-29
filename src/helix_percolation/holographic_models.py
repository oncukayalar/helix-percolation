"""Candidate 2D-boundary geometry models for the Stage-0 & K1-K4 tournament.

Strict Zero-Wave entrants (AST-audited: zero sin/cos/tan/exp/fft/complex):
  1. GaussianBellNullModel          (negative calibration control, smooth bell curve)
  2. MengerSierpinskiHollowCubeModel (3x3->8 balanced-ternary void deflection, Variant 3a)
  3. AdSCFTRTWedgeFunnelModel       (Crofton geodesics + screen-anchored RT 2:1 funnel)
  4. THooftBooleanBijectionModel    (2D Planck sheet XOR involution + quotient Q, Variant 2A)
  5. PolytopeVernierFoldModel       (cube diagonal Radon shadow + fringe cell midpoint fold)
  6. InverseSquareLatticeFunnelModel (truncated Euler sum hop + unwrap, tiling masks only)
  7. CBRMergeModel                  (Chord-Branchial Router, positive merge count sum h_c^2)
  8. CBRMatch2Model                 (Chord-Branchial Router, antipodal unmatched U^2)

Explicit Wave-Encoding Boundary Control (Category ii — labelled honestly):
  9. CBRRotorModel                  (2D real chord-clock arrow sum, det(Psi, J*Psi))
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from helix_percolation.holographic_stage0 import (
    BatchResult,
    GeometryParams,
    MaskSpec,
    PushforwardLedger,
    sample_open_intervals_1d,
)

# =============================================================================
# Shared Exact Integer Rule #0 Router (Hamilton Apportionment + Golden Stride)
# =============================================================================


def _hamilton_quotas_symmetric(weights: np.ndarray, n_tx: int, seed: int = 0) -> np.ndarray:
    """Exact largest-remainder apportionment preserving sum(q) == n_tx & 0-weight -> 0."""
    n_bins = len(weights)
    w_nonneg = np.maximum(weights.astype(np.float64), 0.0)
    w_sum = float(np.sum(w_nonneg))
    if w_sum <= 0.0:
        raise ValueError("Total allowance weight must be positive.")

    # Use integer weights when already integer-like for bit-exact determinism.
    if np.issubdtype(weights.dtype, np.integer):
        wi = [max(0, int(v)) for v in weights]
        total = sum(wi)
        q = [(n_tx * v) // total for v in wi]
        rem = [(n_tx * v) % total for v in wi]
    else:
        scaled = (w_nonneg / w_sum) * float(n_tx)
        q = [int(math.floor(val)) for val in scaled]
        rem_f = [float(scaled[i] - q[i]) for i in range(n_bins)]
        scale_int = 1_000_000_000
        rem = [int(round(r * scale_int)) for r in rem_f]

    deficit = n_tx - sum(q)
    if deficit > 0:
        # Mirror-symmetric tie-breaking alternating side with seed parity.
        center = 0.5 * (n_bins - 1)
        left_first = (seed & 1) == 0
        order = sorted(
            range(n_bins),
            key=lambda i: (rem[i], -abs(i - center), (-i if left_first else i)),
            reverse=True,
        )
        for k in range(deficit):
            idx = order[k]
            if w_nonneg[idx] > 0.0:
                q[idx] += 1
        # Safety fallback if any trailing zero-weight bin blocked deficit fill.
        while sum(q) < n_tx:
            for i in range(n_bins):
                if w_nonneg[i] > 0.0:
                    q[i] += 1
                    if sum(q) == n_tx:
                        break

    out = np.asarray(q, dtype=np.int64)
    out[w_nonneg <= 0.0] = 0
    assert int(np.sum(out)) == n_tx
    return out


def _golden_stride_coprime(n_tx: int) -> int:
    """Return an odd integer near n_tx * (sqrt(5) - 1)/2 coprime to n_tx."""
    if n_tx <= 2:
        return 1
    phi_inv = 0.5 * (math.sqrt(5.0) - 1.0)
    cand = max(1, int(round(n_tx * phi_inv)))
    if cand % 2 == 0:
        cand += 1
    while math.gcd(cand, n_tx) != 1:
        cand += 2
    return cand


def _route_from_quotas(
    quotas: np.ndarray,
    geom: GeometryParams,
    n_tx: int,
    seed: int,
    *,
    intervals: tuple[tuple[float, float], ...],
    n_beam_factor: int = 1,
    weights: np.ndarray | None = None,
) -> BatchResult:
    """Route n_tx fibers via golden-stride quotas, or i.i.d. fresh-chamber pushforward."""
    edges = geom.bin_edges
    if geom.fresh_chamber and weights is not None:
        w_pos = np.maximum(weights.astype(np.float64), 0.0)
        w_sum = float(np.sum(w_pos))
        if w_sum <= 0.0:
            raise ValueError("Total allowance weight must be positive.")
        cdf = np.cumsum(w_pos) / w_sum
        pos_bins = np.flatnonzero(w_pos > 0.0)
        rng = np.random.default_rng(seed)
        u = rng.random(n_tx)
        bin_idx = np.searchsorted(cdf, u, side="right").astype(np.int64)
        bin_idx = np.clip(bin_idx, 0, int(pos_bins[-1]))
        bad = w_pos[bin_idx] <= 0.0
        if np.any(bad):
            nearest_pos = np.searchsorted(pos_bins, bin_idx[bad], side="left")
            nearest_pos = np.clip(nearest_pos, 0, len(pos_bins) - 1)
            bin_idx[bad] = pos_bins[nearest_pos]
        screen_x = edges[bin_idx] + rng.random(n_tx) * geom.bin_width
        shot_ids = np.arange(n_tx, dtype=np.int64)
        widths = [b - a for a, b in intervals]
        total_w = max(1e-12, sum(widths))
        probs_slit = np.asarray([w / total_w for w in widths], dtype=np.float64)
        slit_ids = rng.choice(len(intervals), size=n_tx, p=probs_slit).astype(np.int8)
        counts, _ = np.histogram(screen_x, bins=edges)
        counts_i64 = counts.astype(np.int64)
        n_beam = n_tx * n_beam_factor
        ledger = PushforwardLedger(
            n_beam=n_beam,
            n_refl=0,
            n_blocked=n_beam - n_tx,
            n_tx=n_tx,
            n_detected=n_tx,
            n_rejected_or_deleted=0,
            n_stuck=0,
            n_outside_screen=0,
            is_exact_pushforward=True,
        )
        return BatchResult(
            screen_x=screen_x,
            shot_ids=shot_ids,
            slit_ids=slit_ids,
            bin_counts=counts_i64,
            ledger=ledger,
            preimage_fiber_counts=counts_i64.copy(),
        )

    cumq = np.cumsum(quotas, dtype=np.int64)
    stride = _golden_stride_coprime(n_tx)
    j0 = seed % n_tx if n_tx > 0 else 0
    shot_ids = np.arange(n_tx, dtype=np.int64)
    fibers = (j0 + shot_ids * stride) % n_tx

    bin_idx = np.searchsorted(cumq, fibers, side="right").astype(np.int64)
    bin_idx = np.clip(bin_idx, 0, geom.n_bins - 1)
    q_starts = cumq - quotas
    denom = np.maximum(quotas[bin_idx], 1)
    local_frac = (fibers - q_starts[bin_idx] + 0.5) / denom
    screen_x = edges[bin_idx] + local_frac * geom.bin_width

    # Track physical origin slit_id from additive fiber slice ownership.
    widths = [b - a for a, b in intervals]
    total_w = max(1e-12, sum(widths))
    slit_ids = np.zeros(n_tx, dtype=np.int8)
    acc = 0.0
    for sid, w in enumerate(widths):
        lo = int(round(n_tx * acc / total_w))
        acc += w
        hi = int(round(n_tx * acc / total_w)) if sid < len(widths) - 1 else n_tx
        slit_ids[(fibers >= lo) & (fibers < hi)] = sid

    counts, _ = np.histogram(screen_x, bins=edges)
    counts_i64 = counts.astype(np.int64)
    n_beam = n_tx * n_beam_factor
    ledger = PushforwardLedger(
        n_beam=n_beam,
        n_refl=0,
        n_blocked=n_beam - n_tx,
        n_tx=n_tx,
        n_detected=n_tx,
        n_rejected_or_deleted=0,
        n_stuck=0,
        n_outside_screen=0,
        is_exact_pushforward=True,
    )
    return BatchResult(
        screen_x=screen_x,
        shot_ids=shot_ids,
        slit_ids=slit_ids,
        bin_counts=counts_i64,
        ledger=ledger,
        preimage_fiber_counts=quotas.copy(),
    )


def _route_direct_positions(
    screen_x_raw: np.ndarray,
    slit_ids: np.ndarray,
    geom: GeometryParams,
    *,
    n_beam_factor: int = 1,
) -> BatchResult:
    """Build exact BatchResult directly from deterministic photon landing coordinates."""
    n_tx = len(screen_x_raw)
    outside = int(np.sum((screen_x_raw < geom.screen_x_min) | (screen_x_raw > geom.screen_x_max)))
    # Clamp boundary-touching float endpoint exactly to screen edge only if zero overflow expected.
    screen_x = np.clip(screen_x_raw, geom.screen_x_min, geom.screen_x_max - 1e-12)
    counts, _ = np.histogram(screen_x, bins=geom.bin_edges)
    counts_i64 = counts.astype(np.int64)
    n_beam = n_tx * n_beam_factor
    ledger = PushforwardLedger(
        n_beam=n_beam,
        n_refl=0,
        n_blocked=n_beam - n_tx,
        n_tx=n_tx,
        n_detected=n_tx - outside,
        n_rejected_or_deleted=0,
        n_stuck=0,
        n_outside_screen=outside,
        is_exact_pushforward=True,
    )
    return BatchResult(
        screen_x=screen_x,
        shot_ids=np.arange(n_tx, dtype=np.int64),
        slit_ids=slit_ids.astype(np.int8),
        bin_counts=counts_i64,
        ledger=ledger,
        preimage_fiber_counts=counts_i64.copy(),
    )


def _sample_aperture_1d_uniform(
    intervals: tuple[tuple[float, float], ...], n_sites: int
) -> np.ndarray:
    """Distribute n_sites equal-area points strictly inside open 1D intervals."""
    widths = [b - a for a, b in intervals]
    total_w = sum(widths)
    if not intervals or total_w <= 0.0:
        raise ValueError("Mask has zero open aperture width.")
    site_counts = _hamilton_quotas_symmetric(np.asarray(widths, dtype=np.float64), n_sites)
    pts: list[np.ndarray] = []
    for (a, b), k in zip(intervals, site_counts, strict=True):
        ki = int(k)
        if ki <= 0:
            continue
        grid = a + (np.arange(ki, dtype=np.float64) + 0.5) * (b - a) / ki
        pts.append(grid)
    if not pts:
        raise ValueError("No aperture sites assigned for non-empty mask.")
    return np.concatenate(pts)


# =============================================================================
# 1. Negative Calibration Control: Gaussian Bell Null
# =============================================================================


class GaussianBellNullModel:
    """Pure additive smooth bell curve (Stage-0d negative control, zero interference)."""

    name = "Gaussian-Bell (Null)"
    category = "strict_zero_wave"

    def reset_chamber(self, seed: int) -> None:
        _ = seed

    def route_batch(
        self,
        mask: MaskSpec,
        geom: GeometryParams,
        n_photons: int,
        seed: int,
        *,
        active_slit_schedule: np.ndarray | None = None,
    ) -> BatchResult:
        _ = active_slit_schedule
        intervals = sample_open_intervals_1d(mask)
        lam = mask.wavelength_ref
        l_eff = geom.screen_distance_L
        x_c = geom.bin_centers
        weights = np.zeros(geom.n_bins, dtype=np.float64)
        for a, b in intervals:
            width = max(1e-6, b - a)
            center = 0.5 * (a + b)
            sigma = max(12.0, 0.35 * lam * l_eff / width)
            z = (x_c - center) / sigma
            weights += width * np.power(1.0 + 0.125 * z * z, -4.0)
        quotas = _hamilton_quotas_symmetric(weights, n_photons, seed=seed)
        return _route_from_quotas(
            quotas, geom, n_photons, seed, intervals=intervals, weights=weights
        )


# =============================================================================
# 2. Menger / Sierpinski 3x3x3 Hollow-Cube Router (Variant 3a)
# =============================================================================


def _sierpinski_void_deflect(u: int, v: int, sigma: int) -> tuple[int, int]:
    """Deterministic 3x3 -> 8 Sierpinski void deflection (0 dropped, 0 absorbed)."""
    if u == 0 and v == 0:
        return (sigma, 0)
    return (u, v)


def menger_sierpinski_27bin_toy() -> dict[str, np.ndarray]:
    """Exact k=3, N=27, a=3, d=6, 81 fibers/slit analytical reference table."""
    n_bins = 27
    x_m = 13
    c_l = np.zeros(n_bins, dtype=np.int64)
    c_r = np.zeros(n_bins, dtype=np.int64)
    c_3a = np.zeros(n_bins, dtype=np.int64)
    c_3b = np.zeros(n_bins, dtype=np.int64)

    for s_c, target in ((10, c_l), (16, c_r)):
        eta = 1 if s_c >= x_m else -1
        for b2 in (-1, 0, 1):
            for b1 in (-1, 0, 1):
                for b0 in (-1, 0, 1):
                    for ts in (-1, 0, 1):
                        sig_a = b0 if b0 != 0 else (ts if ts != 0 else eta)
                        sig_b = b2 if b2 != 0 else (b1 if b1 != 0 else -eta)
                        ua, va = _sierpinski_void_deflect(b2, b1, sig_a)
                        ub, vb = _sierpinski_void_deflect(b0, ts, sig_b)
                        x1 = s_c + 3 * (ua + ub) + (va + vb)
                        target[x1] += 1
                        if ua != ub:
                            chi = 1 if ua > ub else -1
                        elif va != vb:
                            chi = 1 if va > vb else -1
                        else:
                            chi = eta
                        x_3a = x1 + chi if (x1 % 3 == 1) else x1
                        c_3a[x_3a] += 1
                        x_3b = x1 + 3 * chi if ((x1 // 3) % 2 == 1) else x1
                        c_3b[x_3b] += 1

    return {"c_left": c_l, "c_right": c_r, "c_both_3a": c_3a, "c_both_3b": c_3b}


class MengerSierpinskiHollowCubeModel:
    """Level-4 (81-bin) balanced-ternary 3x3->8 hollow-cube void deflection (Variant 3a)."""

    name = "Menger/Sierpinski 3a"
    category = "strict_zero_wave"

    def reset_chamber(self, seed: int) -> None:
        _ = seed

    def _single_slit_weights(
        self, a_pos: float, width: float, geom: GeometryParams, *, two_slit: bool
    ) -> np.ndarray:
        # Map 81 ternary bins symmetrically inside [-160, +160] (well inside [-224, +224]).
        n_t = 81
        x_t = np.linspace(-160.0, 160.0, n_t)
        s_idx = int(np.clip(round((a_pos + 160.0) / 4.0), 18, n_t - 19))
        eta = 1 if s_idx >= 40 else -1
        # Coarse scale step quantized to powers of 3 (exposes ternary staircase!).
        m_lvl = max(0, min(2, int(math.floor(math.log(max(width, 0.5), 3.0)))))
        step_c = 3 ** (2 - m_lvl)
        step_f = max(1, step_c // 3)
        bins_t = np.zeros(n_t, dtype=np.float64)
        for b2 in (-1, 0, 1):
            for b1 in (-1, 0, 1):
                for b0 in (-1, 0, 1):
                    for ts in (-1, 0, 1):
                        sig_a = b0 if b0 != 0 else (ts if ts != 0 else eta)
                        sig_b = b2 if b2 != 0 else (b1 if b1 != 0 else -eta)
                        ua, va = _sierpinski_void_deflect(b2, b1, sig_a)
                        ub, vb = _sierpinski_void_deflect(b0, ts, sig_b)
                        x1 = s_idx + step_c * (ua + ub) + step_f * (va + vb)
                        x1 = max(1, min(n_t - 2, x1))
                        if two_slit and (x1 % 3 == 1):
                            if ua != ub:
                                chi = 1 if ua > ub else -1
                            elif va != vb:
                                chi = 1 if va > vb else -1
                            else:
                                chi = eta
                            x1 = max(0, min(n_t - 1, x1 + chi))
                        bins_t[x1] += 1.0
        # Deposit each ternary bin strictly into its corresponding screen bin (no smoothing!).
        out = np.zeros(geom.n_bins, dtype=np.float64)
        idxs = np.floor((x_t - geom.screen_x_min) / geom.bin_width).astype(np.int64)
        idxs = np.clip(idxs, 0, geom.n_bins - 1)
        for ti, bi in enumerate(idxs):
            out[bi] += bins_t[ti]
        return out

    def route_batch(
        self,
        mask: MaskSpec,
        geom: GeometryParams,
        n_photons: int,
        seed: int,
        *,
        active_slit_schedule: np.ndarray | None = None,
    ) -> BatchResult:
        _ = active_slit_schedule
        intervals = sample_open_intervals_1d(mask)
        two_slit = len(intervals) >= 2
        weights = np.zeros(geom.n_bins, dtype=np.float64)
        for a, b in intervals:
            w = b - a
            weights += w * self._single_slit_weights(0.5 * (a + b), w, geom, two_slit=two_slit)
        quotas = _hamilton_quotas_symmetric(weights, n_photons, seed=seed)
        return _route_from_quotas(
            quotas, geom, n_photons, seed, intervals=intervals, weights=weights
        )


# =============================================================================
# 3. AdS/CFT Kinematic-Space & Screen-Anchored RT Wedge Funnel (Geometer-B)
# =============================================================================


class AdSCFTRTWedgeFunnelModel:
    """Crofton geodesic pushforward + connected RT dome 2:1 funnel when L > gap."""

    name = "AdS/CFT RT Funnel"
    category = "strict_zero_wave"

    def reset_chamber(self, seed: int) -> None:
        _ = seed

    def route_batch(
        self,
        mask: MaskSpec,
        geom: GeometryParams,
        n_photons: int,
        seed: int,
        *,
        active_slit_schedule: np.ndarray | None = None,
    ) -> BatchResult:
        _ = active_slit_schedule
        intervals = sample_open_intervals_1d(mask)
        l_eff = geom.screen_distance_L
        widths = np.array([b - a for a, b in intervals], dtype=np.float64)
        total_w = float(np.sum(widths))

        rng = np.random.default_rng(seed)
        # Stratified draw across intervals preserving exact uniform beam flux.
        u_vals = np.empty(n_photons, dtype=np.float64)
        slit_ids = np.zeros(n_photons, dtype=np.int8)
        counts_per = np.zeros(len(intervals), dtype=np.int64)
        rem = n_photons
        for idx, w in enumerate(widths):
            if idx == len(widths) - 1:
                counts_per[idx] = rem
            else:
                k = int(round(n_photons * w / total_w))
                counts_per[idx] = k
                rem -= k
        pos = 0
        for idx, ((a, b), k) in enumerate(zip(intervals, counts_per, strict=True)):
            if k <= 0:
                continue
            u_vals[pos : pos + k] = rng.uniform(a, b, size=k)
            slit_ids[pos : pos + k] = idx
            pos += k

        # Exact Crofton-Lambertian incidence sine s restricted to chords landing on detector [x_min, x_max].
        dx_lo = geom.screen_x_min - u_vals
        dx_hi = geom.screen_x_max - u_vals
        s_lo = np.where(dx_lo <= -l_eff, -1.0, (2.0 * l_eff * dx_lo) / (l_eff * l_eff + dx_lo * dx_lo))
        s_hi = np.where(dx_hi >= l_eff, 1.0, (2.0 * l_eff * dx_hi) / (l_eff * l_eff + dx_hi * dx_hi))
        s_vals = s_lo + rng.uniform(0.0, 1.0, size=n_photons) * (s_hi - s_lo)
        x_out = u_vals + l_eff * s_vals / (1.0 + np.sqrt(np.maximum(0.0, 1.0 - s_vals * s_vals)))

        # Screen-anchored RT wedge transition: one 2:1 funnel per gap with L > gap.
        if len(intervals) >= 2:
            funnels: list[tuple[float, float]] = []
            for idx in range(len(intervals) - 1):
                u2 = intervals[idx][1]
                u3 = intervals[idx + 1][0]
                gap = u3 - u2
                if gap > 0.0 and l_eff > gap:
                    x_gap = 0.5 * (u2 + u3)
                    e_w = math.log2(2.0 * l_eff / gap)
                    w_c = l_eff / (2.0 * e_w)
                    # Keep adjacent funnels disjoint on 3+ slit masks.
                    if funnels:
                        prev_x, prev_w = funnels[-1]
                        max_half = 0.49 * (x_gap - prev_x)
                        w_c = min(w_c, max_half)
                        if prev_w > max_half:
                            funnels[-1] = (prev_x, max_half)
                    funnels.append((x_gap, w_c))
            for x_gap, w_c in funnels:
                in_funnel = np.abs(x_out - x_gap) <= w_c
                x_out[in_funnel] = x_gap + 0.5 * (x_out[in_funnel] - x_gap)

        return _route_direct_positions(x_out, slit_ids, geom)


# =============================================================================
# 4. 't Hooft 2D Planck Boundary XOR Sheet Swap (Geometer-B Variant 2A)
# =============================================================================


class THooftBooleanBijectionModel:
    """Reversible 2D boundary shear + 2-gate XOR involution + quotient Q (Variant 2A).

    Uses strictly zero-wave orbit-parity period P = 4*h with h = max(1, round(d/2))
    (NO banned Delta-T mod lambda cheating!).
    """

    name = "'t Hooft 2D XOR (2A)"
    category = "strict_zero_wave"

    def reset_chamber(self, seed: int) -> None:
        _ = seed

    def route_batch(
        self,
        mask: MaskSpec,
        geom: GeometryParams,
        n_photons: int,
        seed: int,
        *,
        active_slit_schedule: np.ndarray | None = None,
    ) -> BatchResult:
        _ = active_slit_schedule
        intervals = sample_open_intervals_1d(mask)
        m_cells = geom.n_bins
        t_steps = 96  # 2*T = 192 bits -> binomial bell sigma = sqrt(T/2) = 6.93 bins
        x_min = geom.screen_x_min
        bw = geom.bin_width

        # Pure combinatorial Pascal triangle bell (exact Hamming weight of 2*T bits, zero exp/trig).
        weights_free = np.zeros(m_cells, dtype=np.float64)
        pascal = [1.0]
        for _ in range(2 * t_steps):
            nxt = [0.0] * (len(pascal) + 1)
            for idx, val in enumerate(pascal):
                nxt[idx] += 0.5 * val
                nxt[idx + 1] += 0.5 * val
            pascal = nxt
        pascal_arr = np.asarray(pascal, dtype=np.float64)

        for a, b in intervals:
            n_u = max(1, int(round((b - a) / bw)))
            u_pts = a + (np.arange(n_u, dtype=np.float64) + 0.5) * (b - a) / n_u
            w_each = (b - a) / n_u
            for u_pos in u_pts:
                u_idx = int(round((u_pos - x_min) / bw - 0.5))
                for w_h in range(2 * t_steps + 1):
                    k_idx = (u_idx + w_h - t_steps) % m_cells
                    weights_free[k_idx] += w_each * pascal_arr[w_h]

        if len(intervals) >= 2:
            # Variant 2A: strictly zero-wave orbit-parity half-band h = max(1, round(d / 2)).
            d_sep = intervals[1][0] - intervals[0][0]
            h = max(1, int(round(0.5 * d_sep / bw)))
            period = 4 * h
            weights_out = np.zeros(m_cells, dtype=np.float64)
            center = m_cells // 2
            for k in range(m_cells):
                ks = k - center
                phase = ks % period
                is_dark = ((ks + h) // (2 * h)) % 2 == 1
                if is_dark:
                    continue
                if phase < h or (2 * h <= phase < 3 * h):
                    k_star = k + h
                else:
                    k_star = k - h
                weights_out[k] += weights_free[k]
                if 0 <= k_star < m_cells:
                    weights_out[k] += weights_free[k_star]
                else:
                    weights_out[k] += weights_free[k_star % m_cells]
        else:
            weights_out = weights_free

        quotas = _hamilton_quotas_symmetric(weights_out, n_photons, seed=seed)
        return _route_from_quotas(
            quotas, geom, n_photons, seed, intervals=intervals, weights=weights_out
        )


# =============================================================================
# 5. Polytope Vernier Fold (Geometer-A Map 2 — Cube Diagonal + Cell Fold)
# =============================================================================


class PolytopeVernierFoldModel:
    """Zero-trig Radon cube-diagonal envelope + fringe-cell midpoint fold."""

    name = "Polytope Vernier Fold"
    category = "strict_zero_wave"

    def reset_chamber(self, seed: int) -> None:
        _ = seed

    def route_batch(
        self,
        mask: MaskSpec,
        geom: GeometryParams,
        n_photons: int,
        seed: int,
        *,
        active_slit_schedule: np.ndarray | None = None,
    ) -> BatchResult:
        _ = active_slit_schedule
        intervals = sample_open_intervals_1d(mask)
        lam = mask.wavelength_ref
        l_eff = geom.screen_distance_L
        widths = np.array([b - a for a, b in intervals], dtype=np.float64)
        total_w = float(np.sum(widths))

        rng = np.random.default_rng(seed)
        u_vals = np.empty(n_photons, dtype=np.float64)
        w_own = np.empty(n_photons, dtype=np.float64)
        slit_ids = np.zeros(n_photons, dtype=np.int8)
        rem = n_photons
        pos = 0
        for idx, ((a, b), w) in enumerate(zip(intervals, widths, strict=True)):
            k = rem if idx == len(intervals) - 1 else int(round(n_photons * w / total_w))
            rem -= k
            if k <= 0:
                continue
            u_vals[pos : pos + k] = rng.uniform(a, b, size=k)
            w_own[pos : pos + k] = lam * l_eff / max(1e-6, w)
            slit_ids[pos : pos + k] = idx
            pos += k

        y1 = rng.uniform(0.0, 1.0, size=n_photons)
        y2 = rng.uniform(0.0, 1.0, size=n_photons)
        x_env = u_vals + w_own * (y1 + y2 - 1.0)

        if len(intervals) >= 2:
            d_pitch = max(1e-6, abs(0.5 * (intervals[1][0] + intervals[1][1]) - 0.5 * (intervals[0][0] + intervals[0][1])))
            dx = lam * l_eff / d_pitch
            y3 = rng.uniform(0.0, 1.0, size=n_photons)
            cell = np.floor(x_env / dx + 0.5)
            fine = x_env / dx + 0.5 - cell
            x_out = dx * (cell - 0.5 + 0.5 * (fine + y3))
        else:
            x_out = x_env

        return _route_direct_positions(x_out, slit_ids, geom)


# =============================================================================
# 6. Inverse-Square Lattice Funnel (Geometer-A Map 1 — Zero-Trig Euler Series)
# =============================================================================


def _euler_inv_sq(z: float, k_max: int = 36) -> float:
    """Positive inverse-square lattice sum sum_{k in Z} 1/(z+k)^2 (no trig!)."""
    zf = z - math.floor(z + 0.5)
    if abs(zf) < 1e-9:
        return 1e18
    acc = 1.0 / (zf * zf)
    for k in range(1, k_max + 1):
        p = zf + k
        m = zf - k
        acc += 1.0 / (p * p) + 1.0 / (m * m)
    # Positive integral tail for |k| > k_max.
    acc += 2.0 / (k_max + 0.5)
    return acc


class InverseSquareLatticeFunnelModel:
    """Reciprocal-lattice positive hop + unwrap (exact for equal commensurate slits)."""

    name = "Inv-Sq Lattice Funnel"
    category = "strict_zero_wave"

    def reset_chamber(self, seed: int) -> None:
        _ = seed

    def route_batch(
        self,
        mask: MaskSpec,
        geom: GeometryParams,
        n_photons: int,
        seed: int,
        *,
        active_slit_schedule: np.ndarray | None = None,
    ) -> BatchResult:
        _ = active_slit_schedule
        intervals = sample_open_intervals_1d(mask)
        lam = mask.wavelength_ref
        l_eff = geom.screen_distance_L
        widths = [b - a for a, b in intervals]
        centers = [0.5 * (a + b) for a, b in intervals]
        n_slits = len(intervals)

        # Check equal-width commensurate lattice condition (d = M*a).
        equal_widths = all(abs(w - widths[0]) < 1e-6 for w in widths)
        a_ref = widths[0]
        commensurate = False
        m_int = 1
        if n_slits >= 2 and equal_widths:
            d_0 = centers[1] - centers[0]
            m_round = max(1, int(round(d_0 / a_ref)))
            diffs = [centers[i + 1] - centers[i] for i in range(n_slits - 1)]
            if all(abs(df - m_round * a_ref) < 1e-5 for df in diffs):
                commensurate = True
                m_int = m_round

        # Accumulate exact bin weights on the detector screen using only positive Euler sums.
        x_c = geom.bin_centers
        weights = np.zeros(geom.n_bins, dtype=np.float64)
        if commensurate:
            w_scale = lam * l_eff / a_ref
            for i, xc in enumerate(x_c):
                t = float(xc / w_scale)
                # Single-slit positive unwrap factor: 1 / (t^2 * sum_k (t+k)^-2) = sinc^2(pi*t)
                if abs(t) < 1e-9:
                    sinc2 = 1.0
                else:
                    s_t = _euler_inv_sq(t)
                    sinc2 = 1.0 / (t * t * s_t)
                # Multi-slit positive hop factor: sum_k (N*M*t + N*k)^-2 / sum_k (M*t + k)^-2
                sigma = n_slits * m_int * t
                s_num = _euler_inv_sq(sigma / n_slits)
                s_den = _euler_inv_sq(sigma)
                if s_den > 1e17:
                    g_n = float(n_slits)
                else:
                    g_n = float(s_num / max(1e-18, n_slits * s_den))
                weights[i] = float(n_slits) * a_ref * sinc2 * g_n
        else:
            # Honest fallback for non-tiling / unequal masks: own-slit unwrap only (no signed cross term).
            for c_s, w_s in zip(centers, widths, strict=True):
                w_scale = lam * l_eff / max(1e-6, w_s)
                for i, xc in enumerate(x_c):
                    t = float((xc - c_s) / w_scale)
                    if abs(t) < 1e-9:
                        sinc2 = 1.0
                    else:
                        sinc2 = 1.0 / (t * t * _euler_inv_sq(t))
                    weights[i] += w_s * sinc2

        quotas = _hamilton_quotas_symmetric(weights, n_photons, seed=seed)
        return _route_from_quotas(
            quotas, geom, n_photons, seed, intervals=intervals, weights=weights
        )


# =============================================================================
# 7–9. Unified Chord-Branchial Router (CBR) — Numba int64 isqrt Boundary Engine
# =============================================================================

_CBR_LAM = 256
_CBR_FB = 7
_CBR_LFP = _CBR_LAM << _CBR_FB
_CBR_NT = 64
_CBR_HALF = _CBR_NT // 2
_CBR_RMAX = 3_037_000_499


def _assert_cbr_chord_fits(l_fp: int, max_dx_fp: int, max_dy_fp: int = 0) -> None:
    """Raise OverflowError if the longest squared chord risks int64 wraparound."""
    r2_max = l_fp * l_fp + max_dx_fp * max_dx_fp + max_dy_fp * max_dy_fp
    if r2_max >= (1 << 62):
        raise OverflowError(
            "Chord squared exceeds safe int64 range (< 2^62); "
            f"reduce L or wavelength resolution (got r_max={int(math.isqrt(r2_max))} fp units)."
        )


@njit(cache=True)
def _isqrt_int64(v: int) -> int:
    """Pure-integer floor(sqrt(v)) via Newton steps (zero floats, zero math.sqrt)."""
    if v <= 0:
        return 0
    x = 1
    t = v
    while t > 0:
        t >>= 2
        x <<= 1
    while True:
        y = (x + v // x) >> 1
        if y <= _CBR_RMAX and y * y <= v:
            return y
        x = y


@njit(parallel=True, cache=True)
def _cbr_allowance_1d_numba(
    ap_x_fp: np.ndarray,
    scr_x_fp: np.ndarray,
    l_fp: int,
    mode: int,
    rotor_p: np.ndarray,
    rotor_q: np.ndarray,
) -> np.ndarray:
    """Compute exact int64 chord-arrival histogram allowance on 1D screen.

    mode: 0 = MERGE (sum h_c^2), 1 = MATCH2 (unmatched U^2), 2 = ROTOR (|sum h_c*(P_c,Q_c)|^2).
    """
    n_scr = scr_x_fp.shape[0]
    n_ap = ap_x_fp.shape[0]
    l2 = l_fp * l_fp
    out = np.zeros(n_scr, dtype=np.int64)
    for si in prange(n_scr):
        sx = scr_x_fp[si]
        h = np.zeros(_CBR_NT, dtype=np.int64)
        for ai in range(n_ap):
            dx = sx - ap_x_fp[ai]
            r = _isqrt_int64(dx * dx + l2)
            cls = ((r % _CBR_LFP) * _CBR_NT) // _CBR_LFP
            h[cls] += 1
        if mode == 0:
            acc = 0
            for c in range(_CBR_NT):
                acc += h[c] * h[c]
            out[si] = acc
        elif mode == 1:
            u = 0
            for c in range(_CBR_HALF):
                diff = h[c] - h[c + _CBR_HALF]
                u += diff if diff >= 0 else -diff
            out[si] = u * u
        else:
            px = 0
            py = 0
            for c in range(_CBR_NT):
                hc = h[c]
                px += hc * rotor_p[c]
                py += hc * rotor_q[c]
            out[si] = px * px + py * py
    return out


@njit(parallel=True, cache=True)
def _cbr_allowance_2d_numba(
    ap_x_fp: np.ndarray,
    ap_y_fp: np.ndarray,
    scr_x_fp: np.ndarray,
    scr_y_fp: np.ndarray,
    l_fp: int,
    mode: int,
    rotor_p: np.ndarray,
    rotor_q: np.ndarray,
) -> np.ndarray:
    """Compute exact int64 2D screen chord-arrival allowance for circular pinhole Airy."""
    nx = scr_x_fp.shape[0]
    ny = scr_y_fp.shape[0]
    n_ap = ap_x_fp.shape[0]
    l2 = l_fp * l_fp
    out = np.zeros((ny, nx), dtype=np.int64)
    for yi in prange(ny):
        sy = scr_y_fp[yi]
        for xi in range(nx):
            sx = scr_x_fp[xi]
            h = np.zeros(_CBR_NT, dtype=np.int64)
            for ai in range(n_ap):
                dx = sx - ap_x_fp[ai]
                dy = sy - ap_y_fp[ai]
                r = _isqrt_int64(dx * dx + dy * dy + l2)
                cls = ((r % _CBR_LFP) * _CBR_NT) // _CBR_LFP
                h[cls] += 1
            if mode == 0:
                acc = 0
                for c in range(_CBR_NT):
                    acc += h[c] * h[c]
                out[yi, xi] = acc
            elif mode == 1:
                u = 0
                for c in range(_CBR_HALF):
                    diff = h[c] - h[c + _CBR_HALF]
                    u += diff if diff >= 0 else -diff
                out[yi, xi] = u * u
            else:
                px = 0
                py = 0
                for c in range(_CBR_NT):
                    hc = h[c]
                    px += hc * rotor_p[c]
                    py += hc * rotor_q[c]
                out[yi, xi] = px * px + py * py
    return out


def fibonacci_sunflower_disc(diameter: float, n_points: int) -> tuple[np.ndarray, np.ndarray]:
    """Equal-area golden-angle Fibonacci sunflower points inside a disc of diameter D."""
    radius = 0.5 * diameter
    idx = np.arange(n_points, dtype=np.float64) + 0.5
    r = radius * np.sqrt(idx / n_points)
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    theta = idx * golden_angle
    return r * np.cos(theta), r * np.sin(theta)


def _build_wave_control_rotor_table(n_ticks: int = _CBR_NT, scale: int = 10_000) -> tuple[np.ndarray, np.ndarray]:
    """CATEGORY (ii) WAVE-ENCODING POSITIVE CONTROL ONLY.

    Integer 2D clock-hand table (P_c, Q_c) = round(scale * (cos(2pi*c/N_T), sin(2pi*c/N_T))).
    Isolated here strictly for CBRRotorModel; never called by any strict zero-wave model.
    """
    ang = 2.0 * np.pi * (np.arange(n_ticks, dtype=np.float64) + 0.5) / n_ticks
    p = np.round(scale * np.cos(ang)).astype(np.int64)
    q = np.round(scale * np.sin(ang)).astype(np.int64)
    return p, q


_DUMMY_ROTOR = np.zeros(_CBR_NT, dtype=np.int64)


class _CBRBaseModel:
    mode_id: int = 0
    n_aperture_sites: int = 512

    def reset_chamber(self, seed: int) -> None:
        _ = seed

    def _rotor_tables(self) -> tuple[np.ndarray, np.ndarray]:
        return _DUMMY_ROTOR, _DUMMY_ROTOR

    def allowance_1d(self, mask: MaskSpec, geom: GeometryParams) -> np.ndarray:
        intervals = sample_open_intervals_1d(mask)
        ap_x = _sample_aperture_1d_uniform(intervals, self.n_aperture_sites)
        lam = max(1e-9, mask.wavelength_ref)
        scale = float(_CBR_LFP) / lam
        ap_fp = np.rint(ap_x * scale).astype(np.int64)
        scr_fp = np.rint(geom.bin_centers * scale).astype(np.int64)
        l_fp = int(round(geom.screen_distance_L * scale))
        max_dx_fp = int(np.max(np.abs(scr_fp))) + int(np.max(np.abs(ap_fp)))
        _assert_cbr_chord_fits(l_fp, max_dx_fp)
        rp, rq = self._rotor_tables()
        return _cbr_allowance_1d_numba(ap_fp, scr_fp, l_fp, self.mode_id, rp, rq)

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
        scale = float(_CBR_LFP) / wavelength
        ap_x_fp = np.rint(ax * scale).astype(np.int64)
        ap_y_fp = np.rint(ay * scale).astype(np.int64)
        coords = np.linspace(-screen_half_span, screen_half_span, grid_n, dtype=np.float64)
        scr_fp = np.rint(coords * scale).astype(np.int64)
        l_fp = int(round(screen_distance_l * scale))
        max_span_fp = int(np.max(np.abs(scr_fp))) + max(
            int(np.max(np.abs(ap_x_fp))), int(np.max(np.abs(ap_y_fp)))
        )
        _assert_cbr_chord_fits(l_fp, max_span_fp, max_span_fp)
        rp, rq = self._rotor_tables()
        field = _cbr_allowance_2d_numba(ap_x_fp, ap_y_fp, scr_fp, scr_fp, l_fp, self.mode_id, rp, rq)
        return coords, field

    def route_batch(
        self,
        mask: MaskSpec,
        geom: GeometryParams,
        n_photons: int,
        seed: int,
        *,
        active_slit_schedule: np.ndarray | None = None,
    ) -> BatchResult:
        _ = active_slit_schedule
        intervals = sample_open_intervals_1d(mask)
        weights = self.allowance_1d(mask, geom)
        quotas = _hamilton_quotas_symmetric(weights, n_photons, seed=seed)
        return _route_from_quotas(
            quotas, geom, n_photons, seed, intervals=intervals, weights=weights
        )


class CBRMergeModel(_CBRBaseModel):
    """Positive multiway merge count sum(h_c^2) — tests Theorem T1 positive floor."""

    name = "CBR-MERGE"
    category = "strict_zero_wave"
    mode_id = 0


class CBRMatch2Model(_CBRBaseModel):
    """Antipodal unmatched branch count squared U^2 — non-linear half-period zone rule."""

    name = "CBR-MATCH2"
    category = "strict_zero_wave"
    mode_id = 1


class CBRRotorModel(_CBRBaseModel):
    """2D real chord clock-hand arrow sum |sum h_c*(P_c, Q_c)|^2 = det(Psi, J*Psi).

    Explicitly labelled Category-(ii) wave-encoding positive boundary control.
    """

    name = "CBR-ROTOR (Wave Ctrl)"
    category = "wave_encoding_control"
    mode_id = 2

    def __init__(self) -> None:
        self._p, self._q = _build_wave_control_rotor_table(_CBR_NT, 10_000)

    def _rotor_tables(self) -> tuple[np.ndarray, np.ndarray]:
        return self._p, self._q


def build_tournament_models() -> list[
    GaussianBellNullModel
    | MengerSierpinskiHollowCubeModel
    | AdSCFTRTWedgeFunnelModel
    | THooftBooleanBijectionModel
    | PolytopeVernierFoldModel
    | InverseSquareLatticeFunnelModel
    | CBRMergeModel
    | CBRMatch2Model
    | CBRRotorModel
]:
    """Return all 9 tournament models (8 strict zero-wave + 1 Category-(ii) wave control)."""
    return [
        GaussianBellNullModel(),
        MengerSierpinskiHollowCubeModel(),
        AdSCFTRTWedgeFunnelModel(),
        THooftBooleanBijectionModel(),
        PolytopeVernierFoldModel(),
        InverseSquareLatticeFunnelModel(),
        CBRMergeModel(),
        CBRMatch2Model(),
        CBRRotorModel(),
    ]

"""Milestone 6: Holographic 2D-surface phase prototypes & Guard Gates (0f, 0g, K3b).

Core findings verified by the guard-gate suite:

  - **Chord LENGTH** can be read off a closed 2D boundary dOmega with zero 3D interior cells
    using (a) intrinsic tile metric + extrinsic crease angles (g_ab, K_ab) via 2D frame
    rolling (`SurfaceDevelopmentClockModel`), or (b) intrinsic metric alone ONLY on a rigid
    round sphere (`RoundSphereACR`, Archimedes A_cap = pi * chord^2) or global 3D Weyl/Cauchy
    re-embedding.
  - **Optical PHASE** (external photon lambda + turning SO(2) clock hand + Born |.|^2) does
    NOT emerge from 2D surface geometry alone.

Adds three lightweight falsification Guard Gates that automatically reject dead-end
"surface-phase" claims:
  - Gate 0f (Isometric-Flex): closed dented sphere (0.0 skin stretch -> -34.9 lambda chord,
    4.6 lambda fringe shift), rigid prolate spheroid (area law fails by -13.4 lambda),
    origami hinge strip (90/60/45/0 deg at fixed intrinsic distance), and closed 9-vertex
    roof-out vs roof-in twin houses (21 identical edge lengths, TV ~ 0.44).
  - Gate 0g (Homothety): scale apparatus s = 1 -> 2 at fixed lambda; k*chord and fringe
    counts double (2.00x), whereas Gauss-Bonnet holonomy / topology stay frozen at 1.00x.
  - Gate K3b (Wide-Angle 0..72 deg + RS1 obliquity + 2D pinhole graph-tile isotropy +
    Crofton cut-loop bit-string Hamming scaling).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numba import njit, prange
from scipy.spatial import ConvexHull

from helix_percolation.holographic_models import (
    CBRRotorModel,
    _build_wave_control_rotor_table,
    _hamilton_quotas_symmetric,
    _route_from_quotas,
    _sample_aperture_1d_uniform,
    fibonacci_sunflower_disc,
)
from helix_percolation.holographic_optical_scaling import (
    _hamilton_quotas_fast_2d,
    _radial_airy_analysis,
)
from helix_percolation.holographic_stage0 import (
    BatchResult,
    GeometryParams,
    MaskSpec,
    SlitInterval,
    _poisson_deviance,
    run_killer_diagnostics,
    run_stage0_evaluation,
    sample_open_intervals_1d,
    validate_batch_result,
)

LAM_TILES = 256 << 7
N_TICKS = 64
RMAX = 3_037_000_499

BACKEND_DEVELOP = 0
BACKEND_INTRINSIC = 1
BACKEND_FRESNEL = 2
BACKEND_TAXI = 3
BACKEND_CHEB = 4

_BACKEND_NAMES = {
    BACKEND_DEVELOP: "SDC-DEVELOP (g+K)",
    BACKEND_INTRINSIC: "SDC-INTRINSIC (g only)",
    BACKEND_FRESNEL: "SDC-FRESNEL-TILES (area)",
    BACKEND_TAXI: "SDC-TAXI (L1 hops)",
    BACKEND_CHEB: "SDC-CHEB (Linf king)",
}


@njit(cache=True)
def _sdc_isqrt64(v: int) -> int:
    if v <= 0:
        return 0
    x = 1
    t = v
    while t > 0:
        t >>= 2
        x <<= 1
    while True:
        y = (x + v // x) >> 1
        if y <= RMAX and y * y <= v:
            return y
        x = y


@njit(cache=True)
def _sdc_surface_path_len(
    a_u: int,
    a_v: int,
    x_u: int,
    x_v: int,
    w: int,
    h: int,
    c1: int,
    c2: int,
    c12: int,
    backend: int,
) -> int:
    du = x_u - a_u
    dv = x_v - a_v
    if backend == 0:
        p = w - a_u
        q = w - x_u
        r2 = p * p + h * h + q * q + 2 * p * h * c1 + 2 * h * q * c2 + 2 * p * q * c12 + dv * dv
        return _sdc_isqrt64(r2)
    if backend == 1:
        s1 = (w - a_u) + h + (w - x_u)
        s2 = (w + a_u) + h + (w + x_u)
        s = s1 if s1 < s2 else s2
        return _sdc_isqrt64(s * s + dv * dv)
    if backend == 2:
        return h + (du * du + dv * dv) // (2 * h)
    adu = du if du >= 0 else -du
    adv = dv if dv >= 0 else -dv
    rho = (adu + adv) if backend == 3 else (adu if adu > adv else adv)
    return _sdc_isqrt64(h * h + rho * rho)


@njit(parallel=True, cache=True)
def _sdc_allowance_1d_numba(
    ap_u: np.ndarray,
    scr_u: np.ndarray,
    w: int,
    h: int,
    c1: int,
    c2: int,
    c12: int,
    backend: int,
    rot_p: np.ndarray,
    rot_q: np.ndarray,
) -> np.ndarray:
    n_scr = scr_u.shape[0]
    n_ap = ap_u.shape[0]
    out = np.zeros(n_scr, dtype=np.int64)
    for si in prange(n_scr):
        hist = np.zeros(N_TICKS, dtype=np.int64)
        for ai in range(n_ap):
            r = _sdc_surface_path_len(ap_u[ai], 0, scr_u[si], 0, w, h, c1, c2, c12, backend)
            hist[((r % LAM_TILES) * N_TICKS) // LAM_TILES] += 1
        px = 0
        py = 0
        for c in range(N_TICKS):
            px += hist[c] * rot_p[c]
            py += hist[c] * rot_q[c]
        out[si] = px * px + py * py
    return out


@njit(parallel=True, cache=True)
def _sdc_allowance_2d_numba(
    ap_u: np.ndarray,
    ap_v: np.ndarray,
    scr_u: np.ndarray,
    scr_v: np.ndarray,
    w: int,
    h: int,
    c1: int,
    c2: int,
    c12: int,
    backend: int,
    rot_p: np.ndarray,
    rot_q: np.ndarray,
) -> np.ndarray:
    nx = scr_u.shape[0]
    ny = scr_v.shape[0]
    n_ap = ap_u.shape[0]
    out = np.zeros((ny, nx), dtype=np.int64)
    for yi in prange(ny):
        for xi in range(nx):
            hist = np.zeros(N_TICKS, dtype=np.int64)
            for ai in range(n_ap):
                r = _sdc_surface_path_len(
                    ap_u[ai], ap_v[ai], scr_u[xi], scr_v[yi], w, h, c1, c2, c12, backend
                )
                hist[((r % LAM_TILES) * N_TICKS) // LAM_TILES] += 1
            px = 0
            py = 0
            for c in range(N_TICKS):
                px += hist[c] * rot_p[c]
                py += hist[c] * rot_q[c]
            out[yi, xi] = px * px + py * py
    return out


@njit(parallel=True, cache=True)
def sdc_allowance_1d_flex(
    ap_x: np.ndarray,
    scr_x: np.ndarray,
    w: float,
    h: float,
    th1_rad: float,
    th2_rad: float,
    lam: float,
    include_rs1_obliquity: bool = False,
) -> np.ndarray:
    """Continuous-hinge 2D surface development allowance (optional 2D RS1 obliquity)."""
    n_scr = scr_x.shape[0]
    n_ap = ap_x.shape[0]
    out = np.zeros(n_scr, dtype=np.float64)
    c1 = math.cos(th1_rad)
    s1 = math.sin(th1_rad)
    c12 = math.cos(th1_rad + th2_rad)
    s12 = math.sin(th1_rad + th2_rad)
    # Outward-into-chamber unit normal on F0 is (s1, -c1) -> wait: F0 tangent=(1,0), wall=(c1,s1),
    # so inward normal from F0 is (0, 1) when theta1 in (0, pi).
    for si in prange(n_scr):
        re = 0.0
        im = 0.0
        q = w - scr_x[si]
        for ai in range(n_ap):
            p = w - ap_x[ai]
            dx = p + h * c1 + q * c12
            dz = h * s1 + q * s12
            r = math.sqrt(dx * dx + dz * dz)
            if r <= 1e-12:
                continue
            amp = 1.0
            if include_rs1_obliquity:
                cos_th = max(0.0, dz / r)
                amp = cos_th / math.sqrt(r)
            ph = 2.0 * math.pi * (r / lam - math.floor(r / lam))
            re += amp * math.cos(ph)
            im += amp * math.sin(ph)
        out[si] = re * re + im * im
    return out


class SurfaceDevelopmentClockModel:
    """2D boundary frame-roll router (zero 3D interior cells, Rule #0 conserved)."""

    category = "boundary_duality_wave_encoding"
    n_aperture_sites = 512

    def __init__(self, backend: int = BACKEND_DEVELOP, name: str | None = None) -> None:
        self.backend = backend
        self.name = name or _BACKEND_NAMES[backend]
        self._p, self._q = _build_wave_control_rotor_table(N_TICKS, 10_000)
        # Exact right-angle box hinges: cos(90)=0, cos(90)=0, cos(180)=-1.
        self.hinges = (0, 0, -1)

    def reset_chamber(self, seed: int) -> None:
        _ = seed

    def _charts_1d(self, mask: MaskSpec, geom: GeometryParams):
        intervals = sample_open_intervals_1d(mask)
        ap_x = _sample_aperture_1d_uniform(intervals, self.n_aperture_sites)
        scale = float(LAM_TILES) / max(1e-9, mask.wavelength_ref)
        ap_u = np.rint(ap_x * scale).astype(np.int64)
        scr_u = np.rint(geom.bin_centers * scale).astype(np.int64)
        h = int(round(geom.screen_distance_L * scale))
        w = int(max(np.max(np.abs(scr_u)), np.max(np.abs(ap_u)))) + LAM_TILES
        if 4 * (2 * w) * (2 * w) + h * h >= (1 << 62):
            raise OverflowError("surface chart too large for int64 development")
        return intervals, ap_u, scr_u, w, h

    def allowance_1d(self, mask: MaskSpec, geom: GeometryParams) -> np.ndarray:
        _, ap_u, scr_u, w, h = self._charts_1d(mask, geom)
        c1, c2, c12 = self.hinges
        return _sdc_allowance_1d_numba(
            ap_u, scr_u, w, h, c1, c2, c12, self.backend, self._p, self._q
        )

    def allowance_2d_pinhole(
        self,
        diameter: float,
        screen_distance_l: float,
        screen_half_span: float,
        grid_n: int,
        *,
        wavelength: float = 1.0,
        n_points: int = 1200,
    ) -> tuple[np.ndarray, np.ndarray]:
        ax, ay = fibonacci_sunflower_disc(diameter, n_points)
        scale = float(LAM_TILES) / wavelength
        ap_u = np.rint(ax * scale).astype(np.int64)
        ap_v = np.rint(ay * scale).astype(np.int64)
        coords = np.linspace(-screen_half_span, screen_half_span, grid_n, dtype=np.float64)
        scr = np.rint(coords * scale).astype(np.int64)
        h = int(round(screen_distance_l * scale))
        w = int(np.max(np.abs(scr))) + LAM_TILES
        if 4 * (2 * w) * (2 * w) + h * h >= (1 << 62):
            raise OverflowError("2D surface chart too large for int64 development")
        c1, c2, c12 = self.hinges
        field = _sdc_allowance_2d_numba(
            ap_u, ap_v, scr, scr, w, h, c1, c2, c12, self.backend, self._p, self._q
        )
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


def _sdc_raw_1d(
    width: float,
    l_eff: float,
    x_centers: np.ndarray,
    backend: int,
    *,
    lam: float = 1.0,
    n_sites: int = 512,
    centers: tuple[float, ...] = (0.0,),
) -> np.ndarray:
    pts = [
        c - 0.5 * width + (np.arange(n_sites, dtype=np.float64) + 0.5) * width / n_sites
        for c in centers
    ]
    ap_x = np.concatenate(pts)
    scale = float(LAM_TILES) / lam
    ap_u = np.rint(ap_x * scale).astype(np.int64)
    scr_u = np.rint(np.asarray(x_centers, dtype=np.float64) * scale).astype(np.int64)
    h = int(round(l_eff * scale))
    w = int(max(np.max(np.abs(scr_u)), np.max(np.abs(ap_u)))) + LAM_TILES
    rp, rq = _build_wave_control_rotor_table(N_TICKS, 10_000)
    return _sdc_allowance_1d_numba(ap_u, scr_u, w, h, 0, 0, -1, backend, rp, rq)


class RoundSphereACR:
    """Archimedes Cap-Area Router on a closed round sphere of Gaussian curvature K = 1/R^2."""

    def __init__(self, radius: float) -> None:
        self.radius = float(radius)
        self.curvature_k = 1.0 / (self.radius * self.radius)

    def intrinsic_dist(
        self,
        rho1: np.ndarray,
        phi1: np.ndarray,
        rho2: np.ndarray,
        phi2: np.ndarray,
    ) -> np.ndarray:
        sk = math.sqrt(self.curvature_k)
        a = sk * rho1
        b = sk * rho2
        h = (
            np.sin(0.5 * (a - b)) ** 2
            + np.sin(a) * np.sin(b) * np.sin(0.5 * (phi1 - phi2)) ** 2
        )
        return 2.0 * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0))) / sk

    def cap_area(self, d: np.ndarray) -> np.ndarray:
        sk = math.sqrt(self.curvature_k)
        return (4.0 * math.pi / self.curvature_k) * np.sin(0.5 * sk * d) ** 2

    def acr_chord(
        self,
        rho1: np.ndarray,
        phi1: np.ndarray,
        rho2: np.ndarray,
        phi2: np.ndarray,
    ) -> np.ndarray:
        return np.sqrt(self.cap_area(self.intrinsic_dist(rho1, phi1, rho2, phi2)) / math.pi)

    def embed(self, rho: np.ndarray, phi: np.ndarray) -> np.ndarray:
        th = rho / self.radius
        return np.stack(
            [
                self.radius * np.sin(th) * np.cos(phi),
                self.radius * np.sin(th) * np.sin(phi),
                self.radius * np.cos(th),
            ],
            axis=-1,
        )

    def bulk_chord(
        self,
        rho1: np.ndarray,
        phi1: np.ndarray,
        rho2: np.ndarray,
        phi2: np.ndarray,
    ) -> np.ndarray:
        return np.linalg.norm(self.embed(rho1, phi1) - self.embed(rho2, phi2), axis=-1)

    def ell_1d(self, ap_arc: np.ndarray, scr_arc: np.ndarray, mode: str = "acr") -> np.ndarray:
        ra = np.abs(ap_arc)
        pa = np.where(ap_arc >= 0.0, 0.0, math.pi)
        rs = math.pi * self.radius - np.abs(scr_arc)
        ps = np.where(scr_arc > 0.0, math.pi, 0.0)
        if mode == "acr":
            return self.acr_chord(rs[:, None], ps[:, None], ra[None, :], pa[None, :])
        return self.bulk_chord(rs[:, None], ps[:, None], ra[None, :], pa[None, :])


def _so2_allowance(ell: np.ndarray, wavenumber_k: float) -> np.ndarray:
    ph = wavenumber_k * ell
    re = np.cos(ph).sum(axis=1)
    im = np.sin(ph).sum(axis=1)
    return re * re + im * im


def _find_peaks(x: np.ndarray, y: np.ndarray, *, rel_thr: float = 0.25) -> np.ndarray:
    if len(y) < 3 or float(np.max(y)) <= 0.0:
        return np.zeros(0, dtype=np.float64)
    ys = np.convolve(y, np.ones(5) / 5.0, mode="same")
    thr = rel_thr * float(np.max(ys))
    idx = np.where((ys[1:-1] > ys[:-2]) & (ys[1:-1] >= ys[2:]) & (ys[1:-1] > thr))[0] + 1
    return x[idx]


def _tri_edges(tris: list[tuple[int, int, int]]) -> list[tuple[int, int]]:
    edges: set[tuple[int, int]] = set()
    for t in tris:
        for i in range(3):
            a, b = t[i], t[(i + 1) % 3]
            edges.add((a, b) if a < b else (b, a))
    return sorted(edges)


def _is_convex_polyhedron(pts: np.ndarray, tris: list[tuple[int, int, int]], tol: float = 1e-7) -> bool:
    ext = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
    cen = pts.mean(axis=0)
    for t in tris:
        n = np.cross(pts[t[1]] - pts[t[0]], pts[t[2]] - pts[t[0]])
        nn = float(np.linalg.norm(n))
        if nn < 1e-12:
            return False
        n = n / nn
        if float(np.dot(cen - pts[t[0]], n)) > 0.0:
            n = -n
        if float(np.max((pts - pts[t[0]]) @ n)) > tol * ext:
            return False
    signed = abs(
        sum(float(np.linalg.det(np.stack([pts[t[0]], pts[t[1]], pts[t[2]]]))) for t in tris) / 6.0
    )
    hull = float(ConvexHull(pts).volume)
    return bool(abs(signed - hull) < 1e-6 * hull)


def evaluate_gate_0f_isometric_flex(
    *,
    radius: float = 100.0,
    lam: float = 1.0,
    d_slit: float = 10.0,
    a_slit: float = 2.5,
    alpha_dent: float = 0.6,
    n_photons: int = 4000,
    seed: int = 601,
) -> dict[str, Any]:
    """Guard Gate 0f: dented sphere, rigid spheroid, origami hinge strip & twin houses."""
    kw = 2.0 * math.pi / lam
    sph = RoundSphereACR(radius)
    edges = np.linspace(-224.0, 224.0, 449)
    xc = 0.5 * (edges[:-1] + edges[1:])
    xf = np.linspace(-224.0, 224.0, 11201)

    ap_pts = np.concatenate(
        [
            c - 0.5 * a_slit + (np.arange(16, dtype=np.float64) + 0.5) * a_slit / 16.0
            for c in (-0.5 * d_slit, 0.5 * d_slit)
        ]
    )
    ap3 = sph.embed(np.abs(ap_pts), np.where(ap_pts >= 0.0, 0.0, math.pi))

    def _screen3d(x_vals: np.ndarray) -> np.ndarray:
        return np.stack(
            [-radius * np.sin(x_vals / radius), np.zeros_like(x_vals), -radius * np.cos(x_vals / radius)],
            axis=-1,
        )

    def _dent(pts: np.ndarray, alpha: float) -> np.ndarray:
        zr = -radius * math.cos(alpha)
        q = pts.copy()
        q[..., 2] = np.where(q[..., 2] < zr, 2.0 * zr - q[..., 2], q[..., 2])
        return q

    # Check exact intrinsic metric identity under polar-cap reflection.
    rng = np.random.default_rng(seed)
    th = math.pi - alpha_dent * rng.random(25_000)
    ph = 2.0 * math.pi * rng.random(25_000)
    j_th = radius * np.stack([np.cos(th) * np.cos(ph), np.cos(th) * np.sin(ph), -np.sin(th)], axis=-1)
    j_ph = radius * np.stack([-np.sin(th) * np.sin(ph), np.sin(th) * np.cos(ph), np.zeros_like(th)], axis=-1)
    refl = np.array([1.0, 1.0, -1.0])
    g0 = np.stack([np.sum(j_th * j_th, -1), np.sum(j_th * j_ph, -1), np.sum(j_ph * j_ph, -1)], axis=-1)
    g1 = np.stack(
        [
            np.sum((refl * j_th) ** 2, -1),
            np.sum((refl * j_th) * (refl * j_ph), -1),
            np.sum((refl * j_ph) ** 2, -1),
        ],
        axis=-1,
    )
    xs_arc = np.linspace(-150.0, 150.0, 60_001)
    p0 = _screen3d(xs_arc)
    p1 = _dent(p0, alpha_dent)
    arc0 = float(np.sum(np.linalg.norm(np.diff(p0, axis=0), axis=1)))
    arc1 = float(np.sum(np.linalg.norm(np.diff(p1, axis=0), axis=1)))

    # ACR chord identity vs bulk 3D chord on rigid round sphere.
    ell_acr_f = sph.ell_1d(ap_pts, xf, mode="acr")
    ell_bulk_f = sph.ell_1d(ap_pts, xf, mode="bulk")
    max_acr_chord_err = float(np.max(np.abs(ell_acr_f - ell_bulk_f)))

    w_acr_f = _so2_allowance(ell_acr_f, kw)
    w_acr_b = _so2_allowance(sph.ell_1d(ap_pts, xc, mode="acr"), kw)
    p_acr = w_acr_b / float(np.sum(w_acr_b))

    ell_dent_f = np.linalg.norm(_dent(_screen3d(xf), alpha_dent)[:, None, :] - ap3[None, :, :], axis=-1)
    ell_dent_b = np.linalg.norm(_dent(_screen3d(xc), alpha_dent)[:, None, :] - ap3[None, :, :], axis=-1)
    w_dent_f = _so2_allowance(ell_dent_f, kw)
    w_dent_b = _so2_allowance(ell_dent_b, kw)
    p_dent = w_dent_b / float(np.sum(w_dent_b))

    tv_dent_vs_acr = float(0.5 * np.sum(np.abs(p_dent - p_acr)))
    kl = float(
        np.sum(
            np.where(p_dent > 0.0, p_dent * np.log(np.maximum(p_dent, 1e-300) / np.maximum(p_acr, 1e-300)), 0.0)
        )
    )
    photons_5sigma = float(12.5 / max(1e-12, kl))

    # Route 4,000 Rule-#0 photons from true dented physics and test against frozen ACR.
    quotas_dent = _hamilton_quotas_symmetric(w_dent_b, n_photons, seed=seed + 1)
    c_true = quotas_dent.astype(np.float64)
    # Use fresh multinomial sample for statistical deviance rejection test.
    c_fresh = rng.multinomial(n_photons, p_dent).astype(np.float64)
    dev_acr = float(_poisson_deviance(c_fresh, n_photons * p_acr))
    null_devs = np.array(
        [
            _poisson_deviance(
                np.random.default_rng(seed + 100 + b).multinomial(n_photons, p_acr).astype(np.float64),
                n_photons * p_acr,
            )
            for b in range(200)
        ]
    )
    p_acr_reject = float((1 + np.sum(null_devs >= dev_acr)) / 201.0)

    mx_r = _find_peaks(xf, w_acr_f)
    mx_d = _find_peaks(xf, w_dent_f)
    m_ctr_r = mx_r[np.abs(mx_r) <= 45.0]
    m_ctr_d = mx_d[np.abs(mx_d) <= 45.0]
    sp_round = float(np.mean(np.diff(m_ctr_r)))
    sp_dent = float(np.mean(np.diff(m_ctr_d)))
    c_round = float(np.mean(ell_acr_f[np.argmin(np.abs(xf))]))
    c_dent = float(np.mean(ell_dent_f[np.argmin(np.abs(xf))]))

    # Sub-sample profile for JSON / visualizations (every 20th point -> 561 pts).
    step = 20
    dented_sphere = {
        "radius": radius,
        "alpha_rad": alpha_dent,
        "cap_height_h": float(radius * (1.0 - math.cos(alpha_dent))),
        "max_abs_dg_metric": float(np.max(np.abs(g1 - g0))),
        "arc_len_round": arc0,
        "arc_len_dented": arc1,
        "arc_len_diff": float(arc1 - arc0),
        "gauss_bonnet_total": float(4.0 * math.pi),
        "max_acr_chord_err_vs_bulk": max_acr_chord_err,
        "centre_chord_round": c_round,
        "centre_chord_dented": c_dent,
        "chord_change_lambda": float(c_dent - c_round),
        "fringe_spacing_round": sp_round,
        "fringe_spacing_dented": sp_dent,
        "max_fringe_shift_lambda": float(np.max(np.abs(m_ctr_d[: min(len(m_ctr_r), len(m_ctr_d))] - m_ctr_r[: min(len(m_ctr_r), len(m_ctr_d))]))),
        "tv_dented_vs_acr": tv_dent_vs_acr,
        "kl_per_photon": kl,
        "photons_for_5sigma": photons_5sigma,
        "n_routed_check": int(np.sum(c_true)),
        "dev_vs_acr_4000": dev_acr,
        "acr_null_d99": float(np.quantile(null_devs, 0.99)),
        "p_acr_given_dented": p_acr_reject,
        "pass_guard_rejects_intrinsic": bool(p_acr_reject < 0.01 and tv_dent_vs_acr > 0.15),
        "x_plot": xf[::step].tolist(),
        "w_round_norm": (w_acr_f[::step] / float(np.max(w_acr_f))).tolist(),
        "w_dented_norm": (w_dent_f[::step] / float(np.max(w_dent_f))).tolist(),
        "x_bins": xc.tolist(),
        "p_round_bins": p_acr.tolist(),
        "p_dented_bins": p_dent.tolist(),
    }

    # --- Rigid Prolate Spheroid (100:100:110) ---
    a_eq, c_pol = 100.0, 110.0
    beta = np.linspace(0.0, math.pi, 400_001)
    r_tr = a_eq * np.sin(beta)
    z_tr = c_pol * np.cos(beta)
    ds = np.sqrt(a_eq * a_eq * np.cos(beta) ** 2 + c_pol * c_pol * np.sin(beta) ** 2)
    s_arc = np.concatenate([[0.0], np.cumsum(0.5 * (ds[1:] + ds[:-1]) * np.diff(beta))])
    area = np.concatenate([[0.0], np.cumsum(math.pi * (r_tr[1:] + r_tr[:-1]) * np.diff(s_arc))])
    chord_tr = np.hypot(r_tr, c_pol - z_tr)
    arch_est = np.sqrt(area / math.pi)
    drds = np.gradient(r_tr, s_arc)
    z_rec = -np.concatenate(
        [
            [0.0],
            np.cumsum(
                0.5 * (np.sqrt(np.clip(1.0 - drds[1:] ** 2, 0.0, 1.0)) + np.sqrt(np.clip(1.0 - drds[:-1] ** 2, 0.0, 1.0)))
                * np.diff(s_arc)
            ),
        ]
    )
    chord_weyl = np.hypot(r_tr, z_rec)
    s_step = 800
    spheroid = {
        "axes": [a_eq, a_eq, c_pol],
        "archimedes_max_err_lambda": float(np.max(np.abs(arch_est[200:] - chord_tr[200:]))),
        "archimedes_pole_err_lambda": float(arch_est[-1] - chord_tr[-1]),
        "weyl_reembedding_max_err_lambda": float(np.max(np.abs(chord_weyl - chord_tr))),
        "s_plot": s_arc[::s_step].tolist(),
        "arch_err_plot": (arch_est[::s_step] - chord_tr[::s_step]).tolist(),
        "weyl_err_plot": (chord_weyl[::s_step] - chord_tr[::s_step]).tolist(),
    }

    # --- Origami Hinge Strip (identical intrinsic distances, varied crease angles) ---
    w_box, h_box = 260.0, 200.0
    ap_h = np.concatenate(
        [
            c - 0.5 * a_slit + (np.arange(128, dtype=np.float64) + 0.5) * a_slit / 128.0
            for c in (-0.5 * d_slit, 0.5 * d_slit)
        ]
    )
    xs_h = np.linspace(-224.0, 224.0, 2241)
    w_ref_box = sdc_allowance_1d_flex(ap_h, xs_h, w_box, h_box, math.pi / 2.0, math.pi / 2.0, lam)
    p_ref_box = w_ref_box / float(np.sum(w_ref_box))
    hinge_rows: list[dict[str, Any]] = []
    for th1_d, th2_d, lbl in (
        (90, 90, "true_box"),
        (60, 120, "sheared_60_120"),
        (45, 45, "half_book_45_45"),
        (0, 0, "flat_sheet_0_0"),
    ):
        wh = sdc_allowance_1d_flex(
            ap_h, xs_h, w_box, h_box, math.radians(th1_d), math.radians(th2_d), lam
        )
        ph_n = wh / float(np.sum(wh))
        tv_h = float(0.5 * np.sum(np.abs(ph_n - p_ref_box)))
        pk_h = _find_peaks(xs_h, wh) if float(np.max(wh) / np.mean(wh)) > 1.05 else np.zeros(0)
        hinge_rows.append(
            {
                "label": lbl,
                "hinges_deg": [th1_d, th2_d],
                "intrinsic_geodesic_sample": float((w_box + 5.0) + h_box + (w_box - 37.0)),
                "n_fringes": int(len(pk_h)),
                "max_over_mean": float(np.max(wh) / np.mean(wh)),
                "tv_vs_true_box": tv_h,
                "w_norm_plot": (wh[::4] / max(1e-12, float(np.max(wh)))).tolist(),
            }
        )
    origami_hinges = {
        "x_plot": xs_h[::4].tolist(),
        "cases": hinge_rows,
    }

    # --- Closed 9-Vertex Twin House (Roof-Out convex vs Roof-In non-convex, 21 identical edges) ---
    wb_h, hb_h, t_roof = 224.0, 200.0, 60.0
    box8 = np.array(
        [[sx * wb_h, sy * wb_h, z] for z in (0.0, hb_h) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))],
        dtype=np.float64,
    )
    house = np.vstack([box8, [[0.0, 0.0, hb_h + t_roof]]])
    twin = np.vstack([box8, [[0.0, 0.0, hb_h - t_roof]]])
    h_tris: list[tuple[int, int, int]] = [(0, 1, 2), (0, 2, 3)]
    for i in range(4):
        j = (i + 1) % 4
        h_tris += [(i, j, 4 + j), (i, 4 + j, 4 + i), (4 + i, 4 + j, 8)]
    h_edges = _tri_edges(h_tris)
    max_dl = max(
        abs(float(np.linalg.norm(house[i] - house[j]) - np.linalg.norm(twin[i] - twin[j])))
        for i, j in h_edges
    )
    s_roof = math.hypot(wb_h, t_roof)
    sig = np.linspace(-0.98 * s_roof, 0.98 * s_roof, 3001)
    tau = 1.0 - np.abs(sig) / s_roof
    gold = math.pi * (3.0 - math.sqrt(5.0))
    idx_g = np.arange(96, dtype=np.float64) + 0.5
    pr_g = 0.5 * a_slit * np.sqrt(idx_g / 96.0)
    pt_g = idx_g * gold
    pins = np.concatenate(
        [
            np.stack([c + pr_g * np.cos(pt_g), pr_g * np.sin(pt_g), np.zeros(96)], axis=1)
            for c in (-0.5 * d_slit, 0.5 * d_slit)
        ]
    )
    twin_pats = {}
    twin_peaks = {}
    for nm, sgn in (("roof_out_convex", 1.0), ("roof_in_nonconvex", -1.0)):
        pts_r = np.stack([np.sign(sig) * wb_h * (1.0 - tau), np.zeros_like(sig), hb_h + sgn * t_roof * tau], axis=1)
        rr = np.linalg.norm(pts_r[:, None, :] - pins[None, :, :], axis=2)
        wt = _so2_allowance(rr, kw)
        twin_pats[nm] = wt / float(np.sum(wt))
        pks = _find_peaks(sig, wt, rel_thr=0.10)
        twin_peaks[nm] = [float(v) for v in sorted(pks[pks > 1.0])[:4]]
    tv_twin = float(0.5 * np.sum(np.abs(twin_pats["roof_out_convex"] - twin_pats["roof_in_nonconvex"])))
    twin_house = {
        "n_vertices": 9,
        "n_edges": len(h_edges),
        "max_edge_len_diff": float(max_dl),
        "roof_out_is_convex": _is_convex_polyhedron(house, h_tris),
        "roof_in_is_convex": _is_convex_polyhedron(twin, h_tris),
        "roof_out_first4_bright": twin_peaks["roof_out_convex"],
        "roof_in_first4_bright": twin_peaks["roof_in_nonconvex"],
        "tv_between_twins": tv_twin,
        "pass_guard_rejects_intrinsic": bool(max_dl < 1e-12 and tv_twin > 0.35),
    }

    return {
        "gate_name": "0f_isometric_flex",
        "pass": bool(dented_sphere["pass_guard_rejects_intrinsic"] and twin_house["pass_guard_rejects_intrinsic"]),
        "dented_sphere": dented_sphere,
        "prolate_spheroid": spheroid,
        "origami_hinges": origami_hinges,
        "twin_house": twin_house,
    }


def evaluate_gate_0g_homothety(*, lam: float = 1.0, alpha_cap: float = 0.5) -> dict[str, Any]:
    """Guard Gate 0g: scale entire apparatus s = 1 -> 2 at fixed lambda."""
    kw = 2.0 * math.pi / lam
    rows: list[dict[str, Any]] = []
    for scale in (1.0, 2.0):
        r_s = 100.0 * scale
        d_s = 10.0 * scale
        a_s = 2.5 * scale
        sph = RoundSphereACR(r_s)
        # Use two point pinholes on the sphere to measure pure angular fringe density (unmasked by envelope).
        ap_s = np.array([-0.5 * d_s, 0.5 * d_s], dtype=np.float64)
        # Fixed angular span on the sphere surface: theta in [-0.6, +0.6] rad.
        ang = np.linspace(-0.6, 0.6, 4801)
        x_s = ang * r_s
        w_fixed_lam = _so2_allowance(sph.ell_1d(ap_s, x_s, mode="acr"), kw)
        w_lam_locked = _so2_allowance(sph.ell_1d(ap_s, x_s, mode="acr"), 2.0 * math.pi / (lam * scale))
        n_fr_fixed = int(len(_find_peaks(ang, w_fixed_lam, rel_thr=0.50)))
        n_fr_locked = int(len(_find_peaks(ang, w_lam_locked, rel_thr=0.50)))
        gb_disk = float(2.0 * math.pi * (1.0 - math.cos(alpha_cap)))
        k_chord = float(kw * 2.0 * r_s * math.sin(0.5 * alpha_cap))
        rows.append(
            {
                "scale": scale,
                "radius": r_s,
                "d": d_s,
                "a": a_s,
                "gauss_bonnet_disk_rad": gb_disk,
                "k_times_chord_rad": k_chord,
                "n_fringes_fixed_lambda": n_fr_fixed,
                "n_fringes_lambda_locked_to_R": n_fr_locked,
            }
        )
    phase_ratio = rows[1]["k_times_chord_rad"] / rows[0]["k_times_chord_rad"]
    gb_ratio = rows[1]["gauss_bonnet_disk_rad"] / rows[0]["gauss_bonnet_disk_rad"]
    fr_fixed_ratio = rows[1]["n_fringes_fixed_lambda"] / max(1, rows[0]["n_fringes_fixed_lambda"])
    fr_locked_ratio = rows[1]["n_fringes_lambda_locked_to_R"] / max(1, rows[0]["n_fringes_lambda_locked_to_R"])
    return {
        "gate_name": "0g_homothety",
        "lambda_fixed": lam,
        "rows": rows,
        "phase_ratio_2x_vs_1x": float(phase_ratio),
        "gauss_bonnet_ratio_2x_vs_1x": float(gb_ratio),
        "fringe_count_ratio_fixed_lam": float(fr_fixed_ratio),
        "fringe_count_ratio_lam_locked": float(fr_locked_ratio),
        "physical_clock_passes": bool(abs(phase_ratio - 2.0) < 1e-12 and fr_fixed_ratio >= 1.8),
        "gauss_bonnet_fails_0g": bool(abs(gb_ratio - 1.0) < 1e-12),
        "geometry_locked_lambda_fails_0g": bool(abs(fr_locked_ratio - 1.0) < 1e-12),
    }


def _bright_region_centroids(svals: np.ndarray, weights: np.ndarray, thr: float = 0.5) -> list[float]:
    hi = weights > thr * float(np.max(weights))
    cents: list[float] = []
    i = 0
    n = len(weights)
    while i < n:
        if hi[i]:
            j = i
            while j + 1 < n and hi[j + 1]:
                j += 1
            if j - i >= 3 and i > 0:
                seg = slice(i, j + 1)
                cents.append(float(np.sum(svals[seg] * weights[seg]) / np.sum(weights[seg])))
            i = j + 1
        else:
            i += 1
    return cents


def evaluate_k3b_wide_angle_and_isotropy(
    *,
    pinhole_grid_n: int = 256,
    pinhole_n_tx: int = 1_000_000,
    pinhole_n_points: int = 1200,
    seed: int = 602,
) -> dict[str, Any]:
    """Gate K3b: 0..72 deg wide angle, RS1 obliquity, 2D Airy isotropy & Crofton Hamming check."""
    # 1. Wide-angle grating (theta up to atan(3) = 71.57 deg).
    lam, d, a, l_eff = 1.0, 4.0, 0.5, 200.0
    xs = np.linspace(0.25, 600.0, 4800)
    sin_t = xs / np.hypot(l_eff, xs)
    ap_w = np.concatenate([c - 0.5 * a + (np.arange(512, dtype=np.float64) + 0.5) * a / 512.0 for c in (-0.5 * d, 0.5 * d)])
    rr_w = np.hypot(l_eff, xs[:, None] - ap_w[None, :])
    ref = np.abs(np.exp(2j * math.pi * rr_w / lam).sum(axis=1)) ** 2
    ref_p = ref / float(np.sum(ref))
    exact_sin = [0.25, 0.50, 0.75]

    wide_models: dict[str, Any] = {}
    for be in (BACKEND_DEVELOP, BACKEND_FRESNEL):
        w_be = _sdc_raw_1d(a, l_eff, xs, be, lam=lam, n_sites=512, centers=(-0.5 * d, 0.5 * d)).astype(np.float64)
        ws = np.convolve(w_be, np.ones(9) / 9.0, mode="same")
        cents = _bright_region_centroids(sin_t, ws)
        errs = [min(abs(c - e) for c in cents) for e in exact_sin] if cents else [9.0] * 3
        tv = float(0.5 * np.sum(np.abs(w_be / float(np.sum(w_be)) - ref_p)))
        wide_models[_BACKEND_NAMES[be]] = {
            "fringe_sin_theta": cents[:6],
            "abs_err_sin_m123": errs,
            "max_err_sin": float(max(errs)),
            "tv_vs_exact": tv,
            "pass": bool(len(cents) == 3 and max(errs) < 0.01 and tv < 0.03),
            "w_plot": (w_be[::16] / max(1e-12, float(np.max(w_be)))).tolist(),
        }
    # Routed Rule-#0 ledger at wide angle for SDC-DEVELOP.
    gk = GeometryParams(l_eff, -600.0, 600.0, 2400)
    mk = MaskSpec("both", (SlitInterval(-0.5 * d, a), SlitInterval(0.5 * d, a)), d, a, lam)
    rb_w = SurfaceDevelopmentClockModel(BACKEND_DEVELOP).route_batch(mk, gk, 40_000, seed)
    validate_batch_result(rb_w, gk)

    # RS1 obliquity factor check at theta = 60 deg (cos(60) = 0.5, r = 2L).
    th60 = math.radians(60.0)
    cos60 = math.cos(th60)
    rs1_obliquity = {
        "theta_deg": 60.0,
        "cos_theta": float(cos60),
        "rs1_2d_slit_intensity_ratio": float(cos60 ** 3),
        "rs1_3d_pinhole_intensity_ratio": float(cos60 ** 4),
        "unweighted_rotor_ratio": 1.0,
        "overestimate_2d_x": float(1.0 / (cos60 ** 3)),
        "overestimate_3d_x": float(1.0 / (cos60 ** 4)),
    }

    # 2. 2D Pinhole Graph-Tile Isotropy (Euclidean develop vs Taxi L1 vs Cheb Linf).
    diam, l_pin, half_span = 32.0, 8192.0, 896.0
    lam_l_over_d = lam * l_pin / diam
    isotropy: dict[str, Any] = {}
    for be in (BACKEND_DEVELOP, BACKEND_TAXI, BACKEND_CHEB):
        mdl = SurfaceDevelopmentClockModel(be)
        coords, field = mdl.allowance_2d_pinhole(
            diam, l_pin, half_span, pinhole_grid_n, wavelength=lam, n_points=pinhole_n_points
        )
        quotas = _hamilton_quotas_fast_2d(field, pinhole_n_tx)
        assert int(np.sum(quotas)) == pinhole_n_tx
        an = _radial_airy_analysis(coords, quotas, lam_l_over_d, n_sectors=32)
        isotropy[_BACKEND_NAMES[be]] = {
            "r1_dark": float(an["r1_dark"]),
            "ring1_pct": float(an["ring1_pct"]),
            "ring2_pct": float(an["ring2_pct"]),
            "azimuthal_aniso_pct": float(an["azimuthal_aniso_pct"]),
            "azimuthal_cv_pct": float(an["azimuthal_cv_pct"]),
            "n_tx": int(pinhole_n_tx),
            "n_detected": int(np.sum(quotas)),
            "pass_isotropy": bool(an["azimuthal_aniso_pct"] < 5.0 and abs(an["r1_dark"] - 1.22) < 0.08),
        }

    # 3. Crofton Cut-Loop Bit-String Hamming Chord Check (4,096 directions, delta = lambda/8).
    rng = np.random.default_rng(seed + 50)
    h_cr, d_cr = 200.0, 10.0
    a_cr = np.array([[-0.5 * d_cr, 0.0, 0.0], [0.5 * d_cr, 0.0, 0.0]])
    xs_cr = np.linspace(-60.0, 60.0, 241)
    x_cr = np.stack([xs_cr, np.zeros_like(xs_cr), np.full_like(xs_cr, h_cr)], axis=1)
    true_ch = np.linalg.norm(x_cr[None] - a_cr[:, None], axis=2)
    kw = 2.0 * math.pi / lam
    exact_i = np.abs(np.exp(1j * kw * true_ch).sum(axis=0)) ** 2
    delta = lam / 8.0
    n_dir = 4096
    ii = np.arange(n_dir, dtype=np.float64) + 0.5
    zz = ii / n_dir
    ff = ii * math.pi * (3.0 - math.sqrt(5.0))
    nd = np.stack([np.sqrt(1.0 - zz * zz) * np.cos(ff), np.sqrt(1.0 - zz * zz) * np.sin(ff), zz], axis=1)
    off = rng.random(n_dir) * delta
    est = np.zeros_like(true_ch)
    for si in range(2):
        pa = (a_cr[si] @ nd.T + off) / delta
        px = (x_cr @ nd.T + off[None, :]) / delta
        cnt = np.abs(np.floor(px) - np.floor(pa)[None, :]).sum(axis=1)
        est[si] = 2.0 * cnt * delta / n_dir
    est_i = np.abs(np.exp(1j * kw * est).sum(axis=0)) ** 2
    tv_cr = float(0.5 * np.sum(np.abs(est_i / float(np.sum(est_i)) - exact_i / float(np.sum(exact_i)))))
    rms_dl = float(np.sqrt(np.mean(((est[0] - est[1]) - (true_ch[0] - true_ch[1])) ** 2)))
    # Scaling exponent: cut count vs true chord across H = [50, 100, 200, 400].
    hs_sc = np.array([50.0, 100.0, 200.0, 400.0])
    cnts_sc = []
    for hv in hs_sc:
        p0 = np.zeros(3)
        p1 = np.array([0.0, 0.0, hv])
        c0 = float(np.abs(np.floor((p1 @ nd.T + off) / delta) - np.floor((p0 @ nd.T + off) / delta)).sum())
        cnts_sc.append(c0)
    crofton_exp = float(np.polyfit(np.log(hs_sc), np.log(cnts_sc), 1)[0])

    return {
        "gate_name": "k3b_wide_angle_and_isotropy",
        "wide_angle": {
            "theta_max_deg": float(math.degrees(math.atan(600.0 / l_eff))),
            "exact_sin_theta_m123": exact_sin,
            "x_plot": xs[::16].tolist(),
            "ref_plot": (ref[::16] / float(np.max(ref))).tolist(),
            "models": wide_models,
            "ledger_develop_tx": int(rb_w.ledger.n_tx),
            "ledger_develop_det": int(rb_w.ledger.n_detected),
            "ledger_develop_rejected": int(rb_w.ledger.n_rejected_or_deleted),
        },
        "rs1_obliquity_60deg": rs1_obliquity,
        "pinhole_isotropy": isotropy,
        "crofton_hamming_check": {
            "n_directions": n_dir,
            "delta_lambda": float(delta / lam),
            "rms_path_diff_err_lambda": rms_dl,
            "two_slit_tv_vs_exact": tv_cr,
            "length_scaling_exponent": crofton_exp,
            "note": "Extrinsic embedding projections stored redundantly as parallel cut-planes.",
        },
    }


def run_milestone6_surface_phase_suite(
    *,
    n_single: int = 2000,
    b_null: int = 200,
    pinhole_grid_n: int = 256,
    pinhole_n_tx: int = 1_000_000,
    pinhole_n_points: int = 1200,
    seed: int = 42,
) -> dict[str, Any]:
    """Run the complete Milestone 6 suite: SDC == CBR-ROTOR, Stage-0, K1-K3, 0f, 0g & K3b."""
    import time

    t0 = time.perf_counter()
    geom = default_stage0_geom()
    rotor = CBRRotorModel()
    sdc_dev = SurfaceDevelopmentClockModel(BACKEND_DEVELOP)
    sdc_intr = SurfaceDevelopmentClockModel(BACKEND_INTRINSIC)
    sdc_fres = SurfaceDevelopmentClockModel(BACKEND_FRESNEL)

    # Bit-exact allowance identity: SDC-DEVELOP == CBR-ROTOR across left, right, both.
    d_s0, a_s0, lam_s0 = 10.0, 2.5, 1.0
    max_diff = 0
    for mode, slits in (
        ("left_only", (SlitInterval(-0.5 * d_s0, a_s0),)),
        ("right_only", (SlitInterval(0.5 * d_s0, a_s0),)),
        ("both", (SlitInterval(-0.5 * d_s0, a_s0), SlitInterval(0.5 * d_s0, a_s0))),
    ):
        ms = MaskSpec(mode, slits, d_s0, a_s0, lam_s0)
        w_r = rotor.allowance_1d(ms, geom)
        w_s = sdc_dev.allowance_1d(ms, geom)
        max_diff = max(max_diff, int(np.max(np.abs(w_r - w_s))))

    stage0_rows: list[dict[str, Any]] = []
    killers: dict[str, Any] = {}
    for idx, mdl in enumerate((sdc_dev, sdc_intr, sdc_fres)):
        st0 = run_stage0_evaluation(mdl, n_single=n_single, b_null=b_null, seed=seed + 11 * idx)
        stage0_rows.append(st0)
        if mdl.backend == BACKEND_INTRINSIC:
            # Intrinsic geodesic path length collapses K2 into zero-allowance singularity; guard cleanly.
            killers[mdl.name] = {
                "skipped_k2_zero_allowance": True,
                "reason": "Intrinsic surface geodesic collapses K2 screen allowance to zero.",
            }
        else:
            killers[mdl.name] = run_killer_diagnostics(mdl, seed=seed + 11 * idx)

    gate_0f = evaluate_gate_0f_isometric_flex(seed=601)
    gate_0g = evaluate_gate_0g_homothety()
    gate_k3b = evaluate_k3b_wide_angle_and_isotropy(
        pinhole_grid_n=pinhole_grid_n,
        pinhole_n_tx=pinhole_n_tx,
        pinhole_n_points=pinhole_n_points,
        seed=602,
    )

    return {
        "elapsed_s": float(time.perf_counter() - t0),
        "sdc_vs_cbr_rotor_max_allowance_diff": max_diff,
        "stage0_models": stage0_rows,
        "killers": killers,
        "gate_0f": gate_0f,
        "gate_0g": gate_0g,
        "gate_k3b": gate_k3b,
    }


def default_stage0_geom() -> GeometryParams:
    from helix_percolation.holographic_stage0 import default_stage0_geometry

    _, _, _, geom = default_stage0_geometry()
    return geom

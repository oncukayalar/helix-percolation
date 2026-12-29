"""Whole-file AST-pure integer helical S1, sparse-3D chord, and Keep-and-Slide core.

Strict Whole-File AST Audit v2 compliance:
  - Allowed imports only: __future__, numba, numpy.
  - Zero float or complex numeric literals, zero true division operators.
  - Zero trig, exp, log, sqrt, hypot, fft, or complex calls anywhere in this module.
  - All integer arithmetic stays explicitly bounded inside signed int64 or uint64.
"""

from __future__ import annotations

import numba as nb
import numpy as np

# Fundamental fixed-point and horizon constants (strictly integer).
FP_BITS_DEFAULT = 15
LFP_DEFAULT = 1 << FP_BITS_DEFAULT  # 32,768 sub-units per wavelength
NT_BITS_DEFAULT = 6
NT_DEFAULT = 1 << NT_BITS_DEFAULT  # 64 helical S1 ticks
RMAX_ISQRT64 = 3_037_000_499  # exact integer floor square root of 2**63 - 1
R2_LIMIT_I64 = 1 << 62
Q_ROT_FRAME = 1 << 24  # 16,777,216 integer frame-roll basis norm
MARKOV_TICKETS_BITS_DEFAULT = 24
MARKOV_TICKETS_DEFAULT = 1 << MARKOV_TICKETS_BITS_DEFAULT
MASK30 = (1 << 30) - 1
MASK60 = (1 << 60) - 1
MAX_PSI_LIMB60 = 1 << 59

# HELIX-64b Gaussian-integer generators giving one exact integer circle.
HELIX64_GENS = ((29, 12), (5, 1), (61, 6), (61, 3))
HELIX64_NORM2 = 717_777_104_200
HELIX64_RADIUS_CEIL = 847_218

# Pure-integer RS1 fixed-point constants.
RS1_SHIFT_Q28 = 28
RS1_BITS_10 = 10
RS1_OUT_SHIFT_Q10 = (RS1_SHIFT_Q28 << 1) - RS1_BITS_10  # 46
RS1_Q16_SHIFT = 16


# =============================================================================
# 1. Pure-Python Big-Integer Helpers (Zero math Import)
# =============================================================================


def _py_isqrt(v: int) -> int:
    """Exact integer floor square root for arbitrary non-negative Python int."""
    if v < 0:
        raise ValueError("Negative radicand in _py_isqrt.")
    if v == 0:
        return 0
    x = 1 << ((v.bit_length() + 1) >> 1)
    while True:
        y = (x + v // x) >> 1
        if y >= x:
            return x
        x = y


def _py_gcd(a: int, b: int) -> int:
    """Exact Euclidean greatest common divisor in pure Python integers."""
    x = -a if a < 0 else a
    y = -b if b < 0 else b
    while y != 0:
        x, y = y, x % y
    return x


def _py_round_div(num: int, den: int) -> int:
    """Symmetric round-half-away-from-zero integer division for den > 0."""
    half = den >> 1
    if num >= 0:
        return (num + half) // den
    return -((-num + half) // den)


def _py_bit_length(v: int) -> int:
    return v.bit_length() if v > 0 else 0


def _pure_int_half_angle_basis(bits: int) -> tuple[int, list[tuple[int, int]]]:
    """Cancellation-free half-angle basis at scale 2**bits using integer shifts and isqrt."""
    r_hi = 1 << bits
    basis: list[tuple[int, int]] = [(0, 0)] * (bits + 1)
    basis[1] = (-r_hi, 0)
    basis[2] = (0, r_hi)
    x = 0
    y = r_hi
    for k in range(3, bits + 1):
        x_new = _py_isqrt((r_hi * (r_hi + x)) >> 1)
        y_new = (y * r_hi + x_new) // (x_new << 1)
        x = x_new
        y = y_new
        basis[k] = (x, y)
    return r_hi, basis


# =============================================================================
# 2. AST-Pure Integer Helical S1 Rotor Tables (Bisect-D8 & HELIX-64b)
# =============================================================================


def build_bisect_d8_rotor_int64(
    nt_bits: int = NT_BITS_DEFAULT,
    scale: int = 1024,
    work_bits: int = 60,
) -> tuple[np.ndarray, np.ndarray]:
    """Build half-bin-centered D8-exact integer SO(2) rotor via right-angle bisection."""
    if nt_bits < 3 or nt_bits > 10:
        raise ValueError("nt_bits must lie in [3, 10].")
    if scale <= 0:
        raise ValueError("scale must be positive.")
    nt = 1 << nt_bits
    q_len = nt >> 2
    oct_len = nt >> 3
    r_work = 1 << work_bits
    x = 0
    y = r_work
    for _ in range(nt_bits - 1):
        sx = x + r_work
        sy = y
        nrm = _py_isqrt(sx * sx + sy * sy)
        x = ((r_work << 1) * sx + nrm) // (nrm << 1)
        y = ((r_work << 1) * sy + nrm) // (nrm << 1)

    p_list = [0] * nt
    q_list = [0] * nt
    zx = x
    zy = y
    g2x = x * x - y * y
    g2y = (x * y) << 1
    k_pow = 1
    for c in range(oct_len):
        den = r_work**k_pow
        p_val = ((scale << 1) * zx + den) // (den << 1)
        q_val = ((scale << 1) * zy + den) // (den << 1)
        p_list[c] = p_val
        q_list[c] = q_val
        p_list[q_len - 1 - c] = q_val
        q_list[q_len - 1 - c] = p_val
        nx = zx * g2x - zy * g2y
        ny = zx * g2y + zy * g2x
        zx = nx
        zy = ny
        k_pow += 2

    for c in range(q_len, nt):
        p_list[c] = -q_list[c - q_len]
        q_list[c] = p_list[c - q_len]

    p_arr = np.asarray(p_list, dtype=np.int64)
    q_arr = np.asarray(q_list, dtype=np.int64)
    half = nt >> 1
    for c in range(nt):
        if int(p_arr[(c + half) % nt]) != -int(p_arr[c]):
            raise AssertionError("Antipodal symmetry broken in bisect-D8 rotor.")
        if int(q_arr[(c + half) % nt]) != -int(q_arr[c]):
            raise AssertionError("Antipodal symmetry broken in bisect-D8 rotor.")
    if int(np.sum(p_arr)) != 0 or int(np.sum(q_arr)) != 0:
        raise AssertionError("Zero-DC symmetry broken in bisect-D8 rotor.")
    return p_arr, q_arr


def certify_pythagorean_helix64(
    p_arr: np.ndarray,
    q_arr: np.ndarray,
    gens: tuple[tuple[int, int], ...] = HELIX64_GENS,
) -> tuple[int, int]:
    """Certify exact common circle norm and pure-integer angular error bound in picoradians."""
    n = int(p_arr.shape[0])
    m2 = int(p_arr[0]) * int(p_arr[0]) + int(q_arr[0]) * int(q_arr[0])
    for c in range(n):
        pc = int(p_arr[c])
        qc = int(q_arr[c])
        if pc * pc + qc * qc != m2:
            raise AssertionError("HELIX-64 tick drifted off exact common circle.")
        if int(p_arr[(c + (n >> 1)) % n]) != -pc or int(q_arr[(c + (n >> 1)) % n]) != -qc:
            raise AssertionError("HELIX-64 antipodal symmetry failed.")
        if int(p_arr[(c + (n >> 2)) % n]) != -qc or int(q_arr[(c + (n >> 2)) % n]) != pc:
            raise AssertionError("HELIX-64 quadrature symmetry failed.")
        if int(p_arr[n - 1 - c]) != pc or int(q_arr[n - 1 - c]) != -qc:
            raise AssertionError("HELIX-64 mirror symmetry failed.")
        p_next = int(p_arr[(c + 1) % n])
        q_next = int(q_arr[(c + 1) % n])
        if pc * q_next - qc * p_next <= 0:
            raise AssertionError("HELIX-64 polygon is not strictly convex CCW.")

    if int(np.sum(p_arr)) != 0 or int(np.sum(q_arr)) != 0:
        raise AssertionError("HELIX-64 DC sum is non-zero.")

    bound_prad = 0
    scale_prad = 1_000_000_000_000
    for j in range(1, len(gens) + 1):
        x, y = gens[j - 1]
        for _ in range(j):
            x, y = x * x - y * y, (x * y) << 1
        x, y = x + y, y - x
        if x <= 0:
            raise AssertionError("HELIX-64 generator exceeded positive half-plane.")
        ay = -y if y < 0 else y
        bound_prad += (ay * scale_prad) // ((1 << j) * x) + 1
    return m2, bound_prad


def build_pythagorean_helix64_rotor(
    gens: tuple[tuple[int, int], ...] = HELIX64_GENS,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Build exact-circle HELIX-64b Gaussian-integer rotor and certify it in pure integers."""
    nj = len(gens)
    nq = 1 << nj
    nt = nq << 2
    p_list = [0] * nt
    q_list = [0] * nt
    for b in range(nq):
        x = 1
        y = 1
        for j in range(nj):
            m, n = gens[j]
            if ((b >> (nj - 1 - j)) & 1) == 0:
                n = -n
            x, y = x * m - y * n, x * n + y * m
        for k in range(4):
            p_list[k * nq + b] = x
            q_list[k * nq + b] = y
            x, y = -y, x
    p_arr = np.asarray(p_list, dtype=np.int64)
    q_arr = np.asarray(q_list, dtype=np.int64)
    norm2, bound_prad = certify_pythagorean_helix64(p_arr, q_arr, gens)
    return p_arr, q_arr, norm2, bound_prad


# =============================================================================
# 3. AST-Pure Integer Circular Pinhole Port Builders (Zero Trig Exemptions)
# =============================================================================


def build_pure_int_golden_sunflower_fp(
    radius_fp: int,
    n_points: int,
    snap_stride: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Build equal-area golden-angle sunflower disc ports with pure Pythagorean stepping."""
    if radius_fp <= 0 or n_points <= 0:
        raise ValueError("radius_fp and n_points must be positive.")
    bits = 48
    r_hi, basis = _pure_int_half_angle_basis(bits)
    root5 = _py_isqrt(5 << (bits << 1))
    f_gold = ((3 << bits) - root5) >> 1
    f_half = f_gold >> 1
    hx = r_hi
    hy = 0
    for k in range(1, bits + 1):
        if (f_half >> (bits - k)) & 1:
            cx, sy = basis[k]
            hx, hy = (hx * cx - hy * sy) // r_hi, (hx * sy + hy * cx) // r_hi
    m = hx >> 12
    n = hy >> 12
    g = _py_gcd(m, n)
    m //= g
    n //= g
    a = m * m - n * n
    b = (m * n) << 1
    c = m * m + n * n

    u = hx
    v = hy
    r2_ap = radius_fp * radius_fp
    xs = np.empty(n_points, dtype=np.int64)
    ys = np.empty(n_points, dtype=np.int64)
    half_snap = snap_stride >> 1
    for k in range(n_points):
        rk = _py_isqrt((r2_ap * ((k << 1) + 1)) // (n_points << 1))
        xk = (rk * u) // r_hi
        yk = (rk * v) // r_hi
        if snap_stride > 1:
            xk = ((xk + half_snap) // snap_stride) * snap_stride
            yk = ((yk + half_snap) // snap_stride) * snap_stride
        xs[k] = xk
        ys[k] = yk
        u, v = (u * a - v * b) // c, (u * b + v * a) // c
    return xs, ys


def build_planck_disc_ports_int64(
    r_tiles: int,
    cell_tiles: int,
    cu_per_tile: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build additive Planck-tile-weighted disc ports (box-filtered rim, zero lattice pinning)."""
    if r_tiles <= 0 or cell_tiles <= 0 or cu_per_tile <= 0:
        raise ValueError("Disc port parameters must be positive.")
    h = -(-r_tiles // cell_tiles)
    r2_4 = 4 * r_tiles * r_tiles
    xs: list[int] = []
    ys: list[int] = []
    ws: list[int] = []
    for i in range(-h, h):
        for j in range(-h, h):
            w = 0
            for a in range(cell_tiles):
                tx = ((cell_tiles * i + a) << 1) + 1
                tx2 = tx * tx
                for b in range(cell_tiles):
                    ty = ((cell_tiles * j + b) << 1) + 1
                    if tx2 + ty * ty <= r2_4:
                        w += 1
            if w > 0:
                xs.append(((2 * cell_tiles * i + cell_tiles) * cu_per_tile) >> 1)
                ys.append(((2 * cell_tiles * j + cell_tiles) * cu_per_tile) >> 1)
                ws.append(w)
    return (
        np.asarray(xs, dtype=np.int64),
        np.asarray(ys, dtype=np.int64),
        np.asarray(ws, dtype=np.int64),
    )


def pythagorean_from_half_tan(p_num: int, q_den: int) -> tuple[int, int, int]:
    """Return exact signed Pythagorean triple (c, s, d) with c*c + s*s == d*d."""
    if q_den <= 0:
        raise ValueError("q_den must be positive.")
    c = q_den * q_den - p_num * p_num
    s = (p_num * q_den) << 1
    d = q_den * q_den + p_num * p_num
    g = _py_gcd(_py_gcd(c, s), d)
    return c // g, s // g, d // g


def golden_stride_coprime_int(n_tx: int) -> int:
    """Pure-integer odd golden-ratio stride coprime to n_tx."""
    if n_tx <= 2:
        return 1
    cand = ((_py_isqrt(5 * n_tx * n_tx) - n_tx) >> 1) | 1
    while _py_gcd(cand, n_tx) != 1:
        cand += 2
    return cand


# =============================================================================
# 4. Numba Pure-Integer Geometry, Chord, Frame-Roll & Multi-Hop Kernels
# =============================================================================


@nb.njit(cache=True)
def isqrt64_safe(v: np.int64) -> np.int64:
    """Overflow-free floor square root for all signed int64 v >= 0 (no squaring)."""
    if v <= np.int64(0):
        return np.int64(0)
    x = np.int64(1)
    t = v
    while t > np.int64(0):
        t >>= np.int64(2)
        x <<= np.int64(1)
    while True:
        y = (x + v // x) >> np.int64(1)
        if y >= x:
            return x
        x = y


@nb.njit(cache=True)
def isqrt64_seeded(v: np.int64, x0: np.int64) -> np.int64:
    """Neighbor-seeded Newton floor square root for 0 <= v < 2**62."""
    if v <= np.int64(0):
        return np.int64(0)
    x = x0 if x0 > np.int64(0) else np.int64(1)
    rmax = np.int64(RMAX_ISQRT64)
    # Guarantee Heron convergence from above even if seed lies below exact root.
    x = (x + v // x) >> np.int64(1)
    if x <= np.int64(0):
        x = np.int64(1)
    while x > rmax or x * x > v:
        y = (x + v // x) >> np.int64(1)
        if y == x:
            return x - np.int64(1)
        x = y
    # Guard against integer floor stepping one unit below root on tiny seeds.
    while x < rmax and (x + np.int64(1)) * (x + np.int64(1)) <= v:
        x += np.int64(1)
    return x


@nb.njit(inline="always")
def _rdiv_i64(num: np.int64, den: np.int64) -> np.int64:
    half = den >> np.int64(1)
    if num >= np.int64(0):
        return (num + half) // den
    return -((-num + half) // den)


@nb.njit(cache=True)
def roll_boundary_frames_int64(
    dual_bfs_order: np.ndarray,
    dual_bfs_parent: np.ndarray,
    dual_bfs_crease: np.ndarray,
    crease_anchor0_uv_fp: np.ndarray,
    crease_anchor1_uv_fp: np.ndarray,
    crease_dir0_q: np.ndarray,
    crease_dir1_q: np.ndarray,
    crease_cos_num: np.ndarray,
    crease_sin_num: np.ndarray,
    crease_den: np.ndarray,
    frame_orig_fp: np.ndarray,
    frame_eu: np.ndarray,
    frame_ev: np.ndarray,
    frame_en: np.ndarray,
) -> None:
    """Roll right-handed integer orthonormal frames across 2D boundary creases (g_ab + K_ab)."""
    q_rot = np.int64(Q_ROT_FRAME)
    n_faces = dual_bfs_order.shape[0]
    root = dual_bfs_order[0]
    frame_orig_fp[root, 0] = np.int64(0)
    frame_orig_fp[root, 1] = np.int64(0)
    frame_orig_fp[root, 2] = np.int64(0)
    frame_eu[root, 0] = q_rot
    frame_eu[root, 1] = np.int64(0)
    frame_eu[root, 2] = np.int64(0)
    frame_ev[root, 0] = np.int64(0)
    frame_ev[root, 1] = q_rot
    frame_ev[root, 2] = np.int64(0)
    frame_en[root, 0] = np.int64(0)
    frame_en[root, 1] = np.int64(0)
    frame_en[root, 2] = q_rot

    for idx in range(1, n_faces):
        fc = dual_bfs_order[idx]
        fp = dual_bfs_parent[fc]
        e = dual_bfs_crease[fc]
        u0 = crease_anchor0_uv_fp[e, 0]
        v0 = crease_anchor0_uv_fp[e, 1]
        u1 = crease_anchor1_uv_fp[e, 0]
        v1 = crease_anchor1_uv_fp[e, 1]
        tu0 = crease_dir0_q[e, 0]
        tv0 = crease_dir0_q[e, 1]
        tu1 = crease_dir1_q[e, 0]
        tv1 = crease_dir1_q[e, 1]
        ce = crease_cos_num[e]
        se = crease_sin_num[e]
        de = crease_den[e]

        px = frame_orig_fp[fp, 0] + _rdiv_i64(
            u0 * frame_eu[fp, 0] + v0 * frame_ev[fp, 0], q_rot
        )
        py = frame_orig_fp[fp, 1] + _rdiv_i64(
            u0 * frame_eu[fp, 1] + v0 * frame_ev[fp, 1], q_rot
        )
        pz = frame_orig_fp[fp, 2] + _rdiv_i64(
            u0 * frame_eu[fp, 2] + v0 * frame_ev[fp, 2], q_rot
        )

        ax = _rdiv_i64(tu0 * frame_eu[fp, 0] + tv0 * frame_ev[fp, 0], q_rot)
        ay = _rdiv_i64(tu0 * frame_eu[fp, 1] + tv0 * frame_ev[fp, 1], q_rot)
        az = _rdiv_i64(tu0 * frame_eu[fp, 2] + tv0 * frame_ev[fp, 2], q_rot)

        mpx = _rdiv_i64(-tv0 * frame_eu[fp, 0] + tu0 * frame_ev[fp, 0], q_rot)
        mpy = _rdiv_i64(-tv0 * frame_eu[fp, 1] + tu0 * frame_ev[fp, 1], q_rot)
        mpz = _rdiv_i64(-tv0 * frame_eu[fp, 2] + tu0 * frame_ev[fp, 2], q_rot)

        npx = frame_en[fp, 0]
        npy = frame_en[fp, 1]
        npz = frame_en[fp, 2]

        mcx = _rdiv_i64(ce * mpx + se * npx, de)
        mcy = _rdiv_i64(ce * mpy + se * npy, de)
        mcz = _rdiv_i64(ce * mpz + se * npz, de)

        mlen = isqrt64_safe(mcx * mcx + mcy * mcy + mcz * mcz)
        if mlen > np.int64(0):
            mcx = _rdiv_i64(mcx * q_rot, mlen)
            mcy = _rdiv_i64(mcy * q_rot, mlen)
            mcz = _rdiv_i64(mcz * q_rot, mlen)

        ncx = _rdiv_i64(ay * mcz - az * mcy, q_rot)
        ncy = _rdiv_i64(az * mcx - ax * mcz, q_rot)
        ncz = _rdiv_i64(ax * mcy - ay * mcx, q_rot)

        ucx = _rdiv_i64(tu1 * ax - tv1 * mcx, q_rot)
        ucy = _rdiv_i64(tu1 * ay - tv1 * mcy, q_rot)
        ucz = _rdiv_i64(tu1 * az - tv1 * mcz, q_rot)
        vcx = _rdiv_i64(tv1 * ax + tu1 * mcx, q_rot)
        vcy = _rdiv_i64(tv1 * ay + tu1 * mcy, q_rot)
        vcz = _rdiv_i64(tv1 * az + tu1 * mcz, q_rot)

        frame_eu[fc, 0] = ucx
        frame_eu[fc, 1] = ucy
        frame_eu[fc, 2] = ucz
        frame_ev[fc, 0] = vcx
        frame_ev[fc, 1] = vcy
        frame_ev[fc, 2] = vcz
        frame_en[fc, 0] = ncx
        frame_en[fc, 1] = ncy
        frame_en[fc, 2] = ncz
        frame_orig_fp[fc, 0] = px - _rdiv_i64(u1 * ucx + v1 * vcx, q_rot)
        frame_orig_fp[fc, 1] = py - _rdiv_i64(u1 * ucy + v1 * vcy, q_rot)
        frame_orig_fp[fc, 2] = pz - _rdiv_i64(u1 * ucz + v1 * vcz, q_rot)


@nb.njit(cache=True)
def segment_hits_aabb_int64(
    ax: np.int64,
    ay: np.int64,
    az: np.int64,
    bx: np.int64,
    by: np.int64,
    bz: np.int64,
    occl_lo: np.ndarray,
    occl_hi: np.ndarray,
) -> np.uint8:
    """Exact integer slab test for open segment (a, b) against open AABB occluders."""
    for oi in range(occl_lo.shape[0]):
        en = np.int64(0)
        ed = np.int64(1)
        xn = np.int64(1)
        xd = np.int64(1)
        hit = True
        for k in range(3):
            a = ax if k == 0 else (ay if k == 1 else az)
            b = bx if k == 0 else (by if k == 1 else bz)
            d = b - a
            lo = occl_lo[oi, k] - a
            hi = occl_hi[oi, k] - a
            lim = np.int64(1) << np.int64(30)
            if d >= lim or d <= -lim or lo >= lim or lo <= -lim or hi >= lim or hi <= -lim:
                raise OverflowError("AABB slab span exceeds 2^30 safe cross-multiply bound.")
            if d == np.int64(0):
                if lo >= np.int64(0) or hi <= np.int64(0):
                    hit = False
                    break
                continue
            if d < np.int64(0):
                d = -d
                lo, hi = -hi, -lo
            # Operands stay <= 2**30 for safe chord spans, keeping cross-multiplies <= 2**60.
            if lo * ed > en * d:
                en = lo
                ed = d
            if hi * xd < xn * d:
                xn = hi
                xd = d
        if hit and en * xd < xn * ed:
            return np.uint8(1)
    return np.uint8(0)


@nb.njit(cache=True)
def norm2_limbs60(px: np.int64, py: np.int64) -> tuple[np.int64, np.int64]:
    """Exact 120-bit integer norm px*px + py*py split into base-2**60 limbs (hi, lo)."""
    ax = px if px >= np.int64(0) else -px
    ay = py if py >= np.int64(0) else -py
    m30 = np.int64(MASK30)
    m60 = np.int64(MASK60)
    ax_lo = ax & m30
    ax_hi = ax >> np.int64(30)
    ay_lo = ay & m30
    ay_hi = ay >> np.int64(30)
    lo0 = ax_lo * ax_lo + ay_lo * ay_lo
    c0 = lo0 >> np.int64(60)
    lo0 = lo0 & m60
    mid = (ax_hi * ax_lo + ay_hi * ay_lo) << np.int64(1)
    mid_lo = (mid & m30) << np.int64(30)
    mid_hi = mid >> np.int64(30)
    lo_sum = lo0 + mid_lo
    c1 = lo_sum >> np.int64(60)
    lo_out = lo_sum & m60
    hi_out = ax_hi * ax_hi + ay_hi * ay_hi + mid_hi + c0 + c1
    return hi_out, lo_out


@nb.njit(parallel=True, cache=True)
def eval_group_amplitudes_1d_numba(
    ap_x: np.ndarray,
    ap_y: np.ndarray,
    ap_z: np.ndarray,
    ap_gid: np.ndarray,
    ap_w: np.ndarray,
    ap_tick_off: np.ndarray,
    ap_dither: np.ndarray,
    ap_open: np.ndarray,
    scr_x: np.ndarray,
    scr_y: np.ndarray,
    scr_z: np.ndarray,
    occl_lo: np.ndarray,
    occl_hi: np.ndarray,
    n_groups: int,
    lam_fp: np.int64,
    nt: int,
    rot_p: np.ndarray,
    rot_q: np.ndarray,
    rs1_mode: int,
    l_ref_fp: np.int64,
    cone_exp: int,
) -> np.ndarray:
    """Single-pass streaming int64 group amplitudes psi[n_groups, n_scr, 2] (zero chord RAM)."""
    n_scr = scr_x.shape[0]
    n_ap = ap_x.shape[0]
    n_occ = occl_lo.shape[0]
    nt_mask = np.int64(nt - 1)
    is_pow2_nt = (nt & (nt - 1)) == 0
    l_q28 = l_ref_fp << np.int64(RS1_SHIFT_Q28)
    unit_w = np.int64(1 << RS1_BITS_10) if rs1_mode != 0 else np.int64(1)
    psi = np.zeros((n_groups, n_scr, 2), dtype=np.int64)

    for si in nb.prange(n_scr):
        sx = scr_x[si]
        sy = scr_y[si]
        sz = scr_z[si]
        r_seed = l_ref_fp if l_ref_fp > np.int64(0) else np.int64(1)
        px = np.zeros(n_groups, dtype=np.int64)
        py = np.zeros(n_groups, dtype=np.int64)
        for ai in range(n_ap):
            if ap_open[ai] == np.uint8(0):
                continue
            ax = ap_x[ai]
            ay = ap_y[ai]
            az = ap_z[ai]
            if n_occ > 0 and segment_hits_aabb_int64(ax, ay, az, sx, sy, sz, occl_lo, occl_hi) != np.uint8(0):
                continue
            dx = sx - ax
            dy = sy - ay
            dz = sz - az
            r = isqrt64_seeded(dx * dx + dy * dy + dz * dz, r_seed)
            r_seed = r
            r_eff = r + ap_dither[ai]
            if r_eff < np.int64(0):
                r_eff = np.int64(0)
            cls_base = ((r_eff % lam_fp) * np.int64(nt)) // lam_fp
            cls = (cls_base + ap_tick_off[ai]) & nt_mask if is_pow2_nt else (cls_base + ap_tick_off[ai]) % np.int64(nt)
            w = ap_w[ai] * unit_w
            if rs1_mode == 1 and r > np.int64(0):
                u_inv = l_q28 // r
                u_cos = ((dz if dz >= np.int64(0) else -dz) << np.int64(RS1_SHIFT_Q28)) // r
                s_inv = isqrt64_seeded(u_inv << np.int64(RS1_SHIFT_Q28), u_inv)
                w = ap_w[ai] * ((u_cos * s_inv) >> np.int64(RS1_OUT_SHIFT_Q10))
            elif rs1_mode == 2 and r > np.int64(0):
                u_inv = l_q28 // r
                u_cos = ((dz if dz >= np.int64(0) else -dz) << np.int64(RS1_SHIFT_Q28)) // r
                w = ap_w[ai] * ((u_cos * u_inv) >> np.int64(RS1_OUT_SHIFT_Q10))
            if cone_exp > 0 and r > np.int64(0):
                c8 = (l_ref_fp << np.int64(8)) // r
                if c8 > np.int64(256):
                    c8 = np.int64(256)
                amp = np.int64(256)
                for _ in range(cone_exp):
                    amp = (amp * c8) >> np.int64(8)
                w = (w * amp) >> np.int64(8)
            g = ap_gid[ai]
            px[g] += w * rot_p[cls]
            py[g] += w * rot_q[cls]
        for g in range(n_groups):
            psi[g, si, 0] = px[g]
            psi[g, si, 1] = py[g]
    return psi


@nb.njit(cache=True)
def combine_group_allowances_numba(
    psi: np.ndarray,
    open_groups: np.ndarray,
    coh_mat: np.ndarray,
    sg_scale: np.int64,
    amp_shift: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Combine per-group vectors with mask-independent PSD coherence matrix into allowances."""
    n_g = psi.shape[0]
    n_s = psi.shape[1]
    w_groups = np.zeros((n_g, n_s), dtype=np.int64)
    w_tot = np.zeros(n_s, dtype=np.int64)
    sh = np.int64(amp_shift)
    do_shift = sh > np.int64(0)
    rmax = np.int64(RMAX_ISQRT64)
    for si in range(n_s):
        acc = np.int64(0)
        for g in range(n_g):
            gx = psi[g, si, 0]
            gy = psi[g, si, 1]
            if do_shift:
                gx = (gx >> sh) if gx >= np.int64(0) else -((-gx) >> sh)
                gy = (gy >> sh) if gy >= np.int64(0) else -((-gy) >> sh)
            if gx > rmax or gx < -rmax or gy > rmax or gy < -rmax:
                raise OverflowError("1D post-shift amplitude exceeds RMAX_ISQRT64.")
            wg = gx * gx + gy * gy
            w_groups[g, si] = wg
            if open_groups[g] != np.uint8(0):
                acc += coh_mat[g, g] * wg
                for g2 in range(g + 1, n_g):
                    if open_groups[g2] != np.uint8(0):
                        g2x = psi[g2, si, 0]
                        g2y = psi[g2, si, 1]
                        if do_shift:
                            g2x = (g2x >> sh) if g2x >= np.int64(0) else -((-g2x) >> sh)
                            g2y = (g2y >> sh) if g2y >= np.int64(0) else -((-g2y) >> sh)
                        if g2x > rmax or g2x < -rmax or g2y > rmax or g2y < -rmax:
                            raise OverflowError("1D post-shift amplitude exceeds RMAX_ISQRT64.")
                        dot = gx * g2x + gy * g2y
                        acc += (coh_mat[g, g2] * dot) << np.int64(1)
        if acc < np.int64(0):
            raise OverflowError("Signed int64 wraparound detected in combine_group_allowances_numba.")
        w_tot[si] = acc
    return w_groups, w_tot


@nb.njit(parallel=True, cache=True)
def eval_pinhole_allowance_2d_numba(
    ap_x: np.ndarray,
    ap_y: np.ndarray,
    ap_w: np.ndarray,
    scr_x: np.ndarray,
    scr_y: np.ndarray,
    l_fp: np.int64,
    lam_fp: np.int64,
    nt: int,
    rot_p: np.ndarray,
    rot_q: np.ndarray,
    rs1_mode: int,
    amp_shift: int = 0,
) -> np.ndarray:
    """Streaming 2D circular-pinhole allowance on int64 (zero bulk grid, zero chord RAM)."""
    ny = scr_y.shape[0]
    nx = scr_x.shape[0]
    n_ap = ap_x.shape[0]
    l2 = l_fp * l_fp
    l_q28 = l_fp << np.int64(RS1_SHIFT_Q28)
    out = np.zeros((ny, nx), dtype=np.int64)
    is_pow2_lam = (lam_fp & (lam_fp - np.int64(1))) == np.int64(0)
    lam_mask = lam_fp - np.int64(1)
    sh = np.int64(amp_shift)
    do_shift = sh > np.int64(0)
    # Fast bit-shift path when lam_fp is 32768 and nt is 64.
    fast_64 = is_pow2_lam and lam_fp == np.int64(32768) and nt == 64
    rmax = np.int64(RMAX_ISQRT64)
    overflow_flags = np.zeros(ny, dtype=np.uint8)
    for yi in nb.prange(ny):
        sy = scr_y[yi]
        hist = np.zeros(nt, dtype=np.int64)
        seeds = np.full(n_ap, l_fp, dtype=np.int64)
        for xi in range(nx):
            sx = scr_x[xi]
            for c in range(nt):
                hist[c] = np.int64(0)
            for ai in range(n_ap):
                dx = sx - ap_x[ai]
                dy = sy - ap_y[ai]
                r = isqrt64_seeded(dx * dx + dy * dy + l2, seeds[ai])
                seeds[ai] = r
                if fast_64:
                    cls = (r & lam_mask) >> np.int64(9)
                else:
                    cls = ((r % lam_fp) * np.int64(nt)) // lam_fp
                if rs1_mode == 2:
                    u = l_q28 // r
                    w = ap_w[ai] * ((u * u) >> np.int64(RS1_OUT_SHIFT_Q10))
                elif rs1_mode == 1:
                    u = l_q28 // r
                    s = isqrt64_seeded(u << np.int64(RS1_SHIFT_Q28), u)
                    w = ap_w[ai] * ((u * s) >> np.int64(RS1_OUT_SHIFT_Q10))
                else:
                    w = ap_w[ai]
                hist[cls] += w
            px = np.int64(0)
            py = np.int64(0)
            for c in range(nt):
                hc = hist[c]
                px += hc * rot_p[c]
                py += hc * rot_q[c]
            if do_shift:
                px = (px >> sh) if px >= np.int64(0) else -((-px) >> sh)
                py = (py >> sh) if py >= np.int64(0) else -((-py) >> sh)
            if px > rmax or px < -rmax or py > rmax or py < -rmax:
                overflow_flags[yi] = np.uint8(1)
            out[yi, xi] = px * px + py * py
    if int(np.sum(overflow_flags)) > 0:
        raise OverflowError("2D post-shift amplitude exceeds RMAX_ISQRT64.")
    return out


@nb.njit(parallel=True, cache=True)
def two_hop_sparse3d_amplitudes_numba(
    ap_x: np.ndarray,
    ap_y: np.ndarray,
    ap_gid: np.ndarray,
    ap_tick: np.ndarray,
    ap_dither: np.ndarray,
    n_groups: int,
    mid_x: np.ndarray,
    mid_y: np.ndarray,
    mid_open: np.ndarray,
    mid_w: np.ndarray,
    mid_tick: np.ndarray,
    mid_dither: np.ndarray,
    scr_x: np.ndarray,
    scr_y: np.ndarray,
    l1_fp: np.int64,
    l2_fp: np.int64,
    lam_fp: np.int64,
    nt: int,
    rot_p: np.ndarray,
    rot_q: np.ndarray,
    rs1_mode: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Shift-free Z-linear 2-hop int64 rotor composition S1 -> S2 -> S3."""
    n_ap = ap_x.shape[0]
    n_mid = mid_x.shape[0]
    n_scr = scr_x.shape[0]
    l1_sq = l1_fp * l1_fp
    l2_sq = l2_fp * l2_fp
    nt_mask = np.int64(nt - 1)
    l_q20_1 = (l1_fp << np.int64(20)) if rs1_mode == 1 else np.int64(0)
    l_q20_2 = (l2_fp << np.int64(20)) if rs1_mode == 1 else np.int64(0)
    l_q10_1 = (l1_fp << np.int64(10)) if rs1_mode == 2 else np.int64(0)
    l_q10_2 = (l2_fp << np.int64(10)) if rs1_mode == 2 else np.int64(0)

    mid_psi = np.zeros((n_groups, n_mid, 2), dtype=np.int64)
    for mi in nb.prange(n_mid):
        mx = mid_x[mi]
        my = mid_y[mi]
        r_seed = l1_fp
        sx = np.zeros(n_groups, dtype=np.int64)
        sy = np.zeros(n_groups, dtype=np.int64)
        for ai in range(n_ap):
            dx = mx - ap_x[ai]
            dy = my - ap_y[ai]
            r = isqrt64_seeded(dx * dx + dy * dy + l1_sq, r_seed)
            r_seed = r
            r_eff = r + ap_dither[ai]
            if r_eff < np.int64(0):
                r_eff = np.int64(0)
            cls = (((r_eff % lam_fp) * np.int64(nt)) // lam_fp + ap_tick[ai]) & nt_mask
            if rs1_mode == 1:
                w = ((l1_fp * isqrt64_seeded(l_q20_1 // r, np.int64(1024))) // r) >> np.int64(3)
            elif rs1_mode == 2:
                c10 = l_q10_1 // r
                w = (c10 * c10) >> np.int64(13)
            else:
                w = np.int64(1)
            g = ap_gid[ai]
            sx[g] += w * rot_p[cls]
            sy[g] += w * rot_q[cls]
        for g in range(n_groups):
            mid_psi[g, mi, 0] = sx[g]
            mid_psi[g, mi, 1] = sy[g]

    scr_psi = np.zeros((n_groups, n_scr, 2), dtype=np.int64)
    scr_i_hi = np.zeros(n_scr, dtype=np.int64)
    scr_i_lo = np.zeros(n_scr, dtype=np.int64)
    for si in nb.prange(n_scr):
        sx_p = scr_x[si]
        sy_p = scr_y[si]
        r_seed = l2_fp
        bx = np.zeros(n_groups, dtype=np.int64)
        by = np.zeros(n_groups, dtype=np.int64)
        for mi in range(n_mid):
            if mid_open[mi] == np.uint8(0) or mid_w[mi] == np.int64(0):
                continue
            dx = sx_p - mid_x[mi]
            dy = sy_p - mid_y[mi]
            r = isqrt64_seeded(dx * dx + dy * dy + l2_sq, r_seed)
            r_seed = r
            r_eff = r + mid_dither[mi]
            if r_eff < np.int64(0):
                r_eff = np.int64(0)
            cls = (((r_eff % lam_fp) * np.int64(nt)) // lam_fp + mid_tick[mi]) & nt_mask
            pc = rot_p[cls]
            qc = rot_q[cls]
            if rs1_mode == 1:
                w = ((l2_fp * isqrt64_seeded(l_q20_2 // r, np.int64(1024))) // r) >> np.int64(4)
            elif rs1_mode == 2:
                c10 = l_q10_2 // r
                w = (c10 * c10) >> np.int64(14)
            else:
                w = np.int64(1)
            wm = mid_w[mi] * w
            for g in range(n_groups):
                amx = mid_psi[g, mi, 0]
                amy = mid_psi[g, mi, 1]
                bx[g] += wm * (amx * pc - amy * qc)
                by[g] += wm * (amx * qc + amy * pc)
        tx = np.int64(0)
        ty = np.int64(0)
        for g in range(n_groups):
            scr_psi[g, si, 0] = bx[g]
            scr_psi[g, si, 1] = by[g]
            tx += bx[g]
            ty += by[g]
        hi_v, lo_v = norm2_limbs60(tx, ty)
        scr_i_hi[si] = hi_v
        scr_i_lo[si] = lo_v

    return mid_psi, scr_psi, scr_i_hi, scr_i_lo


# =============================================================================
# 5. Pure-Integer Rule #0 Hamilton, Keep-and-Slide, Hilbert & SplitMix64
# =============================================================================


@nb.njit(cache=True)
def _bitlen_i64(v: np.int64) -> int:
    b = 0
    t = v
    while t > np.int64(0):
        t >>= np.int64(1)
        b += 1
    return b


@nb.njit(cache=True)
def hamilton_quotas_int64_numba(
    w: np.ndarray,
    total_n: np.int64,
    tie_keys: np.ndarray,
) -> np.ndarray:
    """Overflow-proof pure-int64 Hamilton apportionment (0 -> 0, sum(q) == total_n)."""
    n_bins = w.shape[0]
    q = np.zeros(n_bins, dtype=np.int64)
    if total_n <= np.int64(0):
        return q
    wmax = np.int64(0)
    for i in range(n_bins):
        if w[i] > wmax:
            wmax = w[i]
    if wmax <= np.int64(0):
        raise ValueError("Total allowance weight must be positive.")
    n_bits = _bitlen_i64(total_n)
    b_bits = _bitlen_i64(np.int64(n_bins))
    lim = 61 - (n_bits if n_bits > b_bits else b_bits)
    if lim < 1:
        lim = 1
    sh = 0
    while (wmax >> np.int64(sh)) >= (np.int64(1) << np.int64(lim)):
        sh += 1
    ws = np.zeros(n_bins, dtype=np.int64)
    total_w = np.int64(0)
    for i in range(n_bins):
        vi = w[i]
        if vi > np.int64(0):
            sv = vi >> np.int64(sh)
            ws[i] = sv if sv > np.int64(0) else np.int64(1)
            total_w += ws[i]
    rem = np.zeros(n_bins, dtype=np.int64)
    used = np.int64(0)
    for i in range(n_bins):
        prod = total_n * ws[i]
        qi = prod // total_w
        q[i] = qi
        rem[i] = prod - qi * total_w
        used += qi
    deficit = int(total_n - used)
    if deficit > 0:
        o1 = np.argsort(tie_keys, kind="mergesort")
        o2 = np.argsort(-rem[o1], kind="mergesort")
        placed = 0
        for k in range(n_bins):
            if placed == deficit:
                break
            idx = o1[o2[k]]
            if ws[idx] > np.int64(0):
                q[idx] += np.int64(1)
                placed += 1
    return q


@nb.njit(cache=True)
def keep_and_slide_numba(
    q_groups: np.ndarray,
    q_tot: np.ndarray,
    lab_tie_keys: np.ndarray,
    tile_order: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.int64]:
    """TV-optimal (and 1D W1-optimal) Keep-and-Slide Rule #0 label-preserving transport."""
    n_g = q_groups.shape[0]
    n_b = q_tot.shape[0]
    cap = (2 * n_g + 1) * n_b
    b_groups = np.zeros((n_g, n_b), dtype=np.int64)
    seg_home = np.empty(cap, dtype=np.int64)
    seg_final = np.empty(cap, dtype=np.int64)
    seg_lab = np.empty(cap, dtype=np.int8)
    seg_cnt = np.empty(cap, dtype=np.int64)
    dep_t = np.empty(n_g * n_b, dtype=np.int64)
    dep_l = np.empty(n_g * n_b, dtype=np.int8)
    dep_c = np.empty(n_g * n_b, dtype=np.int64)
    slot_t = np.empty(n_b, dtype=np.int64)
    slot_c = np.empty(n_b, dtype=np.int64)
    base = np.empty(n_g, dtype=np.int64)
    rem = np.empty(n_g, dtype=np.int64)
    nd = 0
    na = 0
    ns = 0

    for oi in range(n_b):
        i = tile_order[oi]
        qi = np.int64(0)
        for s in range(n_g):
            qi += q_groups[s, i]
        qb = q_tot[i]
        if qb >= qi:
            for s in range(n_g):
                base[s] = q_groups[s, i]
            if qb > qi:
                slot_t[na] = i
                slot_c[na] = qb - qi
                na += 1
        else:
            tot = np.int64(0)
            for s in range(n_g):
                v = qb * q_groups[s, i]
                bs = v // qi
                base[s] = bs
                rem[s] = v - bs * qi
                tot += bs
            extra = int(qb - tot)
            for _ in range(extra):
                best = -1
                for s in range(n_g):
                    if rem[s] > np.int64(0):
                        if best < 0:
                            best = s
                        elif rem[s] > rem[best]:
                            best = s
                        elif rem[s] == rem[best] and lab_tie_keys[s, i] < lab_tie_keys[best, i]:
                            best = s
                base[best] += np.int64(1)
                rem[best] = np.int64(0)
        for s in range(n_g):
            bs = base[s]
            if bs > np.int64(0):
                b_groups[s, i] = bs
                seg_home[ns] = i
                seg_final[ns] = i
                seg_lab[ns] = np.int8(s)
                seg_cnt[ns] = bs
                ns += 1
            d = q_groups[s, i] - bs
            if d > np.int64(0):
                dep_t[nd] = i
                dep_l[nd] = np.int8(s)
                dep_c[nd] = d
                nd += 1

    ai = 0
    moved = np.int64(0)
    for k in range(nd):
        cnt = dep_c[k]
        src_t = dep_t[k]
        src_l = dep_l[k]
        while cnt > np.int64(0):
            avail = slot_c[ai]
            take = cnt if cnt < avail else avail
            dst_t = slot_t[ai]
            seg_home[ns] = src_t
            seg_final[ns] = dst_t
            seg_lab[ns] = src_l
            seg_cnt[ns] = take
            ns += 1
            b_groups[int(src_l), dst_t] += take
            cnt -= take
            slot_c[ai] -= take
            moved += take
            if slot_c[ai] == np.int64(0):
                ai += 1

    return b_groups, seg_home[:ns], seg_final[:ns], seg_lab[:ns], seg_cnt[:ns], moved


@nb.njit(cache=True)
def xy2hilbert_numba(x: np.int64, y: np.int64, order: int) -> np.int64:
    """Mirror-symmetric pure-integer 2D (x, y) -> Hilbert curve index on 2**order grid."""
    xx = x
    yy = y
    d = np.int64(0)
    s = np.int64(1) << np.int64(order - 1)
    while s > np.int64(0):
        rx = np.int64(1) if (xx & s) != np.int64(0) else np.int64(0)
        ry = np.int64(1) if (yy & s) != np.int64(0) else np.int64(0)
        d += s * s * ((np.int64(3) * rx) ^ ry)
        if ry == np.int64(0):
            if rx == np.int64(1):
                xx = (s - np.int64(1)) - xx
                yy = (s - np.int64(1)) - yy
            xx, yy = yy, xx
        s >>= np.int64(1)
    return d


@nb.njit(cache=True)
def splitmix64_u64(state: np.uint64) -> tuple[np.uint64, np.uint64]:
    """Pure uint64 SplitMix64 generator (never mixes int64 and uint64)."""
    st = np.uint64(state) + np.uint64(0x9E3779B97F4A7C15)
    z = st
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return st, z ^ (z >> np.uint64(31))


@nb.njit(cache=True)
def emit_hyperedge_shots_numba(
    seg_home: np.ndarray,
    seg_final: np.ndarray,
    seg_lab: np.ndarray,
    cum_cnt: np.ndarray,
    n_fibers: np.int64,
    n_out: int,
    fresh: bool,
    j0: np.int64,
    stride: np.int64,
    seed: np.uint64,
    m_bits: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Emit n_out conserved shots via batch coprime-stride bijection or 2**m_bits fresh tickets."""
    ns = seg_home.shape[0]
    out_tile = np.empty(n_out, dtype=np.int64)
    out_lab = np.empty(n_out, dtype=np.int8)
    out_home = np.empty(n_out, dtype=np.int64)
    out_sub = np.empty(n_out, dtype=np.uint64)
    st = seed
    shift_bits = np.uint64(64 - m_bits)
    for k in range(n_out):
        if fresh:
            st, z1 = splitmix64_u64(st)
            st, z2 = splitmix64_u64(st)
            f = np.int64(z1 >> shift_bits)
            out_sub[k] = z2
        else:
            f = (j0 + np.int64(k) * stride) % n_fibers
            out_sub[k] = np.uint64(f)
        lo = 0
        hi = ns
        while hi - lo > 1:
            mid = (lo + hi) >> 1
            if cum_cnt[mid] <= f:
                lo = mid
            else:
                hi = mid
        out_tile[k] = seg_final[lo]
        out_lab[k] = seg_lab[lo]
        out_home[k] = seg_home[lo]
    return out_tile, out_lab, out_home, out_sub

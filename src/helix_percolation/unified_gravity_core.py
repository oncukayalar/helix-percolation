"""Whole-file AST-pure integer sparse-CSR emergent gravity core (Milestone U7b).

Strict Whole-File AST Audit v3 compliance:
  - Allowed imports only: __future__, numba, numpy.
  - Zero float or complex numeric literals, zero true division operators, zero uint64.
  - Zero trig, exp, log, sqrt, hypot, fft, or complex calls anywhere in this module.
  - Zero prescribed radial or logarithmic formulas: activity potentials emerge solely
    from the 6-neighbor symplectic integer Laplacian on an explicit sparse 3D CSR graph
    around a 26-node hollow 3x3x3 brick whose core (0, 0, 0) is absent from the CSR.
  - Zero 3D dense lattice cubes or 3D patch arrays: CSR construction and midplane
    integration use sorted 1D int64 coordinate keys with binary search and 2D patches.
  - Every np.zeros/empty/full/asarray specifies dtype=np.int64.
  - All scalar, origin, query, shape, index, degree, symmetry, and overflow
    preconditions are validated BEFORE Numba signed int64 (nsw) arithmetic;
    overflow flags use int64 (zero float/complex calltypes in serial and parallel).
"""

from __future__ import annotations

import numba as nb
import numpy as np

# Shared pre-arithmetic operand bounds (referenced directly by Z3 checks in G6).
MAX_CSR_NODES = 262_144
MAX_HALF_R = 39  # full ball at half_r=39 has 250,016 nodes < MAX_CSR_NODES
MAX_ACT_ABS = 1 << 48
MAX_SRC_ABS = 1 << 44
MAX_P_NUM = 8
MAX_Q_DEN = 64
MAX_RAMP = 64
MAX_DAMP_PRE = 1 << 58
MAX_PATCH_DIM = 128
MAX_Z_HALF = 48
MAX_COL_ACT = 1 << 48
MAX_KAPPA_NUM = 1 << 10
MAX_LP_FP = 1 << 14
MAX_LAM_FP = 1 << 20
MAX_TICK_CAP = 4096
MAX_DR_CAP_FP = 1 << 24
MAX_ORIGIN_LP = 1 << 20
MAX_QUERY_FP = 1 << 40
COL_PRESHIFT_LIM = 1 << 37
MIN_AREF_PRESHIFT = 1 << 22
MAX_SEED_I64 = 1 << 60


@nb.njit(cache=True)
def _pack_coord_key(x: np.int64, y: np.int64, z: np.int64) -> np.int64:
    """Pack integer coordinates in [-1024, 1023]^3 into a strictly monotonic int64 key."""
    off = np.int64(1024)
    return ((x + off) << np.int64(22)) | ((y + off) << np.int64(11)) | (z + off)


@nb.njit(cache=True)
def _bsearch_key(keys: np.ndarray, target: np.int64) -> int:
    """Exact binary search in strictly increasing int64 key array; returns -1 if absent."""
    lo = 0
    hi = keys.shape[0] - 1
    while lo <= hi:
        mid = (lo + hi) >> 1
        kv = keys[mid]
        if kv == target:
            return mid
        if kv < target:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1


@nb.njit(cache=True)
def _sym_div(num: np.int64, den: np.int64) -> np.int64:
    """Exact symmetric round-toward-zero integer division for den > 0."""
    if num >= np.int64(0):
        return num // den
    return -((-num) // den)


@nb.njit(cache=True)
def _site_keep_hash_i64(
    x: np.int64,
    y: np.int64,
    z: np.int64,
    seed_i64: np.int64,
    keep_permille: np.int64,
) -> np.int64:
    """Deterministic positive 31-bit integer site mask (zero uint64, zero nsw overflow)."""
    if keep_permille >= np.int64(1000):
        return np.int64(1)
    m31 = np.int64((1 << 31) - 1)
    off = np.int64(1024)
    h = (seed_i64 ^ (seed_i64 >> np.int64(31))) & m31
    h = (h ^ ((x + off) * np.int64(73856093))) & m31
    h = (h ^ ((y + off) * np.int64(19349663))) & m31
    h = (h ^ ((z + off) * np.int64(83492791))) & m31
    h = ((h ^ (h >> np.int64(16))) * np.int64(668265263)) & m31
    h = ((h ^ (h >> np.int64(13))) * np.int64(1274126177)) & m31
    h = (h ^ (h >> np.int64(16))) & m31
    if (h % np.int64(1000)) < keep_permille:
        return np.int64(1)
    return np.int64(0)


@nb.njit(cache=True)
def build_sparse_csr_ball_numba(
    half_r: int,
    keep_permille: int,
    seed_i64: np.int64,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Build explicit 6-neighbor sparse CSR ball around a 26-node hollow 3x3x3 brick.

    Allocates zero 3D lattice cubes: stores strictly sorted 1D int64 coordinate keys
    and resolves 6-neighbors via binary search. The sealed core (0, 0, 0) is excluded,
    all 26 shell nodes in {-1, 0, 1}^3 minus {(0, 0, 0)} are forced present, and
    outer-boundary nodes record exact Robin radiation numerators robin_num[i] over
    lattice steps exiting the Euclidean ball (never interior percolation vacancies).
    """
    if half_r < 2 or half_r > MAX_HALF_R:
        raise ValueError("half_r outside [2, MAX_HALF_R].")
    if keep_permille < 1 or keep_permille > 1000:
        raise ValueError("keep_permille outside [1, 1000].")
    if seed_i64 < np.int64(0) or seed_i64 > np.int64(MAX_SEED_I64):
        raise ValueError("seed_i64 outside [0, MAX_SEED_I64].")

    hr = np.int64(half_r)
    r2_max = hr * hr
    kp = np.int64(keep_permille)
    n_nodes = np.int64(0)

    for ix in range(-half_r, half_r + 1):
        x = np.int64(ix)
        x2 = x * x
        for iy in range(-half_r, half_r + 1):
            y = np.int64(iy)
            xy2 = x2 + y * y
            if xy2 > r2_max:
                continue
            for iz in range(-half_r, half_r + 1):
                z = np.int64(iz)
                if xy2 + z * z > r2_max:
                    continue
                if x == np.int64(0) and y == np.int64(0) and z == np.int64(0):
                    continue
                is_sh = (
                    x >= np.int64(-1) and x <= np.int64(1)
                    and y >= np.int64(-1) and y <= np.int64(1)
                    and z >= np.int64(-1) and z <= np.int64(1)
                )
                if is_sh or _site_keep_hash_i64(x, y, z, seed_i64, kp) != np.int64(0):
                    if n_nodes >= np.int64(MAX_CSR_NODES):
                        raise OverflowError("CSR node count exceeds MAX_CSR_NODES.")
                    n_nodes += np.int64(1)

    nn = int(n_nodes)
    node_x = np.zeros(nn, dtype=np.int64)
    node_y = np.zeros(nn, dtype=np.int64)
    node_z = np.zeros(nn, dtype=np.int64)
    node_key = np.zeros(nn, dtype=np.int64)
    is_shell_arr = np.zeros(nn, dtype=np.int64)
    robin_num = np.zeros(nn, dtype=np.int64)
    r2_node = np.zeros(nn, dtype=np.int64)

    idx = 0
    for ix in range(-half_r, half_r + 1):
        x = np.int64(ix)
        x2 = x * x
        for iy in range(-half_r, half_r + 1):
            y = np.int64(iy)
            xy2 = x2 + y * y
            if xy2 > r2_max:
                continue
            for iz in range(-half_r, half_r + 1):
                z = np.int64(iz)
                r2 = xy2 + z * z
                if r2 > r2_max:
                    continue
                if x == np.int64(0) and y == np.int64(0) and z == np.int64(0):
                    continue
                is_sh = (
                    x >= np.int64(-1) and x <= np.int64(1)
                    and y >= np.int64(-1) and y <= np.int64(1)
                    and z >= np.int64(-1) and z <= np.int64(1)
                )
                if is_sh or _site_keep_hash_i64(x, y, z, seed_i64, kp) != np.int64(0):
                    node_x[idx] = x
                    node_y[idx] = y
                    node_z[idx] = z
                    node_key[idx] = _pack_coord_key(x, y, z)
                    r2_node[idx] = r2
                    if is_sh:
                        is_shell_arr[idx] = np.int64(1)
                    # Robin radiation numerator over steps exiting the Euclidean ball.
                    rn = np.int64(0)
                    if (x + np.int64(1)) * (x + np.int64(1)) + y * y + z * z > r2_max and x > np.int64(0):
                        rn += x
                    if (x - np.int64(1)) * (x - np.int64(1)) + y * y + z * z > r2_max and x < np.int64(0):
                        rn -= x
                    if x * x + (y + np.int64(1)) * (y + np.int64(1)) + z * z > r2_max and y > np.int64(0):
                        rn += y
                    if x * x + (y - np.int64(1)) * (y - np.int64(1)) + z * z > r2_max and y < np.int64(0):
                        rn -= y
                    if x * x + y * y + (z + np.int64(1)) * (z + np.int64(1)) > r2_max and z > np.int64(0):
                        rn += z
                    if x * x + y * y + (z - np.int64(1)) * (z - np.int64(1)) > r2_max and z < np.int64(0):
                        rn -= z
                    robin_num[idx] = rn
                    idx += 1

    row_ptr = np.zeros(nn + 1, dtype=np.int64)
    for i in range(nn):
        x = node_x[i]
        y = node_y[i]
        z = node_z[i]
        deg = np.int64(0)
        if _bsearch_key(node_key, _pack_coord_key(x + np.int64(1), y, z)) >= 0:
            deg += np.int64(1)
        if _bsearch_key(node_key, _pack_coord_key(x - np.int64(1), y, z)) >= 0:
            deg += np.int64(1)
        if _bsearch_key(node_key, _pack_coord_key(x, y + np.int64(1), z)) >= 0:
            deg += np.int64(1)
        if _bsearch_key(node_key, _pack_coord_key(x, y - np.int64(1), z)) >= 0:
            deg += np.int64(1)
        if _bsearch_key(node_key, _pack_coord_key(x, y, z + np.int64(1))) >= 0:
            deg += np.int64(1)
        if _bsearch_key(node_key, _pack_coord_key(x, y, z - np.int64(1))) >= 0:
            deg += np.int64(1)
        row_ptr[i + 1] = row_ptr[i] + deg

    col_idx = np.zeros(int(row_ptr[nn]), dtype=np.int64)
    for i in range(nn):
        x = node_x[i]
        y = node_y[i]
        z = node_z[i]
        pos = int(row_ptr[i])
        n1 = _bsearch_key(node_key, _pack_coord_key(x + np.int64(1), y, z))
        if n1 >= 0:
            col_idx[pos] = np.int64(n1)
            pos += 1
        n2 = _bsearch_key(node_key, _pack_coord_key(x - np.int64(1), y, z))
        if n2 >= 0:
            col_idx[pos] = np.int64(n2)
            pos += 1
        n3 = _bsearch_key(node_key, _pack_coord_key(x, y + np.int64(1), z))
        if n3 >= 0:
            col_idx[pos] = np.int64(n3)
            pos += 1
        n4 = _bsearch_key(node_key, _pack_coord_key(x, y - np.int64(1), z))
        if n4 >= 0:
            col_idx[pos] = np.int64(n4)
            pos += 1
        n5 = _bsearch_key(node_key, _pack_coord_key(x, y, z + np.int64(1)))
        if n5 >= 0:
            col_idx[pos] = np.int64(n5)
            pos += 1
        n6 = _bsearch_key(node_key, _pack_coord_key(x, y, z - np.int64(1)))
        if n6 >= 0:
            col_idx[pos] = np.int64(n6)
            pos += 1

    return node_x, node_y, node_z, node_key, is_shell_arr, row_ptr, col_idx, robin_num, r2_node


@nb.njit(parallel=True, cache=True)
def step_csr_activity_symplectic_numba(
    row_ptr: np.ndarray,
    col_idx: np.ndarray,
    robin_num: np.ndarray,
    r2_node: np.ndarray,
    act: np.ndarray,
    pi_a: np.ndarray,
    rem: np.ndarray,
    src: np.ndarray,
    p_num: np.int64,
    q_den: np.int64,
    ramp: np.int64,
    damp_mode: np.int64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One symplectic 6-neighbor integer activity step on the explicit sparse CSR graph.

    damp_mode == 0: undamped conservative symplectic leapfrog (bit-identical to dense
      6-neighbor stepper, exact causal light cone at Manhattan distance T - 1).
    damp_mode == 1: critically damped relaxation (15/16 momentum damping) with exact
      outer-ball Robin radiation condition -sym_div(act * robin_num, r2_node) driving
      the field to a true stationary T-independent harmonic potential.
    """
    n_nodes = act.shape[0]
    if n_nodes <= 0 or n_nodes > MAX_CSR_NODES:
        raise ValueError("n_nodes outside [1, MAX_CSR_NODES].")
    if (
        row_ptr.shape[0] != n_nodes + 1
        or robin_num.shape[0] != n_nodes
        or r2_node.shape[0] != n_nodes
        or pi_a.shape[0] != n_nodes
        or rem.shape[0] != n_nodes
        or src.shape[0] != n_nodes
    ):
        raise ValueError("CSR state array shape mismatch.")
    if p_num < np.int64(1) or p_num > np.int64(MAX_P_NUM):
        raise ValueError("p_num outside [1, MAX_P_NUM].")
    if q_den < np.int64(1) or q_den > np.int64(MAX_Q_DEN):
        raise ValueError("q_den outside [1, MAX_Q_DEN].")
    if ramp < np.int64(0) or ramp > np.int64(MAX_RAMP):
        raise ValueError("ramp outside [0, MAX_RAMP].")
    if damp_mode != np.int64(0) and damp_mode != np.int64(1):
        raise ValueError("damp_mode must be 0 or 1.")

    n_edges = col_idx.shape[0]
    if row_ptr[0] != np.int64(0) or row_ptr[n_nodes] != np.int64(n_edges):
        raise ValueError("Invalid CSR row_ptr endpoints.")

    act_lim = np.int64(MAX_ACT_ABS)
    src_lim = np.int64(MAX_SRC_ABS)
    rob_lim = np.int64(3 * MAX_HALF_R)
    r2_lim = np.int64(3 * MAX_HALF_R * MAX_HALF_R)
    for i in range(n_nodes):
        s_e = row_ptr[i]
        e_e = row_ptr[i + 1]
        if s_e < np.int64(0) or e_e < s_e or e_e > np.int64(n_edges):
            raise ValueError("Invalid CSR row_ptr range.")
        if e_e - s_e > np.int64(6):
            raise ValueError("CSR node degree exceeds 6.")
        ai = act[i]
        pi = pi_a[i]
        ri = rem[i]
        si = src[i]
        rni = robin_num[i]
        r2i = r2_node[i]
        if ai > act_lim or ai < -act_lim:
            raise OverflowError("act exceeds MAX_ACT_ABS.")
        if pi > act_lim or pi < -act_lim:
            raise OverflowError("pi_a exceeds MAX_ACT_ABS.")
        if ri >= q_den or ri <= -q_den:
            raise ValueError("rem magnitude must be strictly less than q_den.")
        if si > src_lim or si < -src_lim:
            raise OverflowError("src exceeds MAX_SRC_ABS.")
        if rni < np.int64(0) or rni > rob_lim:
            raise ValueError("robin_num outside [0, 3*MAX_HALF_R].")
        if r2i < np.int64(1) or r2i > r2_lim:
            raise ValueError("r2_node outside [1, 3*MAX_HALF_R^2].")
        for e in range(int(s_e), int(e_e)):
            nb_i = col_idx[e]
            if nb_i < np.int64(0) or nb_i >= np.int64(n_nodes):
                raise ValueError("CSR col_idx out of range.")

    act_next = np.zeros(n_nodes, dtype=np.int64)
    pi_next = np.zeros(n_nodes, dtype=np.int64)
    rem_next = np.zeros(n_nodes, dtype=np.int64)
    ov_flags = np.zeros(n_nodes, dtype=np.int64)
    do_robin = damp_mode == np.int64(1)
    damp_lim = np.int64(MAX_DAMP_PRE)

    for i in nb.prange(n_nodes):
        ai = act[i]
        lap = np.int64(0)
        s_e = int(row_ptr[i])
        e_e = int(row_ptr[i + 1])
        for e in range(s_e, e_e):
            nb_i = int(col_idx[e])
            lap += act[nb_i] - ai
        if do_robin and robin_num[i] > np.int64(0):
            # Local Robin radiation condition: du/dn + (n.x / |x|^2) u = 0.
            lap -= _sym_div(ai * robin_num[i], r2_node[i])
        # Guaranteed safe: |p_num * lap + src * ramp + rem| < 2^59 << 2^63 - 1.
        num = p_num * lap + src[i] * ramp + rem[i]
        delta = _sym_div(num, q_den)
        rn = num - q_den * delta
        pn_raw = pi_a[i] + delta
        if pn_raw > damp_lim or pn_raw < -damp_lim:
            ov_flags[i] = np.int64(1)
            pn = np.int64(0)
        elif do_robin:
            pn = _sym_div(pn_raw * np.int64(15), np.int64(16))
        else:
            pn = pn_raw
        if pn > act_lim or pn < -act_lim:
            ov_flags[i] = np.int64(1)
            pn = np.int64(0)
        an = ai + pn
        if an > act_lim or an < -act_lim:
            ov_flags[i] = np.int64(1)
            an = np.int64(0)
        act_next[i] = an
        pi_next[i] = pn
        rem_next[i] = rn

    if int(np.sum(ov_flags)) > 0:
        raise OverflowError("Post-step activity or momentum exceeds MAX_ACT_ABS.")
    return act_next, pi_next, rem_next


@nb.njit(parallel=True, cache=True)
def integrate_csr_activity_midplane_numba(
    node_x: np.ndarray,
    node_y: np.ndarray,
    node_z: np.ndarray,
    node_key: np.ndarray,
    act: np.ndarray,
    half_r: int,
    x0_lp: np.int64,
    y0_lp: np.int64,
    nx_p: int,
    ny_p: int,
    z_half_lp: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate sparse CSR activity along z in [-z_half_lp, z_half_lp] using 2D arrays only.

    Queries strictly sorted 1D node_key values via binary search (zero 3D patch arrays).
    Excludes the sealed core (0, 0, 0) and skips all points outside x^2+y^2+z^2 <= half_r^2
    so exterior vacuum is never gap-filled. Interior percolation vacancies inside the ball
    are bridged by averaging present 6-neighbors. Accumulates non-negative activity mass
    (positive entries v_eff > 0) and applies one separable [1, 2, 1] smooth (// 16).
    """
    n_nodes = act.shape[0]
    if n_nodes <= 0 or n_nodes > MAX_CSR_NODES:
        raise ValueError("n_nodes outside [1, MAX_CSR_NODES].")
    if (
        node_x.shape[0] != n_nodes
        or node_y.shape[0] != n_nodes
        or node_z.shape[0] != n_nodes
        or node_key.shape[0] != n_nodes
    ):
        raise ValueError("CSR node coordinate/key array shape mismatch.")
    if half_r < 2 or half_r > MAX_HALF_R:
        raise ValueError("half_r outside [2, MAX_HALF_R].")
    xy_lim = np.int64(MAX_ORIGIN_LP)
    if x0_lp > xy_lim or x0_lp < -xy_lim or y0_lp > xy_lim or y0_lp < -xy_lim:
        raise ValueError("x0_lp or y0_lp outside [-MAX_ORIGIN_LP, MAX_ORIGIN_LP].")
    if nx_p < 3 or nx_p > MAX_PATCH_DIM or ny_p < 3 or ny_p > MAX_PATCH_DIM:
        raise ValueError("Patch dimensions outside [3, MAX_PATCH_DIM].")
    if z_half_lp < 1 or z_half_lp > MAX_Z_HALF:
        raise ValueError("z_half_lp outside [1, MAX_Z_HALF].")

    act_lim = np.int64(MAX_ACT_ABS)
    col_lim = np.int64(MAX_COL_ACT)
    prev_k = np.int64(-1)
    for i in range(n_nodes):
        ai = act[i]
        if ai > act_lim or ai < -act_lim:
            raise OverflowError("act exceeds MAX_ACT_ABS.")
        vx = node_x[i]
        vy = node_y[i]
        vz = node_z[i]
        if vx == np.int64(0) and vy == np.int64(0) and vz == np.int64(0):
            raise ValueError("Sealed core (0, 0, 0) must not appear in CSR.")
        kv = node_key[i]
        if kv <= prev_k:
            raise ValueError("node_key must be strictly increasing.")
        prev_k = kv

    r2_max = np.int64(half_r) * np.int64(half_r)
    col_raw = np.zeros((nx_p, ny_p), dtype=np.int64)
    ov_flags = np.zeros(nx_p, dtype=np.int64)

    for ix in nb.prange(nx_p):
        wx = x0_lp + np.int64(ix)
        wx2 = wx * wx
        for iy in range(ny_p):
            wy = y0_lp + np.int64(iy)
            wxy2 = wx2 + wy * wy
            if wxy2 > r2_max:
                continue
            csum = np.int64(0)
            for iz in range(-z_half_lp, z_half_lp + 1):
                wz = np.int64(iz)
                if wxy2 + wz * wz > r2_max:
                    continue
                if wx == np.int64(0) and wy == np.int64(0) and wz == np.int64(0):
                    continue
                pos = _bsearch_key(node_key, _pack_coord_key(wx, wy, wz))
                if pos >= 0:
                    v_eff = act[pos]
                else:
                    n_sum = np.int64(0)
                    n_cnt = np.int64(0)
                    p1 = _bsearch_key(node_key, _pack_coord_key(wx + np.int64(1), wy, wz))
                    if p1 >= 0:
                        n_sum += act[p1]
                        n_cnt += np.int64(1)
                    p2 = _bsearch_key(node_key, _pack_coord_key(wx - np.int64(1), wy, wz))
                    if p2 >= 0:
                        n_sum += act[p2]
                        n_cnt += np.int64(1)
                    p3 = _bsearch_key(node_key, _pack_coord_key(wx, wy + np.int64(1), wz))
                    if p3 >= 0:
                        n_sum += act[p3]
                        n_cnt += np.int64(1)
                    p4 = _bsearch_key(node_key, _pack_coord_key(wx, wy - np.int64(1), wz))
                    if p4 >= 0:
                        n_sum += act[p4]
                        n_cnt += np.int64(1)
                    p5 = _bsearch_key(node_key, _pack_coord_key(wx, wy, wz + np.int64(1)))
                    if p5 >= 0:
                        n_sum += act[p5]
                        n_cnt += np.int64(1)
                    p6 = _bsearch_key(node_key, _pack_coord_key(wx, wy, wz - np.int64(1)))
                    if p6 >= 0:
                        n_sum += act[p6]
                        n_cnt += np.int64(1)
                    if n_cnt > np.int64(0):
                        v_eff = _sym_div(n_sum, n_cnt)
                    else:
                        v_eff = np.int64(0)
                if v_eff > np.int64(0):
                    if csum > col_lim - v_eff:
                        ov_flags[ix] = np.int64(1)
                        csum = col_lim
                    else:
                        csum += v_eff
            col_raw[ix, iy] = csum

    if int(np.sum(ov_flags)) > 0:
        raise OverflowError("Column activity exceeds MAX_COL_ACT.")

    tmp_x = np.zeros((nx_p, ny_p), dtype=np.int64)
    for ix in range(nx_p):
        im = ix - 1 if ix > 0 else 0
        ip = ix + 1 if ix + 1 < nx_p else nx_p - 1
        for iy in range(ny_p):
            tmp_x[ix, iy] = col_raw[im, iy] + (col_raw[ix, iy] << np.int64(1)) + col_raw[ip, iy]

    col_smooth = np.zeros((nx_p, ny_p), dtype=np.int64)
    for ix in range(nx_p):
        for iy in range(ny_p):
            jm = iy - 1 if iy > 0 else 0
            jp = iy + 1 if iy + 1 < ny_p else ny_p - 1
            s16 = tmp_x[ix, jm] + (tmp_x[ix, iy] << np.int64(1)) + tmp_x[ix, jp]
            col_smooth[ix, iy] = s16 >> np.int64(4)

    return col_raw, col_smooth


@nb.njit(cache=True)
def sample_midplane_clock_and_ruler_numba(
    col_smooth: np.ndarray,
    x0_lp: np.int64,
    y0_lp: np.int64,
    lp_fp: np.int64,
    q_x_fp: np.ndarray,
    q_y_fp: np.ndarray,
    a_ref: np.int64,
    kappa_num: np.int64,
    kappa_shift: np.int64,
    tick_fp_0: np.int64,
    lam_fp_0: np.int64,
    lam_fp_query: np.int64,
    dtick_cap: np.int64,
    dr_cap_fp: np.int64,
    gr_mode: int,
    strict_inside: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integer bilinear lookup mapping emergent CSR column activity to (dtick_q, dr_fp).

    Uses floor((cq_s * kappa_num * tick_fp_0) / ar_s) >> kappa_shift for dr_fp,
    rounds dr_fp to reference clock ticks dt_0 = (dr_fp + tick_fp_0 // 2) // tick_fp_0,
    and scales clock ticks by lam_fp_0 / lam_fp_query so broadband polychromatic runs
    receive genuine dispersionless time delay through mid_tick directly.
    gr_mode: 0 = flat, 1 = 1x clock (dtick_q, 0), 2 = 1x ruler (0, dr_fp), 3 = 2x (dtick_q, dr_fp).
    """
    nx_p = col_smooth.shape[0]
    ny_p = col_smooth.shape[1]
    n_q = q_x_fp.shape[0]
    if q_y_fp.shape[0] != n_q:
        raise ValueError("Query coordinate shape mismatch.")
    if nx_p < 2 or nx_p > MAX_PATCH_DIM or ny_p < 2 or ny_p > MAX_PATCH_DIM:
        raise ValueError("col_smooth dimensions outside [2, MAX_PATCH_DIM].")
    xy_lim = np.int64(MAX_ORIGIN_LP)
    if x0_lp > xy_lim or x0_lp < -xy_lim or y0_lp > xy_lim or y0_lp < -xy_lim:
        raise ValueError("x0_lp or y0_lp outside [-MAX_ORIGIN_LP, MAX_ORIGIN_LP].")
    if lp_fp < np.int64(1) or lp_fp > np.int64(MAX_LP_FP):
        raise ValueError("lp_fp outside [1, MAX_LP_FP].")
    if a_ref < np.int64(1):
        raise ValueError("a_ref must be positive.")
    if kappa_num < np.int64(0) or kappa_num > np.int64(MAX_KAPPA_NUM):
        raise ValueError("kappa_num outside [0, MAX_KAPPA_NUM].")
    if kappa_shift < np.int64(0) or kappa_shift > np.int64(24):
        raise ValueError("kappa_shift outside [0, 24].")
    if tick_fp_0 < np.int64(1) or tick_fp_0 > lp_fp:
        raise ValueError("tick_fp_0 outside [1, lp_fp].")
    if lam_fp_0 < np.int64(64) or lam_fp_0 > np.int64(MAX_LAM_FP):
        raise ValueError("lam_fp_0 outside [64, MAX_LAM_FP].")
    if lam_fp_query < np.int64(64) or lam_fp_query > np.int64(MAX_LAM_FP):
        raise ValueError("lam_fp_query outside [64, MAX_LAM_FP].")
    if dtick_cap < np.int64(0) or dtick_cap > np.int64(MAX_TICK_CAP):
        raise ValueError("dtick_cap outside [0, MAX_TICK_CAP].")
    if dr_cap_fp < np.int64(0) or dr_cap_fp > np.int64(MAX_DR_CAP_FP):
        raise ValueError("dr_cap_fp outside [0, MAX_DR_CAP_FP].")
    if dtick_cap * tick_fp_0 < dr_cap_fp:
        raise ValueError("dtick_cap * tick_fp_0 must be >= dr_cap_fp.")
    if gr_mode < 0 or gr_mode > 3:
        raise ValueError("gr_mode outside [0, 3].")
    if strict_inside != 0 and strict_inside != 1:
        raise ValueError("strict_inside must be 0 or 1.")

    q_lim = np.int64(MAX_QUERY_FP)
    for q in range(n_q):
        if q_x_fp[q] > q_lim or q_x_fp[q] < -q_lim or q_y_fp[q] > q_lim or q_y_fp[q] < -q_lim:
            raise ValueError("Query coordinate outside [-MAX_QUERY_FP, MAX_QUERY_FP].")

    col_lim = np.int64(MAX_COL_ACT)
    preshift_lim = np.int64(COL_PRESHIFT_LIM)
    min_aref_pre = np.int64(MIN_AREF_PRESHIFT)
    for ix in range(nx_p):
        for iy in range(ny_p):
            cv = col_smooth[ix, iy]
            if cv < np.int64(0) or cv > col_lim:
                raise OverflowError("col_smooth entry outside [0, MAX_COL_ACT].")
            if cv > preshift_lim and a_ref < min_aref_pre:
                raise ValueError("a_ref too small for col_smooth > COL_PRESHIFT_LIM pre-shift path.")

    out_col = np.zeros(n_q, dtype=np.int64)
    out_dtick = np.zeros(n_q, dtype=np.int64)
    out_dr_fp = np.zeros(n_q, dtype=np.int64)

    x0_fp = x0_lp * lp_fp
    y0_fp = y0_lp * lp_fp
    max_ux = np.int64(nx_p - 1) * lp_fp
    max_uy = np.int64(ny_p - 1) * lp_fp
    half_tick_0 = tick_fp_0 >> np.int64(1)
    half_lam_q = lam_fp_query >> np.int64(1)
    k_mul = kappa_num * tick_fp_0
    same_lam = lam_fp_query == lam_fp_0

    for q in range(n_q):
        ux = q_x_fp[q] - x0_fp
        uy = q_y_fp[q] - y0_fp
        if ux < np.int64(0) or ux > max_ux or uy < np.int64(0) or uy > max_uy:
            if strict_inside != 0:
                raise ValueError("Query coordinate outside midplane col_smooth patch.")
            continue
        ix = int(ux // lp_fp)
        fx = ux - np.int64(ix) * lp_fp
        ix1 = ix + 1 if ix + 1 < nx_p else ix
        iy = int(uy // lp_fp)
        fy = uy - np.int64(iy) * lp_fp
        iy1 = iy + 1 if iy + 1 < ny_p else iy
        w0 = lp_fp - fx
        r0 = (w0 * col_smooth[ix, iy] + fx * col_smooth[ix1, iy]) // lp_fp
        r1 = (w0 * col_smooth[ix, iy1] + fx * col_smooth[ix1, iy1]) // lp_fp
        col_q = ((lp_fp - fy) * r0 + fy * r1) // lp_fp
        out_col[q] = col_q

        if gr_mode == 0 or kappa_num == np.int64(0) or col_q == np.int64(0):
            continue

        if col_q > preshift_lim:
            cq_s = col_q >> np.int64(11)
            ar_s = a_ref >> np.int64(11)
        else:
            cq_s = col_q
            ar_s = a_ref
        prod = cq_s * k_mul
        dr_raw = (prod // ar_s) >> kappa_shift
        if dr_raw > dr_cap_fp:
            dr_raw = dr_cap_fp
        dt_0 = (dr_raw + half_tick_0) // tick_fp_0
        if dt_0 > dtick_cap:
            dt_0 = dtick_cap
        if same_lam:
            dt_q = dt_0
        else:
            # Wavelength-scaled clock tick preserves exact physical time delay across pitches.
            dt_q = (dt_0 * lam_fp_0 + half_lam_q) // lam_fp_query
            if dt_q > dtick_cap:
                dt_q = dtick_cap

        if gr_mode == 1:
            out_dtick[q] = dt_q
        elif gr_mode == 2:
            out_dr_fp[q] = dr_raw
        else:
            out_dtick[q] = dt_q
            out_dr_fp[q] = dr_raw

    return out_col, out_dtick, out_dr_fp

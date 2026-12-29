"""Whole-file AST-v3 pure-integer live percolation and thick waveguide core (Milestone U7c).

Strict Whole-File AST Audit v3 compliance:
  - Allowed imports only: __future__, numba, numpy.
  - Zero float or complex numeric literals, zero true division operators, zero uint64.
  - Zero trig, exp, log, sqrt, hypot, fft, or complex calls anywhere in this module.
  - Zero np.ndarray constructors, zero **= augassign, zero Pow > 3, zero njit signatures.
  - Every np.zeros/empty/full/asarray specifies dtype=np.int64.
  - Pure-int64 Shellsort (zero float sitofp/fptosi instructions in LLVM IR).
  - All scalar, shape, coordinate, weight, rotor, index, INT64_MIN, and overflow
    preconditions are validated sequentially BEFORE any signed int64 (nsw) arithmetic.
"""

from __future__ import annotations

import numba as nb
import numpy as np

# Shared integer fixed-point & safety bounds (imported directly by Z3 in Gate W6).
Q10 = 1 << 10
Q12 = 1 << 12
Q16 = 1 << 16
Q20 = 1 << 20
Q24 = 1 << 24
M30 = (1 << 30) - 1
M60 = (1 << 60) - 1
RMAX_ISQRT64 = 3_037_000_499
R2_LIMIT_I64 = 1 << 62

MAX_STAGE_BRICKS = 262_144
MAX_STAGE_ANCHORS = 262_144
MAX_OCCLUDERS = 16_384
MAX_STAGE_COORD_FP = 1 << 28
MAX_LP_FP = 1 << 15
MAX_LAM_FP = 1 << 20
MAX_PORT_WEIGHT = 1 << 16
MAX_ROTOR_ABS = 1 << 20
MAX_PORTS_ACTIVE = 4_096
MAX_PIXELS_1D = 8_192
MAX_GROUPS = 16
MAX_AMBIENT_SITES = 16_384
MAX_SHOTS = 1_000_000
MAX_SEED_I64 = (1 << 60) - 1
MAX_K_TICK = 4_096
MAX_CLUSTER_QUOTA = 1 << 30  # Q24 * MAX_CLUSTER_QUOTA = 2^54 < 2^63; Hamilton unshifted when total_n * max_w <= 2^60
MAX_PSI_ENTRY_ABS = 1 << 46  # Matches eval_stage_port_pixel_matrix_numba domain (2^12 * 2^46 = 2^58 < 2^62)
MAX_PSI_SORKIN_ABS = 1 << 20
MAX_SORKIN_SLIT_AMP = 2_000_000  # 65536 * 16 * (2e6)^2 = 4.19e18 < 2^62
MAX_SORKIN_REAL = 65_536
MAX_BRICK_COORD_LP = 32_767
BRICK_COORD_OFF = 32_768
MAX_ODD_MODE = 15
MAX_EVAN_X_Q16 = 16 << 16
MAX_HAMILTON_TOTAL = 1 << 60

# Rational pi ~= 205887 / 65536 (error < 4.5e-6) and circular-pore Bessel constants.
PI_Q16 = 205_887
CUT_DEN = 1_000_000
TE11_CUT_NUM = 586_067  # round(j'_{1,1} / pi * 1e6)
TM01_CUT_NUM = 765_480  # round(j_{0,1} / pi * 1e6 = 765479.75)
J01_Q12 = 9_850  # round(2.4048255577 * 4096)
J11P_Q12 = 7_541  # round(1.8411837813 * 4096)

# Brick & anchor constants matching Sparse3DChordStage.
BRICK_SRC_ID = 0
BRICK_RIM_ID = 1
BRICK_OBS_ID = 2
BRICK_DET_ID = 3
ROLE_EMIT_ID = 1
ROLE_PORT_ID = 2
ROLE_PIX_ID = 4

# Odd-mode overlap weights 8 / (m * pi)^2 in parts per 1_000_000 (m = 1, 3, 5, 7, 9, 11, 13, 15).
ODD_OVERLAP_PPM = (810_569, 90_063, 32_423, 16_542, 10_007, 6_699, 4_796, 3_603)


# =============================================================================
# 1. Pure-Int64 Arithmetic, Shellsort, 60-Bit Feistel PRNG, isqrt, AABB Slab
# =============================================================================


@nb.njit(cache=True)
def _abs_i64(x: np.int64) -> np.int64:
    """Safe signed int64 absolute value that rejects INT64_MIN instead of wrapping."""
    min_i64 = -(np.int64(1) << np.int64(62)) * np.int64(2)
    if x == min_i64:
        raise OverflowError("INT64_MIN cannot be negated in signed int64.")
    return x if x >= np.int64(0) else -x


@nb.njit(cache=True)
def _sort_i64_inplace(arr: np.ndarray) -> None:
    """Pure-int64 in-place Shellsort (avoids Numba argsort float sitofp/fptosi IR)."""
    n = np.int64(arr.shape[0])
    gap = n >> np.int64(1)
    while gap > np.int64(0):
        for i in range(gap, n):
            tmp = arr[i]
            j = i
            while j >= gap and arr[j - gap] > tmp:
                arr[j] = arr[j - gap]
                j -= gap
            arr[j] = tmp
        gap = gap >> np.int64(1)


@nb.njit(cache=True)
def isqrt64_safe_wpc(v: np.int64) -> np.int64:
    """Exact integer floor square root for 0 <= v < 2^62 (zero float, zero wrap)."""
    if v < np.int64(0) or v >= np.int64(R2_LIMIT_I64):
        raise ValueError("isqrt64_safe_wpc radicand outside [0, 2^62).")
    if v == np.int64(0):
        return np.int64(0)
    x = np.int64(1)
    t = v
    while t > np.int64(0):
        t = t >> np.int64(2)
        x = x << np.int64(1)
    while True:
        y = (x + v // x) >> np.int64(1)
        if y >= x:
            return x
        if y <= np.int64(RMAX_ISQRT64) and y * y <= v:
            return y
        x = y


@nb.njit(cache=True)
def _feistel_round_f30(r_val: np.int64, rk: np.int64, c_mul: np.int64) -> np.int64:
    """Pure non-negative 30-bit mixing function with every multiply < 2^60."""
    m30 = np.int64(M30)
    v = (r_val ^ rk) & m30
    v = ((v * c_mul) + np.int64(1013904223 & M30)) & m30
    v = v ^ (v >> np.int64(15))
    v = (v * np.int64(374761393)) & m30
    v = v ^ (v >> np.int64(13))
    return v & m30


@nb.njit(cache=True)
def feistel60_perm_i64(x_i64: np.int64, key_i64: np.int64) -> np.int64:
    """4-round invertible 60-bit Feistel bijection on [0, 2^60) in signed int64."""
    if x_i64 < np.int64(0) or x_i64 > np.int64(M60):
        raise ValueError("feistel60_perm_i64 input outside [0, 2^60).")
    if key_i64 < np.int64(0) or key_i64 > np.int64(M60):
        raise ValueError("feistel60_perm_i64 key outside [0, 2^60).")
    m30 = np.int64(M30)
    lo = x_i64 & m30
    hi = (x_i64 >> np.int64(30)) & m30
    k0 = key_i64 & m30
    k1 = (key_i64 >> np.int64(30)) & m30
    c0 = np.int64(668265263)
    c1 = np.int64(850532099)
    c2 = np.int64(739982445)
    c3 = np.int64(548653197)

    rk0 = (k0 ^ np.int64(173528191)) & m30
    f0 = _feistel_round_f30(lo, rk0, c0)
    lo_n = hi ^ f0
    hi = lo
    lo = lo_n

    rk1 = (k1 ^ np.int64(429118243)) & m30
    f1 = _feistel_round_f30(lo, rk1, c1)
    lo_n = hi ^ f1
    hi = lo
    lo = lo_n

    rk2 = ((k0 ^ k1) ^ np.int64(691827361)) & m30
    f2 = _feistel_round_f30(lo, rk2, c2)
    lo_n = hi ^ f2
    hi = lo
    lo = lo_n

    rk3 = ((k0 + k1) ^ np.int64(918273645)) & m30
    f3 = _feistel_round_f30(lo, rk3, c3)
    lo_n = hi ^ f3
    hi = lo
    lo = lo_n

    return ((hi & m30) << np.int64(30)) | (lo & m30)


@nb.njit(cache=True)
def shot_ticket_q24_i64(
    seed_i64: np.int64,
    shot_k: np.int64,
    stream_tag: np.int64,
) -> np.int64:
    """Stateless 24-bit uniform ticket in [0, Q24) keyed by (seed, shot_k, stream_tag)."""
    if seed_i64 < np.int64(0) or seed_i64 > np.int64(MAX_SEED_I64):
        raise ValueError("seed_i64 outside [0, MAX_SEED_I64].")
    if shot_k < np.int64(0) or shot_k >= np.int64(MAX_SHOTS * 8):
        raise ValueError("shot_k outside valid bound.")
    if stream_tag < np.int64(0) or stream_tag >= np.int64(1 << 20):
        raise ValueError("stream_tag outside [0, 2^20).")
    x_in = (stream_tag << np.int64(24)) | (shot_k & np.int64((1 << 24) - 1))
    # Two-stage nonlinear seed mixing breaks related-key correlation across nearby seeds.
    s_mix1 = feistel60_perm_i64(seed_i64, np.int64(798_549_162_871_944_893))
    s_mix2 = feistel60_perm_i64(
        s_mix1 ^ np.int64(416_890_315_642_771_337),
        np.int64(971_385_426_159_037_741),
    )
    h = feistel60_perm_i64(x_in ^ s_mix1, s_mix2)
    return (h >> np.int64(16)) & np.int64(Q24 - 1)


@nb.njit(cache=True)
def aabb_blocked_wpc(
    ax: np.int64,
    ay: np.int64,
    az: np.int64,
    bx: np.int64,
    by: np.int64,
    bz: np.int64,
    occl_lo: np.ndarray,
    occl_hi: np.ndarray,
) -> np.int64:
    """Exact integer open-segment AABB slab test with pre-checked coord bounds (< 2^30 safe)."""
    c_lim = np.int64(MAX_STAGE_COORD_FP)
    if (
        ax < -c_lim or ax > c_lim
        or ay < -c_lim or ay > c_lim
        or az < -c_lim or az > c_lim
        or bx < -c_lim or bx > c_lim
        or by < -c_lim or by > c_lim
        or bz < -c_lim or bz > c_lim
    ):
        raise OverflowError("AABB segment coordinate exceeds MAX_STAGE_COORD_FP.")
    lim = np.int64(1) << np.int64(30)
    n_occ = occl_lo.shape[0]
    for oi in range(n_occ):
        en = np.int64(0)
        ed = np.int64(1)
        xn = np.int64(1)
        xd = np.int64(1)
        hit = np.int64(1)
        for k in range(3):
            if k == 0:
                a = ax
                b = bx
            elif k == 1:
                a = ay
                b = by
            else:
                a = az
                b = bz
            lv = occl_lo[oi, k]
            hv = occl_hi[oi, k]
            if lv < -c_lim or lv > c_lim or hv < -c_lim or hv > c_lim or lv > hv:
                raise OverflowError("AABB box coordinate outside valid range.")
            d = b - a
            lo = lv - a
            hi = hv - a
            if d >= lim or d <= -lim or lo >= lim or lo <= -lim or hi >= lim or hi <= -lim:
                raise OverflowError("AABB slab operand exceeds 2^30 cross-multiply bound.")
            if d == np.int64(0):
                if lo >= np.int64(0) or hi <= np.int64(0):
                    hit = np.int64(0)
                    break
                continue
            if d < np.int64(0):
                d = -d
                tmp = lo
                lo = -hi
                hi = -tmp
            if lo * ed > en * d:
                en = lo
                ed = d
            if hi * xd < xn * d:
                xn = hi
                xd = d
        if hit == np.int64(1) and en * xd < xn * ed:
            return np.int64(1)
    return np.int64(0)


# =============================================================================
# 2. Sparse3DChordStage Hollow-Brick Validator & 3-Axis Merged RIM/OBS AABBs
# =============================================================================


@nb.njit(cache=True)
def _pack_lp_zyx(x: np.int64, y: np.int64, z: np.int64) -> np.int64:
    off = np.int64(BRICK_COORD_OFF)
    return ((z + off) << np.int64(34)) | ((y + off) << np.int64(17)) | (x + off)


@nb.njit(cache=True)
def _bsearch_i64(arr: np.ndarray, target: np.int64) -> np.int64:
    lo = np.int64(0)
    hi = np.int64(arr.shape[0] - 1)
    while lo <= hi:
        mid = (lo + hi) >> np.int64(1)
        kv = arr[mid]
        if kv == target:
            return mid
        if kv < target:
            lo = mid + np.int64(1)
        else:
            hi = mid - np.int64(1)
    return np.int64(-1)


@nb.njit(cache=True)
def _merge_touching_boxes(lo_buf: np.ndarray, hi_buf: np.ndarray, n_occ: np.int64) -> np.int64:
    """Iteratively merge equal-cross-section touching boxes along x, y, and z."""
    alive = np.full(n_occ, np.int64(1), dtype=np.int64)
    changed = np.int64(1)
    while changed == np.int64(1):
        changed = np.int64(0)
        for i in range(n_occ):
            if alive[i] == np.int64(0):
                continue
            for j in range(i + np.int64(1), n_occ):
                if alive[j] == np.int64(0):
                    continue
                for axis in range(3):
                    a1 = (axis + 1) % 3
                    a2 = (axis + 2) % 3
                    if (
                        lo_buf[i, a1] == lo_buf[j, a1]
                        and hi_buf[i, a1] == hi_buf[j, a1]
                        and lo_buf[i, a2] == lo_buf[j, a2]
                        and hi_buf[i, a2] == hi_buf[j, a2]
                    ):
                        if hi_buf[i, axis] >= lo_buf[j, axis] and lo_buf[i, axis] <= hi_buf[j, axis]:
                            if lo_buf[j, axis] < lo_buf[i, axis]:
                                lo_buf[i, axis] = lo_buf[j, axis]
                            if hi_buf[j, axis] > hi_buf[i, axis]:
                                hi_buf[i, axis] = hi_buf[j, axis]
                            alive[j] = np.int64(0)
                            changed = np.int64(1)
                            break
    out_n = np.int64(0)
    for i in range(n_occ):
        if alive[i] == np.int64(1):
            for k in range(3):
                lo_buf[out_n, k] = lo_buf[i, k]
                hi_buf[out_n, k] = hi_buf[i, k]
            out_n += np.int64(1)
    return out_n


@nb.njit(cache=True)
def extract_and_validate_stage_bricks_numba(
    brick_cell_lp: np.ndarray,
    brick_mask: np.ndarray,
    brick_kind: np.ndarray,
    anchor_xyz_fp: np.ndarray,
    anchor_brick: np.ndarray,
    anchor_role: np.ndarray,
    lp_fp: np.int64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate all Sparse3DChordStage bricks/anchors and extract 3-axis merged RIM/OBS AABBs."""
    n_b = brick_cell_lp.shape[0]
    n_a = anchor_xyz_fp.shape[0]
    if n_b < 0 or n_b > MAX_STAGE_BRICKS:
        raise ValueError("brick count outside [0, MAX_STAGE_BRICKS].")
    if brick_cell_lp.shape[1] != 3:
        raise ValueError("brick_cell_lp must have shape (N_b, 3).")
    if brick_mask.shape[0] != n_b or brick_kind.shape[0] != n_b:
        raise ValueError("brick array shape mismatch.")
    if n_a < 0 or n_a > MAX_STAGE_ANCHORS:
        raise ValueError("anchor count outside [0, MAX_STAGE_ANCHORS].")
    if anchor_xyz_fp.shape[1] != 3:
        raise ValueError("anchor_xyz_fp must have shape (N_a, 3).")
    if anchor_brick.shape[0] != n_a or anchor_role.shape[0] != n_a:
        raise ValueError("anchor array shape mismatch.")
    if lp_fp <= np.int64(0) or lp_fp > np.int64(MAX_LP_FP) or (lp_fp & np.int64(1)) != np.int64(0):
        raise ValueError("lp_fp must be even and in [2, MAX_LP_FP].")

    half_b = (np.int64(3) * lp_fp) >> np.int64(1)
    core_half = lp_fp >> np.int64(1)
    all26 = np.int64((1 << 26) - 1)
    coord_lim = np.int64(MAX_BRICK_COORD_LP)
    c_lim = np.int64(MAX_STAGE_COORD_FP)
    core_keys = np.empty(n_b, dtype=np.int64)
    sorted_keys = np.empty(n_b, dtype=np.int64)
    n_shell = np.int64(0)
    n_rim_obs = np.int64(0)

    for i in range(n_b):
        bx = brick_cell_lp[i, 0]
        by = brick_cell_lp[i, 1]
        bz = brick_cell_lp[i, 2]
        if (
            bx < -coord_lim or bx > coord_lim
            or by < -coord_lim or by > coord_lim
            or bz < -coord_lim or bz > coord_lim
        ):
            raise ValueError("brick coordinate exceeds MAX_BRICK_COORD_LP.")
        abx = bx if bx >= np.int64(0) else -bx
        aby = by if by >= np.int64(0) else -by
        abz = bz if bz >= np.int64(0) else -bz
        if abx * lp_fp + half_b > c_lim or aby * lp_fp + half_b > c_lim or abz * lp_fp + half_b > c_lim:
            raise ValueError("brick extent exceeds MAX_STAGE_COORD_FP.")
        mk = brick_mask[i]
        if mk <= np.int64(0) or mk > all26:
            raise ValueError("brick_mask outside [1, 2^26 - 1].")
        kd = brick_kind[i]
        if kd < np.int64(BRICK_SRC_ID) or kd > np.int64(BRICK_DET_ID):
            raise ValueError("brick_kind outside [0, 3].")
        for bit in range(26):
            if ((mk >> np.int64(bit)) & np.int64(1)) == np.int64(1):
                n_shell += np.int64(1)
        if kd == np.int64(BRICK_RIM_ID) or kd == np.int64(BRICK_OBS_ID):
            n_rim_obs += np.int64(1)
        pk = _pack_lp_zyx(bx, by, bz)
        core_keys[i] = pk
        sorted_keys[i] = pk

    _sort_i64_inplace(sorted_keys)
    for i in range(1, n_b):
        if sorted_keys[i] == sorted_keys[i - 1]:
            raise ValueError("Duplicate brick core detected in Sparse3DChordStage.")

    for i in range(n_b):
        bx = brick_cell_lp[i, 0]
        by = brick_cell_lp[i, 1]
        bz = brick_cell_lp[i, 2]
        mk = brick_mask[i]
        bit = np.int64(0)
        for ox in range(-1, 2):
            for oy in range(-1, 2):
                for oz in range(-1, 2):
                    if ox == 0 and oy == 0 and oz == 0:
                        continue
                    if ((mk >> bit) & np.int64(1)) == np.int64(1):
                        sk = _pack_lp_zyx(bx + np.int64(ox), by + np.int64(oy), bz + np.int64(oz))
                        if _bsearch_i64(sorted_keys, sk) >= np.int64(0):
                            raise ValueError("Brick shell cell collides with another brick sealed core.")
                    bit += np.int64(1)

    n_attached = np.int64(0)
    for a in range(n_a):
        ax = anchor_xyz_fp[a, 0]
        ay = anchor_xyz_fp[a, 1]
        az = anchor_xyz_fp[a, 2]
        if ax < -c_lim or ax > c_lim or ay < -c_lim or ay > c_lim or az < -c_lim or az > c_lim:
            raise ValueError("anchor coordinate exceeds MAX_STAGE_COORD_FP.")
        rl = anchor_role[a]
        if rl != np.int64(ROLE_EMIT_ID) and rl != np.int64(ROLE_PORT_ID) and rl != np.int64(ROLE_PIX_ID):
            raise ValueError("anchor_role outside {EMIT, PORT, PIX}.")
        bi = anchor_brick[a]
        if bi < np.int64(-1) or bi >= np.int64(n_b):
            raise ValueError("anchor_brick index out of bounds.")
        if bi >= np.int64(0):
            n_attached += np.int64(1)
            bk = brick_kind[bi]
            if rl == np.int64(ROLE_EMIT_ID) and bk != np.int64(BRICK_SRC_ID):
                raise ValueError("ROLE_EMIT anchor must attach to BRICK_SRC.")
            if rl == np.int64(ROLE_PIX_ID) and bk != np.int64(BRICK_DET_ID):
                raise ValueError("ROLE_PIX anchor must attach to BRICK_DET.")
            dx = _abs_i64(ax - brick_cell_lp[bi, 0] * lp_fp)
            dy = _abs_i64(ay - brick_cell_lp[bi, 1] * lp_fp)
            dz = _abs_i64(az - brick_cell_lp[bi, 2] * lp_fp)
            mx = dx if dx >= dy else dy
            if dz > mx:
                mx = dz
            if mx > half_b or mx < core_half:
                raise ValueError("Attached anchor must lie on outer brick shell, not sealed core.")

    if n_rim_obs == np.int64(0):
        stats0 = np.asarray([n_b, n_shell, 0, n_attached], dtype=np.int64)
        return np.zeros((0, 3), dtype=np.int64), np.zeros((0, 3), dtype=np.int64), stats0

    occ_keys = np.empty(n_rim_obs, dtype=np.int64)
    pos = np.int64(0)
    for i in range(n_b):
        kd = brick_kind[i]
        if kd == np.int64(BRICK_RIM_ID) or kd == np.int64(BRICK_OBS_ID):
            occ_keys[pos] = core_keys[i]
            pos += np.int64(1)
    _sort_i64_inplace(occ_keys)
    mask17 = np.int64((1 << 17) - 1)
    off = np.int64(BRICK_COORD_OFF)

    lo_buf = np.empty((n_rim_obs, 3), dtype=np.int64)
    hi_buf = np.empty((n_rim_obs, 3), dtype=np.int64)
    n_occ = np.int64(0)
    cur_x0 = np.int64(0)
    cur_x1 = np.int64(0)
    cur_y = np.int64(0)
    cur_z = np.int64(0)
    for i in range(n_rim_obs):
        pk = occ_keys[i]
        bx = (pk & mask17) - off
        by = ((pk >> np.int64(17)) & mask17) - off
        bz = ((pk >> np.int64(34)) & mask17) - off
        if i == 0:
            cur_x0 = bx
            cur_x1 = bx
            cur_y = by
            cur_z = bz
        elif bz == cur_z and by == cur_y and (bx - cur_x1) <= np.int64(3):
            cur_x1 = bx
        else:
            lo_buf[n_occ, 0] = cur_x0 * lp_fp - half_b
            lo_buf[n_occ, 1] = cur_y * lp_fp - half_b
            lo_buf[n_occ, 2] = cur_z * lp_fp - half_b
            hi_buf[n_occ, 0] = cur_x1 * lp_fp + half_b
            hi_buf[n_occ, 1] = cur_y * lp_fp + half_b
            hi_buf[n_occ, 2] = cur_z * lp_fp + half_b
            n_occ += np.int64(1)
            cur_x0 = bx
            cur_x1 = bx
            cur_y = by
            cur_z = bz
    lo_buf[n_occ, 0] = cur_x0 * lp_fp - half_b
    lo_buf[n_occ, 1] = cur_y * lp_fp - half_b
    lo_buf[n_occ, 2] = cur_z * lp_fp - half_b
    hi_buf[n_occ, 0] = cur_x1 * lp_fp + half_b
    hi_buf[n_occ, 1] = cur_y * lp_fp + half_b
    hi_buf[n_occ, 2] = cur_z * lp_fp + half_b
    n_occ += np.int64(1)

    n_occ = _merge_touching_boxes(lo_buf, hi_buf, n_occ)
    if n_occ > np.int64(MAX_OCCLUDERS):
        raise ValueError("Merged occluder count exceeds MAX_OCCLUDERS.")
    occl_lo = np.empty((n_occ, 3), dtype=np.int64)
    occl_hi = np.empty((n_occ, 3), dtype=np.int64)
    for oi in range(n_occ):
        for k in range(3):
            occl_lo[oi, k] = lo_buf[oi, k]
            occl_hi[oi, k] = hi_buf[oi, k]
    stats = np.asarray([n_b, n_shell, n_rim_obs, n_attached], dtype=np.int64)
    return occl_lo, occl_hi, stats


# =============================================================================
# 3. Single-Port Chord Matrix & Live Per-Shot Bond-Percolation Routers
# =============================================================================


@nb.njit(cache=True)
def _rs1_weight_q10_i64(r: np.int64, l_ref_fp: np.int64, rs1_mode: np.int64) -> np.int64:
    """Pure-integer Rayleigh-Sommerfeld obliquity weight in Q10 (0=unit, 1=2D, 2=3D)."""
    if rs1_mode == np.int64(0):
        return np.int64(1)
    if r <= np.int64(0):
        return np.int64(0)
    lr = l_ref_fp if l_ref_fp > np.int64(0) else r
    if r <= lr:
        return np.int64(Q10)
    cos_q12 = (lr << np.int64(12)) // r
    if rs1_mode == np.int64(2):
        return (cos_q12 * cos_q12) >> np.int64(14)
    sc_q12 = isqrt64_safe_wpc(cos_q12 << np.int64(12))
    return (cos_q12 * sc_q12) >> np.int64(14)


@nb.njit(cache=True)
def _check_chord_geometry_inputs(
    port_xyz: np.ndarray,
    port_w: np.ndarray,
    port_tick: np.ndarray,
    port_open: np.ndarray,
    pix_xyz: np.ndarray,
    occl_lo: np.ndarray,
    occl_hi: np.ndarray,
    lam_fp: np.int64,
    nt: np.int64,
    rot_p: np.ndarray,
    rot_q: np.ndarray,
    rs1_mode: np.int64,
    l_ref_fp: np.int64,
    use_emit_chord: np.int64,
    emit_xyz: np.ndarray,
) -> None:
    n_p = port_xyz.shape[0]
    n_d = pix_xyz.shape[0]
    n_o = occl_lo.shape[0]
    if n_p < 1 or n_p > MAX_PORTS_ACTIVE:
        raise ValueError("port count outside [1, MAX_PORTS_ACTIVE].")
    if n_d < 1 or n_d > MAX_PIXELS_1D:
        raise ValueError("pixel count outside [1, MAX_PIXELS_1D].")
    if port_xyz.shape[1] != 3 or pix_xyz.shape[1] != 3:
        raise ValueError("anchor coordinate arrays must have 3 columns.")
    if port_w.shape[0] != n_p or port_tick.shape[0] != n_p or port_open.shape[0] != n_p:
        raise ValueError("port array shape mismatch.")
    if n_o > MAX_OCCLUDERS or occl_hi.shape[0] != n_o:
        raise ValueError("occluder array shape mismatch or exceeds MAX_OCCLUDERS.")
    if n_o > 0 and (occl_lo.shape[1] != 3 or occl_hi.shape[1] != 3):
        raise ValueError("occluder boxes must have 3 columns.")
    if lam_fp <= np.int64(0) or lam_fp > np.int64(MAX_LAM_FP):
        raise ValueError("lam_fp outside [1, MAX_LAM_FP].")
    if nt < 4 or nt > 1024 or (nt & (nt - 1)) != 0:
        raise ValueError("nt must be a power of 2 in [4, 1024].")
    if rot_p.shape[0] != nt or rot_q.shape[0] != nt:
        raise ValueError("rotor table length mismatch.")
    if rs1_mode < np.int64(0) or rs1_mode > np.int64(2):
        raise ValueError("rs1_mode outside {0, 1, 2}.")
    if l_ref_fp < np.int64(0) or l_ref_fp > np.int64(MAX_STAGE_COORD_FP):
        raise ValueError("l_ref_fp outside [0, MAX_STAGE_COORD_FP].")
    if use_emit_chord != np.int64(0) and use_emit_chord != np.int64(1):
        raise ValueError("use_emit_chord must be 0 or 1.")
    c_lim = np.int64(MAX_STAGE_COORD_FP)
    if use_emit_chord == np.int64(1):
        if emit_xyz.shape[0] != 3:
            raise ValueError("emit_xyz must have length 3.")
        for k in range(3):
            if emit_xyz[k] < -c_lim or emit_xyz[k] > c_lim:
                raise ValueError("emit_xyz coordinate exceeds MAX_STAGE_COORD_FP.")
    for i in range(n_p):
        if (
            port_xyz[i, 0] < -c_lim or port_xyz[i, 0] > c_lim
            or port_xyz[i, 1] < -c_lim or port_xyz[i, 1] > c_lim
            or port_xyz[i, 2] < -c_lim or port_xyz[i, 2] > c_lim
        ):
            raise ValueError("port coordinate exceeds MAX_STAGE_COORD_FP.")
        if port_w[i] < np.int64(0) or port_w[i] > np.int64(MAX_PORT_WEIGHT):
            raise ValueError("port_w outside [0, MAX_PORT_WEIGHT].")
        if port_open[i] != np.int64(0) and port_open[i] != np.int64(1):
            raise ValueError("port_open must be 0 or 1.")
        if port_tick[i] < np.int64(-nt) or port_tick[i] >= np.int64(nt * 2):
            raise ValueError("port_tick outside safe range.")
    for j in range(n_d):
        if (
            pix_xyz[j, 0] < -c_lim or pix_xyz[j, 0] > c_lim
            or pix_xyz[j, 1] < -c_lim or pix_xyz[j, 1] > c_lim
            or pix_xyz[j, 2] < -c_lim or pix_xyz[j, 2] > c_lim
        ):
            raise ValueError("pixel coordinate exceeds MAX_STAGE_COORD_FP.")
    for o in range(n_o):
        for k in range(3):
            lv = occl_lo[o, k]
            hv = occl_hi[o, k]
            if lv < -c_lim or lv > c_lim or hv < -c_lim or hv > c_lim:
                raise ValueError("occluder coordinate exceeds MAX_STAGE_COORD_FP.")
            if lv > hv:
                raise ValueError("occluder lo > hi.")
    r_lim = np.int64(MAX_ROTOR_ABS)
    for c in range(nt):
        pv = rot_p[c]
        qv = rot_q[c]
        if pv < -r_lim or pv > r_lim or qv < -r_lim or qv > r_lim:
            raise ValueError("rotor entry exceeds MAX_ROTOR_ABS.")


@nb.njit(parallel=True, cache=True)
def eval_stage_port_pixel_matrix_numba(
    port_xyz: np.ndarray,
    port_w: np.ndarray,
    port_tick: np.ndarray,
    port_open: np.ndarray,
    pix_xyz: np.ndarray,
    occl_lo: np.ndarray,
    occl_hi: np.ndarray,
    lam_fp: np.int64,
    nt: np.int64,
    rot_p: np.ndarray,
    rot_q: np.ndarray,
    rs1_mode: np.int64,
    l_ref_fp: np.int64,
    use_emit_chord: np.int64,
    emit_xyz: np.ndarray,
) -> np.ndarray:
    """Evaluate exact int64 single-port chord amplitudes psi_port[n_ports, n_pix, 2]."""
    _check_chord_geometry_inputs(
        port_xyz, port_w, port_tick, port_open, pix_xyz, occl_lo, occl_hi,
        lam_fp, nt, rot_p, rot_q, rs1_mode, l_ref_fp, use_emit_chord, emit_xyz,
    )
    n_p = port_xyz.shape[0]
    n_d = pix_xyz.shape[0]
    n_o = occl_lo.shape[0]
    nt_mask = nt - np.int64(1)
    lam_mask = lam_fp - np.int64(1)
    is_pow2_lam = (lam_fp & lam_mask) == np.int64(0)
    res1 = np.zeros(n_p, dtype=np.int64)
    if use_emit_chord == np.int64(1):
        ex = emit_xyz[0]
        ey = emit_xyz[1]
        ez = emit_xyz[2]
        for i in range(n_p):
            sdx = port_xyz[i, 0] - ex
            sdy = port_xyz[i, 1] - ey
            sdz = port_xyz[i, 2] - ez
            r1 = isqrt64_safe_wpc(sdx * sdx + sdy * sdy + sdz * sdz)
            res1[i] = (r1 & lam_mask) if is_pow2_lam else (r1 % lam_fp)

    psi_port = np.zeros((n_p, n_d, 2), dtype=np.int64)
    for j in nb.prange(n_d):
        bx = pix_xyz[j, 0]
        by = pix_xyz[j, 1]
        bz = pix_xyz[j, 2]
        for i in range(n_p):
            if port_open[i] == np.int64(0) or port_w[i] == np.int64(0):
                continue
            ax = port_xyz[i, 0]
            ay = port_xyz[i, 1]
            az = port_xyz[i, 2]
            if n_o > 0 and aabb_blocked_wpc(ax, ay, az, bx, by, bz, occl_lo, occl_hi) == np.int64(1):
                continue
            dx = bx - ax
            dy = by - ay
            dz = bz - az
            r = isqrt64_safe_wpc(dx * dx + dy * dy + dz * dz)
            r_tot = r + res1[i]
            rem = (r_tot & lam_mask) if is_pow2_lam else (r_tot % lam_fp)
            c = (((rem * nt) // lam_fp) + port_tick[i]) & nt_mask
            rw = _rs1_weight_q10_i64(r, l_ref_fp, rs1_mode)
            eff_w = port_w[i] * rw
            psi_port[i, j, 0] = eff_w * rot_p[c]
            psi_port[i, j, 1] = eff_w * rot_q[c]
    return psi_port


@nb.njit(cache=True)
def _hamilton_i64_into(
    weights: np.ndarray,
    n_bins: np.int64,
    total_n: np.int64,
    out_q: np.ndarray,
    tie_parity: np.int64,
    used_flag: np.ndarray,
) -> None:
    """Largest-remainder Hamilton apportionment (unshifted/exact when total_n * max_weight <= 2^60)."""
    for j in range(n_bins):
        out_q[j] = np.int64(0)
        used_flag[j] = np.int64(0)
    if total_n <= np.int64(0):
        return
    if total_n > np.int64(MAX_HAMILTON_TOTAL):
        raise OverflowError("Hamilton total_n exceeds 2^60 safety bound.")
    w_sum = np.int64(0)
    w_max = np.int64(0)
    for j in range(n_bins):
        wv = weights[j]
        if wv > np.int64(0):
            w_sum += wv
            if wv > w_max:
                w_max = wv
    if w_sum <= np.int64(0):
        return
    sh = np.int64(0)
    lim = np.int64(MAX_HAMILTON_TOTAL)
    while (w_max >> sh) > np.int64(0) and total_n > (lim // (w_max >> sh)):
        sh += np.int64(1)
    if sh > np.int64(0):
        w_sum = np.int64(0)
        for j in range(n_bins):
            wv = weights[j] >> sh
            if wv < np.int64(0):
                wv = np.int64(0)
            used_flag[j] = wv
            w_sum += wv
        if w_sum <= np.int64(0):
            best = np.int64(0)
            for j in range(1, n_bins):
                if weights[j] > weights[best]:
                    best = j
            for j in range(n_bins):
                out_q[j] = np.int64(0)
            out_q[best] = total_n
            return
    else:
        for j in range(n_bins):
            used_flag[j] = weights[j]

    assigned = np.int64(0)
    for j in range(n_bins):
        wv = used_flag[j]
        if wv > np.int64(0):
            q = (total_n * wv) // w_sum
            out_q[j] = q
            assigned += q
    rem_need = total_n - assigned
    chosen_flag = np.zeros(n_bins, dtype=np.int64)
    for _ in range(rem_need):
        best_j = np.int64(-1)
        best_r = np.int64(-1)
        for j in range(n_bins):
            if chosen_flag[j] != np.int64(0):
                continue
            wv = used_flag[j]
            if wv <= np.int64(0):
                continue
            rj = (total_n * wv) % w_sum
            if rj > best_r:
                best_r = rj
                best_j = j
            elif rj == best_r and best_j >= np.int64(0):
                if tie_parity != np.int64(0) and j > best_j:
                    best_j = j
        if best_j >= np.int64(0):
            out_q[best_j] += np.int64(1)
            chosen_flag[best_j] = np.int64(1)


@nb.njit(cache=True)
def _route_one_cluster_keep_and_slide(
    n_groups: np.int64,
    n_d: np.int64,
    grp_psi_x: np.ndarray,
    grp_psi_y: np.ndarray,
    grp_w: np.ndarray,
    k_tick: np.int64,
    entry_g: np.int64,
    ticket_q24: np.int64,
) -> tuple[np.int64, np.int64, np.int64]:
    """Exact integer Keep-and-Slide draw; drops fully shadowed groups instead of blocking lit ones."""
    max_abs = np.int64(0)
    for j in range(n_d):
        sx = np.int64(0)
        sy = np.int64(0)
        for g in range(n_groups):
            vx = grp_psi_x[g, j]
            vy = grp_psi_y[g, j]
            ax = _abs_i64(vx)
            ay = _abs_i64(vy)
            if ax > max_abs:
                max_abs = ax
            if ay > max_abs:
                max_abs = ay
            sx += vx
            sy += vy
        asx = _abs_i64(sx)
        asy = _abs_i64(sy)
        if asx > max_abs:
            max_abs = asx
        if asy > max_abs:
            max_abs = asy
    # Adaptive shift keeps squared amplitudes safe in int64 (~2.5e-7 relative precision).
    sh_amp = np.int64(0)
    while (max_abs >> sh_amp) > np.int64(4_000_000):
        sh_amp += np.int64(1)

    solo_w = np.zeros(n_d, dtype=np.int64)
    q_entry = np.zeros(n_d, dtype=np.int64)
    tmp_buf = np.zeros(n_d, dtype=np.int64)
    eff_w = np.zeros(n_groups, dtype=np.int64)
    lit_tot_w = np.int64(0)
    n_lit_g = np.int64(0)
    for g in range(n_groups):
        if grp_w[g] <= np.int64(0):
            continue
        g_w_sum = np.int64(0)
        for j in range(n_d):
            px = grp_psi_x[g, j] >> sh_amp
            py = grp_psi_y[g, j] >> sh_amp
            g_w_sum += px * px + py * py
        if g_w_sum > np.int64(0):
            eff_w[g] = grp_w[g]
            lit_tot_w += grp_w[g]
            n_lit_g += np.int64(1)

    # Return blocked ONLY when the entry group itself has zero solo intensity on all pixels.
    if eff_w[entry_g] <= np.int64(0):
        return np.int64(-1), np.int64(-1), np.int64(0)

    m_c = k_tick * lit_tot_w
    m_entry = k_tick * eff_w[entry_g]
    ticket = (ticket_q24 * m_entry) >> np.int64(24)

    for j in range(n_d):
        px = grp_psi_x[entry_g, j] >> sh_amp
        py = grp_psi_y[entry_g, j] >> sh_amp
        solo_w[j] = px * px + py * py

    if n_lit_g <= np.int64(1):
        _hamilton_i64_into(solo_w, n_d, m_entry, q_entry, np.int64(0), tmp_buf)
        cum = np.int64(0)
        for j in range(n_d):
            cum += q_entry[j]
            if ticket < cum:
                return j, j, np.int64(0)
        return np.int64(-1), np.int64(-1), np.int64(0)

    q_solo = np.zeros((n_groups, n_d), dtype=np.int64)
    joint_w = np.zeros(n_d, dtype=np.int64)
    q_joint = np.zeros(n_d, dtype=np.int64)
    for g in range(n_groups):
        if eff_w[g] <= np.int64(0):
            continue
        for j in range(n_d):
            px = grp_psi_x[g, j] >> sh_amp
            py = grp_psi_y[g, j] >> sh_amp
            solo_w[j] = px * px + py * py
        _hamilton_i64_into(solo_w, n_d, k_tick * eff_w[g], tmp_buf, np.int64(0), q_joint)
        for j in range(n_d):
            q_solo[g, j] = tmp_buf[j]

    joint_w_sum = np.int64(0)
    for j in range(n_d):
        sx = np.int64(0)
        sy = np.int64(0)
        for g in range(n_groups):
            if eff_w[g] <= np.int64(0):
                continue
            sx += grp_psi_x[g, j]
            sy += grp_psi_y[g, j]
        px = sx >> sh_amp
        py = sy >> sh_amp
        wv = px * px + py * py
        joint_w[j] = wv
        joint_w_sum += wv
    if joint_w_sum <= np.int64(0):
        return np.int64(-1), np.int64(-1), np.int64(0)
    _hamilton_i64_into(joint_w, n_d, m_c, q_joint, np.int64(0), tmp_buf)

    keep_entry = np.zeros(n_d, dtype=np.int64)
    def_entry = np.zeros(n_d, dtype=np.int64)
    s_plus = np.zeros(n_d, dtype=np.int64)
    rem_d = np.zeros(n_groups, dtype=np.int64)
    g_w = np.zeros(n_groups, dtype=np.int64)
    g_q = np.zeros(n_groups, dtype=np.int64)
    g_tmp = np.zeros(n_groups, dtype=np.int64)
    for j in range(n_d):
        q_sum_j = np.int64(0)
        for g in range(n_groups):
            q_sum_j += q_solo[g, j]
        qj = q_joint[j]
        if qj >= q_sum_j:
            keep_entry[j] = q_solo[entry_g, j]
            s_plus[j] = qj - q_sum_j
        else:
            for g in range(n_groups):
                g_w[g] = q_solo[g, j]
            _hamilton_i64_into(g_w, n_groups, qj, g_q, j & np.int64(1), g_tmp)
            keep_entry[j] = g_q[entry_g]
            for g in range(n_groups):
                d_gj = q_solo[g, j] - g_q[g]
                rem_d[g] += d_gj
                if g == entry_g:
                    def_entry[j] = d_gj

    cum_s = np.int64(0)
    solo_pix = np.int64(-1)
    off = np.int64(0)
    for j in range(n_d):
        qv = q_solo[entry_g, j]
        if ticket < cum_s + qv:
            solo_pix = j
            off = ticket - cum_s
            break
        cum_s += qv
    if solo_pix < np.int64(0):
        return np.int64(-1), np.int64(-1), np.int64(0)

    if off < keep_entry[solo_pix]:
        return solo_pix, solo_pix, np.int64(0)

    rank = off - keep_entry[solo_pix]
    for j in range(solo_pix):
        rank += def_entry[j]

    cum_p = np.int64(0)
    hit_pix = solo_pix
    for j in range(n_d):
        sp = s_plus[j]
        if sp <= np.int64(0):
            continue
        _hamilton_i64_into(rem_d, n_groups, sp, g_q, j & np.int64(1), g_tmp)
        for g in range(n_groups):
            rem_d[g] -= g_q[g]
        add_e = g_q[entry_g]
        if add_e > np.int64(0):
            if rank < cum_p + add_e:
                hit_pix = j
                break
            cum_p += add_e
    return hit_pix, solo_pix, _abs_i64(hit_pix - solo_pix)


@nb.njit(cache=True)
def _check_live_shot_inputs(
    seed_i64: np.int64,
    shot_offset: np.int64,
    n_shots: np.int64,
    p_bond_q24: np.int64,
    n_ambient_sites: np.int64,
    port_ambient_idx: np.ndarray,
    port_gid: np.ndarray,
    port_w: np.ndarray,
    port_open: np.ndarray,
    shutter_sched_gid: np.ndarray,
    n_groups: np.int64,
    k_tick: np.int64,
) -> None:
    n_p = port_ambient_idx.shape[0]
    if n_p < 1 or n_p > MAX_PORTS_ACTIVE:
        raise ValueError("port count outside [1, MAX_PORTS_ACTIVE].")
    if seed_i64 < np.int64(0) or seed_i64 > np.int64(MAX_SEED_I64):
        raise ValueError("seed_i64 outside [0, MAX_SEED_I64].")
    if n_shots < np.int64(1) or n_shots > np.int64(MAX_SHOTS):
        raise ValueError("n_shots outside [1, MAX_SHOTS].")
    max_shot_abs = np.int64(MAX_SHOTS * 8)
    if shot_offset < np.int64(0) or shot_offset >= max_shot_abs or shot_offset > (max_shot_abs - n_shots):
        raise ValueError("shot_offset + n_shots exceeds valid PRNG range.")
    if p_bond_q24 < np.int64(0) or p_bond_q24 > np.int64(Q24):
        raise ValueError("p_bond_q24 outside [0, Q24].")
    if n_ambient_sites < np.int64(1) or n_ambient_sites > np.int64(MAX_AMBIENT_SITES):
        raise ValueError("n_ambient_sites outside [1, MAX_AMBIENT_SITES].")
    if n_groups < np.int64(1) or n_groups > np.int64(MAX_GROUPS):
        raise ValueError("n_groups outside [1, MAX_GROUPS].")
    if k_tick < np.int64(1) or k_tick > np.int64(MAX_K_TICK):
        raise ValueError("k_tick outside [1, MAX_K_TICK].")
    if (
        port_gid.shape[0] != n_p
        or port_w.shape[0] != n_p
        or port_open.shape[0] != n_p
        or shutter_sched_gid.shape[0] != n_shots
    ):
        raise ValueError("Live percolation input shape mismatch.")
    prev_u = np.int64(-1)
    grp_open_w = np.zeros(n_groups, dtype=np.int64)
    tot_open_w = np.int64(0)
    for i in range(n_p):
        u = port_ambient_idx[i]
        if u < np.int64(0) or u >= n_ambient_sites:
            raise ValueError("port_ambient_idx outside [0, n_ambient_sites).")
        if u < prev_u:
            raise ValueError("port_ambient_idx must be non-decreasing.")
        prev_u = u
        if port_gid[i] < np.int64(0) or port_gid[i] >= n_groups:
            raise ValueError("port_gid outside [0, n_groups).")
        if port_w[i] < np.int64(0) or port_w[i] > np.int64(MAX_PORT_WEIGHT):
            raise ValueError("port_w outside [0, MAX_PORT_WEIGHT].")
        if port_open[i] != np.int64(0) and port_open[i] != np.int64(1):
            raise ValueError("port_open must be 0 or 1.")
        if port_open[i] == np.int64(1) and port_w[i] > np.int64(0):
            grp_open_w[port_gid[i]] += port_w[i]
            tot_open_w += port_w[i]
    # Bound k_tick * tot_open_w <= 2^30 so ticket_q24 * m_entry <= 2^54 (unshifted Hamilton if total_n * max_w <= 2^60).
    if tot_open_w > (np.int64(MAX_CLUSTER_QUOTA) // k_tick):
        raise OverflowError("k_tick * tot_open_w exceeds MAX_CLUSTER_QUOTA (2^30).")
    for k in range(n_shots):
        sg = shutter_sched_gid[k]
        if sg < np.int64(-1) or sg >= n_groups:
            raise ValueError("shutter_sched_gid entry outside [-1, n_groups).")
        if sg < np.int64(0):
            if tot_open_w <= np.int64(0):
                raise ValueError("Zero active open port weight for scheduled shot.")
        elif grp_open_w[sg] <= np.int64(0):
            raise ValueError("Zero active open port weight for scheduled group shot.")


@nb.njit(cache=True)
def _draw_ambient_cluster_bounds(
    seed_i64: np.int64,
    shot_abs: np.int64,
    p_bond_q24: np.int64,
    n_ambient_sites: np.int64,
    port_ambient_idx: np.ndarray,
    port_gid: np.ndarray,
    port_w: np.ndarray,
    port_open: np.ndarray,
    sh_gid: np.int64,
) -> tuple[np.int64, np.int64, np.int64]:
    """Draw entry port and mask-independent ambient bond-connected interval [u_L, u_R]."""
    n_p = port_ambient_idx.shape[0]
    w_tot = np.int64(0)
    u_min_act = n_ambient_sites
    u_max_act = np.int64(-1)
    for i in range(n_p):
        if port_open[i] == np.int64(1) and port_w[i] > np.int64(0):
            if sh_gid < np.int64(0) or port_gid[i] == sh_gid:
                w_tot += port_w[i]
                u = port_ambient_idx[i]
                if u < u_min_act:
                    u_min_act = u
                if u > u_max_act:
                    u_max_act = u

    t_ent = shot_ticket_q24_i64(seed_i64, shot_abs, np.int64(0))
    pick = (t_ent * w_tot) >> np.int64(24)
    cum = np.int64(0)
    i_ent = np.int64(-1)
    for i in range(n_p):
        if port_open[i] == np.int64(1) and port_w[i] > np.int64(0):
            if sh_gid < np.int64(0) or port_gid[i] == sh_gid:
                if pick < cum + port_w[i]:
                    i_ent = i
                    break
                cum += port_w[i]

    u_ent = port_ambient_idx[i_ent]
    u_l = u_ent
    u_r = u_ent
    if p_bond_q24 >= np.int64(Q24):
        u_l = u_min_act
        u_r = u_max_act
    elif p_bond_q24 > np.int64(0):
        b = u_ent - np.int64(1)
        while b >= u_min_act:
            if shot_ticket_q24_i64(seed_i64, shot_abs, np.int64(16) + b) < p_bond_q24:
                u_l = b
                b -= np.int64(1)
            else:
                break
        b = u_ent
        while b < u_max_act:
            if shot_ticket_q24_i64(seed_i64, shot_abs, np.int64(16) + b) < p_bond_q24:
                b += np.int64(1)
                u_r = b
            else:
                break
    return i_ent, u_l, u_r


@nb.njit(parallel=True, cache=True)
def route_live_percolation_shots_prefix_numba(
    seed_i64: np.int64,
    shot_offset: np.int64,
    n_shots: np.int64,
    p_bond_q24: np.int64,
    n_ambient_sites: np.int64,
    port_ambient_idx: np.ndarray,
    port_gid: np.ndarray,
    port_w: np.ndarray,
    port_open: np.ndarray,
    shutter_sched_gid: np.ndarray,
    psi_port: np.ndarray,
    n_groups: np.int64,
    k_tick: np.int64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parallel live per-shot bond percolation using pre-evaluated single-port matrix."""
    _check_live_shot_inputs(
        seed_i64, shot_offset, n_shots, p_bond_q24, n_ambient_sites,
        port_ambient_idx, port_gid, port_w, port_open, shutter_sched_gid, n_groups, k_tick,
    )
    n_p = psi_port.shape[0]
    n_d = psi_port.shape[1]
    if n_p != port_ambient_idx.shape[0] or psi_port.shape[2] != 2:
        raise ValueError("psi_port shape mismatch.")
    if n_d < 1 or n_d > MAX_PIXELS_1D:
        raise ValueError("pixel count outside [1, MAX_PIXELS_1D].")
    p_lim = np.int64(MAX_PSI_ENTRY_ABS)
    for i in range(n_p):
        for j in range(n_d):
            vx = psi_port[i, j, 0]
            vy = psi_port[i, j, 1]
            if vx < -p_lim or vx > p_lim or vy < -p_lim or vy > p_lim:
                raise OverflowError("psi_port entry exceeds MAX_PSI_ENTRY_ABS.")

    hit_pix = np.empty(n_shots, dtype=np.int64)
    solo_pix = np.empty(n_shots, dtype=np.int64)
    entry_gid = np.empty(n_shots, dtype=np.int64)
    slide_bins = np.empty(n_shots, dtype=np.int64)

    for k in nb.prange(n_shots):
        shot_abs = shot_offset + k
        sh_gid = shutter_sched_gid[k]
        i_ent, u_l, u_r = _draw_ambient_cluster_bounds(
            seed_i64, shot_abs, p_bond_q24, n_ambient_sites,
            port_ambient_idx, port_gid, port_w, port_open, sh_gid,
        )
        eg = port_gid[i_ent]
        entry_gid[k] = eg

        grp_px = np.zeros((n_groups, n_d), dtype=np.int64)
        grp_py = np.zeros((n_groups, n_d), dtype=np.int64)
        grp_w = np.zeros(n_groups, dtype=np.int64)
        for i in range(n_p):
            u = port_ambient_idx[i]
            if u < u_l:
                continue
            if u > u_r:
                break
            if port_open[i] == np.int64(1) and port_w[i] > np.int64(0):
                if sh_gid < np.int64(0) or port_gid[i] == sh_gid:
                    g = port_gid[i]
                    grp_w[g] += port_w[i]
                    for j in range(n_d):
                        grp_px[g, j] += psi_port[i, j, 0]
                        grp_py[g, j] += psi_port[i, j, 1]

        t_route = shot_ticket_q24_i64(seed_i64, shot_abs, np.int64(1))
        hp, sp, sb = _route_one_cluster_keep_and_slide(
            n_groups, n_d, grp_px, grp_py, grp_w, k_tick, eg, t_route,
        )
        hit_pix[k] = hp
        solo_pix[k] = sp
        slide_bins[k] = sb
    return hit_pix, solo_pix, entry_gid, slide_bins


@nb.njit(cache=True)
def route_live_percolation_shots_streaming_numba(
    seed_i64: np.int64,
    shot_offset: np.int64,
    n_shots: np.int64,
    p_bond_q24: np.int64,
    n_ambient_sites: np.int64,
    port_xyz: np.ndarray,
    port_ambient_idx: np.ndarray,
    port_gid: np.ndarray,
    port_w: np.ndarray,
    port_tick: np.ndarray,
    port_open: np.ndarray,
    pix_xyz: np.ndarray,
    occl_lo: np.ndarray,
    occl_hi: np.ndarray,
    shutter_sched_gid: np.ndarray,
    n_groups: np.int64,
    lam_fp: np.int64,
    nt: np.int64,
    rot_p: np.ndarray,
    rot_q: np.ndarray,
    rs1_mode: np.int64,
    l_ref_fp: np.int64,
    k_tick: np.int64,
    use_emit_chord: np.int64,
    emit_xyz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Zero-cache streaming live per-shot bond percolation matching prefix mode bit-for-bit."""
    _check_chord_geometry_inputs(
        port_xyz, port_w, port_tick, port_open, pix_xyz, occl_lo, occl_hi,
        lam_fp, nt, rot_p, rot_q, rs1_mode, l_ref_fp, use_emit_chord, emit_xyz,
    )
    _check_live_shot_inputs(
        seed_i64, shot_offset, n_shots, p_bond_q24, n_ambient_sites,
        port_ambient_idx, port_gid, port_w, port_open, shutter_sched_gid, n_groups, k_tick,
    )
    n_p = port_xyz.shape[0]
    n_d = pix_xyz.shape[0]
    n_o = occl_lo.shape[0]
    nt_mask = nt - np.int64(1)
    lam_mask = lam_fp - np.int64(1)
    is_pow2_lam = (lam_fp & lam_mask) == np.int64(0)
    res1 = np.zeros(n_p, dtype=np.int64)
    if use_emit_chord == np.int64(1):
        ex = emit_xyz[0]
        ey = emit_xyz[1]
        ez = emit_xyz[2]
        for i in range(n_p):
            sdx = port_xyz[i, 0] - ex
            sdy = port_xyz[i, 1] - ey
            sdz = port_xyz[i, 2] - ez
            r1 = isqrt64_safe_wpc(sdx * sdx + sdy * sdy + sdz * sdz)
            res1[i] = (r1 & lam_mask) if is_pow2_lam else (r1 % lam_fp)

    hit_pix = np.empty(n_shots, dtype=np.int64)
    solo_pix = np.empty(n_shots, dtype=np.int64)
    entry_gid = np.empty(n_shots, dtype=np.int64)
    slide_bins = np.empty(n_shots, dtype=np.int64)
    grp_px = np.zeros((n_groups, n_d), dtype=np.int64)
    grp_py = np.zeros((n_groups, n_d), dtype=np.int64)
    grp_w = np.zeros(n_groups, dtype=np.int64)

    for k in range(n_shots):
        shot_abs = shot_offset + k
        sh_gid = shutter_sched_gid[k]
        i_ent, u_l, u_r = _draw_ambient_cluster_bounds(
            seed_i64, shot_abs, p_bond_q24, n_ambient_sites,
            port_ambient_idx, port_gid, port_w, port_open, sh_gid,
        )
        eg = port_gid[i_ent]
        entry_gid[k] = eg

        for g in range(n_groups):
            grp_w[g] = np.int64(0)
            for j in range(n_d):
                grp_px[g, j] = np.int64(0)
                grp_py[g, j] = np.int64(0)

        for i in range(n_p):
            u = port_ambient_idx[i]
            if u < u_l:
                continue
            if u > u_r:
                break
            if port_open[i] == np.int64(1) and port_w[i] > np.int64(0):
                if sh_gid < np.int64(0) or port_gid[i] == sh_gid:
                    g = port_gid[i]
                    grp_w[g] += port_w[i]
                    ax = port_xyz[i, 0]
                    ay = port_xyz[i, 1]
                    az = port_xyz[i, 2]
                    pw = port_w[i]
                    pt = port_tick[i]
                    r1_i = res1[i]
                    for j in range(n_d):
                        bx = pix_xyz[j, 0]
                        by = pix_xyz[j, 1]
                        bz = pix_xyz[j, 2]
                        if n_o > 0 and aabb_blocked_wpc(ax, ay, az, bx, by, bz, occl_lo, occl_hi) == np.int64(1):
                            continue
                        dx = bx - ax
                        dy = by - ay
                        dz = bz - az
                        r = isqrt64_safe_wpc(dx * dx + dy * dy + dz * dz)
                        r_tot = r + r1_i
                        rem = (r_tot & lam_mask) if is_pow2_lam else (r_tot % lam_fp)
                        c = (((rem * nt) // lam_fp) + pt) & nt_mask
                        rw = _rs1_weight_q10_i64(r, l_ref_fp, rs1_mode)
                        eff_w = pw * rw
                        grp_px[g, j] += eff_w * rot_p[c]
                        grp_py[g, j] += eff_w * rot_q[c]

        t_route = shot_ticket_q24_i64(seed_i64, shot_abs, np.int64(1))
        hp, sp, sb = _route_one_cluster_keep_and_slide(
            n_groups, n_d, grp_px, grp_py, grp_w, k_tick, eg, t_route,
        )
        hit_pix[k] = hp
        solo_pix[k] = sp
        slide_bins[k] = sb
    return hit_pix, solo_pix, entry_gid, slide_bins


@nb.njit(cache=True)
def enumerate_live_router_subset_probs_numba(
    seed_i64: np.int64,
    n_realizations: np.int64,
    p_bond_q24: np.int64,
    n_ambient_sites: np.int64,
    port_ambient_idx: np.ndarray,
    port_gid: np.ndarray,
    port_w: np.ndarray,
    open_mask: np.ndarray,
    psi_port: np.ndarray,
    k_tick: np.int64,
) -> np.ndarray:
    """Exact integer enumeration of the live router's cluster-quota flux for one open mask.

    On each bond draw rr, open ports partition into connected clusters C. By Keep-and-Slide
    marginal conservation, the router's weighted sum of landing counts equals q_joint(j | C),
    summing to k_tick * W_O across all clusters of realization rr identically.
    """
    n_p = port_ambient_idx.shape[0]
    n_d = psi_port.shape[1]
    if seed_i64 < np.int64(0) or seed_i64 > np.int64(MAX_SEED_I64):
        raise ValueError("seed_i64 outside [0, MAX_SEED_I64].")
    if n_realizations < np.int64(1) or n_realizations > np.int64(MAX_SORKIN_REAL):
        raise ValueError("n_realizations outside [1, MAX_SORKIN_REAL].")
    if p_bond_q24 < np.int64(0) or p_bond_q24 > np.int64(Q24):
        raise ValueError("p_bond_q24 outside [0, Q24].")
    if n_ambient_sites < np.int64(2) or n_ambient_sites > np.int64(MAX_AMBIENT_SITES):
        raise ValueError("n_ambient_sites outside [2, MAX_AMBIENT_SITES].")
    if n_p < 1 or n_p > MAX_PORTS_ACTIVE or n_d < 1 or n_d > MAX_PIXELS_1D:
        raise ValueError("Port or pixel count out of range.")
    if (
        port_gid.shape[0] != n_p
        or port_w.shape[0] != n_p
        or open_mask.shape[0] != n_p
        or psi_port.shape[0] != n_p
        or psi_port.shape[2] != 2
    ):
        raise ValueError("Enumeration input shape mismatch.")
    if k_tick < np.int64(1) or k_tick > np.int64(MAX_K_TICK):
        raise ValueError("k_tick outside [1, MAX_K_TICK].")
    tot_open_w = np.int64(0)
    prev_u = np.int64(-1)
    for i in range(n_p):
        u = port_ambient_idx[i]
        if u < np.int64(0) or u >= n_ambient_sites or u < prev_u:
            raise ValueError("port_ambient_idx invalid or unsorted.")
        prev_u = u
        if port_gid[i] < np.int64(0) or port_gid[i] >= np.int64(MAX_GROUPS):
            raise ValueError("port_gid outside [0, MAX_GROUPS).")
        if port_w[i] < np.int64(0) or port_w[i] > np.int64(MAX_PORT_WEIGHT):
            raise ValueError("port_w out of bounds.")
        if open_mask[i] != np.int64(0) and open_mask[i] != np.int64(1):
            raise ValueError("open_mask must be 0 or 1.")
        if open_mask[i] == np.int64(1):
            tot_open_w += port_w[i]
    if tot_open_w <= np.int64(0):
        raise ValueError("open_mask has zero total weight.")
    if tot_open_w > (np.int64(MAX_CLUSTER_QUOTA) // k_tick):
        raise OverflowError("k_tick * tot_open_w exceeds MAX_CLUSTER_QUOTA.")
    p_lim = np.int64(MAX_PSI_ENTRY_ABS)
    for i in range(n_p):
        for j in range(n_d):
            if psi_port[i, j, 0] < -p_lim or psi_port[i, j, 0] > p_lim:
                raise OverflowError("psi_port entry exceeds MAX_PSI_ENTRY_ABS.")
            if psi_port[i, j, 1] < -p_lim or psi_port[i, j, 1] > p_lim:
                raise OverflowError("psi_port entry exceeds MAX_PSI_ENTRY_ABS.")

    out_q_sum = np.zeros(n_d, dtype=np.int64)
    bond_open = np.zeros(n_ambient_sites, dtype=np.int64)
    g_px = np.zeros((MAX_GROUPS, n_d), dtype=np.int64)
    g_py = np.zeros((MAX_GROUPS, n_d), dtype=np.int64)
    g_w = np.zeros(MAX_GROUPS, dtype=np.int64)
    eff_w = np.zeros(MAX_GROUPS, dtype=np.int64)
    j_w = np.zeros(n_d, dtype=np.int64)
    q_c = np.zeros(n_d, dtype=np.int64)
    tmp_b = np.zeros(n_d, dtype=np.int64)

    for rr in range(n_realizations):
        for b in range(n_ambient_sites - np.int64(1)):
            if p_bond_q24 >= np.int64(Q24):
                bond_open[b] = np.int64(1)
            elif p_bond_q24 <= np.int64(0):
                bond_open[b] = np.int64(0)
            else:
                bond_open[b] = np.int64(1) if shot_ticket_q24_i64(seed_i64, rr, np.int64(16) + b) < p_bond_q24 else np.int64(0)

        i_s = np.int64(0)
        while i_s < n_p:
            if open_mask[i_s] == np.int64(0) or port_w[i_s] == np.int64(0):
                i_s += np.int64(1)
                continue
            i_e = i_s
            while i_e + np.int64(1) < n_p:
                # Find next open port; check ambient bonds between i_e and i_next!
                i_next = i_e + np.int64(1)
                while i_next < n_p and (open_mask[i_next] == np.int64(0) or port_w[i_next] == np.int64(0)):
                    i_next += np.int64(1)
                if i_next >= n_p:
                    break
                u0 = port_ambient_idx[i_e]
                u1 = port_ambient_idx[i_next]
                linked = np.int64(1)
                for b in range(u0, u1):
                    if bond_open[b] == np.int64(0):
                        linked = np.int64(0)
                        break
                if linked == np.int64(1):
                    i_e = i_next
                else:
                    break

            for g in range(MAX_GROUPS):
                g_w[g] = np.int64(0)
                eff_w[g] = np.int64(0)
                for j in range(n_d):
                    g_px[g, j] = np.int64(0)
                    g_py[g, j] = np.int64(0)
            for i in range(i_s, i_e + np.int64(1)):
                if open_mask[i] == np.int64(1) and port_w[i] > np.int64(0):
                    g = port_gid[i]
                    g_w[g] += port_w[i]
                    for j in range(n_d):
                        g_px[g, j] += psi_port[i, j, 0]
                        g_py[g, j] += psi_port[i, j, 1]

            max_abs = np.int64(0)
            for j in range(n_d):
                sx = np.int64(0)
                sy = np.int64(0)
                for g in range(MAX_GROUPS):
                    if g_w[g] <= np.int64(0):
                        continue
                    vx = g_px[g, j]
                    vy = g_py[g, j]
                    ax = _abs_i64(vx)
                    ay = _abs_i64(vy)
                    if ax > max_abs:
                        max_abs = ax
                    if ay > max_abs:
                        max_abs = ay
                    sx += vx
                    sy += vy
                asx = _abs_i64(sx)
                asy = _abs_i64(sy)
                if asx > max_abs:
                    max_abs = asx
                if asy > max_abs:
                    max_abs = asy
            sh_amp = np.int64(0)
            while (max_abs >> sh_amp) > np.int64(4_000_000):
                sh_amp += np.int64(1)

            lit_tot_w = np.int64(0)
            for g in range(MAX_GROUPS):
                if g_w[g] <= np.int64(0):
                    continue
                g_ws = np.int64(0)
                for j in range(n_d):
                    px = g_px[g, j] >> sh_amp
                    py = g_py[g, j] >> sh_amp
                    g_ws += px * px + py * py
                if g_ws > np.int64(0):
                    eff_w[g] = g_w[g]
                    lit_tot_w += g_w[g]
            if lit_tot_w > np.int64(0):
                jw_sum = np.int64(0)
                for j in range(n_d):
                    sx = np.int64(0)
                    sy = np.int64(0)
                    for g in range(MAX_GROUPS):
                        if eff_w[g] <= np.int64(0):
                            continue
                        sx += g_px[g, j]
                        sy += g_py[g, j]
                    px = sx >> sh_amp
                    py = sy >> sh_amp
                    wv = px * px + py * py
                    j_w[j] = wv
                    jw_sum += wv
                if jw_sum > np.int64(0):
                    _hamilton_i64_into(j_w, n_d, k_tick * lit_tot_w, q_c, np.int64(0), tmp_b)
                    for j in range(n_d):
                        out_q_sum[j] += q_c[j]
            i_s = i_e + np.int64(1)
    return out_q_sum


@nb.njit(cache=True)
def eval_sorkin_ambient_vs_series_bonds_numba(
    seed_i64: np.int64,
    n_realizations: np.int64,
    p_bond_q24: np.int64,
    n_ambient_sites: np.int64,
    port_ambient_idx: np.ndarray,
    port_gid: np.ndarray,
    psi_port: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact int64 3-slit Sorkin identity check vs p_bond-driven mask-dependent series control.

    Ambient mode is an algebraic identity check over mask-independent bond clusters (always 0).
    Series mode uses the SAME drawn bond_open[b], except for mask (0, 2) bonds crossing closed
    slit 1's ports are severed, so series_k3 scales genuinely with p_bond (0 at p_bond = 0).
    """
    if seed_i64 < np.int64(0) or seed_i64 > np.int64(MAX_SEED_I64):
        raise ValueError("seed_i64 outside [0, MAX_SEED_I64].")
    if n_realizations < np.int64(1) or n_realizations > np.int64(MAX_SORKIN_REAL):
        raise ValueError("n_realizations outside [1, MAX_SORKIN_REAL].")
    if p_bond_q24 < np.int64(0) or p_bond_q24 > np.int64(Q24):
        raise ValueError("p_bond_q24 outside [0, Q24].")
    if n_ambient_sites < np.int64(2) or n_ambient_sites > np.int64(MAX_AMBIENT_SITES):
        raise ValueError("n_ambient_sites outside [2, MAX_AMBIENT_SITES].")
    n_p = port_ambient_idx.shape[0]
    n_d = psi_port.shape[1]
    if n_p < 1 or n_p > MAX_PORTS_ACTIVE or n_d < 1 or n_d > MAX_PIXELS_1D:
        raise ValueError("Port or pixel count out of bounds.")
    if port_gid.shape[0] != n_p or psi_port.shape[0] != n_p or psi_port.shape[2] != 2:
        raise ValueError("Sorkin input shape mismatch.")
    prev_u = np.int64(-1)
    for i in range(n_p):
        u = port_ambient_idx[i]
        if u < np.int64(0) or u >= n_ambient_sites or u < prev_u:
            raise ValueError("port_ambient_idx invalid or unsorted.")
        prev_u = u
        if port_gid[i] < np.int64(0) or port_gid[i] > np.int64(2):
            raise ValueError("port_gid must lie in {0, 1, 2} for 3-slit Sorkin.")

    # Pre-check every entry before any multiply so n_realizations * sum |psi|^2 < 2^60.
    e_lim = np.int64(MAX_PSI_SORKIN_ABS)
    max_entry = np.int64(0)
    for i in range(n_p):
        for j in range(n_d):
            vx = psi_port[i, j, 0]
            vy = psi_port[i, j, 1]
            if vx < -e_lim or vx > e_lim or vy < -e_lim or vy > e_lim:
                raise OverflowError("Sorkin psi_port entry exceeds MAX_PSI_SORKIN_ABS.")
            ax = vx if vx >= np.int64(0) else -vx
            ay = vy if vy >= np.int64(0) else -vy
            if ax > max_entry:
                max_entry = ax
            if ay > max_entry:
                max_entry = ay
    if n_p * max_entry > np.int64(MAX_SORKIN_SLIT_AMP):
        raise OverflowError("Sorkin slit amplitude exceeds MAX_SORKIN_SLIT_AMP safe accumulator bound.")

    k3_ambient = np.zeros(n_d, dtype=np.int64)
    k3_series = np.zeros(n_d, dtype=np.int64)
    grp_px = np.zeros((3, n_d), dtype=np.int64)
    grp_py = np.zeros((3, n_d), dtype=np.int64)
    bond_open = np.zeros(n_ambient_sites, dtype=np.int64)

    for rr in range(n_realizations):
        for b in range(n_ambient_sites - np.int64(1)):
            if p_bond_q24 >= np.int64(Q24):
                bond_open[b] = np.int64(1)
            elif p_bond_q24 <= np.int64(0):
                bond_open[b] = np.int64(0)
            else:
                bond_open[b] = np.int64(1) if shot_ticket_q24_i64(seed_i64, rr, np.int64(16) + b) < p_bond_q24 else np.int64(0)

        i_start = np.int64(0)
        while i_start < n_p:
            i_end = i_start
            while i_end + np.int64(1) < n_p:
                u0 = port_ambient_idx[i_end]
                u1 = port_ambient_idx[i_end + np.int64(1)]
                linked = np.int64(1)
                for b in range(u0, u1):
                    if bond_open[b] == np.int64(0):
                        linked = np.int64(0)
                        break
                if linked == np.int64(1):
                    i_end += np.int64(1)
                else:
                    break

            for g in range(3):
                for j in range(n_d):
                    grp_px[g, j] = np.int64(0)
                    grp_py[g, j] = np.int64(0)
            for i in range(i_start, i_end + np.int64(1)):
                g = port_gid[i]
                for j in range(n_d):
                    grp_px[g, j] += psi_port[i, j, 0]
                    grp_py[g, j] += psi_port[i, j, 1]
            for j in range(n_d):
                p0x = grp_px[0, j]
                p0y = grp_py[0, j]
                p1x = grp_px[1, j]
                p1y = grp_py[1, j]
                p2x = grp_px[2, j]
                p2y = grp_py[2, j]
                i0 = p0x * p0x + p0y * p0y
                i1 = p1x * p1x + p1y * p1y
                i2 = p2x * p2x + p2y * p2y
                i01 = (p0x + p1x) * (p0x + p1x) + (p0y + p1y) * (p0y + p1y)
                i12 = (p1x + p2x) * (p1x + p2x) + (p1y + p2y) * (p1y + p2y)
                i02_amb = (p0x + p2x) * (p0x + p2x) + (p0y + p2y) * (p0y + p2y)
                i012 = (p0x + p1x + p2x) * (p0x + p1x + p2x) + (p0y + p1y + p2y) * (p0y + p1y + p2y)
                k3_ambient[j] += i012 - i01 - i12 - i02_amb + i0 + i1 + i2
                # Bond-driven series control: when slit 1 is present in this bond-connected cluster,
                # closing slit 1 in mask (0,2) severs the 0--1--2 bond chain, turning i02 incoherent!
                i02_ser = (i0 + i2) if (p1x != np.int64(0) or p1y != np.int64(0)) else i02_amb
                k3_series[j] += i012 - i01 - i12 - i02_ser + i0 + i1 + i2
            i_start = i_end + np.int64(1)

    return k3_ambient, k3_series


# =============================================================================
# 4. Pure-Integer Bounded exp(-x), 2D Multimode Waveguide & 3D Circular Pores
# =============================================================================


@nb.njit(cache=True)
def exp_neg_q20_numba(x_q16: np.int64) -> np.int64:
    """Compute bounded round(Q20 * exp(-x)) within 9 units of Q20 for x = x_q16 / 2^16 >= 0."""
    if x_q16 < np.int64(0):
        raise ValueError("exp_neg_q20_numba requires non-negative x_q16.")
    if x_q16 >= np.int64(MAX_EVAN_X_Q16):
        return np.int64(0)
    if x_q16 == np.int64(0):
        return np.int64(Q20)
    d = x_q16
    t1 = d
    t2 = (d * d + np.int64(1 << 24)) >> np.int64(25)
    t3 = (t2 * d + np.int64(3 << 23)) // np.int64(3 << 24)
    t4 = (t3 * d + np.int64(1 << 25)) >> np.int64(26)
    e_q24 = np.int64(Q24) - t1 + t2 - t3 + t4
    if e_q24 < np.int64(0):
        e_q24 = np.int64(0)
    if e_q24 > np.int64(Q24):
        e_q24 = np.int64(Q24)
    for _ in range(8):
        e_q24 = (e_q24 * e_q24 + np.int64(1 << 23)) >> np.int64(24)
    out = (e_q24 + np.int64(8)) >> np.int64(4)
    if out > np.int64(Q20):
        return np.int64(Q20)
    return out


@nb.njit(cache=True)
def _bounded_ratio_q20(a_lin: np.int64, b_lin: np.int64) -> np.int64:
    """Compute Q20 * a^2 // (a^2 + b^2) in [0, Q20] with adaptive shift preventing wrap."""
    aa = _abs_i64(a_lin)
    bb = _abs_i64(b_lin)
    if aa == np.int64(0):
        return np.int64(0)
    if bb == np.int64(0):
        return np.int64(Q20)
    mx = aa if aa >= bb else bb
    sh = np.int64(0)
    while (mx >> sh) > np.int64(500_000_000):
        sh += np.int64(1)
    as_v = aa >> sh
    bs_v = bb >> sh
    if as_v == np.int64(0):
        return np.int64(0)
    a2 = as_v * as_v
    b2 = bs_v * bs_v
    denom = a2 + b2
    if a2 <= np.int64(1 << 41):
        return (a2 << np.int64(20)) // denom
    return a2 // (denom >> np.int64(20))


@nb.njit(cache=True)
def waveguide_2d_slit_modal_profile_numba(
    a_eff_fp: np.int64,
    w_z_fp: np.int64,
    lam_fp: np.int64,
    n_ports: np.int64,
    max_odd_m: np.int64,
    rot_p: np.ndarray,
    rot_q: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.int64, np.ndarray]:
    """Compute thick parallel-plate TM_z multimode exit profile and Parseval-normalized T in Q20."""
    if a_eff_fp <= np.int64(0) or a_eff_fp > np.int64(MAX_STAGE_COORD_FP >> 4):
        raise ValueError("a_eff_fp outside valid positive bound.")
    if w_z_fp < np.int64(0) or w_z_fp > np.int64(MAX_STAGE_COORD_FP >> 4):
        raise ValueError("w_z_fp outside valid non-negative bound.")
    if lam_fp <= np.int64(0) or lam_fp > np.int64(MAX_LAM_FP):
        raise ValueError("lam_fp outside [1, MAX_LAM_FP].")
    if n_ports < np.int64(1) or n_ports > np.int64(MAX_PORTS_ACTIVE):
        raise ValueError("n_ports outside [1, MAX_PORTS_ACTIVE].")
    if max_odd_m < np.int64(1) or max_odd_m > np.int64(MAX_ODD_MODE) or (max_odd_m & np.int64(1)) == np.int64(0):
        raise ValueError("max_odd_m must be odd in [1, MAX_ODD_MODE].")
    nt = np.int64(rot_p.shape[0])
    if nt < np.int64(8) or nt > np.int64(1024) or (nt & (nt - np.int64(1))) != np.int64(0):
        raise ValueError("rotor length must be power of 2 in [8, 1024].")
    if rot_q.shape[0] != nt:
        raise ValueError("rotor length mismatch.")
    r_lim = np.int64(MAX_ROTOR_ABS)
    for c in range(nt):
        if rot_p[c] < -r_lim or rot_p[c] > r_lim or rot_q[c] < -r_lim or rot_q[c] > r_lim:
            raise ValueError("rotor entry exceeds MAX_ROTOR_ABS.")
    r_scale = isqrt64_safe_wpc(rot_p[0] * rot_p[0] + rot_q[0] * rot_q[0])
    if r_scale <= np.int64(0) or r_scale > np.int64(MAX_ROTOR_ABS):
        raise ValueError("rotor scale outside valid bound.")
    two_scale = np.int64(2) * r_scale
    for c in range(nt):
        ap = _abs_i64(rot_p[c])
        aq = _abs_i64(rot_q[c])
        rad_c = isqrt64_safe_wpc(rot_p[c] * rot_p[c] + rot_q[c] * rot_q[c])
        if ap > two_scale or aq > two_scale or rad_c > two_scale or rad_c * np.int64(2) < r_scale:
            raise ValueError("rotor table magnitude inconsistent with rot[0] scale.")

    two_a = a_eff_fp << np.int64(1)
    n_modes = (max_odd_m + np.int64(1)) >> np.int64(1)
    mode_t_q20 = np.zeros(n_modes, dtype=np.int64)
    mode_amp_q10 = np.zeros(n_modes, dtype=np.int64)
    mode_tick = np.zeros(n_modes, dtype=np.int64)
    ov_w = np.asarray(ODD_OVERLAP_PPM, dtype=np.int64)

    t_weighted_sum = np.int64(0)
    for mi in range(n_modes):
        m_ord = np.int64((mi << 1) + 1)
        m_lam = m_ord * lam_fp
        if two_a > m_lam:
            rad = isqrt64_safe_wpc(two_a * two_a - m_lam * m_lam)
            k0_n = np.int64(Q10)
            kz_n = (rad << np.int64(10)) // two_a
            dr_wg = (w_z_fp * rad) // two_a
            t_wg = ((dr_wg % lam_fp) * nt) // lam_fp
            if dr_wg * np.int64(16) < lam_fp:
                # Continuous small-angle limit matching T -> 1 / (1 + (pi * w_z / lam)^2) as kz -> 0+.
                a_lin = np.int64(Q16)
                b_lin = (np.int64(PI_Q16) * w_z_fp) // lam_fp
                t_m = _bounded_ratio_q20(a_lin, b_lin)
            else:
                sin_abs = _abs_i64(rot_q[t_wg])
                a_lin = (np.int64(2) * k0_n * kz_n) * r_scale
                b_lin = (k0_n * k0_n - kz_n * kz_n) * sin_abs
                t_m = _bounded_ratio_q20(a_lin, b_lin)
            amp_m = isqrt64_safe_wpc(t_m)
            mode_t_q20[mi] = t_m
            mode_amp_q10[mi] = amp_m // m_ord
            mode_tick[mi] = t_wg
        else:
            rad_ev = isqrt64_safe_wpc(m_lam * m_lam - two_a * two_a)
            if rad_ev == np.int64(0):
                a_lin = np.int64(Q16)
                b_lin = (np.int64(PI_Q16) * w_z_fp) // lam_fp
                t_m = _bounded_ratio_q20(a_lin, b_lin)
            else:
                k0_n = (two_a << np.int64(16)) // m_lam
                kap_n = (rad_ev << np.int64(16)) // m_lam
                num_ratio = (w_z_fp << np.int64(12)) // lam_fp
                rad_ratio = (rad_ev << np.int64(12)) // two_a
                kw_q16 = (((np.int64(2) * np.int64(PI_Q16)) * num_ratio) >> np.int64(12)) * rad_ratio >> np.int64(12)
                u_q20 = exp_neg_q20_numba(kw_q16)
                u2_q20 = (u_q20 * u_q20 + np.int64(Q20 >> 1)) >> np.int64(20)
                om_q20 = np.int64(Q20) - u2_q20
                a_lin = (np.int64(4) * k0_n * kap_n) * u_q20
                b_lin = (k0_n * k0_n + kap_n * kap_n) * om_q20
                t_m = _bounded_ratio_q20(a_lin, b_lin)
            amp_m = isqrt64_safe_wpc(t_m)
            mode_t_q20[mi] = t_m
            mode_amp_q10[mi] = amp_m // m_ord
            mode_tick[mi] = np.int64(0)
        t_weighted_sum += ov_w[mi] * mode_t_q20[mi]

    # Parseval normalization: divide by full CUT_DEN = 1_000_000 (not truncated ov_sum).
    t_throat_q20 = t_weighted_sum // np.int64(CUT_DEN)
    if t_throat_q20 > np.int64(Q20):
        t_throat_q20 = np.int64(Q20)

    port_w = np.empty(n_ports, dtype=np.int64)
    port_tick = np.empty(n_ports, dtype=np.int64)
    m_span = n_ports + np.int64(1)
    half_nt = nt >> np.int64(1)
    nt_mask = nt - np.int64(1)
    for pi_idx in range(n_ports):
        k_idx = pi_idx + np.int64(1)
        ux = np.int64(0)
        uy = np.int64(0)
        for mi in range(n_modes):
            m_ord = np.int64((mi << 1) + 1)
            c_sin = ((half_nt * m_ord * k_idx) // m_span) & nt_mask
            phi_m = rot_q[c_sin]
            am = mode_amp_q10[mi]
            tm = mode_tick[mi]
            ux += ((am * phi_m) // r_scale) * rot_p[tm] // r_scale
            uy += ((am * phi_m) // r_scale) * rot_q[tm] // r_scale
        amp_p = isqrt64_safe_wpc(ux * ux + uy * uy)
        if amp_p < np.int64(1):
            amp_p = np.int64(1)
        if amp_p > np.int64(MAX_PORT_WEIGHT):
            amp_p = np.int64(MAX_PORT_WEIGHT)
        best_c = np.int64(0)
        best_dot = rot_p[0] * ux + rot_q[0] * uy
        for c in range(1, nt):
            dt = rot_p[c] * ux + rot_q[c] * uy
            if dt > best_dot:
                best_dot = dt
                best_c = c
        port_w[pi_idx] = amp_p
        port_tick[pi_idx] = best_c
    return port_w, port_tick, t_throat_q20, mode_t_q20


@nb.njit(cache=True)
def bessel_j0_q16_numba(u_q12: np.int64) -> np.int64:
    """5-term pure-integer Bessel J_0(u) in Q16 (<= 4.3e-4 err on [0, 2.405]; <= 3.8e-3 at 3.0)."""
    if u_q12 < np.int64(0) or u_q12 > np.int64(3 * Q12):
        raise ValueError("u_q12 outside [0, 3 * Q12].")
    x2 = (u_q12 * u_q12) >> np.int64(8)
    t1 = x2 >> np.int64(2)
    t2 = (t1 * x2) // np.int64(16 << 16)
    t3 = (t2 * x2) // np.int64(36 << 16)
    t4 = (t3 * x2) // np.int64(64 << 16)
    return np.int64(Q16) - t1 + t2 - t3 + t4


@nb.njit(cache=True)
def bessel_j1_prime_norm_q16_numba(u_q12: np.int64) -> np.int64:
    """5-term pure-integer normalized 2*J'_1(u) in Q16 for u in [0, 2.5]."""
    if u_q12 < np.int64(0) or u_q12 > np.int64(10_240):
        raise ValueError("u_q12 outside [0, 2.5 * Q12].")
    x2 = (u_q12 * u_q12) >> np.int64(8)
    c1 = x2 >> np.int64(2)
    c2 = (c1 * x2) // np.int64(16 << 16)
    c3 = (c2 * x2) // np.int64(36 << 16)
    c4 = (c3 * x2) // np.int64(64 << 16)
    t1 = (c1 * np.int64(3)) >> np.int64(1)
    t2 = (c2 * np.int64(5)) // np.int64(3)
    t3 = (c3 * np.int64(7)) >> np.int64(2)
    t4 = (c4 * np.int64(9)) // np.int64(5)
    return np.int64(Q16) - t1 + t2 - t3 + t4


@nb.njit(cache=True)
def waveguide_3d_pore_transmission_and_weights_numba(
    diam_fp: np.int64,
    w_z_fp: np.int64,
    lam_fp: np.int64,
    port_r_fp: np.ndarray,
    mode_kind: np.int64,
    rot_q: np.ndarray,
) -> tuple[np.int64, np.ndarray]:
    """Compute 3D circular pore transmission Q20 & azimuthally averaged Bessel radial weights.

    mode_kind: 0 = TE_11 (cutoff 0.586067 * lam), 1 = TM_01 (cutoff 0.765480 * lam).
    """
    if diam_fp <= np.int64(0) or diam_fp > np.int64(MAX_STAGE_COORD_FP >> 4):
        raise ValueError("diam_fp outside valid positive bound.")
    if w_z_fp < np.int64(0) or w_z_fp > np.int64(MAX_STAGE_COORD_FP >> 4):
        raise ValueError("w_z_fp outside valid non-negative bound.")
    if lam_fp <= np.int64(0) or lam_fp > np.int64(MAX_LAM_FP):
        raise ValueError("lam_fp outside [1, MAX_LAM_FP].")
    if mode_kind != np.int64(0) and mode_kind != np.int64(1):
        raise ValueError("mode_kind must be 0 (TE_11) or 1 (TM_01).")
    nt = np.int64(rot_q.shape[0])
    if nt < np.int64(8) or (nt & (nt - np.int64(1))) != np.int64(0):
        raise ValueError("rot_q length must be power of 2 >= 8.")
    r_lim = np.int64(MAX_ROTOR_ABS)
    r_scale = np.int64(0)
    for c in range(nt):
        qv = rot_q[c]
        if qv < -r_lim or qv > r_lim:
            raise ValueError("rot_q entry exceeds MAX_ROTOR_ABS.")
        av = qv if qv >= np.int64(0) else -qv
        if av > r_scale:
            r_scale = av
    if r_scale <= np.int64(0):
        r_scale = np.int64(1)
    n_p = port_r_fp.shape[0]
    if n_p < np.int64(1) or n_p > np.int64(MAX_PORTS_ACTIVE):
        raise ValueError("n_ports outside [1, MAX_PORTS_ACTIVE].")
    r_max_fp = diam_fp >> np.int64(1)
    if r_max_fp <= np.int64(0):
        raise ValueError("pore radius must be positive.")

    cut_num = np.int64(TE11_CUT_NUM) if mode_kind == np.int64(0) else np.int64(TM01_CUT_NUM)
    cut_den = np.int64(CUT_DEN)
    lhs = diam_fp * cut_den
    rhs = lam_fp * cut_num

    mx = lhs if lhs >= rhs else rhs
    sh = np.int64(0)
    while (mx >> sh) > np.int64(1 << 20):
        sh += np.int64(1)
    l_s = lhs >> sh
    r_s = rhs >> sh

    if lhs > rhs:
        rad = isqrt64_safe_wpc(l_s * l_s - r_s * r_s)
        k0_n = np.int64(Q10)
        kz_n = (rad << np.int64(10)) // l_s
        dr_wg = (w_z_fp * rad) // l_s
        if dr_wg * np.int64(16) < lam_fp:
            a_lin = np.int64(Q16)
            b_lin = (np.int64(PI_Q16) * w_z_fp) // lam_fp
            t_pore_q20 = _bounded_ratio_q20(a_lin, b_lin)
        else:
            t_wg = ((dr_wg % lam_fp) * nt) // lam_fp
            sin_abs = _abs_i64(rot_q[t_wg])
            a_lin = (np.int64(2) * k0_n * kz_n) * r_scale
            b_lin = (k0_n * k0_n - kz_n * kz_n) * sin_abs
            t_pore_q20 = _bounded_ratio_q20(a_lin, b_lin)
    else:
        rad_ev = isqrt64_safe_wpc(r_s * r_s - l_s * l_s)
        if rad_ev == np.int64(0):
            a_lin = np.int64(Q16)
            b_lin = (np.int64(PI_Q16) * w_z_fp) // lam_fp
            t_pore_q20 = _bounded_ratio_q20(a_lin, b_lin)
        else:
            k0_n = (l_s << np.int64(16)) // r_s
            kap_n = (rad_ev << np.int64(16)) // r_s
            num_ratio = (w_z_fp << np.int64(12)) // lam_fp
            rad_ratio = (rad_ev << np.int64(12)) // l_s
            kw_q16 = (((np.int64(2) * np.int64(PI_Q16)) * num_ratio) >> np.int64(12)) * rad_ratio >> np.int64(12)
            u_q20 = exp_neg_q20_numba(kw_q16)
            u2_q20 = (u_q20 * u_q20 + np.int64(Q20 >> 1)) >> np.int64(20)
            om_q20 = np.int64(Q20) - u2_q20
            a_lin = (np.int64(4) * k0_n * kap_n) * u_q20
            b_lin = (k0_n * k0_n + kap_n * kap_n) * om_q20
            t_pore_q20 = _bounded_ratio_q20(a_lin, b_lin)

    weights = np.empty(n_p, dtype=np.int64)
    j_q12 = np.int64(J11P_Q12) if mode_kind == np.int64(0) else np.int64(J01_Q12)
    for i in range(n_p):
        rf = port_r_fp[i]
        if rf < np.int64(0) or rf > r_max_fp:
            raise ValueError("port_r_fp outside [0, diam_fp / 2].")
        u_q12 = (j_q12 * rf) // r_max_fp
        if mode_kind == np.int64(0):
            wv = bessel_j1_prime_norm_q16_numba(u_q12) >> np.int64(6)
        else:
            wv = bessel_j0_q16_numba(u_q12) >> np.int64(6)
        if wv < np.int64(1):
            wv = np.int64(1)
        weights[i] = wv
    return t_pore_q20, weights

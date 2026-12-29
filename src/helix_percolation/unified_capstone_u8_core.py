"""Whole-file AST-v3 pure-integer capstone unification core (Milestone U8).

Strict Whole-File AST Audit v3 compliance:
  - Allowed imports only: __future__, numba, numpy.
  - Zero float or complex numeric literals, zero true division operators, zero uint64.
  - Zero trig, exp, log, sqrt, hypot, fft, or complex calls anywhere in this module.
  - Zero np.ndarray constructors, zero **= augassign, zero Pow > 3, zero njit signatures.
  - Every np.zeros/empty/full/asarray specifies dtype=np.int64.
  - Pure-int64 arithmetic & sorting (zero float sitofp/fptosi/fadd/fmul/fdiv/fsub LLVM IR).
  - All scalar, shape, coordinate, weight, rotor, polarization, gravity, index, INT64_MIN,
    and overflow preconditions are validated BEFORE any signed int64 (nsw) arithmetic.
"""

from __future__ import annotations

import numba as nb
import numpy as np

# Shared integer fixed-point & safety bounds (imported directly by Z3 in Gate X6).
Q10 = 1 << 10
Q12 = 1 << 12
Q16 = 1 << 16
Q20 = 1 << 20
Q24 = 1 << 24
M30 = (1 << 30) - 1
M60 = (1 << 60) - 1
MAX_HALF_HI = M60 >> 1
MAX_PSI_LIMB60 = 1 << 59
RMAX_ISQRT64 = 3_037_000_499
R2_LIMIT_I64 = 1 << 62

MAX_STAGE_COORD_FP = 1 << 28
MAX_LAM_FP = 1 << 20
MAX_PORT_WEIGHT = 1 << 16
MAX_ROTOR_ABS = 1 << 20
MAX_PORTS_ACTIVE = 4_096
MAX_PIXELS_1D = 8_192
MAX_OCCLUDERS = 16_384
MAX_GROUPS = 16
MAX_AMBIENT_SITES = 16_384
MAX_SHOTS = 1_000_000
MAX_SEED_I64 = (1 << 60) - 1
MAX_K_TICK = 4_096
MAX_CLUSTER_QUOTA = 1 << 30
MAX_HAMILTON_TOTAL = 1 << 60

MAX_DTICK = 4_096
MAX_DR_FP = 1 << 24
MAX_ODD_MODE = 15
MAX_EVAN_X_Q16 = 16 << 16
MAX_WG_PORTS = 1_024
MAX_WG_PORT_W = 2_048
MAX_POL_UV = 64
MAX_PORE_TENSOR_W = 2_048
MAX_ANALYZER_UV = 1 << 8
MAX_PBS_COMP = 1 << 48
MAX_TWOHOP_AP = 256
MAX_TWOHOP_MID = 1_024
MAX_TWOHOP_ROT = 1_024
MAX_TWOHOP_MID_W = 256
MAX_TWOHOP_POL = 16
MAX_TWOHOP_HOP1_CAP = 1 << 30
MAX_TWOHOP_OUT_CAP = 1 << 58

# Rational pi ~= 205887 / 65536 (error < 4.5e-6) and circular-pore Bessel constants.
PI_Q16 = 205_887
CUT_DEN = 1_000_000
TE11_CUT_NUM = 586_067  # round(j'_{1,1} / pi * 1e6)
TM01_CUT_NUM = 765_480  # round(j_{0,1} / pi * 1e6)
J01_Q12 = 9_850  # round(2.4048255577 * 4096)
J11P_Q12 = 7_541  # round(1.8411837813 * 4096)

# Odd-mode overlap weights 8 / (m * pi)^2 in parts per 1_000_000 (m = 1, 3, ..., 15).
ODD_OVERLAP_PPM = (810_569, 90_063, 32_423, 16_542, 10_007, 6_699, 4_796, 3_603)


# =============================================================================
# 1. Pure-Int64 Arithmetic, 60-Bit Feistel, isqrt, 120-Bit Limbs, AABB Slab
# =============================================================================


@nb.njit(cache=True)
def _abs_i64(x: np.int64) -> np.int64:
    """Safe signed int64 absolute value rejecting INT64_MIN."""
    min_i64 = -(np.int64(1) << np.int64(62)) * np.int64(2)
    if x == min_i64:
        raise OverflowError("INT64_MIN cannot be negated in signed int64.")
    return x if x >= np.int64(0) else -x


@nb.njit(cache=True)
def isqrt64_safe_u8(v: np.int64) -> np.int64:
    """Exact integer floor square root for 0 <= v < 2^62 (zero float, zero wrap)."""
    if v < np.int64(0) or v >= np.int64(R2_LIMIT_I64):
        raise ValueError("isqrt64_safe_u8 radicand outside [0, 2^62).")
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
def norm2_limbs60_u8(px: np.int64, py: np.int64) -> tuple[np.int64, np.int64]:
    """Return exact (hi, lo) base-2^60 limbs of px*px + py*py for |px|, |py| < 2^59."""
    lim = np.int64(MAX_PSI_LIMB60)
    if px >= lim or px <= -lim or py >= lim or py <= -lim:
        raise OverflowError("norm2_limbs60_u8 operand exceeds 2^59 safety bound.")
    ax = px if px >= np.int64(0) else -px
    ay = py if py >= np.int64(0) else -py
    m30 = np.int64(M30)
    m60 = np.int64(M60)
    axl = ax & m30
    axh = ax >> np.int64(30)
    ayl = ay & m30
    ayh = ay >> np.int64(30)
    lo0 = axl * axl + ayl * ayl
    c0 = lo0 >> np.int64(60)
    lo0 = lo0 & m60
    mid = (axh * axl + ayh * ayl) << np.int64(1)
    mid_lo_up = (mid & m30) << np.int64(30)
    mid_hi = mid >> np.int64(30)
    lo_sum = lo0 + mid_lo_up
    c1 = lo_sum >> np.int64(60)
    lo_out = lo_sum & m60
    hi_out = axh * axh + ayh * ayh + mid_hi + c0 + c1
    if hi_out < np.int64(0) or hi_out > m60:
        raise OverflowError("norm2_limbs60_u8 high limb overflow.")
    return hi_out, lo_out


@nb.njit(cache=True)
def add_limbs60_u8(
    hi1: np.int64,
    lo1: np.int64,
    hi2: np.int64,
    lo2: np.int64,
) -> tuple[np.int64, np.int64]:
    """Exact (hi, lo) sum of two normalized non-negative base-2^60 limb pairs."""
    m60 = np.int64(M60)
    hcap = np.int64(MAX_HALF_HI)
    if (
        lo1 < np.int64(0) or lo1 > m60
        or lo2 < np.int64(0) or lo2 > m60
        or hi1 < np.int64(0) or hi1 > hcap
        or hi2 < np.int64(0) or hi2 > hcap
    ):
        raise OverflowError("add_limbs60_u8 operand outside normalized bounds.")
    lo_sum = lo1 + lo2
    c = lo_sum >> np.int64(60)
    lo_out = lo_sum & m60
    hi_out = hi1 + hi2 + c
    if hi_out < np.int64(0) or hi_out > m60:
        raise OverflowError("add_limbs60_u8 high limb overflow.")
    return hi_out, lo_out


@nb.njit(cache=True)
def _feistel_round_f30(r_val: np.int64, rk: np.int64, c_mul: np.int64) -> np.int64:
    m30 = np.int64(M30)
    v = (r_val ^ rk) & m30
    v = ((v * c_mul) + np.int64(1013904223 & M30)) & m30
    v = v ^ (v >> np.int64(15))
    v = (v * np.int64(374761393)) & m30
    v = v ^ (v >> np.int64(13))
    return v & m30


@nb.njit(cache=True)
def feistel60_perm_u8(x_i64: np.int64, key_i64: np.int64) -> np.int64:
    """4-round invertible 60-bit Feistel bijection on [0, 2^60) matching U7c bit-for-bit."""
    if x_i64 < np.int64(0) or x_i64 > np.int64(M60):
        raise ValueError("feistel60_perm_u8 input outside [0, 2^60).")
    if key_i64 < np.int64(0) or key_i64 > np.int64(M60):
        raise ValueError("feistel60_perm_u8 key outside [0, 2^60).")
    m30 = np.int64(M30)
    lo = x_i64 & m30
    hi = (x_i64 >> np.int64(30)) & m30
    k0 = key_i64 & m30
    k1 = (key_i64 >> np.int64(30)) & m30

    rk0 = (k0 ^ np.int64(173528191)) & m30
    lo_n = hi ^ _feistel_round_f30(lo, rk0, np.int64(668265263))
    hi = lo
    lo = lo_n

    rk1 = (k1 ^ np.int64(429118243)) & m30
    lo_n = hi ^ _feistel_round_f30(lo, rk1, np.int64(850532099))
    hi = lo
    lo = lo_n

    rk2 = ((k0 ^ k1) ^ np.int64(691827361)) & m30
    lo_n = hi ^ _feistel_round_f30(lo, rk2, np.int64(739982445))
    hi = lo
    lo = lo_n

    rk3 = ((k0 + k1) ^ np.int64(918273645)) & m30
    lo_n = hi ^ _feistel_round_f30(lo, rk3, np.int64(548653197))
    hi = lo
    lo = lo_n
    return ((hi & m30) << np.int64(30)) | (lo & m30)


@nb.njit(cache=True)
def shot_ticket_q24_u8(
    seed_i64: np.int64,
    shot_k: np.int64,
    stream_tag: np.int64,
) -> np.int64:
    """Stateless 24-bit uniform ticket in [0, Q24) matching U7c bit-for-bit."""
    if seed_i64 < np.int64(0) or seed_i64 > np.int64(MAX_SEED_I64):
        raise ValueError("seed_i64 outside [0, MAX_SEED_I64].")
    if shot_k < np.int64(0) or shot_k >= np.int64(MAX_SHOTS * 8):
        raise ValueError("shot_k outside valid bound.")
    if stream_tag < np.int64(0) or stream_tag >= np.int64(1 << 20):
        raise ValueError("stream_tag outside [0, 2^20).")
    x_in = (stream_tag << np.int64(24)) | (shot_k & np.int64((1 << 24) - 1))
    s_mix1 = feistel60_perm_u8(seed_i64, np.int64(798_549_162_871_944_893))
    s_mix2 = feistel60_perm_u8(
        s_mix1 ^ np.int64(416_890_315_642_771_337),
        np.int64(971_385_426_159_037_741),
    )
    h = feistel60_perm_u8(x_in ^ s_mix1, s_mix2)
    return (h >> np.int64(16)) & np.int64(Q24 - 1)


@nb.njit(cache=True)
def aabb_blocked_u8(
    ax: np.int64,
    ay: np.int64,
    az: np.int64,
    bx: np.int64,
    by: np.int64,
    bz: np.int64,
    occl_lo: np.ndarray,
    occl_hi: np.ndarray,
) -> np.int64:
    """Exact integer open-segment AABB slab test with pre-checked coord bounds."""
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
    if n_occ > MAX_OCCLUDERS or occl_hi.shape[0] != n_occ:
        raise ValueError("AABB occluder count mismatch or exceeds MAX_OCCLUDERS.")
    if n_occ > 0 and (occl_lo.shape[1] != 3 or occl_hi.shape[1] != 3):
        raise ValueError("AABB occluder arrays must have 3 columns.")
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


@nb.njit(cache=True)
def _rs1_weight_q10_u8(r: np.int64, l_ref_fp: np.int64, rs1_mode: np.int64) -> np.int64:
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
    sc_q12 = isqrt64_safe_u8(cos_q12 << np.int64(12))
    return (cos_q12 * sc_q12) >> np.int64(14)


@nb.njit(cache=True)
def exp_neg_q20_u8(x_q16: np.int64) -> np.int64:
    """Bounded round(Q20 * exp(-x)) within 9 units of Q20 for x = x_q16 / 2^16 >= 0."""
    if x_q16 < np.int64(0):
        raise ValueError("exp_neg_q20_u8 requires non-negative x_q16.")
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
def _bounded_ratio_q20_u8(a_lin: np.int64, b_lin: np.int64) -> np.int64:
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
def _check_rotor_table_u8(rot_p: np.ndarray, rot_q: np.ndarray, nt: np.int64) -> np.int64:
    if nt < np.int64(4) or nt > np.int64(1024) or (nt & (nt - np.int64(1))) != np.int64(0):
        raise ValueError("nt must be a power of 2 in [4, 1024].")
    if rot_p.shape[0] != nt or rot_q.shape[0] != nt:
        raise ValueError("rotor table length mismatch.")
    r_lim = np.int64(MAX_ROTOR_ABS)
    max_r = np.int64(0)
    for c in range(nt):
        pv = rot_p[c]
        qv = rot_q[c]
        if pv < -r_lim or pv > r_lim or qv < -r_lim or qv > r_lim:
            raise OverflowError("rotor entry exceeds MAX_ROTOR_ABS.")
        ap = pv if pv >= np.int64(0) else -pv
        aq = qv if qv >= np.int64(0) else -qv
        if ap > max_r:
            max_r = ap
        if aq > max_r:
            max_r = aq
    return max_r


# =============================================================================
# 2. Gates X1 & X2 — Curved-Space Sparse3DChordStage Matrix & Live Streaming
# =============================================================================


@nb.njit(cache=True)
def _check_curved_stage_inputs(
    port_xyz: np.ndarray,
    port_w: np.ndarray,
    port_tick: np.ndarray,
    port_dtick: np.ndarray,
    port_dr_fp: np.ndarray,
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
    if (
        port_w.shape[0] != n_p
        or port_tick.shape[0] != n_p
        or port_dtick.shape[0] != n_p
        or port_dr_fp.shape[0] != n_p
        or port_open.shape[0] != n_p
    ):
        raise ValueError("curved port array shape mismatch.")
    if n_o > MAX_OCCLUDERS or occl_hi.shape[0] != n_o:
        raise ValueError("occluder array shape mismatch or exceeds MAX_OCCLUDERS.")
    if n_o > 0 and (occl_lo.shape[1] != 3 or occl_hi.shape[1] != 3):
        raise ValueError("occluder boxes must have 3 columns.")
    if lam_fp <= np.int64(0) or lam_fp > np.int64(MAX_LAM_FP):
        raise ValueError("lam_fp outside [1, MAX_LAM_FP].")
    _check_rotor_table_u8(rot_p, rot_q, nt)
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
                raise OverflowError("emit_xyz coordinate exceeds MAX_STAGE_COORD_FP.")
    for i in range(n_p):
        if (
            port_xyz[i, 0] < -c_lim or port_xyz[i, 0] > c_lim
            or port_xyz[i, 1] < -c_lim or port_xyz[i, 1] > c_lim
            or port_xyz[i, 2] < -c_lim or port_xyz[i, 2] > c_lim
        ):
            raise OverflowError("port coordinate exceeds MAX_STAGE_COORD_FP.")
        if port_w[i] < np.int64(0) or port_w[i] > np.int64(MAX_PORT_WEIGHT):
            raise OverflowError("port_w outside [0, MAX_PORT_WEIGHT].")
        if port_open[i] != np.int64(0) and port_open[i] != np.int64(1):
            raise ValueError("port_open must be 0 or 1.")
        if port_tick[i] < -nt or port_tick[i] >= nt * np.int64(2):
            raise ValueError("port_tick outside safe range.")
        if port_dtick[i] < np.int64(0) or port_dtick[i] > np.int64(MAX_DTICK):
            raise ValueError("port_dtick outside [0, MAX_DTICK].")
        if port_dr_fp[i] < np.int64(0) or port_dr_fp[i] > np.int64(MAX_DR_FP):
            raise ValueError("port_dr_fp outside [0, MAX_DR_FP].")
    for j in range(n_d):
        if (
            pix_xyz[j, 0] < -c_lim or pix_xyz[j, 0] > c_lim
            or pix_xyz[j, 1] < -c_lim or pix_xyz[j, 1] > c_lim
            or pix_xyz[j, 2] < -c_lim or pix_xyz[j, 2] > c_lim
        ):
            raise OverflowError("pixel coordinate exceeds MAX_STAGE_COORD_FP.")
    for o in range(n_o):
        for k in range(3):
            lv = occl_lo[o, k]
            hv = occl_hi[o, k]
            if lv < -c_lim or lv > c_lim or hv < -c_lim or hv > c_lim or lv > hv:
                raise OverflowError("occluder coordinate out of bounds.")


@nb.njit(parallel=True, cache=True)
def eval_curved_stage_port_pixel_matrix_numba(
    port_xyz: np.ndarray,
    port_w: np.ndarray,
    port_tick: np.ndarray,
    port_dtick: np.ndarray,
    port_dr_fp: np.ndarray,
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
    """Evaluate exact int64 curved-space port-pixel chord matrix with emergent (dtick, dr_fp)."""
    _check_curved_stage_inputs(
        port_xyz, port_w, port_tick, port_dtick, port_dr_fp, port_open,
        pix_xyz, occl_lo, occl_hi, lam_fp, nt, rot_p, rot_q,
        rs1_mode, l_ref_fp, use_emit_chord, emit_xyz,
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
            r1 = isqrt64_safe_u8(sdx * sdx + sdy * sdy + sdz * sdz)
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
            if n_o > 0 and aabb_blocked_u8(ax, ay, az, bx, by, bz, occl_lo, occl_hi) == np.int64(1):
                continue
            dx = bx - ax
            dy = by - ay
            dz = bz - az
            r = isqrt64_safe_u8(dx * dx + dy * dy + dz * dz)
            r_tot = r + res1[i] + port_dr_fp[i]
            rem = (r_tot & lam_mask) if is_pow2_lam else (r_tot % lam_fp)
            c = (((rem * nt) // lam_fp) + port_tick[i] + port_dtick[i]) & nt_mask
            rw = _rs1_weight_q10_u8(r, l_ref_fp, rs1_mode)
            eff_w = port_w[i] * rw
            psi_port[i, j, 0] = eff_w * rot_p[c]
            psi_port[i, j, 1] = eff_w * rot_q[c]
    return psi_port


@nb.njit(cache=True)
def _hamilton_i64_into_u8(
    weights: np.ndarray,
    n_bins: np.int64,
    total_n: np.int64,
    out_q: np.ndarray,
    tie_parity: np.int64,
    used_flag: np.ndarray,
) -> None:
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
def _route_one_cluster_keep_and_slide_u8(
    n_groups: np.int64,
    n_d: np.int64,
    grp_psi_x: np.ndarray,
    grp_psi_y: np.ndarray,
    grp_w: np.ndarray,
    k_tick: np.int64,
    entry_g: np.int64,
    ticket_q24: np.int64,
) -> tuple[np.int64, np.int64, np.int64]:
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
        _hamilton_i64_into_u8(solo_w, n_d, m_entry, q_entry, np.int64(0), tmp_buf)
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
        _hamilton_i64_into_u8(solo_w, n_d, k_tick * eff_w[g], tmp_buf, np.int64(0), q_joint)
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
    _hamilton_i64_into_u8(joint_w, n_d, m_c, q_joint, np.int64(0), tmp_buf)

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
            _hamilton_i64_into_u8(g_w, n_groups, qj, g_q, j & np.int64(1), g_tmp)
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
        _hamilton_i64_into_u8(rem_d, n_groups, sp, g_q, j & np.int64(1), g_tmp)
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
def _draw_ambient_cluster_bounds_u8(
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

    t_ent = shot_ticket_q24_u8(seed_i64, shot_abs, np.int64(0))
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
            if shot_ticket_q24_u8(seed_i64, shot_abs, np.int64(16) + b) < p_bond_q24:
                u_l = b
                b -= np.int64(1)
            else:
                break
        b = u_ent
        while b < u_max_act:
            if shot_ticket_q24_u8(seed_i64, shot_abs, np.int64(16) + b) < p_bond_q24:
                b += np.int64(1)
                u_r = b
            else:
                break
    return i_ent, u_l, u_r


@nb.njit(cache=True)
def route_live_curved_percolation_shots_streaming_numba(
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
    port_dtick: np.ndarray,
    port_dr_fp: np.ndarray,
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
    """Zero-cache streaming curved-space live bond percolation (matches prefix mode bit-for-bit)."""
    _check_curved_stage_inputs(
        port_xyz, port_w, port_tick, port_dtick, port_dr_fp, port_open,
        pix_xyz, occl_lo, occl_hi, lam_fp, nt, rot_p, rot_q,
        rs1_mode, l_ref_fp, use_emit_chord, emit_xyz,
    )
    if seed_i64 < np.int64(0) or seed_i64 > np.int64(MAX_SEED_I64):
        raise ValueError("seed_i64 outside [0, MAX_SEED_I64].")
    if n_shots < np.int64(1) or n_shots > np.int64(MAX_SHOTS):
        raise ValueError("n_shots outside [1, MAX_SHOTS].")
    if shot_offset < np.int64(0) or shot_offset > np.int64(MAX_SHOTS * 8) - n_shots:
        raise ValueError("shot_offset + n_shots exceeds MAX_SHOTS * 8.")
    if p_bond_q24 < np.int64(0) or p_bond_q24 > np.int64(Q24):
        raise ValueError("p_bond_q24 outside [0, Q24].")
    if n_ambient_sites < np.int64(2) or n_ambient_sites > np.int64(MAX_AMBIENT_SITES):
        raise ValueError("n_ambient_sites outside [2, MAX_AMBIENT_SITES].")
    if n_groups < np.int64(1) or n_groups > np.int64(MAX_GROUPS):
        raise ValueError("n_groups outside [1, MAX_GROUPS].")
    if k_tick < np.int64(1) or k_tick > np.int64(MAX_K_TICK):
        raise ValueError("k_tick outside [1, MAX_K_TICK].")
    n_p = port_xyz.shape[0]
    n_d = pix_xyz.shape[0]
    n_o = occl_lo.shape[0]
    if port_ambient_idx.shape[0] != n_p or port_gid.shape[0] != n_p or shutter_sched_gid.shape[0] != n_shots:
        raise ValueError("live shot array length mismatch.")
    prev_u = np.int64(-1)
    grp_open_w = np.zeros(n_groups, dtype=np.int64)
    tot_open_w = np.int64(0)
    for i in range(n_p):
        u = port_ambient_idx[i]
        if u < np.int64(0) or u >= n_ambient_sites or u < prev_u:
            raise ValueError("port_ambient_idx invalid or unsorted.")
        prev_u = u
        if port_gid[i] < np.int64(0) or port_gid[i] >= n_groups:
            raise ValueError("port_gid out of range.")
        if port_open[i] == np.int64(1) and port_w[i] > np.int64(0):
            grp_open_w[port_gid[i]] += port_w[i]
            tot_open_w += port_w[i]
    if tot_open_w <= np.int64(0):
        raise ValueError("At least one open port with positive weight is required.")
    if tot_open_w > (np.int64(MAX_CLUSTER_QUOTA) // k_tick):
        raise OverflowError("k_tick * tot_open_w exceeds MAX_CLUSTER_QUOTA.")
    for k in range(n_shots):
        sg = shutter_sched_gid[k]
        if sg < np.int64(-1) or sg >= n_groups:
            raise ValueError("shutter_sched_gid out of range.")
        if sg >= np.int64(0) and grp_open_w[sg] <= np.int64(0):
            raise ValueError("Zero active open port weight for scheduled shutter group.")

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
            r1 = isqrt64_safe_u8(sdx * sdx + sdy * sdy + sdz * sdz)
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
        i_ent, u_l, u_r = _draw_ambient_cluster_bounds_u8(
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
                    pt = port_tick[i] + port_dtick[i]
                    r1_i = res1[i] + port_dr_fp[i]
                    for j in range(n_d):
                        bx = pix_xyz[j, 0]
                        by = pix_xyz[j, 1]
                        bz = pix_xyz[j, 2]
                        if n_o > 0 and aabb_blocked_u8(ax, ay, az, bx, by, bz, occl_lo, occl_hi) == np.int64(1):
                            continue
                        dx = bx - ax
                        dy = by - ay
                        dz = bz - az
                        r = isqrt64_safe_u8(dx * dx + dy * dy + dz * dz)
                        r_tot = r + r1_i
                        rem = (r_tot & lam_mask) if is_pow2_lam else (r_tot % lam_fp)
                        c = (((rem * nt) // lam_fp) + pt) & nt_mask
                        rw = _rs1_weight_q10_u8(r, l_ref_fp, rs1_mode)
                        eff_w = pw * rw
                        grp_px[g, j] += eff_w * rot_p[c]
                        grp_py[g, j] += eff_w * rot_q[c]

        t_route = shot_ticket_q24_u8(seed_i64, shot_abs, np.int64(1))
        hp, sp, sb = _route_one_cluster_keep_and_slide_u8(
            n_groups, n_d, grp_px, grp_py, grp_w, k_tick, eg, t_route,
        )
        hit_pix[k] = hp
        solo_pix[k] = sp
        slide_bins[k] = sb
    return hit_pix, solo_pix, entry_gid, slide_bins


# =============================================================================
# 3. Gate X3 — Vector Spin-1 Thick 3 l_P Wire-Grid Polarizer (TEM vs TE_1)
# =============================================================================


@nb.njit(cache=True)
def wire_grid_dualpol_modal_profile_numba(
    a_eff_fp: np.int64,
    w_z_fp: np.int64,
    lam_fp: np.int64,
    n_ports: np.int64,
    max_odd_m: np.int64,
    rot_p: np.ndarray,
    rot_q: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.int64, np.ndarray, np.ndarray, np.int64]:
    """Compute dual-polarization thick parallel-plate throat profiles (E_par TE_1 vs E_perp TEM)."""
    if a_eff_fp <= np.int64(0) or a_eff_fp > np.int64(MAX_STAGE_COORD_FP >> 4):
        raise ValueError("a_eff_fp outside valid positive bound.")
    if w_z_fp < np.int64(0) or w_z_fp > np.int64(MAX_STAGE_COORD_FP >> 4):
        raise ValueError("w_z_fp outside valid non-negative bound.")
    if lam_fp <= np.int64(0) or lam_fp > np.int64(MAX_LAM_FP):
        raise ValueError("lam_fp outside [1, MAX_LAM_FP].")
    if n_ports < np.int64(1) or n_ports > np.int64(MAX_WG_PORTS):
        raise ValueError("n_ports outside [1, MAX_WG_PORTS].")
    if max_odd_m < np.int64(1) or max_odd_m > np.int64(MAX_ODD_MODE) or (max_odd_m & np.int64(1)) == np.int64(0):
        raise ValueError("max_odd_m must be odd in [1, MAX_ODD_MODE].")
    nt = np.int64(rot_p.shape[0])
    if nt < np.int64(8) or nt > np.int64(1024) or (nt & (nt - np.int64(1))) != np.int64(0):
        raise ValueError("rotor length must be power of 2 in [8, 1024].")
    _check_rotor_table_u8(rot_p, rot_q, nt)
    r_scale = isqrt64_safe_u8(rot_p[0] * rot_p[0] + rot_q[0] * rot_q[0])
    if r_scale <= np.int64(0) or r_scale > np.int64(MAX_ROTOR_ABS):
        raise ValueError("rotor scale outside valid bound.")
    two_scale = np.int64(2) * r_scale
    for c in range(nt):
        ap = _abs_i64(rot_p[c])
        aq = _abs_i64(rot_q[c])
        rad_c = isqrt64_safe_u8(rot_p[c] * rot_p[c] + rot_q[c] * rot_q[c])
        if ap > two_scale or aq > two_scale or rad_c > two_scale or rad_c * np.int64(2) < r_scale:
            raise ValueError("rotor table magnitude inconsistent with rot[0] scale.")

    # 1. E_parallel (TM_z / TE_1 odd modes, cutoff a = 0.5 * lambda).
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
            rad = isqrt64_safe_u8(two_a * two_a - m_lam * m_lam)
            k0_n = np.int64(Q10)
            kz_n = (rad << np.int64(10)) // two_a
            dr_wg = (w_z_fp * rad) // two_a
            t_wg = ((dr_wg % lam_fp) * nt) // lam_fp
            if dr_wg * np.int64(16) < lam_fp:
                a_lin = np.int64(Q16)
                b_lin = (np.int64(PI_Q16) * w_z_fp) // lam_fp
                t_m = _bounded_ratio_q20_u8(a_lin, b_lin)
            else:
                sin_abs = _abs_i64(rot_q[t_wg])
                a_lin = (np.int64(2) * k0_n * kz_n) * r_scale
                b_lin = (k0_n * k0_n - kz_n * kz_n) * sin_abs
                t_m = _bounded_ratio_q20_u8(a_lin, b_lin)
            amp_m = isqrt64_safe_u8(t_m)
            mode_t_q20[mi] = t_m
            mode_amp_q10[mi] = amp_m // m_ord
            mode_tick[mi] = t_wg
        else:
            rad_ev = isqrt64_safe_u8(m_lam * m_lam - two_a * two_a)
            if rad_ev == np.int64(0):
                a_lin = np.int64(Q16)
                b_lin = (np.int64(PI_Q16) * w_z_fp) // lam_fp
                t_m = _bounded_ratio_q20_u8(a_lin, b_lin)
            else:
                k0_n = (two_a << np.int64(16)) // m_lam
                kap_n = (rad_ev << np.int64(16)) // m_lam
                num_ratio = (w_z_fp << np.int64(12)) // lam_fp
                rad_ratio = (rad_ev << np.int64(12)) // two_a
                kw_q16 = (((np.int64(2) * np.int64(PI_Q16)) * num_ratio) >> np.int64(12)) * rad_ratio >> np.int64(12)
                u_q20 = exp_neg_q20_u8(kw_q16)
                u2_q20 = (u_q20 * u_q20 + np.int64(Q20 >> 1)) >> np.int64(20)
                om_q20 = np.int64(Q20) - u2_q20
                a_lin = (np.int64(4) * k0_n * kap_n) * u_q20
                b_lin = (k0_n * k0_n + kap_n * kap_n) * om_q20
                t_m = _bounded_ratio_q20_u8(a_lin, b_lin)
            amp_m = isqrt64_safe_u8(t_m)
            mode_t_q20[mi] = t_m
            mode_amp_q10[mi] = amp_m // m_ord
            mode_tick[mi] = np.int64(0)
        t_weighted_sum += ov_w[mi] * mode_t_q20[mi]

    t_par_q20 = t_weighted_sum // np.int64(CUT_DEN)
    if t_par_q20 > np.int64(Q20):
        t_par_q20 = np.int64(Q20)

    port_w_par = np.empty(n_ports, dtype=np.int64)
    port_tick_par = np.empty(n_ports, dtype=np.int64)
    m_span = n_ports + np.int64(1)
    half_nt = nt >> np.int64(1)
    nt_mask = nt - np.int64(1)
    max_par_amp = np.int64(0)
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
        amp_p = isqrt64_safe_u8(ux * ux + uy * uy)
        if amp_p < np.int64(1):
            amp_p = np.int64(1)
        if amp_p > np.int64(MAX_WG_PORT_W):
            amp_p = np.int64(MAX_WG_PORT_W)
        if amp_p > max_par_amp:
            max_par_amp = amp_p
        best_c = np.int64(0)
        best_dot = rot_p[0] * ux + rot_q[0] * uy
        for c in range(1, nt):
            dt = rot_p[c] * ux + rot_q[c] * uy
            if dt > best_dot:
                best_dot = dt
                best_c = c
        port_w_par[pi_idx] = amp_p
        port_tick_par[pi_idx] = best_c

    # Normalize modal spatial shape to peak Q10 = 1024 (matching port_w_perp) so chord
    # propagation applies sqrt(T_par) and sqrt(T_perp) symmetrically once per polarization.
    if max_par_amp > np.int64(0):
        for pi_idx in range(n_ports):
            nw = (port_w_par[pi_idx] * np.int64(Q10)) // max_par_amp
            if nw < np.int64(1):
                nw = np.int64(1)
            port_w_par[pi_idx] = nw

    # 2. E_perp (TE_z / TEM m = 0 mode): idealized passive unit-transmission channel (T_perp = 1 in [0, 1]).
    t_perp_q20 = np.int64(Q20)
    tick_tem = (((w_z_fp % lam_fp) * nt) // lam_fp) & nt_mask
    port_w_perp = np.full(n_ports, np.int64(Q10), dtype=np.int64)
    port_tick_perp = np.full(n_ports, tick_tem, dtype=np.int64)
    return port_w_par, port_tick_par, t_par_q20, port_w_perp, port_tick_perp, t_perp_q20


@nb.njit(parallel=True, cache=True)
def eval_wire_grid_spin1_chords_numba(
    port_xyz: np.ndarray,
    port_w_perp: np.ndarray,
    port_tick_perp: np.ndarray,
    port_w_par: np.ndarray,
    port_tick_par: np.ndarray,
    port_open: np.ndarray,
    pix_xyz: np.ndarray,
    occl_lo: np.ndarray,
    occl_hi: np.ndarray,
    pol_u: np.int64,
    pol_v: np.int64,
    t_perp_q20: np.int64,
    t_par_q20: np.int64,
    lam_fp: np.int64,
    nt: np.int64,
    rot_p: np.ndarray,
    rot_q: np.ndarray,
    rs1_mode: np.int64,
    l_ref_fp: np.int64,
) -> tuple[np.ndarray, np.int64, np.int64, np.int64]:
    """Propagate 2-component (H=E_perp TEM, V=E_par TE_1) spin-1 photons through thick wire-grid slits."""
    n_p = port_xyz.shape[0]
    n_d = pix_xyz.shape[0]
    n_o = occl_lo.shape[0]
    if n_p < 1 or n_p > MAX_WG_PORTS or n_d < 1 or n_d > MAX_PIXELS_1D:
        raise ValueError("wire-grid port or pixel count out of bounds.")
    if port_xyz.shape[1] != 3 or pix_xyz.shape[1] != 3:
        raise ValueError("coordinate arrays must have 3 columns.")
    if (
        port_w_perp.shape[0] != n_p
        or port_tick_perp.shape[0] != n_p
        or port_w_par.shape[0] != n_p
        or port_tick_par.shape[0] != n_p
        or port_open.shape[0] != n_p
    ):
        raise ValueError("wire-grid port array shape mismatch.")
    if n_o > MAX_OCCLUDERS or occl_hi.shape[0] != n_o:
        raise ValueError("occluder shape mismatch.")
    if n_o > 0 and (occl_lo.shape[1] != 3 or occl_hi.shape[1] != 3):
        raise ValueError("occluder boxes must have 3 columns.")
    if pol_u < -np.int64(MAX_POL_UV) or pol_u > np.int64(MAX_POL_UV):
        raise ValueError("pol_u outside [-MAX_POL_UV, MAX_POL_UV].")
    if pol_v < -np.int64(MAX_POL_UV) or pol_v > np.int64(MAX_POL_UV):
        raise ValueError("pol_v outside [-MAX_POL_UV, MAX_POL_UV].")
    d2 = pol_u * pol_u + pol_v * pol_v
    if d2 <= np.int64(0):
        raise ValueError("Polarization direction (pol_u, pol_v) cannot be (0, 0).")
    if t_perp_q20 < np.int64(0) or t_perp_q20 > np.int64(Q20):
        raise ValueError("t_perp_q20 outside [0, Q20].")
    if t_par_q20 < np.int64(0) or t_par_q20 > np.int64(Q20):
        raise ValueError("t_par_q20 outside [0, Q20].")
    if lam_fp <= np.int64(0) or lam_fp > np.int64(MAX_LAM_FP):
        raise ValueError("lam_fp outside [1, MAX_LAM_FP].")
    _check_rotor_table_u8(rot_p, rot_q, nt)
    if rs1_mode < np.int64(0) or rs1_mode > np.int64(2):
        raise ValueError("rs1_mode outside {0, 1, 2}.")
    if l_ref_fp < np.int64(0) or l_ref_fp > np.int64(MAX_STAGE_COORD_FP):
        raise ValueError("l_ref_fp outside [0, MAX_STAGE_COORD_FP].")

    c_lim = np.int64(MAX_STAGE_COORD_FP)
    for i in range(n_p):
        if (
            port_xyz[i, 0] < -c_lim or port_xyz[i, 0] > c_lim
            or port_xyz[i, 1] < -c_lim or port_xyz[i, 1] > c_lim
            or port_xyz[i, 2] < -c_lim or port_xyz[i, 2] > c_lim
        ):
            raise OverflowError("port coordinate exceeds MAX_STAGE_COORD_FP.")
        if port_w_perp[i] < np.int64(0) or port_w_perp[i] > np.int64(MAX_WG_PORT_W):
            raise OverflowError("port_w_perp exceeds MAX_WG_PORT_W.")
        if port_w_par[i] < np.int64(0) or port_w_par[i] > np.int64(MAX_WG_PORT_W):
            raise OverflowError("port_w_par exceeds MAX_WG_PORT_W.")
        if port_open[i] != np.int64(0) and port_open[i] != np.int64(1):
            raise ValueError("port_open must be 0 or 1.")
        if port_tick_perp[i] < -nt or port_tick_perp[i] >= nt * np.int64(2):
            raise ValueError("port_tick_perp out of bounds.")
        if port_tick_par[i] < -nt or port_tick_par[i] >= nt * np.int64(2):
            raise ValueError("port_tick_par out of bounds.")
    for j in range(n_d):
        if (
            pix_xyz[j, 0] < -c_lim or pix_xyz[j, 0] > c_lim
            or pix_xyz[j, 1] < -c_lim or pix_xyz[j, 1] > c_lim
            or pix_xyz[j, 2] < -c_lim or pix_xyz[j, 2] > c_lim
        ):
            raise OverflowError("pixel coordinate exceeds MAX_STAGE_COORD_FP.")
    for oi in range(n_o):
        for k in range(3):
            lv = occl_lo[oi, k]
            hv = occl_hi[oi, k]
            if lv < -c_lim or lv > c_lim or hv < -c_lim or hv > c_lim or lv > hv:
                raise OverflowError("wire-grid occluder box out of bounds or inverted.")

    # Exact rational 2-polarization Parseval flux ledger (tx_num + refl_num == tot_den).
    q20_i64 = np.int64(Q20)
    u2 = pol_u * pol_u
    v2 = pol_v * pol_v
    tx_num = u2 * t_perp_q20 + v2 * t_par_q20
    refl_num = u2 * (q20_i64 - t_perp_q20) + v2 * (q20_i64 - t_par_q20)
    tot_den = d2 * q20_i64

    amp_perp_q10 = isqrt64_safe_u8(t_perp_q20)
    amp_par_q10 = isqrt64_safe_u8(t_par_q20)
    nt_mask = nt - np.int64(1)
    lam_mask = lam_fp - np.int64(1)
    is_pow2_lam = (lam_fp & lam_mask) == np.int64(0)

    psi_hv = np.zeros((n_d, 4), dtype=np.int64)
    for j in nb.prange(n_d):
        bx = pix_xyz[j, 0]
        by = pix_xyz[j, 1]
        bz = pix_xyz[j, 2]
        ph = np.int64(0)
        qh = np.int64(0)
        pv = np.int64(0)
        qv = np.int64(0)
        for i in range(n_p):
            if port_open[i] == np.int64(0):
                continue
            ax = port_xyz[i, 0]
            ay = port_xyz[i, 1]
            az = port_xyz[i, 2]
            if n_o > 0 and aabb_blocked_u8(ax, ay, az, bx, by, bz, occl_lo, occl_hi) == np.int64(1):
                continue
            dx = bx - ax
            dy = by - ay
            dz = bz - az
            r = isqrt64_safe_u8(dx * dx + dy * dy + dz * dz)
            rem = (r & lam_mask) if is_pow2_lam else (r % lam_fp)
            base_c = (rem * nt) // lam_fp
            rw = _rs1_weight_q10_u8(r, l_ref_fp, rs1_mode)
            if pol_u != np.int64(0) and amp_perp_q10 > np.int64(0) and port_w_perp[i] > np.int64(0):
                c_h = (base_c + port_tick_perp[i]) & nt_mask
                w_h_rs = port_w_perp[i] if rs1_mode == np.int64(0) else ((port_w_perp[i] * rw) >> np.int64(10))
                ew_h = w_h_rs * amp_perp_q10 * pol_u
                ph += ew_h * rot_p[c_h]
                qh += ew_h * rot_q[c_h]
            if pol_v != np.int64(0) and amp_par_q10 > np.int64(0) and port_w_par[i] > np.int64(0):
                c_v = (base_c + port_tick_par[i]) & nt_mask
                w_v_rs = port_w_par[i] if rs1_mode == np.int64(0) else ((port_w_par[i] * rw) >> np.int64(10))
                ew_v = w_v_rs * amp_par_q10 * pol_v
                pv += ew_v * rot_p[c_v]
                qv += ew_v * rot_q[c_v]
        psi_hv[j, 0] = ph
        psi_hv[j, 1] = qh
        psi_hv[j, 2] = pv
        psi_hv[j, 3] = qv

    return psi_hv, tx_num, refl_num, tot_den


# =============================================================================
# 4. Gate X4 — True 2-Component (H, V) Vector 3D Circular Hollow-Brick Pore
# =============================================================================


@nb.njit(cache=True)
def bessel_j0_q16_u8(u_q12: np.int64) -> np.int64:
    """5-term pure-integer Bessel J_0(u) in Q16 for u in [0, 3 * Q12]."""
    if u_q12 < np.int64(0) or u_q12 > np.int64(3 * Q12):
        raise ValueError("u_q12 outside [0, 3 * Q12].")
    x2 = (u_q12 * u_q12) >> np.int64(8)
    t1 = x2 >> np.int64(2)
    t2 = (t1 * x2) // np.int64(16 << 16)
    t3 = (t2 * x2) // np.int64(36 << 16)
    t4 = (t3 * x2) // np.int64(64 << 16)
    return np.int64(Q16) - t1 + t2 - t3 + t4


@nb.njit(cache=True)
def bessel_j2_q16_u8(u_q12: np.int64) -> np.int64:
    """4-term pure-integer Bessel J_2(u) in Q16 for u in [0, 2.5 * Q12]."""
    if u_q12 < np.int64(0) or u_q12 > np.int64(10_240):
        raise ValueError("u_q12 outside [0, 2.5 * Q12].")
    x2 = (u_q12 * u_q12) >> np.int64(8)  # u^2 in Q16
    t0 = x2 >> np.int64(3)  # u^2 / 8 in Q16
    t1 = (t0 * x2) // np.int64(12 << 16)
    t2 = (t1 * x2) // np.int64(32 << 16)
    t3 = (t2 * x2) // np.int64(60 << 16)
    return t0 - t1 + t2 - t3


@nb.njit(cache=True)
def _pore_mode_trans_q20_u8(
    diam_fp: np.int64,
    w_z_fp: np.int64,
    lam_fp: np.int64,
    cut_num: np.int64,
    rot_q: np.ndarray,
    r_scale: np.int64,
) -> np.int64:
    nt = np.int64(rot_q.shape[0])
    lhs = diam_fp * np.int64(CUT_DEN)
    rhs = lam_fp * cut_num
    mx = lhs if lhs >= rhs else rhs
    sh = np.int64(0)
    while (mx >> sh) > np.int64(1 << 20):
        sh += np.int64(1)
    l_s = lhs >> sh
    r_s = rhs >> sh
    if lhs > rhs:
        rad = isqrt64_safe_u8(l_s * l_s - r_s * r_s)
        k0_n = np.int64(Q10)
        kz_n = (rad << np.int64(10)) // l_s
        dr_wg = (w_z_fp * rad) // l_s
        if dr_wg * np.int64(16) < lam_fp:
            a_lin = np.int64(Q16)
            b_lin = (np.int64(PI_Q16) * w_z_fp) // lam_fp
            return _bounded_ratio_q20_u8(a_lin, b_lin)
        t_wg = ((dr_wg % lam_fp) * nt) // lam_fp
        sin_abs = _abs_i64(rot_q[t_wg])
        a_lin = (np.int64(2) * k0_n * kz_n) * r_scale
        b_lin = (k0_n * k0_n - kz_n * kz_n) * sin_abs
        return _bounded_ratio_q20_u8(a_lin, b_lin)
    rad_ev = isqrt64_safe_u8(r_s * r_s - l_s * l_s)
    if rad_ev == np.int64(0):
        a_lin = np.int64(Q16)
        b_lin = (np.int64(PI_Q16) * w_z_fp) // lam_fp
        return _bounded_ratio_q20_u8(a_lin, b_lin)
    k0_n = (l_s << np.int64(16)) // r_s
    kap_n = (rad_ev << np.int64(16)) // r_s
    num_ratio = (w_z_fp << np.int64(12)) // lam_fp
    rad_ratio = (rad_ev << np.int64(12)) // l_s
    kw_q16 = (((np.int64(2) * np.int64(PI_Q16)) * num_ratio) >> np.int64(12)) * rad_ratio >> np.int64(12)
    u_q20 = exp_neg_q20_u8(kw_q16)
    u2_q20 = (u_q20 * u_q20 + np.int64(Q20 >> 1)) >> np.int64(20)
    om_q20 = np.int64(Q20) - u2_q20
    a_lin = (np.int64(4) * k0_n * kap_n) * u_q20
    b_lin = (k0_n * k0_n + kap_n * kap_n) * om_q20
    return _bounded_ratio_q20_u8(a_lin, b_lin)


@nb.njit(cache=True)
def waveguide_3d_vector_pore_te11_numba(
    diam_fp: np.int64,
    w_z_fp: np.int64,
    lam_fp: np.int64,
    port_dx_fp: np.ndarray,
    port_dy_fp: np.ndarray,
    rot_q: np.ndarray,
) -> tuple[np.int64, np.int64, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute true 2-component (H, V) vector TE_11 Jones aperture tensor in Q10 + TE_11/TM_01 T_q20.

    Exact circular waveguide vector TE_11 Cartesian components at (dx, dy):
      M_hh = 0.5 * (J_0(u) + J_2(u) * cos(2 phi)),   cos(2 phi) = (dx^2 - dy^2) / r^2
      M_hv = M_vh = 0.5 * J_2(u) * sin(2 phi),       sin(2 phi) = (2 * dx * dy) / r^2
      M_vv = 0.5 * (J_0(u) - J_2(u) * cos(2 phi))
    Scaled by 2^10 (Q10) in signed int64 with zero trig calls.
    """
    if diam_fp <= np.int64(0) or diam_fp > np.int64(MAX_STAGE_COORD_FP >> 4):
        raise ValueError("diam_fp outside valid positive bound.")
    if w_z_fp < np.int64(0) or w_z_fp > np.int64(MAX_STAGE_COORD_FP >> 4):
        raise ValueError("w_z_fp outside valid non-negative bound.")
    if lam_fp <= np.int64(0) or lam_fp > np.int64(MAX_LAM_FP):
        raise ValueError("lam_fp outside [1, MAX_LAM_FP].")
    nt = np.int64(rot_q.shape[0])
    if nt < np.int64(8) or nt > np.int64(1024) or (nt & (nt - np.int64(1))) != np.int64(0):
        raise ValueError("rot_q length must be power of 2 in [8, 1024].")
    r_lim = np.int64(MAX_ROTOR_ABS)
    r_scale = np.int64(0)
    for c in range(nt):
        qv = rot_q[c]
        if qv < -r_lim or qv > r_lim:
            raise OverflowError("rot_q entry exceeds MAX_ROTOR_ABS.")
        av = qv if qv >= np.int64(0) else -qv
        if av > r_scale:
            r_scale = av
    if r_scale <= np.int64(0):
        r_scale = np.int64(1)

    n_p = port_dx_fp.shape[0]
    if n_p < np.int64(1) or n_p > np.int64(MAX_WG_PORTS) or port_dy_fp.shape[0] != n_p:
        raise ValueError("pore port arrays invalid or exceed MAX_WG_PORTS.")
    r_max_fp = diam_fp >> np.int64(1)
    if r_max_fp <= np.int64(0):
        raise ValueError("pore radius must be positive.")

    t_te11_q20 = _pore_mode_trans_q20_u8(diam_fp, w_z_fp, lam_fp, np.int64(TE11_CUT_NUM), rot_q, r_scale)
    t_tm01_q20 = _pore_mode_trans_q20_u8(diam_fp, w_z_fp, lam_fp, np.int64(TM01_CUT_NUM), rot_q, r_scale)

    w_hh = np.empty(n_p, dtype=np.int64)
    w_hv = np.empty(n_p, dtype=np.int64)
    w_vh = np.empty(n_p, dtype=np.int64)
    w_vv = np.empty(n_p, dtype=np.int64)

    r_max_sq = r_max_fp * r_max_fp
    for i in range(n_p):
        dx = port_dx_fp[i]
        dy = port_dy_fp[i]
        if _abs_i64(dx) > r_max_fp or _abs_i64(dy) > r_max_fp:
            raise ValueError("port offset exceeds pore radius.")
        r2 = dx * dx + dy * dy
        if r2 > r_max_sq:
            raise ValueError("port radius exceeds pore radius.")
        rf = isqrt64_safe_u8(r2)
        u_q12 = (np.int64(J11P_Q12) * rf) // r_max_fp
        j0_q16 = bessel_j0_q16_u8(u_q12)
        j2_q16 = bessel_j2_q16_u8(u_q12)
        if r2 == np.int64(0):
            c2_q12 = np.int64(0)
            s2_q12 = np.int64(0)
        else:
            # Pure rational Gaussian-integer squaring: (dx + i*dy)^2 / r^2 in Q12.
            c2_num = (dx * dx - dy * dy) << np.int64(12)
            s2_num = (np.int64(2) * dx * dy) << np.int64(12)
            c2_q12 = c2_num // r2 if c2_num >= np.int64(0) else -((-c2_num) // r2)
            s2_q12 = s2_num // r2 if s2_num >= np.int64(0) else -((-s2_num) // r2)
        j2c_prod = j2_q16 * c2_q12
        j2s_prod = j2_q16 * s2_q12
        j2c_q16 = j2c_prod // np.int64(Q12) if j2c_prod >= np.int64(0) else -((-j2c_prod) // np.int64(Q12))
        j2s_q16 = j2s_prod // np.int64(Q12) if j2s_prod >= np.int64(0) else -((-j2s_prod) // np.int64(Q12))
        # 0.5 * (J_0 +- J_2 cos 2phi) scaled from Q16 to Q10 (divide by 2^7 = 128).
        hh_num = j0_q16 + j2c_q16
        vv_num = j0_q16 - j2c_q16
        w_hh[i] = hh_num // np.int64(128) if hh_num >= np.int64(0) else -((-hh_num) // np.int64(128))
        w_vv[i] = vv_num // np.int64(128) if vv_num >= np.int64(0) else -((-vv_num) // np.int64(128))
        hv_val = j2s_q16 // np.int64(128) if j2s_q16 >= np.int64(0) else -((-j2s_q16) // np.int64(128))
        w_hv[i] = hv_val
        w_vh[i] = hv_val

    return t_te11_q20, t_tm01_q20, w_hh, w_hv, w_vh, w_vv


@nb.njit(parallel=True, cache=True)
def eval_3d_vector_pore_screen_numba(
    port_xyz: np.ndarray,
    w_hh: np.ndarray,
    w_hv: np.ndarray,
    w_vh: np.ndarray,
    w_vv: np.ndarray,
    port_open: np.ndarray,
    pix_xyz: np.ndarray,
    occl_lo: np.ndarray,
    occl_hi: np.ndarray,
    in_u: np.int64,
    in_v: np.int64,
    in_tick_h: np.int64,
    in_tick_v: np.int64,
    lam_fp: np.int64,
    nt: np.int64,
    rot_p: np.ndarray,
    rot_q: np.ndarray,
    rs1_mode: np.int64,
    l_ref_fp: np.int64,
) -> np.ndarray:
    """Evaluate 2-component (P_H, Q_H, P_V, Q_V) far-field through a 3D circular vector TE_11 pore."""
    n_p = port_xyz.shape[0]
    n_d = pix_xyz.shape[0]
    n_o = occl_lo.shape[0]
    if n_p < 1 or n_p > MAX_WG_PORTS or n_d < 1 or n_d > MAX_PIXELS_1D:
        raise ValueError("vector pore port or pixel count out of bounds.")
    if port_xyz.shape[1] != 3 or pix_xyz.shape[1] != 3:
        raise ValueError("coordinate arrays must have 3 columns.")
    if (
        w_hh.shape[0] != n_p
        or w_hv.shape[0] != n_p
        or w_vh.shape[0] != n_p
        or w_vv.shape[0] != n_p
        or port_open.shape[0] != n_p
    ):
        raise ValueError("vector pore tensor weight shape mismatch.")
    if n_o > MAX_OCCLUDERS or occl_hi.shape[0] != n_o:
        raise ValueError("occluder shape mismatch.")
    if n_o > 0 and (occl_lo.shape[1] != 3 or occl_hi.shape[1] != 3):
        raise ValueError("occluder boxes must have 3 columns.")
    if in_u < -np.int64(MAX_POL_UV) or in_u > np.int64(MAX_POL_UV):
        raise ValueError("in_u out of bounds.")
    if in_v < -np.int64(MAX_POL_UV) or in_v > np.int64(MAX_POL_UV):
        raise ValueError("in_v out of bounds.")
    if in_u == np.int64(0) and in_v == np.int64(0):
        raise ValueError("Incident polarization (in_u, in_v) cannot be (0, 0).")
    if lam_fp <= np.int64(0) or lam_fp > np.int64(MAX_LAM_FP):
        raise ValueError("lam_fp out of bounds.")
    _check_rotor_table_u8(rot_p, rot_q, nt)
    if in_tick_h < np.int64(0) or in_tick_h >= nt or in_tick_v < np.int64(0) or in_tick_v >= nt:
        raise ValueError("in_tick_h/in_tick_v outside [0, nt).")
    if rs1_mode < np.int64(0) or rs1_mode > np.int64(2):
        raise ValueError("rs1_mode outside {0, 1, 2}.")
    if l_ref_fp < np.int64(0) or l_ref_fp > np.int64(MAX_STAGE_COORD_FP):
        raise ValueError("l_ref_fp out of bounds.")

    c_lim = np.int64(MAX_STAGE_COORD_FP)
    tw_lim = np.int64(MAX_PORE_TENSOR_W)
    for i in range(n_p):
        if (
            port_xyz[i, 0] < -c_lim or port_xyz[i, 0] > c_lim
            or port_xyz[i, 1] < -c_lim or port_xyz[i, 1] > c_lim
            or port_xyz[i, 2] < -c_lim or port_xyz[i, 2] > c_lim
        ):
            raise OverflowError("port coordinate exceeds MAX_STAGE_COORD_FP.")
        if (
            w_hh[i] < -tw_lim or w_hh[i] > tw_lim
            or w_hv[i] < -tw_lim or w_hv[i] > tw_lim
            or w_vh[i] < -tw_lim or w_vh[i] > tw_lim
            or w_vv[i] < -tw_lim or w_vv[i] > tw_lim
        ):
            raise OverflowError("vector pore tensor weight exceeds MAX_PORE_TENSOR_W.")
        if port_open[i] != np.int64(0) and port_open[i] != np.int64(1):
            raise ValueError("port_open must be 0 or 1.")
    for j in range(n_d):
        if (
            pix_xyz[j, 0] < -c_lim or pix_xyz[j, 0] > c_lim
            or pix_xyz[j, 1] < -c_lim or pix_xyz[j, 1] > c_lim
            or pix_xyz[j, 2] < -c_lim or pix_xyz[j, 2] > c_lim
        ):
            raise OverflowError("pixel coordinate exceeds MAX_STAGE_COORD_FP.")
    for oi in range(n_o):
        for k in range(3):
            lv = occl_lo[oi, k]
            hv = occl_hi[oi, k]
            if lv < -c_lim or lv > c_lim or hv < -c_lim or hv > c_lim or lv > hv:
                raise OverflowError("vector pore occluder box out of bounds or inverted.")

    nt_mask = nt - np.int64(1)
    lam_mask = lam_fp - np.int64(1)
    is_pow2_lam = (lam_fp & lam_mask) == np.int64(0)
    psi_hv = np.zeros((n_d, 4), dtype=np.int64)

    for j in nb.prange(n_d):
        bx = pix_xyz[j, 0]
        by = pix_xyz[j, 1]
        bz = pix_xyz[j, 2]
        ph = np.int64(0)
        qh = np.int64(0)
        pv = np.int64(0)
        qv = np.int64(0)
        for i in range(n_p):
            if port_open[i] == np.int64(0):
                continue
            ax = port_xyz[i, 0]
            ay = port_xyz[i, 1]
            az = port_xyz[i, 2]
            if n_o > 0 and aabb_blocked_u8(ax, ay, az, bx, by, bz, occl_lo, occl_hi) == np.int64(1):
                continue
            dx = bx - ax
            dy = by - ay
            dz = bz - az
            r = isqrt64_safe_u8(dx * dx + dy * dy + dz * dz)
            rem = (r & lam_mask) if is_pow2_lam else (r % lam_fp)
            base_c = (rem * nt) // lam_fp
            rw = _rs1_weight_q10_u8(r, l_ref_fp, rs1_mode)
            ch = (base_c + in_tick_h) & nt_mask
            cv = (base_c + in_tick_v) & nt_mask
            # H_out = M_hh * (in_u * e^{i phi_h}) + M_hv * (in_v * e^{i phi_v})
            # V_out = M_vh * (in_u * e^{i phi_h}) + M_vv * (in_v * e^{i phi_v})
            mh_u = w_hh[i] * in_u * rw
            mh_v = w_hv[i] * in_v * rw
            mv_u = w_vh[i] * in_u * rw
            mv_v = w_vv[i] * in_v * rw
            ph += mh_u * rot_p[ch] + mh_v * rot_p[cv]
            qh += mh_u * rot_q[ch] + mh_v * rot_q[cv]
            pv += mv_u * rot_p[ch] + mv_v * rot_p[cv]
            qv += mv_u * rot_q[ch] + mv_v * rot_q[cv]
        psi_hv[j, 0] = ph
        psi_hv[j, 1] = qh
        psi_hv[j, 2] = pv
        psi_hv[j, 3] = qv
    return psi_hv


# =============================================================================
# 5. Gate X5 — Curved-Space Spin-1 Lens (2-Hop) & Curved 3D Quantum Eraser
# =============================================================================


@nb.njit(parallel=True, cache=True)
def eval_curved_spin1_two_hop_numba(
    ap_x: np.ndarray,
    ap_y: np.ndarray,
    ap_pol_u: np.ndarray,
    ap_pol_v: np.ndarray,
    ap_tick_h: np.ndarray,
    ap_tick_v: np.ndarray,
    mid_x: np.ndarray,
    mid_y: np.ndarray,
    mid_open: np.ndarray,
    mid_w: np.ndarray,
    mid_dtick: np.ndarray,
    mid_dr_fp: np.ndarray,
    scr_x: np.ndarray,
    scr_y: np.ndarray,
    l1_fp: np.int64,
    l2_fp: np.int64,
    lam_fp: np.int64,
    nt: np.int64,
    rot_p: np.ndarray,
    rot_q: np.ndarray,
    rs1_mode: np.int64,
) -> np.ndarray:
    """2-hop curved-space spin-1 propagation through stationary 26-node hollow-shell 1/r lens.

    Isotropic gravitational clock (mid_dtick) and ruler (mid_dr_fp) act identically on H and V
    components, parallel-transporting spin-1 polarization with zero spurious birefringence.
    """
    n_ap = ap_x.shape[0]
    n_mid = mid_x.shape[0]
    n_scr = scr_x.shape[0]
    if n_ap < 1 or n_ap > MAX_TWOHOP_AP or n_mid < 1 or n_mid > MAX_TWOHOP_MID or n_scr < 1 or n_scr > MAX_PIXELS_1D:
        raise ValueError("two-hop array dimensions out of bounds.")
    if (
        ap_y.shape[0] != n_ap
        or ap_pol_u.shape[0] != n_ap
        or ap_pol_v.shape[0] != n_ap
        or ap_tick_h.shape[0] != n_ap
        or ap_tick_v.shape[0] != n_ap
        or mid_y.shape[0] != n_mid
        or mid_open.shape[0] != n_mid
        or mid_w.shape[0] != n_mid
        or mid_dtick.shape[0] != n_mid
        or mid_dr_fp.shape[0] != n_mid
        or scr_y.shape[0] != n_scr
    ):
        raise ValueError("two-hop array shape mismatch.")
    c_lim = np.int64(MAX_STAGE_COORD_FP)
    if l1_fp <= np.int64(0) or l1_fp > c_lim or l2_fp <= np.int64(0) or l2_fp > c_lim:
        raise OverflowError("l1_fp or l2_fp out of bounds.")
    if lam_fp <= np.int64(0) or lam_fp > np.int64(MAX_LAM_FP):
        raise ValueError("lam_fp out of bounds.")
    if rs1_mode < np.int64(0) or rs1_mode > np.int64(2):
        raise ValueError("rs1_mode outside {0, 1, 2}.")
    max_rot = _check_rotor_table_u8(rot_p, rot_q, nt)
    if max_rot > np.int64(MAX_TWOHOP_ROT):
        raise OverflowError("two-hop rotor amplitude exceeds MAX_TWOHOP_ROT.")

    max_pol = np.int64(0)
    for ai in range(n_ap):
        if ap_x[ai] < -c_lim or ap_x[ai] > c_lim or ap_y[ai] < -c_lim or ap_y[ai] > c_lim:
            raise OverflowError("ap coord exceeds MAX_STAGE_COORD_FP.")
        au = _abs_i64(ap_pol_u[ai])
        av = _abs_i64(ap_pol_v[ai])
        if au > np.int64(MAX_TWOHOP_POL) or av > np.int64(MAX_TWOHOP_POL):
            raise OverflowError("ap polarization exceeds MAX_TWOHOP_POL.")
        if au > max_pol:
            max_pol = au
        if av > max_pol:
            max_pol = av
        if ap_tick_h[ai] < np.int64(0) or ap_tick_h[ai] >= nt or ap_tick_v[ai] < np.int64(0) or ap_tick_v[ai] >= nt:
            raise ValueError("ap tick out of [0, nt).")

    max_mw = np.int64(0)
    for mi in range(n_mid):
        if mid_x[mi] < -c_lim or mid_x[mi] > c_lim or mid_y[mi] < -c_lim or mid_y[mi] > c_lim:
            raise OverflowError("mid coord exceeds MAX_STAGE_COORD_FP.")
        if mid_open[mi] != np.int64(0) and mid_open[mi] != np.int64(1):
            raise ValueError("mid_open must be 0 or 1.")
        mw = mid_w[mi]
        if mw < np.int64(0) or mw > np.int64(MAX_TWOHOP_MID_W):
            raise OverflowError("mid_w outside [0, MAX_TWOHOP_MID_W].")
        if mw > max_mw:
            max_mw = mw
        if mid_dtick[mi] < np.int64(0) or mid_dtick[mi] > np.int64(MAX_DTICK):
            raise ValueError("mid_dtick outside [0, MAX_DTICK].")
        if mid_dr_fp[mi] < np.int64(0) or mid_dr_fp[mi] > np.int64(MAX_DR_FP):
            raise ValueError("mid_dr_fp outside [0, MAX_DR_FP].")

    for si in range(n_scr):
        if scr_x[si] < -c_lim or scr_x[si] > c_lim or scr_y[si] < -c_lim or scr_y[si] > c_lim:
            raise OverflowError("scr coord exceeds MAX_STAGE_COORD_FP.")

    w1_cap = np.int64(128) if rs1_mode != np.int64(0) else np.int64(1)
    w2_cap = np.int64(64) if rs1_mode != np.int64(0) else np.int64(1)
    hop1_cap = np.int64(n_ap) * max_pol * w1_cap * max_rot
    if hop1_cap > np.int64(MAX_TWOHOP_HOP1_CAP):
        raise OverflowError("two-hop hop-1 amplitude exceeds MAX_TWOHOP_HOP1_CAP.")
    hop2_prod = np.int64(2) * hop1_cap * max_rot
    if max_mw > np.int64(0) and hop2_prod > np.int64(0):
        if np.int64(n_mid) * max_mw * w2_cap > (np.int64(MAX_TWOHOP_OUT_CAP) // hop2_prod):
            raise OverflowError("two-hop screen amplitude exceeds MAX_TWOHOP_OUT_CAP.")

    l1_sq = l1_fp * l1_fp
    l2_sq = l2_fp * l2_fp
    nt_mask = nt - np.int64(1)
    mid_psi = np.zeros((n_mid, 4), dtype=np.int64)

    for mi in nb.prange(n_mid):
        mx = mid_x[mi]
        my = mid_y[mi]
        ph = np.int64(0)
        qh = np.int64(0)
        pv = np.int64(0)
        qv = np.int64(0)
        for ai in range(n_ap):
            dx = mx - ap_x[ai]
            dy = my - ap_y[ai]
            r = isqrt64_safe_u8(dx * dx + dy * dy + l1_sq)
            base_c = ((r % lam_fp) * nt) // lam_fp
            rw1 = _rs1_weight_q10_u8(r, l1_fp, rs1_mode) >> np.int64(3)
            if rs1_mode == np.int64(0):
                rw1 = np.int64(1)
            ch = (base_c + ap_tick_h[ai]) & nt_mask
            cv = (base_c + ap_tick_v[ai]) & nt_mask
            wu = rw1 * ap_pol_u[ai]
            wv = rw1 * ap_pol_v[ai]
            ph += wu * rot_p[ch]
            qh += wu * rot_q[ch]
            pv += wv * rot_p[cv]
            qv += wv * rot_q[cv]
        mid_psi[mi, 0] = ph
        mid_psi[mi, 1] = qh
        mid_psi[mi, 2] = pv
        mid_psi[mi, 3] = qv

    scr_psi = np.zeros((n_scr, 4), dtype=np.int64)
    for si in nb.prange(n_scr):
        sx = scr_x[si]
        sy = scr_y[si]
        b_ph = np.int64(0)
        b_qh = np.int64(0)
        b_pv = np.int64(0)
        b_qv = np.int64(0)
        for mi in range(n_mid):
            if mid_open[mi] == np.int64(0) or mid_w[mi] == np.int64(0):
                continue
            dx = sx - mid_x[mi]
            dy = sy - mid_y[mi]
            r = isqrt64_safe_u8(dx * dx + dy * dy + l2_sq)
            r_eff = r + mid_dr_fp[mi]
            cls = (((r_eff % lam_fp) * nt) // lam_fp + mid_dtick[mi]) & nt_mask
            pc = rot_p[cls]
            qc = rot_q[cls]
            rw2 = _rs1_weight_q10_u8(r, l2_fp, rs1_mode) >> np.int64(4)
            if rs1_mode == np.int64(0):
                rw2 = np.int64(1)
            wm = mid_w[mi] * rw2
            ahx = mid_psi[mi, 0]
            ahy = mid_psi[mi, 1]
            avx = mid_psi[mi, 2]
            avy = mid_psi[mi, 3]
            b_ph += wm * (ahx * pc - ahy * qc)
            b_qh += wm * (ahx * qc + ahy * pc)
            b_pv += wm * (avx * pc - avy * qc)
            b_qv += wm * (avx * qc + avy * pc)
        scr_psi[si, 0] = b_ph
        scr_psi[si, 1] = b_qh
        scr_psi[si, 2] = b_pv
        scr_psi[si, 3] = b_qv
    return scr_psi


@nb.njit(parallel=True, cache=True)
def eval_curved_spin1_eraser_chords_numba(
    ap_x: np.ndarray,
    ap_y: np.ndarray,
    ap_w: np.ndarray,
    ap_gid: np.ndarray,
    ap_pol_u: np.ndarray,
    ap_pol_v: np.ndarray,
    ap_tick_h: np.ndarray,
    ap_tick_v: np.ndarray,
    ap_dtick: np.ndarray,
    ap_dr_fp: np.ndarray,
    n_groups: np.int64,
    scr_x: np.ndarray,
    scr_y: np.ndarray,
    l_fp: np.int64,
    lam_fp: np.int64,
    nt: np.int64,
    rot_p: np.ndarray,
    rot_q: np.ndarray,
    rs1_mode: np.int64,
) -> np.ndarray:
    """Streaming 1-hop curved-space spin-1 (P_H, Q_H, P_V, Q_V) chords for 3D Quantum Eraser."""
    n_ap = ap_x.shape[0]
    n_scr = scr_x.shape[0]
    if n_ap < 1 or n_ap > MAX_PORTS_ACTIVE or n_scr < 1 or n_scr > MAX_PIXELS_1D:
        raise ValueError("eraser aperture or screen count out of bounds.")
    if n_groups < np.int64(1) or n_groups > np.int64(MAX_GROUPS):
        raise ValueError("n_groups outside [1, MAX_GROUPS].")
    if (
        ap_y.shape[0] != n_ap
        or ap_w.shape[0] != n_ap
        or ap_gid.shape[0] != n_ap
        or ap_pol_u.shape[0] != n_ap
        or ap_pol_v.shape[0] != n_ap
        or ap_tick_h.shape[0] != n_ap
        or ap_tick_v.shape[0] != n_ap
        or ap_dtick.shape[0] != n_ap
        or ap_dr_fp.shape[0] != n_ap
        or scr_y.shape[0] != n_scr
    ):
        raise ValueError("eraser array shape mismatch.")
    c_lim = np.int64(MAX_STAGE_COORD_FP)
    if l_fp <= np.int64(0) or l_fp > c_lim or lam_fp <= np.int64(0) or lam_fp > np.int64(MAX_LAM_FP):
        raise OverflowError("l_fp or lam_fp out of bounds.")
    if rs1_mode < np.int64(0) or rs1_mode > np.int64(2):
        raise ValueError("rs1_mode outside {0, 1, 2}.")
    max_rot = _check_rotor_table_u8(rot_p, rot_q, nt)

    max_w = np.int64(0)
    max_pol = np.int64(0)
    for ai in range(n_ap):
        if ap_x[ai] < -c_lim or ap_x[ai] > c_lim or ap_y[ai] < -c_lim or ap_y[ai] > c_lim:
            raise OverflowError("ap coord exceeds MAX_STAGE_COORD_FP.")
        aw = ap_w[ai]
        if aw < np.int64(0) or aw > np.int64(MAX_PORT_WEIGHT):
            raise OverflowError("ap_w outside [0, MAX_PORT_WEIGHT].")
        if aw > max_w:
            max_w = aw
        if ap_gid[ai] < np.int64(0) or ap_gid[ai] >= n_groups:
            raise ValueError("ap_gid out of bounds.")
        au = _abs_i64(ap_pol_u[ai])
        av = _abs_i64(ap_pol_v[ai])
        if au > np.int64(MAX_POL_UV) or av > np.int64(MAX_POL_UV):
            raise OverflowError("ap polarization exceeds MAX_POL_UV.")
        if au > max_pol:
            max_pol = au
        if av > max_pol:
            max_pol = av
        if ap_tick_h[ai] < np.int64(0) or ap_tick_h[ai] >= nt or ap_tick_v[ai] < np.int64(0) or ap_tick_v[ai] >= nt:
            raise ValueError("ap tick out of [0, nt).")
        if ap_dtick[ai] < np.int64(0) or ap_dtick[ai] > np.int64(MAX_DTICK):
            raise ValueError("ap_dtick outside [0, MAX_DTICK].")
        if ap_dr_fp[ai] < np.int64(0) or ap_dr_fp[ai] > np.int64(MAX_DR_FP):
            raise ValueError("ap_dr_fp outside [0, MAX_DR_FP].")
    for si in range(n_scr):
        if scr_x[si] < -c_lim or scr_x[si] > c_lim or scr_y[si] < -c_lim or scr_y[si] > c_lim:
            raise OverflowError("scr coord exceeds MAX_STAGE_COORD_FP.")

    w_rs1_cap = np.int64(Q10) if rs1_mode != np.int64(0) else np.int64(1)
    per_port_cap = max_w * w_rs1_cap * max_pol * max_rot
    if per_port_cap > np.int64(0) and np.int64(n_ap) >= (np.int64(MAX_PBS_COMP) // per_port_cap):
        raise OverflowError("Worst-case curved spin-1 amplitude sum exceeds MAX_PBS_COMP.")

    l2 = l_fp * l_fp
    nt_mask = nt - np.int64(1)
    psi_hv = np.zeros((n_groups, n_scr, 4), dtype=np.int64)
    for si in nb.prange(n_scr):
        sx = scr_x[si]
        sy = scr_y[si]
        acc = np.zeros((n_groups, 4), dtype=np.int64)
        for ai in range(n_ap):
            dx = sx - ap_x[ai]
            dy = sy - ap_y[ai]
            r = isqrt64_safe_u8(dx * dx + dy * dy + l2)
            r_eff = r + ap_dr_fp[ai]
            base_c = ((r_eff % lam_fp) * nt) // lam_fp + ap_dtick[ai]
            rw = _rs1_weight_q10_u8(r, l_fp, rs1_mode)
            w_eff = ap_w[ai] * rw
            g = ap_gid[ai]
            ch = (base_c + ap_tick_h[ai]) & nt_mask
            cv = (base_c + ap_tick_v[ai]) & nt_mask
            wh = w_eff * ap_pol_u[ai]
            wv = w_eff * ap_pol_v[ai]
            acc[g, 0] += wh * rot_p[ch]
            acc[g, 1] += wh * rot_q[ch]
            acc[g, 2] += wv * rot_p[cv]
            acc[g, 3] += wv * rot_q[cv]
        for g in range(n_groups):
            for c in range(4):
                psi_hv[g, si, c] = acc[g, c]
    return psi_hv


@nb.njit(cache=True)
def eval_pbs_two_port_limbs60_u8(
    psi_hv: np.ndarray,
    open_groups: np.ndarray,
    ana_u: np.int64,
    ana_v: np.int64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact 120-bit two-limb PBS two-port intensity projection (plus, minus, total)."""
    n_g = psi_hv.shape[0]
    n_s = psi_hv.shape[1]
    if n_g < 1 or n_g > MAX_GROUPS:
        raise ValueError("PBS group count outside [1, MAX_GROUPS].")
    if psi_hv.shape[2] != 4 or open_groups.shape[0] != n_g:
        raise ValueError("PBS input array shape mismatch.")
    if ana_u < -np.int64(MAX_ANALYZER_UV) or ana_u > np.int64(MAX_ANALYZER_UV):
        raise ValueError("ana_u out of bounds.")
    if ana_v < -np.int64(MAX_ANALYZER_UV) or ana_v > np.int64(MAX_ANALYZER_UV):
        raise ValueError("ana_v out of bounds.")
    if ana_u == np.int64(0) and ana_v == np.int64(0):
        raise ValueError("Analyzer direction (ana_u, ana_v) cannot be (0, 0).")
    comp_lim = np.int64(MAX_PBS_COMP)
    for g in range(n_g):
        if open_groups[g] != np.int64(0) and open_groups[g] != np.int64(1):
            raise ValueError("open_groups entries must be 0 or 1.")

    hi_p = np.zeros(n_s, dtype=np.int64)
    lo_p = np.zeros(n_s, dtype=np.int64)
    hi_m = np.zeros(n_s, dtype=np.int64)
    lo_m = np.zeros(n_s, dtype=np.int64)
    hi_u = np.zeros(n_s, dtype=np.int64)
    lo_u = np.zeros(n_s, dtype=np.int64)

    for si in range(n_s):
        ph = np.int64(0)
        qh = np.int64(0)
        pv = np.int64(0)
        qv = np.int64(0)
        for g in range(n_g):
            if open_groups[g] == np.int64(0):
                continue
            v0 = psi_hv[g, si, 0]
            v1 = psi_hv[g, si, 1]
            v2 = psi_hv[g, si, 2]
            v3 = psi_hv[g, si, 3]
            if (
                v0 < -comp_lim or v0 > comp_lim
                or v1 < -comp_lim or v1 > comp_lim
                or v2 < -comp_lim or v2 > comp_lim
                or v3 < -comp_lim or v3 > comp_lim
            ):
                raise OverflowError("PBS component exceeds MAX_PBS_COMP.")
            ph += v0
            qh += v1
            pv += v2
            qv += v3
        if (
            ph < -comp_lim or ph > comp_lim
            or qh < -comp_lim or qh > comp_lim
            or pv < -comp_lim or pv > comp_lim
            or qv < -comp_lim or qv > comp_lim
        ):
            raise OverflowError("Summed PBS component exceeds MAX_PBS_COMP.")
        pp_x = ana_u * ph + ana_v * pv
        pp_y = ana_u * qh + ana_v * qv
        pm_x = -ana_v * ph + ana_u * pv
        pm_y = -ana_v * qh + ana_u * qv
        hp, lp = norm2_limbs60_u8(pp_x, pp_y)
        hm, lm = norm2_limbs60_u8(pm_x, pm_y)
        hh, lh = norm2_limbs60_u8(ph, qh)
        hv, lv = norm2_limbs60_u8(pv, qv)
        hu, lu = add_limbs60_u8(hh, lh, hv, lv)
        hi_p[si] = hp
        lo_p[si] = lp
        hi_m[si] = hm
        lo_m[si] = lm
        hi_u[si] = hu
        lo_u[si] = lu
    return hi_p, lo_p, hi_m, lo_m, hi_u, lo_u

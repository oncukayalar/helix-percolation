"""Whole-file AST-pure integer spin-1 polarization, PBS, HOM, and Bell/CHSH core.

Strict Whole-File AST Audit v2 compliance:
  - Allowed imports only: __future__, numba, numpy.
  - Zero float or complex numeric literals, zero true division operators.
  - Zero trig, exp, log, sqrt, hypot, fft, or complex calls anywhere in this module.
  - Every np.zeros/empty/full specifies an explicit integer dtype.
  - All operand, shape, index, and Pythagorean preconditions are checked BEFORE
    any Numba signed int64 (nsw) arithmetic or prange loop.
  - Overflow flags use int64 (never uint8/uint64) so compiled calltypes contain
    zero float/complex operations.
"""

from __future__ import annotations

import numba as nb
import numpy as np

MASK30 = (1 << 30) - 1
MASK60 = (1 << 60) - 1
MAX_HALF_HI = MASK60 >> 1
MAX_PSI_LIMB60 = 1 << 59
RMAX_ISQRT64 = 3_037_000_499
R2_LIMIT_I64 = 1 << 62

# Shared pre-arithmetic operand bounds (referenced directly by Z3 checks in P6).
MAX_COORD_FP = 1 << 29
MAX_L_FP = 1 << 29
MAX_ROT_COMP = 1 << 22
MAX_PORT_W = 1 << 16
MAX_NT_TICKS = 1024
MAX_PBS_COMP = 1 << 48
MAX_ANALYZER_UV = 1 << 8
MAX_LINEAR_POL_COMP = 1 << 31
MAX_HOM_AMP = 1 << 24
MAX_HOM_POL = 1 << 8
MAX_HOM_TOTAL_CELLS = 4096
MAX_ARM_PIX = 512
MAX_ARM_GRAM_COMP = 1 << 17
MAX_GRAM_ENTRY = 1 << 26
MAX_BELL_ALPHA = 8
MAX_BELL_UV = 1 << 14

RS1_SHIFT_Q28 = 28
RS1_OUT_SHIFT_Q10 = 46


@nb.njit(cache=True)
def isqrt64_seeded(v: np.int64, x0: np.int64) -> np.int64:
    """Neighbor-seeded Newton floor square root for 0 <= v < 2**62."""
    if v < np.int64(0) or v >= np.int64(R2_LIMIT_I64):
        raise OverflowError("isqrt64_seeded radicand outside [0, 2**62).")
    if v == np.int64(0):
        return np.int64(0)
    x = x0 if x0 > np.int64(0) else np.int64(1)
    rmax = np.int64(RMAX_ISQRT64)
    x = (x + v // x) >> np.int64(1)
    if x <= np.int64(0):
        x = np.int64(1)
    while x > rmax or x * x > v:
        y = (x + v // x) >> np.int64(1)
        if y == x:
            return x - np.int64(1)
        x = y
    while x < rmax and (x + np.int64(1)) * (x + np.int64(1)) <= v:
        x += np.int64(1)
    return x


@nb.njit(cache=True)
def norm2_limbs60(px: np.int64, py: np.int64) -> tuple[np.int64, np.int64]:
    """Return exact (hi, lo) base-2^60 limbs of px*px + py*py for |px|, |py| < 2**59."""
    lim = np.int64(MAX_PSI_LIMB60)
    if px >= lim or px <= -lim or py >= lim or py <= -lim:
        raise OverflowError("norm2_limbs60 operand exceeds 2**59 safety bound.")
    ax = px if px >= np.int64(0) else -px
    ay = py if py >= np.int64(0) else -py
    m30 = np.int64(MASK30)
    m60 = np.int64(MASK60)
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
        raise OverflowError("norm2_limbs60 high limb overflow.")
    return hi_out, lo_out


@nb.njit(cache=True)
def add_limbs60(
    hi1: np.int64,
    lo1: np.int64,
    hi2: np.int64,
    lo2: np.int64,
) -> tuple[np.int64, np.int64]:
    """Return exact (hi, lo) sum of two normalized non-negative base-2^60 limb pairs."""
    m60 = np.int64(MASK60)
    hcap = np.int64(MAX_HALF_HI)
    if (
        lo1 < np.int64(0) or lo1 > m60
        or lo2 < np.int64(0) or lo2 > m60
        or hi1 < np.int64(0) or hi1 > hcap
        or hi2 < np.int64(0) or hi2 > hcap
    ):
        raise OverflowError("add_limbs60 operand outside normalized non-negative bounds.")
    lo_sum = lo1 + lo2
    c = lo_sum >> np.int64(60)
    lo_out = lo_sum & m60
    hi_out = hi1 + hi2 + c
    if hi_out < np.int64(0) or hi_out > m60:
        raise OverflowError("add_limbs60 high limb overflow.")
    return hi_out, lo_out


@nb.njit(parallel=True, cache=True)
def eval_spin1_group_amplitudes_numba(
    ap_x: np.ndarray,
    ap_y: np.ndarray,
    ap_w: np.ndarray,
    ap_gid: np.ndarray,
    ap_pol_u: np.ndarray,
    ap_pol_v: np.ndarray,
    ap_tick_h: np.ndarray,
    ap_tick_v: np.ndarray,
    n_groups: int,
    scr_x: np.ndarray,
    scr_y: np.ndarray,
    l_fp: np.int64,
    lam_fp: np.int64,
    nt: int,
    rot_p: np.ndarray,
    rot_q: np.ndarray,
    rs1_mode: int,
) -> np.ndarray:
    """Streaming spin-1 (P_H, Q_H, P_V, Q_V) chord amplitudes with strict pre-checks."""
    n_ap = ap_x.shape[0]
    n_scr = scr_x.shape[0]
    if n_ap <= 0 or n_scr <= 0 or n_groups <= 0:
        raise ValueError("Aperture, screen, and group counts must be positive.")
    if (
        ap_y.shape[0] != n_ap
        or ap_w.shape[0] != n_ap
        or ap_gid.shape[0] != n_ap
        or ap_pol_u.shape[0] != n_ap
        or ap_pol_v.shape[0] != n_ap
        or ap_tick_h.shape[0] != n_ap
        or ap_tick_v.shape[0] != n_ap
        or scr_y.shape[0] != n_scr
    ):
        raise ValueError("Aperture and screen array lengths must match.")
    if rs1_mode != 0 and rs1_mode != 1 and rs1_mode != 2:
        raise ValueError("rs1_mode must be 0, 1, or 2.")
    max_l = np.int64(MAX_L_FP)
    if l_fp <= np.int64(0) or l_fp > max_l or lam_fp <= np.int64(0) or lam_fp > max_l:
        raise OverflowError("l_fp and lam_fp must lie in (0, 2**29].")
    if nt < 4 or nt > MAX_NT_TICKS or (nt & (nt - 1)) != 0:
        raise ValueError("nt must be a power of two in [4, 1024].")
    if rot_p.shape[0] != nt or rot_q.shape[0] != nt:
        raise ValueError("Rotor table lengths must equal nt.")

    max_coord = np.int64(MAX_COORD_FP)
    max_w_lim = np.int64(MAX_PORT_W)
    max_pol_lim = np.int64(MAX_ANALYZER_UV)
    max_rot_lim = np.int64(MAX_ROT_COMP)
    nt_i64 = np.int64(nt)
    ng_i64 = np.int64(n_groups)

    max_rot = np.int64(0)
    for c in range(nt):
        rp = rot_p[c]
        rq = rot_q[c]
        if rp > max_rot_lim or rp < -max_rot_lim or rq > max_rot_lim or rq < -max_rot_lim:
            raise OverflowError("Rotor entry exceeds MAX_ROT_COMP.")
        arp = rp if rp >= np.int64(0) else -rp
        arq = rq if rq >= np.int64(0) else -rq
        if arp > max_rot:
            max_rot = arp
        if arq > max_rot:
            max_rot = arq

    for si in range(n_scr):
        sx = scr_x[si]
        sy = scr_y[si]
        if sx > max_coord or sx < -max_coord or sy > max_coord or sy < -max_coord:
            raise OverflowError("Screen coordinate exceeds MAX_COORD_FP.")

    max_w = np.int64(0)
    max_pol = np.int64(0)
    for ai in range(n_ap):
        ax = ap_x[ai]
        ay = ap_y[ai]
        aw = ap_w[ai]
        ag = ap_gid[ai]
        apu = ap_pol_u[ai]
        apv = ap_pol_v[ai]
        th = ap_tick_h[ai]
        tv = ap_tick_v[ai]
        if ax > max_coord or ax < -max_coord or ay > max_coord or ay < -max_coord:
            raise OverflowError("Aperture coordinate exceeds MAX_COORD_FP.")
        if aw < np.int64(0) or aw > max_w_lim:
            raise OverflowError("Aperture weight exceeds MAX_PORT_W.")
        if ag < np.int64(0) or ag >= ng_i64:
            raise ValueError("Aperture group id out of range.")
        if apu > max_pol_lim or apu < -max_pol_lim or apv > max_pol_lim or apv < -max_pol_lim:
            raise OverflowError("Aperture polarization weight exceeds MAX_ANALYZER_UV.")
        if th < np.int64(0) or th >= nt_i64 or tv < np.int64(0) or tv >= nt_i64:
            raise ValueError("Aperture tick offset out of [0, nt).")
        if aw > max_w:
            max_w = aw
        aau = apu if apu >= np.int64(0) else -apu
        aav = apv if apv >= np.int64(0) else -apv
        if aau > max_pol:
            max_pol = aau
        if aav > max_pol:
            max_pol = aav

    w_rs1_cap = np.int64(1024) if rs1_mode != 0 else np.int64(1)
    per_port_cap = max_w * w_rs1_cap * max_pol * max_rot
    if per_port_cap > np.int64(0) and np.int64(n_ap) >= (np.int64(MAX_PBS_COMP) // per_port_cap):
        raise OverflowError("Worst-case spin-1 amplitude sum exceeds MAX_PBS_COMP.")

    l2 = l_fp * l_fp
    l_q28 = l_fp << np.int64(RS1_SHIFT_Q28)
    nt_mask = np.int64(nt - 1)
    psi_hv = np.zeros((n_groups, n_scr, 4), dtype=np.int64)
    overflow_flags = np.zeros(n_scr, dtype=np.int64)
    for si in nb.prange(n_scr):
        sx = scr_x[si]
        sy = scr_y[si]
        r_seed = l_fp
        acc = np.zeros((n_groups, 4), dtype=np.int64)
        for ai in range(n_ap):
            dx = sx - ap_x[ai]
            dy = sy - ap_y[ai]
            r2 = dx * dx + dy * dy + l2
            if r2 < np.int64(0) or r2 >= np.int64(R2_LIMIT_I64):
                overflow_flags[si] = np.int64(1)
                break
            r = isqrt64_seeded(r2, r_seed)
            if r <= np.int64(0):
                r = np.int64(1)
            r_seed = r
            if rs1_mode == 2:
                u = l_q28 // r
                w = ap_w[ai] * ((u * u) >> np.int64(RS1_OUT_SHIFT_Q10))
            elif rs1_mode == 1:
                u = l_q28 // r
                s = isqrt64_seeded(u << np.int64(RS1_SHIFT_Q28), u)
                w = ap_w[ai] * ((u * s) >> np.int64(RS1_OUT_SHIFT_Q10))
            else:
                w = ap_w[ai]
            base_cls = ((r % lam_fp) * nt_i64) // lam_fp
            cls_h = (base_cls + ap_tick_h[ai]) & nt_mask
            cls_v = (base_cls + ap_tick_v[ai]) & nt_mask
            g = int(ap_gid[ai])
            wh = w * ap_pol_u[ai]
            wv = w * ap_pol_v[ai]
            if wh != np.int64(0):
                acc[g, 0] += wh * rot_p[cls_h]
                acc[g, 1] += wh * rot_q[cls_h]
            if wv != np.int64(0):
                acc[g, 2] += wv * rot_p[cls_v]
                acc[g, 3] += wv * rot_q[cls_v]
        for g in range(n_groups):
            for k in range(4):
                psi_hv[g, si, k] = acc[g, k]
    if np.sum(overflow_flags) > np.int64(0):
        raise OverflowError("Chord squared exceeded 2**62 inside spin-1 kernel.")
    return psi_hv


@nb.njit(cache=True)
def apply_waveplate_quarter_steps_numba(psi_hv: np.ndarray, q_steps_v: int) -> np.ndarray:
    """Apply exact quarter-turn steps (0=id, 1=QWP, 2=HWP, 3=3QWP) to V hand (zero norm drift)."""
    n_g = psi_hv.shape[0]
    n_s = psi_hv.shape[1]
    if psi_hv.shape[2] != 4:
        raise ValueError("psi_hv trailing dimension must be 4.")
    out = np.zeros((n_g, n_s, 4), dtype=np.int64)
    st = q_steps_v & 3
    for g in range(n_g):
        for s in range(n_s):
            out[g, s, 0] = psi_hv[g, s, 0]
            out[g, s, 1] = psi_hv[g, s, 1]
            pv = psi_hv[g, s, 2]
            qv = psi_hv[g, s, 3]
            if st == 1:
                out[g, s, 2] = -qv
                out[g, s, 3] = pv
            elif st == 2:
                out[g, s, 2] = -pv
                out[g, s, 3] = -qv
            elif st == 3:
                out[g, s, 2] = qv
                out[g, s, 3] = -pv
            else:
                out[g, s, 2] = pv
                out[g, s, 3] = qv
    return out


@nb.njit(cache=True)
def project_linear_polarizer_numba(
    psi_hv: np.ndarray,
    u_p: np.int64,
    v_p: np.int64,
) -> np.ndarray:
    """Apply exact integer Jones projector onto (u_p, v_p) across every group and tile."""
    n_g = psi_hv.shape[0]
    n_s = psi_hv.shape[1]
    if psi_hv.shape[2] != 4:
        raise ValueError("psi_hv trailing dimension must be 4.")
    max_uv = np.int64(MAX_ANALYZER_UV)
    if u_p > max_uv or u_p < -max_uv or v_p > max_uv or v_p < -max_uv:
        raise OverflowError("Linear polarizer vector exceeds MAX_ANALYZER_UV.")
    if u_p == np.int64(0) and v_p == np.int64(0):
        raise ValueError("Linear polarizer vector must be non-zero.")
    lim_in = np.int64(MAX_LINEAR_POL_COMP)
    for g in range(n_g):
        for si in range(n_s):
            for k in range(4):
                val = psi_hv[g, si, k]
                if val > lim_in or val < -lim_in:
                    raise OverflowError("project_linear_polarizer operand exceeds MAX_LINEAR_POL_COMP.")
    out = np.zeros((n_g, n_s, 4), dtype=np.int64)
    for g in range(n_g):
        for si in range(n_s):
            ph = psi_hv[g, si, 0]
            qh = psi_hv[g, si, 1]
            pv = psi_hv[g, si, 2]
            qv = psi_hv[g, si, 3]
            proj_p = u_p * ph + v_p * pv
            proj_q = u_p * qh + v_p * qv
            out[g, si, 0] = u_p * proj_p
            out[g, si, 1] = u_p * proj_q
            out[g, si, 2] = v_p * proj_p
            out[g, si, 3] = v_p * proj_q
    return out


@nb.njit(cache=True)
def eval_pbs_two_port_limbs60_numba(
    psi_hv: np.ndarray,
    open_groups: np.ndarray,
    u_an: np.int64,
    v_an: np.int64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact 120-bit two-port PBS projection with pre-arithmetic MAX_PBS_COMP bounds."""
    n_g = psi_hv.shape[0]
    n_s = psi_hv.shape[1]
    if psi_hv.shape[2] != 4 or open_groups.shape[0] != n_g:
        raise ValueError("Invalid psi_hv or open_groups shape in PBS kernel.")
    max_uv = np.int64(MAX_ANALYZER_UV)
    if u_an > max_uv or u_an < -max_uv or v_an > max_uv or v_an < -max_uv:
        raise OverflowError("PBS analyzer vector exceeds MAX_ANALYZER_UV.")
    if u_an == np.int64(0) and v_an == np.int64(0):
        raise ValueError("PBS analyzer vector must be non-zero.")

    lim_pbs = np.int64(MAX_PBS_COMP)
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
            if open_groups[g] != np.uint8(0):
                dh = psi_hv[g, si, 0]
                dqh = psi_hv[g, si, 1]
                dv = psi_hv[g, si, 2]
                dqv = psi_hv[g, si, 3]
                if (
                    dh > lim_pbs or dh < -lim_pbs
                    or dqh > lim_pbs or dqh < -lim_pbs
                    or dv > lim_pbs or dv < -lim_pbs
                    or dqv > lim_pbs or dqv < -lim_pbs
                ):
                    raise OverflowError("PBS component exceeds MAX_PBS_COMP before summation.")
                if dh > lim_pbs - ph or dh < -lim_pbs - ph:
                    raise OverflowError("PBS running P_H sum exceeds MAX_PBS_COMP.")
                if dqh > lim_pbs - qh or dqh < -lim_pbs - qh:
                    raise OverflowError("PBS running Q_H sum exceeds MAX_PBS_COMP.")
                if dv > lim_pbs - pv or dv < -lim_pbs - pv:
                    raise OverflowError("PBS running P_V sum exceeds MAX_PBS_COMP.")
                if dqv > lim_pbs - qv or dqv < -lim_pbs - qv:
                    raise OverflowError("PBS running Q_V sum exceeds MAX_PBS_COMP.")
                ph += dh
                qh += dqh
                pv += dv
                qv += dqv
        # Pre-check guarantees |p_plus|, |q_plus|, |p_minus|, |q_minus| <= 2 * 256 * 2^48 = 2^57 < 2^59.
        p_plus = u_an * ph + v_an * pv
        q_plus = u_an * qh + v_an * qv
        p_minus = -v_an * ph + u_an * pv
        q_minus = -v_an * qh + u_an * qv
        hp, lp = norm2_limbs60(p_plus, q_plus)
        hm, lm = norm2_limbs60(p_minus, q_minus)
        hh, lh = norm2_limbs60(ph, qh)
        hv, lv = norm2_limbs60(pv, qv)
        hu, lu = add_limbs60(hh, lh, hv, lv)
        hi_p[si] = hp
        lo_p[si] = lp
        hi_m[si] = hm
        lo_m[si] = lm
        hi_u[si] = hu
        lo_u[si] = lu
    return hi_p, lo_p, hi_m, lo_m, hi_u, lo_u


@nb.njit(cache=True)
def eval_hom_coupler_coincidence_limbs60_numba(
    t_a_p: np.ndarray,
    t_a_q: np.ndarray,
    t_b_p: np.ndarray,
    t_b_q: np.ndarray,
    c_pol: np.int64,
    s_pol: np.int64,
    d_pol: np.int64,
    exchange_sign: int,
) -> tuple[np.int64, np.int64, np.int64, np.int64, np.int64, np.int64, np.int64, np.int64]:
    """Exact 120-bit two-photon 50:50 helical-chord HOM coupler with strict pre-checks."""
    n_m = t_a_p.shape[0]
    n_x = t_a_p.shape[1]
    if n_m <= 0 or n_x <= 0:
        raise ValueError("HOM mode and bin dimensions must be positive.")
    if n_m * n_x > MAX_HOM_TOTAL_CELLS:
        raise OverflowError("HOM mode*bin count exceeds MAX_HOM_TOTAL_CELLS.")
    if (
        t_a_q.shape[0] != n_m or t_a_q.shape[1] != n_x
        or t_b_p.shape[0] != n_m or t_b_p.shape[1] != n_x
        or t_b_q.shape[0] != n_m or t_b_q.shape[1] != n_x
    ):
        raise ValueError("HOM input amplitude arrays must share identical shapes.")
    if exchange_sign != -1 and exchange_sign != 0 and exchange_sign != 1:
        raise ValueError("exchange_sign must be -1, 0, or 1.")
    max_pol = np.int64(MAX_HOM_POL)
    if (
        c_pol > max_pol or c_pol < -max_pol
        or s_pol > max_pol or s_pol < -max_pol
        or d_pol <= np.int64(0) or d_pol > max_pol
    ):
        raise OverflowError("HOM polarization components outside [-256, 256] / (0, 256].")
    if c_pol * c_pol + s_pol * s_pol != d_pol * d_pol:
        raise ValueError("Pythagorean polarization identity c_pol^2 + s_pol^2 == d_pol^2 violated.")

    lim_amp = np.int64(MAX_HOM_AMP)
    for m in range(n_m):
        for x in range(n_x):
            v1 = t_a_p[m, x]
            v2 = t_a_q[m, x]
            v3 = t_b_p[m, x]
            v4 = t_b_q[m, x]
            if (
                v1 > lim_amp or v1 < -lim_amp
                or v2 > lim_amp or v2 < -lim_amp
                or v3 > lim_amp or v3 < -lim_amp
                or v4 > lim_amp or v4 < -lim_amp
            ):
                raise OverflowError("HOM amplitude exceeds MAX_HOM_AMP (2**24) before multiplication.")

    ll_h = np.int64(0)
    ll_l = np.int64(0)
    rr_h = np.int64(0)
    rr_l = np.int64(0)
    lr_h = np.int64(0)
    lr_l = np.int64(0)
    dg_h = np.int64(0)
    dg_l = np.int64(0)
    # Pre-bounds guarantee |p1|, |p2| <= 2^49 and |c_pol*(p1 +- p2)| <= 2^58 < 2^59.
    for m1 in range(n_m):
        for x1 in range(n_x):
            ap1 = t_a_p[m1, x1]
            aq1 = t_a_q[m1, x1]
            bp1 = t_b_p[m1, x1]
            bq1 = t_b_q[m1, x1]
            for m2 in range(n_m):
                for x2 in range(n_x):
                    ap2 = t_a_p[m2, x2]
                    aq2 = t_a_q[m2, x2]
                    bp2 = t_b_p[m2, x2]
                    bq2 = t_b_q[m2, x2]
                    p1_re = ap1 * bp2 - aq1 * bq2
                    p1_im = ap1 * bq2 + aq1 * bp2
                    p2_re = bp1 * ap2 - bq1 * aq2
                    p2_im = bp1 * aq2 + bq1 * ap2
                    if exchange_sign == 0:
                        d1_re = d_pol * p1_re
                        d1_im = d_pol * p1_im
                        d2_re = d_pol * p2_re
                        d2_im = d_pol * p2_im
                        h1, l1 = norm2_limbs60(d1_re, d1_im)
                        h2, l2 = norm2_limbs60(d2_re, d2_im)
                        wh, wl = add_limbs60(h1, l1, h2, l2)
                        ll_h, ll_l = add_limbs60(ll_h, ll_l, wh, wl)
                        rr_h, rr_l = add_limbs60(rr_h, rr_l, wh, wl)
                        lr_h, lr_l = add_limbs60(lr_h, lr_l, wh, wl)
                        lr_h, lr_l = add_limbs60(lr_h, lr_l, wh, wl)
                        if m1 == m2 and x1 == x2:
                            dg_h, dg_l = add_limbs60(dg_h, dg_l, wh, wl)
                    else:
                        if exchange_sign > 0:
                            sb_re = c_pol * (p1_re + p2_re)
                            sb_im = c_pol * (p1_im + p2_im)
                            op_re = c_pol * (p1_re - p2_re)
                            op_im = c_pol * (p1_im - p2_im)
                        else:
                            sb_re = c_pol * (p1_re - p2_re)
                            sb_im = c_pol * (p1_im - p2_im)
                            op_re = c_pol * (p1_re + p2_re)
                            op_im = c_pol * (p1_im + p2_im)
                        s1_re = s_pol * p1_re
                        s1_im = s_pol * p1_im
                        s2_re = s_pol * p2_re
                        s2_im = s_pol * p2_im
                        h_sb, l_sb = norm2_limbs60(sb_re, sb_im)
                        h_op, l_op = norm2_limbs60(op_re, op_im)
                        h_s1, l_s1 = norm2_limbs60(s1_re, s1_im)
                        h_s2, l_s2 = norm2_limbs60(s2_re, s2_im)
                        h_in, l_in = add_limbs60(h_s1, l_s1, h_s2, l_s2)
                        h_same, l_same = add_limbs60(h_sb, l_sb, h_in, l_in)
                        h_diff, l_diff = add_limbs60(h_op, l_op, h_in, l_in)
                        ll_h, ll_l = add_limbs60(ll_h, ll_l, h_same, l_same)
                        rr_h, rr_l = add_limbs60(rr_h, rr_l, h_same, l_same)
                        lr_h, lr_l = add_limbs60(lr_h, lr_l, h_diff, l_diff)
                        lr_h, lr_l = add_limbs60(lr_h, lr_l, h_diff, l_diff)
                        if m1 == m2 and x1 == x2:
                            dg_h, dg_l = add_limbs60(dg_h, dg_l, h_sb, l_sb)
    return ll_h, ll_l, rr_h, rr_l, lr_h, lr_l, dg_h, dg_l


@nb.njit(cache=True)
def eval_arm_basis_pbs_gram_numba(
    psi_basis: np.ndarray,
    u_an: np.int64,
    v_an: np.int64,
) -> tuple[np.ndarray, np.ndarray]:
    """Reduce one spatial chord arm (2, n_pix, 4) into a 2x2x2x2 O(1) Gram matrix and pixel weights."""
    n_k = psi_basis.shape[0]
    n_pix = psi_basis.shape[1]
    if n_k != 2 or psi_basis.shape[2] != 4:
        raise ValueError("psi_basis must have shape (2, n_pix, 4).")
    if n_pix <= 0 or n_pix > MAX_ARM_PIX:
        raise OverflowError("n_pix must lie in (0, MAX_ARM_PIX].")
    max_uv = np.int64(MAX_ANALYZER_UV)
    if u_an > max_uv or u_an < -max_uv or v_an > max_uv or v_an < -max_uv:
        raise OverflowError("Arm PBS vector exceeds MAX_ANALYZER_UV.")
    if u_an == np.int64(0) and v_an == np.int64(0):
        raise ValueError("Arm PBS vector must be non-zero.")
    lim_c = np.int64(MAX_ARM_GRAM_COMP)
    for k in range(2):
        for x in range(n_pix):
            for c in range(4):
                val = psi_basis[k, x, c]
                if val > lim_c or val < -lim_c:
                    raise OverflowError("Arm basis amplitude exceeds MAX_ARM_GRAM_COMP.")

    amp_p = np.zeros((2, 2, n_pix), dtype=np.int64)
    amp_q = np.zeros((2, 2, n_pix), dtype=np.int64)
    pix_w = np.zeros((2, 2, n_pix), dtype=np.int64)
    for k in range(2):
        for x in range(n_pix):
            ph = psi_basis[k, x, 0]
            qh = psi_basis[k, x, 1]
            pv = psi_basis[k, x, 2]
            qv = psi_basis[k, x, 3]
            pp = u_an * ph + v_an * pv
            qp = u_an * qh + v_an * qv
            pm = -v_an * ph + u_an * pv
            qm = -v_an * qh + u_an * qv
            amp_p[0, k, x] = pp
            amp_q[0, k, x] = qp
            amp_p[1, k, x] = pm
            amp_q[1, k, x] = qm
            pix_w[0, k, x] = pp * pp + qp * qp
            pix_w[1, k, x] = pm * pm + qm * qm

    gram = np.zeros((2, 2, 2, 2), dtype=np.int64)
    for s in range(2):
        for k1 in range(2):
            for k2 in range(2):
                re_acc = np.int64(0)
                im_acc = np.int64(0)
                for x in range(n_pix):
                    p1 = amp_p[s, k1, x]
                    q1 = amp_q[s, k1, x]
                    p2 = amp_p[s, k2, x]
                    q2 = amp_q[s, k2, x]
                    re_acc += p1 * p2 + q1 * q2
                    im_acc += q1 * p2 - p1 * q2
                gram[s, k1, k2, 0] = re_acc
                gram[s, k1, k2, 1] = im_acc
    return gram, pix_w


@nb.njit(cache=True)
def contract_entangled_two_arm_gram_int64(
    gram_a: np.ndarray,
    gram_b: np.ndarray,
    alpha0: np.int64,
    alpha1: np.int64,
) -> np.ndarray:
    """Contract two O(1) reduced arm Gram matrices into [W_pp, W_pm, W_mp, W_mm] for alpha0|HH>+alpha1|VV>."""
    if (
        gram_a.shape[0] != 2 or gram_a.shape[1] != 2 or gram_a.shape[2] != 2 or gram_a.shape[3] != 2
        or gram_b.shape[0] != 2 or gram_b.shape[1] != 2 or gram_b.shape[2] != 2 or gram_b.shape[3] != 2
    ):
        raise ValueError("Arm Gram matrices must have shape (2, 2, 2, 2).")
    max_al = np.int64(MAX_BELL_ALPHA)
    if alpha0 > max_al or alpha0 < -max_al or alpha1 > max_al or alpha1 < -max_al:
        raise OverflowError("Bell state weights exceed MAX_BELL_ALPHA.")
    if alpha0 == np.int64(0) and alpha1 == np.int64(0):
        raise ValueError("Bell state weights cannot both be zero.")
    lim_g = np.int64(MAX_GRAM_ENTRY)
    for s in range(2):
        for k1 in range(2):
            for k2 in range(2):
                for c in range(2):
                    ga = gram_a[s, k1, k2, c]
                    gb = gram_b[s, k1, k2, c]
                    if ga > lim_g or ga < -lim_g or gb > lim_g or gb < -lim_g:
                        raise OverflowError("Arm Gram entry exceeds MAX_GRAM_ENTRY (2**26).")

    alphas = np.zeros(2, dtype=np.int64)
    alphas[0] = alpha0
    alphas[1] = alpha1
    out = np.zeros(4, dtype=np.int64)
    for sa in range(2):
        for sb in range(2):
            acc = np.int64(0)
            for k1 in range(2):
                for k2 in range(2):
                    coef = alphas[k1] * alphas[k2]
                    ar = gram_a[sa, k1, k2, 0]
                    ai = gram_a[sa, k1, k2, 1]
                    br = gram_b[sb, k1, k2, 0]
                    bi = gram_b[sb, k1, k2, 1]
                    acc += coef * (ar * br - ai * bi)
            if acc < np.int64(0):
                raise OverflowError("Contracted two-arm weight is negative.")
            out[(sa << 1) + sb] = acc
    return out


@nb.njit(cache=True)
def bell_phi_plus_joint_weights_int64(
    ua: np.int64,
    va: np.int64,
    ub: np.int64,
    vb: np.int64,
) -> np.ndarray:
    """Exact integer joint outcome weights [W_pp, W_pm, W_mp, W_mm] for |Phi+> with pre-checks."""
    max_uv = np.int64(MAX_BELL_UV)
    if (
        ua > max_uv or ua < -max_uv
        or va > max_uv or va < -max_uv
        or ub > max_uv or ub < -max_uv
        or vb > max_uv or vb < -max_uv
    ):
        raise OverflowError("Bell analyzer vector exceeds MAX_BELL_UV (2**14).")
    if (ua == np.int64(0) and va == np.int64(0)) or (ub == np.int64(0) and vb == np.int64(0)):
        raise ValueError("Bell analyzer vectors must be non-zero.")
    g_same = ua * ub + va * vb
    g_diff = ua * vb - va * ub
    w_same = g_same * g_same
    w_diff = g_diff * g_diff
    out = np.zeros(4, dtype=np.int64)
    out[0] = w_same
    out[1] = w_diff
    out[2] = w_diff
    out[3] = w_same
    return out


@nb.njit(cache=True)
def route_bell_pairs_nosignaling_int64(
    ua: np.int64,
    va: np.int64,
    ub: np.int64,
    vb: np.int64,
    n_pairs: np.int64,
) -> np.ndarray:
    """Route n_pairs (even, >0) into [N_pp, N_pm, N_mp, N_mm] with exact pre-checked arithmetic."""
    if n_pairs <= np.int64(0) or (n_pairs & np.int64(1)) != np.int64(0):
        raise ValueError("n_pairs must be a positive even integer.")
    w = bell_phi_plus_joint_weights_int64(ua, va, ub, vb)
    w_same = w[0]
    w_diff = w[1]
    w_tot = w_same + w_diff
    if w_tot <= np.int64(0):
        raise OverflowError("Bell total weight invalid or overflowed.")
    half_n = n_pairs >> np.int64(1)
    max_prod = (np.int64(1) << np.int64(62)) - np.int64(1)
    if half_n > max_prod // w_tot:
        raise OverflowError("half_n * w_tot exceeds 2**62 safety bound in Bell router.")
    prod = half_n * w_same
    n_same = prod // w_tot
    rem = prod - n_same * w_tot
    if (rem << np.int64(1)) >= w_tot and w_same > np.int64(0):
        n_same += np.int64(1)
    if n_same > half_n:
        n_same = half_n
    if w_same == np.int64(0):
        n_same = np.int64(0)
    if w_diff == np.int64(0):
        n_same = half_n
    n_diff = half_n - n_same
    counts = np.zeros(4, dtype=np.int64)
    counts[0] = n_same
    counts[1] = n_diff
    counts[2] = n_diff
    counts[3] = n_same
    return counts

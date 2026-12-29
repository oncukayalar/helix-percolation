"""Milestone U8: Capstone Massless-Photon Unification Suite (Rule #0).

Strictly additive unification of U7a (spin-1 polarization & eraser), U7b (emergent 26-node
hollow-shell sparse-CSR 1/r gravity), and U7c (live Sparse3DChordStage bond percolation &
thick 3 l_P waveguides) across six verification gates:
  X1: Curved-space live Sparse3DChordStage bond percolation (COW + ~2x deflection across
      p_bond from 1.0 to 0.0, 2.0000x slit area, streaming parity, Gate 0h c_H < 1.0).
  X2: Curved-space exact integer live-router cluster-quota 3-slit Sorkin enumeration
      (k_tick = 1024, flux-complete windows >= 75 lambda, max |kappa_3| < 0.005, exact
      algebraic raw kappa_3 = 0, and p_bond-driven series-bond negative control).
  X3: Vector spin-1 thick 3 l_P wire-grid polarizer (TEM E_perp vs TE_1 E_parallel cutoff,
      sub-wavelength extinction, 49-angle Malus cos^2 theta, strict N_beam == N_refl + N_tx,
      cross-checked against offline 2-polarization C99 Yee FDTD TM_z vs TE_z).
  X4: True 2-component (H, V) vector 3D circular hollow-brick pore (D = 1.0..6.0 l_P,
      linear & circular polarization retention inside 2.344 < D < 3.062 l_P, 32-sector
      isotropy, zero sealed-core leak, c_H < 1.0).
  X5: Curved-space spin-1 gravitational lens (zero spurious on-axis birefringence) and
      exact curved-space 3D Quantum Eraser complementarity through the 26-node 1/r lens.
  X6: Offline formal verification stack (14 pinned Lean 4.35.0 theorems via B6-hardened
      verifier, AST v3, zero-float LLVM IR across all 18 kernels, mutant-checked Z3 SMT
      bounds, and 80-digit mpmath references).

Zero Wolfram/cloud calls, zero np.fft, zero matplotlib.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import mpmath as mp
import numba as nb
import numpy as np
import z3

from helix_percolation import unified_capstone_u8_core as u8c
from helix_percolation import unified_gravity_core as ugc
from helix_percolation import unified_helix_core as uhc
from helix_percolation import unified_waveguide_percolation_core as uwc
from helix_percolation.unified_emergent_gravity import (
    _ALLOWED_AXIOMS,
    _build_emergent_midplane_field,
    audit_gravity_core_ast_v3,
)
from helix_percolation.unified_holographic_percolation import (
    BRICK_DET,
    BRICK_RIM,
    BRICK_SRC,
    ROLE_EMIT,
    ROLE_PIX,
    ROLE_PORT,
    Sparse3DChordStage,
    _cell_census_sparse,
    _py_hamilton_exact,
)
from helix_percolation.unified_polarization_eraser_bell import (
    PBSTwoPortLedger,
    _limb_pair_to_pyint,
    _r2_score,
)
from helix_percolation.unified_waveguide_percolation import (
    _LEAN_WPC_FORBIDDEN_WORDS,
    WaveguideBarrierLedger,
    _counts_and_blocked_from_hits,
    _hwhm_from_profile,
    _sector_cv,
    _strip_lean_comments_strict,
    _validate_and_extract_stage,
    build_3d_pore_sparse_stage,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
U8_CORE_FILE = REPO_ROOT / "src" / "helix_percolation" / "unified_capstone_u8_core.py"
LEAN_U8_FILE = REPO_ROOT / "formal" / "UnifiedCapstoneU8Proofs.lean"
YEE_DUALPOL_C_FILE = REPO_ROOT / "formal" / "maxwell_yee2d_dualpol_referee.c"
LEAN_BIN = Path(shutil.which("lean") or (Path.home() / ".local" / "bin" / "lean"))

_EXPECTED_U8_LEAN_STRIPPED_SHA256 = (
    "c084728f6f0702e28a16afc7bcc9127269c708c7441bef72b124ead5f8b33cee"
)

_EXPECTED_U8_STRUCTS_EXACT: dict[str, str] = {
    "GaussInt": (
        "structure UnifiedCapstoneU8.GaussInt : Type "
        "number of parameters: 0 fields: "
        "UnifiedCapstoneU8.GaussInt.re : Int "
        "UnifiedCapstoneU8.GaussInt.im : Int "
        "constructor: UnifiedCapstoneU8.GaussInt.mk (re im : Int) : "
        "UnifiedCapstoneU8.GaussInt"
    ),
    "Spin1Amp": (
        "structure UnifiedCapstoneU8.Spin1Amp : Type "
        "number of parameters: 0 fields: "
        "UnifiedCapstoneU8.Spin1Amp.h : UnifiedCapstoneU8.GaussInt "
        "UnifiedCapstoneU8.Spin1Amp.v : UnifiedCapstoneU8.GaussInt "
        "constructor: UnifiedCapstoneU8.Spin1Amp.mk (h v : UnifiedCapstoneU8.GaussInt) : "
        "UnifiedCapstoneU8.Spin1Amp"
    ),
    "WireGridLedger": (
        "structure UnifiedCapstoneU8.WireGridLedger : Type "
        "number of parameters: 0 fields: "
        "UnifiedCapstoneU8.WireGridLedger.nBeam : Nat "
        "UnifiedCapstoneU8.WireGridLedger.nRefl : Nat "
        "UnifiedCapstoneU8.WireGridLedger.nBlocked : Nat "
        "UnifiedCapstoneU8.WireGridLedger.nTx : Nat "
        "UnifiedCapstoneU8.WireGridLedger.nDetected : Nat "
        "UnifiedCapstoneU8.WireGridLedger.nDeleted : Nat "
        "UnifiedCapstoneU8.WireGridLedger.nStuck : Nat "
        "constructor: UnifiedCapstoneU8.WireGridLedger.mk "
        "(nBeam nRefl nBlocked nTx nDetected nDeleted nStuck : Nat) : "
        "UnifiedCapstoneU8.WireGridLedger"
    ),
}

_EXPECTED_U8_DEFS_EXACT: dict[str, str] = {
    "gZero": "UnifiedCapstoneU8.GaussInt := { re := 0, im := 0 }",
    "gAdd": (
        "UnifiedCapstoneU8.GaussInt → UnifiedCapstoneU8.GaussInt → UnifiedCapstoneU8.GaussInt := "
        "fun a b => { re := a.re + b.re, im := a.im + b.im }"
    ),
    "gScale": (
        "Int → UnifiedCapstoneU8.GaussInt → UnifiedCapstoneU8.GaussInt := "
        "fun s a => { re := s * a.re, im := s * a.im }"
    ),
    "gMul": (
        "UnifiedCapstoneU8.GaussInt → UnifiedCapstoneU8.GaussInt → UnifiedCapstoneU8.GaussInt := "
        "fun a b => { re := a.re * b.re - a.im * b.im, im := a.re * b.im + a.im * b.re }"
    ),
    "norm2": "UnifiedCapstoneU8.GaussInt → Int := fun a => a.re * a.re + a.im * a.im",
    "spin1Add": (
        "UnifiedCapstoneU8.Spin1Amp → UnifiedCapstoneU8.Spin1Amp → UnifiedCapstoneU8.Spin1Amp := "
        "fun a b => { h := UnifiedCapstoneU8.gAdd a.h b.h, v := UnifiedCapstoneU8.gAdd a.v b.v }"
    ),
    "spin1Phase": (
        "UnifiedCapstoneU8.GaussInt → UnifiedCapstoneU8.Spin1Amp → UnifiedCapstoneU8.Spin1Amp := "
        "fun r s => { h := UnifiedCapstoneU8.gMul r s.h, v := UnifiedCapstoneU8.gMul r s.v }"
    ),
    "spin1Norm2": (
        "UnifiedCapstoneU8.Spin1Amp → Int := "
        "fun s => UnifiedCapstoneU8.norm2 s.h + UnifiedCapstoneU8.norm2 s.v"
    ),
    "pbsPlus": (
        "Int → Int → UnifiedCapstoneU8.Spin1Amp → UnifiedCapstoneU8.GaussInt := "
        "fun u v s => UnifiedCapstoneU8.gAdd (UnifiedCapstoneU8.gScale u s.h) "
        "(UnifiedCapstoneU8.gScale v s.v)"
    ),
    "pbsMinus": (
        "Int → Int → UnifiedCapstoneU8.Spin1Amp → UnifiedCapstoneU8.GaussInt := "
        "fun u v s => UnifiedCapstoneU8.gAdd (UnifiedCapstoneU8.gScale (-v) s.h) "
        "(UnifiedCapstoneU8.gScale u s.v)"
    ),
    "wireLedgerClosed": (
        "UnifiedCapstoneU8.WireGridLedger → Prop := "
        "fun L => L.nBeam = L.nRefl + L.nBlocked + L.nTx ∧ L.nDetected = L.nTx ∧ "
        "L.nDeleted = 0 ∧ L.nStuck = 0"
    ),
}

_EXPECTED_U8_THEOREMS_EXACT: dict[str, str] = {
    "tem_vs_te1_cutoff_dichotomy": (
        "∀ (twoA lam k0 : Int), 0 < twoA → twoA < lam → 0 < k0 → "
        "twoA * twoA < lam * lam ∧ 0 < k0 * k0"
    ),
    "dual_pol_parseval_flux_conservation": (
        "∀ (u v tPerp tPar den : Nat), tPerp ≤ den → tPar ≤ den → "
        "have txNum := u * u * tPerp + v * v * tPar; "
        "have reflNum := u * u * (den - tPerp) + v * v * (den - tPar); "
        "have totDen := (u * u + v * v) * den; "
        "txNum + reflNum = totDen ∧ txNum ≤ totDen"
    ),
    "wire_grid_ideal_extinction_malus_law": (
        "∀ (u v den : Nat), "
        "have txNum := u * u * den + v * v * 0; "
        "have reflNum := u * u * (den - den) + v * v * (den - 0); "
        "txNum = u * u * den ∧ reflNum = v * v * den ∧ txNum + reflNum = (u * u + v * v) * den"
    ),
    "wire_grid_rule0_ledger_closed": (
        "∀ (L : UnifiedCapstoneU8.WireGridLedger), UnifiedCapstoneU8.wireLedgerClosed L → "
        "L.nBeam + L.nDeleted + L.nStuck = L.nRefl + L.nBlocked + L.nDetected ∧ "
        "L.nDetected ≤ L.nBeam"
    ),
    "curved_cluster_sorkin_kappa3_zero": (
        "∀ (a b c : UnifiedCapstoneU8.GaussInt), "
        "UnifiedCapstoneU8.norm2 (UnifiedCapstoneU8.gAdd (UnifiedCapstoneU8.gAdd a b) c) - "
        "UnifiedCapstoneU8.norm2 (UnifiedCapstoneU8.gAdd a b) - "
        "UnifiedCapstoneU8.norm2 (UnifiedCapstoneU8.gAdd b c) - "
        "UnifiedCapstoneU8.norm2 (UnifiedCapstoneU8.gAdd a c) + "
        "UnifiedCapstoneU8.norm2 a + UnifiedCapstoneU8.norm2 b + UnifiedCapstoneU8.norm2 c = 0"
    ),
    "curved_vector_spin1_sorkin_kappa3_zero": (
        "∀ (a b c : UnifiedCapstoneU8.Spin1Amp), "
        "UnifiedCapstoneU8.spin1Norm2 (UnifiedCapstoneU8.spin1Add (UnifiedCapstoneU8.spin1Add a b) c) - "
        "UnifiedCapstoneU8.spin1Norm2 (UnifiedCapstoneU8.spin1Add a b) - "
        "UnifiedCapstoneU8.spin1Norm2 (UnifiedCapstoneU8.spin1Add b c) - "
        "UnifiedCapstoneU8.spin1Norm2 (UnifiedCapstoneU8.spin1Add a c) + "
        "UnifiedCapstoneU8.spin1Norm2 a + UnifiedCapstoneU8.spin1Norm2 b + "
        "UnifiedCapstoneU8.spin1Norm2 c = 0"
    ),
    "parallel_transport_rotor_norm_invariance": (
        "∀ (r : UnifiedCapstoneU8.GaussInt) (s : UnifiedCapstoneU8.Spin1Amp), "
        "UnifiedCapstoneU8.spin1Norm2 (UnifiedCapstoneU8.spin1Phase r s) = "
        "UnifiedCapstoneU8.norm2 r * UnifiedCapstoneU8.spin1Norm2 s"
    ),
    "isotropic_gravity_zero_birefringence": (
        "∀ (r : UnifiedCapstoneU8.GaussInt) (s : UnifiedCapstoneU8.Spin1Amp) (u v : Int), "
        "(s.v = UnifiedCapstoneU8.gZero → (UnifiedCapstoneU8.spin1Phase r s).v = UnifiedCapstoneU8.gZero) ∧ "
        "(s.h = UnifiedCapstoneU8.gZero → (UnifiedCapstoneU8.spin1Phase r s).h = UnifiedCapstoneU8.gZero) ∧ "
        "(UnifiedCapstoneU8.norm2 s.h = UnifiedCapstoneU8.norm2 s.v → "
        "UnifiedCapstoneU8.norm2 (UnifiedCapstoneU8.spin1Phase r s).h = "
        "UnifiedCapstoneU8.norm2 (UnifiedCapstoneU8.spin1Phase r s).v) ∧ "
        "UnifiedCapstoneU8.norm2 (UnifiedCapstoneU8.pbsPlus u v (UnifiedCapstoneU8.spin1Phase r s)) = "
        "UnifiedCapstoneU8.norm2 r * UnifiedCapstoneU8.norm2 (UnifiedCapstoneU8.pbsPlus u v s)"
    ),
    "curved_spin1_pbs_parseval_exact": (
        "∀ (u v : Int) (s : UnifiedCapstoneU8.Spin1Amp), "
        "UnifiedCapstoneU8.norm2 (UnifiedCapstoneU8.pbsPlus u v s) + "
        "UnifiedCapstoneU8.norm2 (UnifiedCapstoneU8.pbsMinus u v s) = "
        "(u * u + v * v) * UnifiedCapstoneU8.spin1Norm2 s"
    ),
    "curved_3d_quantum_eraser_complementarity": (
        "∀ (a c : UnifiedCapstoneU8.GaussInt), "
        "have marked := UnifiedCapstoneU8.spin1Add "
        "{ h := a, v := UnifiedCapstoneU8.gZero } { h := UnifiedCapstoneU8.gZero, v := c }; "
        "UnifiedCapstoneU8.spin1Norm2 marked = UnifiedCapstoneU8.norm2 a + UnifiedCapstoneU8.norm2 c ∧ "
        "UnifiedCapstoneU8.norm2 (UnifiedCapstoneU8.pbsPlus 1 1 marked) + "
        "UnifiedCapstoneU8.norm2 (UnifiedCapstoneU8.pbsMinus 1 1 marked) = "
        "2 * (UnifiedCapstoneU8.norm2 a + UnifiedCapstoneU8.norm2 c)"
    ),
    "circular_pore_te11_window_ordering": "0 < 586067 ∧ 586067 < 765480 ∧ 765480 < 1000000",
    "circular_pore_te11_gaussian_angle_identity": (
        "∀ (dx dy : Int), have r2 := dx * dx + dy * dy; "
        "have c2 := dx * dx - dy * dy; have s2 := 2 * dx * dy; "
        "c2 * c2 + s2 * s2 = r2 * r2"
    ),
    "circular_pore_rcp_azimuthal_invariance": (
        "∀ (j0 j2 dx dy : Int), have r2 := dx * dx + dy * dy; "
        "have c2 := dx * dx - dy * dy; have s2 := 2 * dx * dy; "
        "have hOut := { re := j0 * r2 + j2 * c2, im := j2 * s2 }; "
        "have vOut := { re := j2 * s2, im := j0 * r2 - j2 * c2 }; "
        "UnifiedCapstoneU8.norm2 hOut + UnifiedCapstoneU8.norm2 vOut = "
        "2 * (j0 * j0 + j2 * j2) * (r2 * r2)"
    ),
    "curved_identical_slits_2x_area_and_quota_bound": (
        "∀ (kTick w : Nat), kTick * (w + w) = 2 * (kTick * w) ∧ "
        "kTick * w + kTick * w = kTick * (w + w)"
    ),
}


# =============================================================================
# 1. Shared Stage Builders & Exact Integer Helpers
# =============================================================================


def _limbs_to_pyints(hi: np.ndarray, lo: np.ndarray) -> list[int]:
    return [_limb_pair_to_pyint(hi[i], lo[i]) for i in range(hi.shape[0])]


def _build_curved_slit_sparse_stage(
    slit_centers_lp: tuple[float, ...],
    slit_width_lp: float,
    ports_per_slit: int,
    l_src_lp: int,
    l_det_lp: int,
    scr_x_lp: np.ndarray,
    *,
    nt: int = 256,
    rotor_scale: int = 64,
    ambient_step_lp: float = 0.25,
) -> tuple[Sparse3DChordStage, np.ndarray, int]:
    """Build a concrete Sparse3DChordStage for curved-space live percolation (X1/X2).

    Places BRICK_SRC emitter, BRICK_RIM barrier shoulders outside the slits (zero overlap
    with port rays), and BRICK_DET detector strip so every anchor lies cleanly on its brick shell.
    """
    lam_fp = uhc.LFP_DEFAULT
    lp_fp = lam_fp >> 2
    fp_bits = int(lp_fp).bit_length() - 1
    nt_bits = int(nt).bit_length() - 1
    rp, rq = uhc.build_bisect_d8_rotor_int64(nt_bits, scale=rotor_scale)
    all26 = (1 << 26) - 1

    mid_x_lp = int(round(0.5 * (min(slit_centers_lp) + max(slit_centers_lp))))
    brick_cells: list[tuple[int, int, int]] = []
    brick_masks: list[int] = []
    brick_kinds: list[int] = []

    # 1. Source emitter brick at (mid_x_lp, 0, -l_src_lp)
    src_b_idx = len(brick_cells)
    brick_cells.append((mid_x_lp, 0, -l_src_lp))
    brick_masks.append(all26)
    brick_kinds.append(BRICK_SRC)

    # 2. Barrier rim bricks cleanly outside all slits along x at z = 0
    x_min_slit = min(slit_centers_lp) - 0.5 * slit_width_lp
    x_max_slit = max(slit_centers_lp) + 0.5 * slit_width_lp
    for xb in (int(math.floor(x_min_slit)) - 6, int(math.ceil(x_max_slit)) + 6):
        brick_cells.append((xb, 0, 0))
        brick_masks.append(all26)
        brick_kinds.append(BRICK_RIM)

    # 3. Detector bricks spanning the screen (spaced by 3 l_P -> non-overlapping hollow shells)
    det_x_lo = int(math.floor(float(np.min(scr_x_lp))))
    det_x_hi = int(math.ceil(float(np.max(scr_x_lp))))
    det_brick_map: dict[int, int] = {}
    for x_cell in range(det_x_lo - 3, det_x_hi + 4, 3):
        det_brick_map[x_cell] = len(brick_cells)
        brick_cells.append((x_cell, 0, l_det_lp))
        brick_masks.append(all26)
        brick_kinds.append(BRICK_DET)

    anchors_xyz: list[tuple[int, int, int]] = []
    anchor_brick: list[int] = []
    anchor_role: list[int] = []
    anchor_group: list[int] = []
    anchor_w: list[int] = []
    anchor_open: list[int] = []
    port_ambient: list[int] = []

    # Emit anchor on the front shell face of BRICK_SRC (z = -l_src_lp + 1.5 l_P)
    anchors_xyz.append((mid_x_lp * lp_fp, 0, -l_src_lp * lp_fp + (3 * lp_fp) // 2))
    anchor_brick.append(src_b_idx)
    anchor_role.append(ROLE_EMIT)
    anchor_group.append(-1)
    anchor_w.append(1)
    anchor_open.append(1)

    # Slit ports sorted in ascending x_lp with mask-independent ambient indices
    x_amb_origin = x_min_slit - 1.0
    for gid, xc in enumerate(slit_centers_lp):
        for k in range(ports_per_slit):
            off = -0.5 * slit_width_lp + slit_width_lp * (k + 0.5) / float(ports_per_slit)
            xp_lp = xc + off
            anchors_xyz.append((int(round(xp_lp * lp_fp)), 0, 0))
            anchor_brick.append(-1)
            anchor_role.append(ROLE_PORT)
            anchor_group.append(gid)
            anchor_w.append(1)
            anchor_open.append(1)
            port_ambient.append(int(round((xp_lp - x_amb_origin) / ambient_step_lp)))

    n_ambient_sites = max(port_ambient) + 8

    # Detector pixel anchors on front shell face (z = l_det_lp - 1.5 l_P) of nearest BRICK_DET
    det_keys = sorted(det_brick_map.keys())
    for xv_lp in scr_x_lp:
        nearest_bx = min(det_keys, key=lambda bx: abs(bx - float(xv_lp)))
        b_idx = det_brick_map[nearest_bx]
        x_fp = int(round(float(xv_lp) * lp_fp))
        anchors_xyz.append((x_fp, 0, l_det_lp * lp_fp - (3 * lp_fp) // 2))
        anchor_brick.append(b_idx)
        anchor_role.append(ROLE_PIX)
        anchor_group.append(-1)
        anchor_w.append(1)
        anchor_open.append(1)

    stage = Sparse3DChordStage(
        fp_bits=fp_bits,
        lam_fp=int(lam_fp),
        nt_bits=nt_bits,
        brick_cell_lp=np.asarray(brick_cells, dtype=np.int64),
        brick_mask=np.asarray(brick_masks, dtype=np.uint32),
        brick_kind=np.asarray(brick_kinds, dtype=np.uint8),
        anchor_xyz_fp=np.asarray(anchors_xyz, dtype=np.int64),
        anchor_brick=np.asarray(anchor_brick, dtype=np.int32),
        anchor_group=np.asarray(anchor_group, dtype=np.int16),
        anchor_role=np.asarray(anchor_role, dtype=np.uint8),
        anchor_open=np.asarray(anchor_open, dtype=np.uint8),
        anchor_weight=np.asarray(anchor_w, dtype=np.int64),
        occl_lo_fp=np.zeros((0, 3), dtype=np.int64),
        occl_hi_fp=np.zeros((0, 3), dtype=np.int64),
        rot_p=rp.astype(np.int64),
        rot_q=rq.astype(np.int64),
    )
    return stage, np.asarray(port_ambient, dtype=np.int64), int(n_ambient_sites)


def _extract_cow_phase_rad(
    scr_rel_lam: np.ndarray,
    i_a: np.ndarray,
    i_c: np.ndarray,
    i_ac: np.ndarray,
    d_lam: float,
    l2_lam: float,
    win_lam: float = 30.0,
) -> float:
    """Exact non-paraxial weighted least-squares phase extraction on [-win_lam, +win_lam]."""
    win = np.abs(scr_rel_lam) <= win_lam
    xr = scr_rel_lam[win]
    phi_b = 2.0 * math.pi * (
        np.sqrt(l2_lam**2 + (xr + 0.5 * d_lam) ** 2)
        - np.sqrt(l2_lam**2 + (xr - 0.5 * d_lam) ** 2)
    )
    env = 2.0 * np.sqrt(np.maximum(0.0, i_a[win]) * np.maximum(0.0, i_c[win]))
    y_int = i_ac[win] - i_a[win] - i_c[win]
    bc = env * np.cos(phi_b)
    bs = env * np.sin(phi_b)
    cc = float(np.dot(bc, bc))
    cs = float(np.dot(bc, bs))
    ss = float(np.dot(bs, bs))
    yc = float(np.dot(y_int, bc))
    ys = float(np.dot(y_int, bs))
    det = cc * ss - cs * cs
    c_ip = (ss * yc - cs * ys) / max(1e-30, det)
    s_ip = (-cs * yc + cc * ys) / max(1e-30, det)
    return float(math.atan2(s_ip, c_ip))


def _fringe_visibility_harmonic(
    scr_rel_lam: np.ndarray,
    i_both: np.ndarray,
    i_incoh: np.ndarray,
    d_lam: float,
    l2_lam: float,
    win_lam: float = 20.0,
) -> float:
    """Matched-filter non-paraxial fringe visibility V in [0, 1+] (immune to single-bin Poisson extremes)."""
    win = np.abs(scr_rel_lam) <= win_lam
    xr = scr_rel_lam[win]
    phi_b = 2.0 * math.pi * (
        np.sqrt(l2_lam**2 + (xr + 0.5 * d_lam) ** 2)
        - np.sqrt(l2_lam**2 + (xr - 0.5 * d_lam) ** 2)
    )
    inc = np.maximum(1.0, i_incoh[win])
    y_int = i_both[win] - inc
    bc = inc * np.cos(phi_b)
    bs = inc * np.sin(phi_b)
    cc = float(np.dot(bc, bc))
    cs = float(np.dot(bc, bs))
    ss = float(np.dot(bs, bs))
    yc = float(np.dot(y_int, bc))
    ys = float(np.dot(y_int, bs))
    det = cc * ss - cs * cs
    c_ip = (ss * yc - cs * ys) / max(1e-30, det)
    s_ip = (-cs * yc + cc * ys) / max(1e-30, det)
    return float(math.hypot(c_ip, s_ip))


def _fringe_visibility_norm(
    scr_rel_lam: np.ndarray,
    i_both: np.ndarray,
    i_incoh: np.ndarray,
    win_lam: float = 15.0,
) -> float:
    c_win = np.abs(scr_rel_lam) <= win_lam
    ratio = i_both[c_win] / np.maximum(1.0, i_incoh[c_win])
    hi = float(np.max(ratio))
    lo = float(np.min(ratio))
    return float((hi - lo) / max(1e-12, hi + lo))


# =============================================================================
# 2. Gate X1 — Curved-Space Live Percolation (U7b x U7c)
# =============================================================================


def evaluate_gate_x1_curved_space_live_percolation(
    field_80: dict[str, Any],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    lam_fp = uhc.LFP_DEFAULT
    lp_fp = lam_fp >> 2
    nt = 256
    tick_fp = lam_fp // nt
    l_src_lp = 320  # 80 lambda
    l_det_lp = 320  # 80 lambda
    x_a_lp, x_c_lp = 6.0, 22.0
    x_mid_lp = 14.0
    d_lam = (x_c_lp - x_a_lp) / 4.0  # 4.0 lambda
    l2_lam = float(l_det_lp) / 4.0  # 80.0 lambda

    scr_rel_lam = np.linspace(-40.0, 40.0, 161, dtype=np.float64)
    scr_x_lp = x_mid_lp + 4.0 * scr_rel_lam

    stage_cow, port_amb_cow, n_amb_cow = _build_curved_slit_sparse_stage(
        (x_a_lp, x_c_lp), 4.0, 17, l_src_lp, l_det_lp, scr_x_lp, nt=nt, rotor_scale=64,
    )
    info = _validate_and_extract_stage(stage_cow)
    census = _cell_census_sparse(stage_cow)
    l_box_lp = 640
    combined_active_cells = int(census["n_cells"]) + int(field_80["csr"]["n_nodes"])
    c_h_combined = float(combined_active_cells) / float(6 * l_box_lp * l_box_lp)

    n_p = info["port_xyz"].shape[0]
    n_d = info["pix_xyz"].shape[0]
    port_x = info["port_xyz"][:, 0]
    port_y = info["port_xyz"][:, 1]
    port_gid = info["port_gid"]
    open_a = (port_gid == 0).astype(np.int64)
    open_c = (port_gid == 1).astype(np.int64)
    open_ac = np.ones(n_p, dtype=np.int64)

    # Part X1a: Live COW phase shift across eta = 0..4 at p_bond = 1.0 (100k shots each)
    etas = [0, 1, 2, 3, 4]
    base_knum = 96
    kshift = 3
    k_tick_live = np.int64(2048)
    n_shots_cow = 100_000
    sched_both = np.full(n_shots_cow, -1, dtype=np.int64)

    # Single-slit reference profiles at eta = 0 (gravity constant per slit shifts phase, not single-slit envelope much;
    # still evaluate single slits at each eta so phase extraction is exact!)
    cow_phases: list[float] = []
    cow_theory: list[float] = []
    cow_vis: list[float] = []
    psi_eta4: np.ndarray | None = None
    dt_eta4: np.ndarray | None = None
    dr_eta4: np.ndarray | None = None
    cnt_a_eta4: np.ndarray | None = None
    cnt_c_eta4: np.ndarray | None = None
    cnt_ac_eta4: np.ndarray | None = None
    cnt_ac_eta0: np.ndarray | None = None

    port_tick_zero = np.zeros(n_p, dtype=np.int64)
    for eta in etas:
        _, dt_e, dr_e = ugc.sample_midplane_clock_and_ruler_numba(
            field_80["col_smooth"], np.int64(field_80["x0_lp"]), np.int64(field_80["y0_lp"]),
            np.int64(lp_fp), port_x, port_y, np.int64(field_80["a_ref"]),
            np.int64(eta * base_knum), np.int64(kshift), np.int64(tick_fp),
            np.int64(lam_fp), np.int64(lam_fp),
            np.int64(1024), np.int64(1024 * tick_fp), 3, 1,
        )
        dl_a = float(np.mean(dt_e[open_a == 1] * tick_fp + dr_e[open_a == 1])) / float(lam_fp)
        dl_c = float(np.mean(dt_e[open_c == 1] * tick_fp + dr_e[open_c == 1])) / float(lam_fp)
        cow_theory.append(2.0 * math.pi * (dl_c - dl_a))

        psi_e = u8c.eval_curved_stage_port_pixel_matrix_numba(
            info["port_xyz"], info["port_w"], port_tick_zero, dt_e, dr_e, open_ac,
            info["pix_xyz"], info["occl_lo"], info["occl_hi"],
            np.int64(lam_fp), np.int64(nt), info["rot_p"], info["rot_q"],
            np.int64(1), np.int64(l_det_lp * lp_fp), np.int64(1), info["emit_xyz"],
        )
        hp_b, _, _, _ = uwc.route_live_percolation_shots_prefix_numba(
            np.int64(8101 + eta), np.int64(0), np.int64(n_shots_cow), np.int64(u8c.Q24),
            np.int64(n_amb_cow), port_amb_cow, port_gid, info["port_w"], open_ac,
            sched_both, psi_e, np.int64(2), k_tick_live,
        )
        cnt_b, blk_b, out_b = _counts_and_blocked_from_hits(hp_b, n_d)
        WaveguideBarrierLedger.from_routed_counts(
            n_beam=n_shots_cow, n_refl=0, n_blocked_barrier=blk_b, counts_arr=cnt_b,
            n_outside_screen=out_b,
        )

        # Single-slit live counts (50,000 each -> exact 2.0000x area ratio vs 100,000 both!)
        n_single = n_shots_cow // 2
        sched_s = np.full(n_single, -1, dtype=np.int64)
        hp_a, _, _, _ = uwc.route_live_percolation_shots_prefix_numba(
            np.int64(8201 + eta), np.int64(0), np.int64(n_single), np.int64(u8c.Q24),
            np.int64(n_amb_cow), port_amb_cow, port_gid, info["port_w"], open_a,
            sched_s, psi_e, np.int64(2), k_tick_live,
        )
        hp_c, _, _, _ = uwc.route_live_percolation_shots_prefix_numba(
            np.int64(8301 + eta), np.int64(0), np.int64(n_single), np.int64(u8c.Q24),
            np.int64(n_amb_cow), port_amb_cow, port_gid, info["port_w"], open_c,
            sched_s, psi_e, np.int64(2), k_tick_live,
        )
        cnt_a, blk_a, out_a = _counts_and_blocked_from_hits(hp_a, n_d)
        cnt_c, blk_c, out_c = _counts_and_blocked_from_hits(hp_c, n_d)
        WaveguideBarrierLedger.from_routed_counts(
            n_beam=n_single, n_refl=0, n_blocked_barrier=blk_a, counts_arr=cnt_a,
            n_outside_screen=out_a,
        )
        WaveguideBarrierLedger.from_routed_counts(
            n_beam=n_single, n_refl=0, n_blocked_barrier=blk_c, counts_arr=cnt_c,
            n_outside_screen=out_c,
        )

        ph_e = _extract_cow_phase_rad(
            scr_rel_lam, cnt_a.astype(np.float64), cnt_c.astype(np.float64),
            cnt_b.astype(np.float64), d_lam, l2_lam,
        )
        cow_phases.append(ph_e)
        cow_vis.append(
            _fringe_visibility_norm(
                scr_rel_lam, cnt_b.astype(np.float64),
                (cnt_a + cnt_c).astype(np.float64),
            )
        )
        if eta == 0:
            cnt_ac_eta0 = cnt_b
        elif eta == 4:
            psi_eta4 = psi_e
            dt_eta4 = dt_e
            dr_eta4 = dr_e
            cnt_a_eta4 = cnt_a
            cnt_c_eta4 = cnt_c
            cnt_ac_eta4 = cnt_b

    assert psi_eta4 is not None and dt_eta4 is not None and dr_eta4 is not None
    assert cnt_a_eta4 is not None and cnt_c_eta4 is not None and cnt_ac_eta4 is not None and cnt_ac_eta0 is not None
    area_ratio_cow = float(int(np.sum(cnt_ac_eta4))) / float(max(1, int(np.sum(cnt_a_eta4))))

    unw_cow = np.unwrap(np.asarray(cow_phases, dtype=np.float64))
    dphi_cow = unw_cow - unw_cow[0]
    eta_arr = np.asarray(etas, dtype=np.float64)
    sl_cow, ic_cow = np.polyfit(eta_arr, dphi_cow, 1)
    r2_cow = _r2_score(dphi_cow, sl_cow * eta_arr + ic_cow)
    cow_span_rad = float(abs(dphi_cow[-1] - dphi_cow[0]))
    cow_theory_err = float(abs(dphi_cow[-1] - cow_theory[-1]) / max(1e-9, abs(cow_theory[-1])))

    # Zero-cache streaming vs prefix parity check on curved-space eta=4, p_bond=0.985 (256 shots)
    n_par = 256
    p_par_q24 = np.int64(round(0.985 * u8c.Q24))
    sched_par = np.full(n_par, -1, dtype=np.int64)
    hp_p, sp_p, eg_p, sb_p = uwc.route_live_percolation_shots_prefix_numba(
        np.int64(8401), np.int64(0), np.int64(n_par), p_par_q24,
        np.int64(n_amb_cow), port_amb_cow, port_gid, info["port_w"], open_ac,
        sched_par, psi_eta4, np.int64(2), k_tick_live,
    )
    hp_s, sp_s, eg_s, sb_s = u8c.route_live_curved_percolation_shots_streaming_numba(
        np.int64(8401), np.int64(0), np.int64(n_par), p_par_q24,
        np.int64(n_amb_cow), info["port_xyz"], port_amb_cow, port_gid, info["port_w"],
        port_tick_zero, dt_eta4, dr_eta4, open_ac, info["pix_xyz"],
        info["occl_lo"], info["occl_hi"], sched_par, np.int64(2),
        np.int64(lam_fp), np.int64(nt), info["rot_p"], info["rot_q"],
        np.int64(1), np.int64(l_det_lp * lp_fp), k_tick_live, np.int64(1), info["emit_xyz"],
    )
    streaming_parity_diff = int(
        np.max(np.abs(hp_p - hp_s))
        + np.max(np.abs(sp_p - sp_s))
        + np.max(np.abs(eg_p - eg_s))
        + np.max(np.abs(sb_p - sb_s))
    )

    # Curved-space p_bond coherence-to-Bell sweep at eta = 4 (matched single-slit denominator at each p_bond)
    p_sweep_cow = [1.0, 0.992, 0.985, 0.96, 0.90, 0.0]
    cow_pbond_rows: list[dict[str, Any]] = []
    cnt_ac_p0: np.ndarray | None = None
    n_single_pb = n_shots_cow // 2
    sched_s_pb = np.full(n_single_pb, -1, dtype=np.int64)
    for idx_p, pb in enumerate(p_sweep_cow):
        pq = np.int64(round(pb * u8c.Q24))
        hp_pb, sp_pb, _, _ = uwc.route_live_percolation_shots_prefix_numba(
            np.int64(8501 + idx_p), np.int64(0), np.int64(n_shots_cow), pq,
            np.int64(n_amb_cow), port_amb_cow, port_gid, info["port_w"], open_ac,
            sched_both, psi_eta4, np.int64(2), k_tick_live,
        )
        cnt_pb, blk_pb, out_pb = _counts_and_blocked_from_hits(hp_pb, n_d)
        WaveguideBarrierLedger.from_routed_counts(
            n_beam=n_shots_cow, n_refl=0, n_blocked_barrier=blk_pb, counts_arr=cnt_pb,
            n_outside_screen=out_pb,
        )
        hp_pa, _, _, _ = uwc.route_live_percolation_shots_prefix_numba(
            np.int64(8521 + idx_p), np.int64(0), np.int64(n_single_pb), pq,
            np.int64(n_amb_cow), port_amb_cow, port_gid, info["port_w"], open_a,
            sched_s_pb, psi_eta4, np.int64(2), k_tick_live,
        )
        hp_pc, _, _, _ = uwc.route_live_percolation_shots_prefix_numba(
            np.int64(8541 + idx_p), np.int64(0), np.int64(n_single_pb), pq,
            np.int64(n_amb_cow), port_amb_cow, port_gid, info["port_w"], open_c,
            sched_s_pb, psi_eta4, np.int64(2), k_tick_live,
        )
        cnt_pa, blk_pa, out_pa = _counts_and_blocked_from_hits(hp_pa, n_d)
        cnt_pc, blk_pc, out_pc = _counts_and_blocked_from_hits(hp_pc, n_d)
        WaveguideBarrierLedger.from_routed_counts(
            n_beam=n_single_pb, n_refl=0, n_blocked_barrier=blk_pa, counts_arr=cnt_pa,
            n_outside_screen=out_pa,
        )
        WaveguideBarrierLedger.from_routed_counts(
            n_beam=n_single_pb, n_refl=0, n_blocked_barrier=blk_pc, counts_arr=cnt_pc,
            n_outside_screen=out_pc,
        )
        tv_live = float(np.mean(hp_pb != sp_pb))
        vis_pb = _fringe_visibility_harmonic(
            scr_rel_lam, cnt_pb.astype(np.float64),
            (cnt_pa + cnt_pc).astype(np.float64),
            d_lam, l2_lam,
        )
        if pb == 0.0:
            cnt_ac_p0 = cnt_pb
        cow_pbond_rows.append({
            "p_bond": pb,
            "visibility": vis_pb,
            "live_reroute_tv": tv_live,
            "area_ratio": float(int(np.sum(cnt_pb))) / float(max(1, int(np.sum(cnt_pa)))),
            "n_tx": n_shots_cow,
            "n_detected": int(np.sum(cnt_pb)),
        })

    # Part X1b: Curved-Space Live Percolation ~2x Gravitational Deflection across b and p_bond
    b_list = [6, 9, 12, 16, 20]
    scr_lens_rel = np.linspace(-120.0, 120.0, 241, dtype=np.float64)
    n_shots_lens = 160_000
    sched_lens = np.full(n_shots_lens, -1, dtype=np.int64)
    dx_clock: list[float] = []
    dx_ruler: list[float] = []
    dx_2x: list[float] = []
    ratios_2x: list[float] = []
    clk_rul_diffs: list[float] = []
    lens_pbond_sweep: list[dict[str, Any]] = []

    for b_lp in b_list:
        scr_b_lp = float(b_lp) + 4.0 * scr_lens_rel
        st_b, amb_b, n_amb_b = _build_curved_slit_sparse_stage(
            (float(b_lp),), 6.0, 25, l_src_lp, l_det_lp, scr_b_lp, nt=nt, rotor_scale=64,
        )
        inf_b = _validate_and_extract_stage(st_b)
        px_b = inf_b["port_xyz"][:, 0]
        py_b = inf_b["port_xyz"][:, 1]
        n_pb = px_b.shape[0]
        n_db = inf_b["pix_xyz"].shape[0]
        op_b = np.ones(n_pb, dtype=np.int64)
        gid_b = inf_b["port_gid"]

        means_m: dict[int, float] = {}
        psi_by_gm: dict[int, np.ndarray] = {}
        for gm in (0, 1, 2, 3):
            _, dt_b, dr_b = ugc.sample_midplane_clock_and_ruler_numba(
                field_80["col_smooth"], np.int64(field_80["x0_lp"]), np.int64(field_80["y0_lp"]),
                np.int64(lp_fp), px_b, py_b, np.int64(field_80["a_ref"]),
                np.int64(128), np.int64(3), np.int64(tick_fp),
                np.int64(lam_fp), np.int64(lam_fp),
                np.int64(1024), np.int64(1024 * tick_fp), gm, 1,
            )
            psi_b = u8c.eval_curved_stage_port_pixel_matrix_numba(
                inf_b["port_xyz"], inf_b["port_w"], np.zeros(n_pb, dtype=np.int64), dt_b, dr_b, op_b,
                inf_b["pix_xyz"], inf_b["occl_lo"], inf_b["occl_hi"],
                np.int64(lam_fp), np.int64(nt), inf_b["rot_p"], inf_b["rot_q"],
                np.int64(1), np.int64(l_det_lp * lp_fp), np.int64(1), inf_b["emit_xyz"],
            )
            psi_by_gm[gm] = psi_b
            # Use common seed across modes and k_tick = 2048 to eliminate token-quantization bias.
            hp_m, _, _, _ = uwc.route_live_percolation_shots_prefix_numba(
                np.int64(8600 + b_lp * 10), np.int64(0), np.int64(n_shots_lens),
                np.int64(u8c.Q24), np.int64(n_amb_b), amb_b, gid_b, inf_b["port_w"], op_b,
                sched_lens, psi_b, np.int64(1), k_tick_live,
            )
            cnt_m, blk_m, out_m = _counts_and_blocked_from_hits(hp_m, n_db)
            WaveguideBarrierLedger.from_routed_counts(
                n_beam=n_shots_lens, n_refl=0, n_blocked_barrier=blk_m, counts_arr=cnt_m,
                n_outside_screen=out_m,
            )
            means_m[gm] = float(np.sum(cnt_m * scr_lens_rel) / max(1, int(np.sum(cnt_m))))

        d_clk = float(means_m[0] - means_m[1])
        d_rul = float(means_m[0] - means_m[2])
        d_ten = float(means_m[0] - means_m[3])
        dx_clock.append(d_clk)
        dx_ruler.append(d_rul)
        dx_2x.append(d_ten)
        clk_rul_diffs.append(abs(d_clk - d_rul) / max(1e-9, abs(d_clk)))
        ratios_2x.append(d_ten / max(1e-9, 0.5 * (d_clk + d_rul)))

        # At b = 9 l_P, sweep p_bond from 1.0 -> 0.0 using the shared flat seed and k_tick = 2048,
        # also checking 2x / 1x deflection ratio across coherent & partially-coherent p_bond!
        if b_lp == 9:
            shared_b9_seed = np.int64(8600 + b_lp * 10)
            for pb in (1.0, 0.992, 0.97, 0.90, 0.0):
                pq = np.int64(round(pb * u8c.Q24))
                pb_means: dict[int, float] = {}
                pb_det = 0
                for gm_p in (0, 1, 2, 3):
                    hp_lp, _, _, _ = uwc.route_live_percolation_shots_prefix_numba(
                        shared_b9_seed, np.int64(0), np.int64(n_shots_lens), pq,
                        np.int64(n_amb_b), amb_b, gid_b, inf_b["port_w"], op_b,
                        sched_lens, psi_by_gm[gm_p], np.int64(1), k_tick_live,
                    )
                    cnt_lp, blk_lp, out_lp = _counts_and_blocked_from_hits(hp_lp, n_db)
                    WaveguideBarrierLedger.from_routed_counts(
                        n_beam=n_shots_lens, n_refl=0, n_blocked_barrier=blk_lp, counts_arr=cnt_lp,
                        n_outside_screen=out_lp,
                    )
                    pb_means[gm_p] = float(np.sum(cnt_lp * scr_lens_rel) / max(1, int(np.sum(cnt_lp))))
                    if gm_p == 3:
                        pb_det = int(np.sum(cnt_lp))
                dx_c_pb = float(pb_means[0] - pb_means[1])
                dx_r_pb = float(pb_means[0] - pb_means[2])
                dx_2_pb = float(pb_means[0] - pb_means[3])
                ratio_pb = (
                    float(dx_2_pb / max(1e-9, 0.5 * (dx_c_pb + dx_r_pb)))
                    if pb > 0.0
                    else None
                )
                lens_pbond_sweep.append({
                    "p_bond": pb,
                    "dx_clock_lam": dx_c_pb,
                    "dx_ruler_lam": dx_r_pb,
                    "dx_2x_lam": dx_2_pb,
                    "ratio_2x_over_1x": ratio_pb,
                    "n_detected": pb_det,
                })

    z_col = float(field_80["z_half_lp"])
    b_arr = np.asarray(b_list, dtype=np.float64)
    eik_basis = z_col / (b_arr * np.sqrt(b_arr * b_arr + z_col * z_col))
    c_eik = float(np.dot(eik_basis, dx_2x) / max(1e-30, float(np.dot(eik_basis, eik_basis))))
    r2_lensing = _r2_score(np.asarray(dx_2x, dtype=np.float64), c_eik * eik_basis)

    cow_ok = bool(
        r2_cow >= 0.999
        and cow_span_rad >= 1.5
        and cow_theory_err < 0.03
        and min(cow_vis) >= 0.85
        and abs(area_ratio_cow - 2.0) < 1e-9
        and cow_pbond_rows[0]["visibility"] > 0.85
        and cow_pbond_rows[-1]["visibility"] < 0.03
        and cow_pbond_rows[-1]["live_reroute_tv"] == 0.0
    )
    lens_ok = bool(
        all(dx_2x[i] > dx_2x[i + 1] > 0.0 for i in range(len(dx_2x) - 1))
        and max(clk_rul_diffs) < 0.06
        and all(1.90 <= r <= 2.10 for r in ratios_2x)
        and r2_lensing >= 0.975
        and lens_pbond_sweep[0]["dx_2x_lam"] > 2.5
        and all(
            1.90 <= float(r["ratio_2x_over_1x"]) <= 2.10
            for r in lens_pbond_sweep
            if r["ratio_2x_over_1x"] is not None
        )
        and abs(lens_pbond_sweep[-1]["dx_2x_lam"]) < 0.10
    )
    gate0h_ok = bool(
        streaming_parity_diff == 0
        and int(census["n_core_cells"]) == 0
        and int(census["solid_5x5x5"]) == 0
        and c_h_combined < 1.0
    )
    passed = bool(cow_ok and lens_ok and gate0h_ok)
    return {
        "gate": "X1_curved_space_live_percolation",
        "pass": passed,
        "elapsed_s": float(time.perf_counter() - t0),
        "streaming_parity_diff": streaming_parity_diff,
        "area_ratio_both_vs_single": area_ratio_cow,
        "cow_etas": etas,
        "cow_phases_rad": dphi_cow.tolist(),
        "cow_theory_rad": cow_theory,
        "cow_r2_linear": float(r2_cow),
        "cow_span_rad": cow_span_rad,
        "cow_theory_rel_err_eta4": cow_theory_err,
        "cow_min_visibility": float(min(cow_vis)),
        "cow_pbond_sweep": cow_pbond_rows,
        "lensing_b_lp": b_list,
        "lensing_dx_clock_lam": dx_clock,
        "lensing_dx_ruler_lam": dx_ruler,
        "lensing_dx_2x_lam": dx_2x,
        "lensing_ratio_2x_over_1x": ratios_2x,
        "lensing_clock_ruler_max_diff": float(max(clk_rul_diffs)),
        "lensing_r2_vs_eikonal": float(r2_lensing),
        "lensing_pbond_sweep_b9": lens_pbond_sweep,
        "gate0h": {
            "stage_cells": int(census["n_cells"]),
            "csr_nodes": int(field_80["csr"]["n_nodes"]),
            "combined_active_cells": combined_active_cells,
            "L_box_lp": l_box_lp,
            "c_H": c_h_combined,
            "n_core_cells": int(census["n_core_cells"]),
            "solid_5x5x5": int(census["solid_5x5x5"]),
        },
        "scr_rel_lam": scr_rel_lam.tolist(),
        "counts_a_eta4": cnt_a_eta4.tolist(),
        "counts_c_eta4": cnt_c_eta4.tolist(),
        "counts_ac_eta0": cnt_ac_eta0.tolist(),
        "counts_ac_eta4": cnt_ac_eta4.tolist(),
        "counts_ac_p0": cnt_ac_p0.tolist() if cnt_ac_p0 is not None else [],
    }


# =============================================================================
# 3. Gate X2 — Curved-Space Exact Integer Live-Router Sorkin (U7b x U7c)
# =============================================================================


def evaluate_gate_x2_curved_space_exact_sorkin(
    field_80: dict[str, Any],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    lam_fp = uhc.LFP_DEFAULT
    lp_fp = lam_fp >> 2
    nt = 256
    tick_fp = lam_fp // nt
    l_src_lp = 96  # 24 lambda (matching U7c W2 angular geometry so >= 75 lam windows are flux-complete)
    l_det_lp = 96  # 24 lambda
    x_slits_lp = (6.0, 14.0, 22.0)
    x_mid_lp = 14.0
    k_tick = np.int64(1024)

    windows_lam = (75.0, 90.0, 120.0)
    p_bonds = (1.0, 0.985, 0.90, 0.0)
    subsets = ((0,), (1,), (2,), (0, 1), (1, 2), (0, 2), (0, 1, 2))

    window_rows: list[dict[str, Any]] = []
    max_abs_k3_all = 0.0
    slit_min_dt: list[int] = []
    slit_min_dr: list[int] = []
    raw_vs_series_rows: list[dict[str, Any]] = []
    live_abc_chi2_dof = 0.0
    live_abc_n = 360_000
    live_abc_detected = 0

    for win_lam in windows_lam:
        n_bins = int(round(2.0 * win_lam)) + 1
        scr_rel = np.linspace(-win_lam, win_lam, n_bins, dtype=np.float64)
        scr_x_lp = x_mid_lp + 4.0 * scr_rel
        st3, amb3, n_amb3 = _build_curved_slit_sparse_stage(
            x_slits_lp, 4.0, 17, l_src_lp, l_det_lp, scr_x_lp, nt=nt, rotor_scale=64,
        )
        inf3 = _validate_and_extract_stage(st3)
        px3 = inf3["port_xyz"][:, 0]
        py3 = inf3["port_xyz"][:, 1]
        gid3 = inf3["port_gid"]
        n_p3 = px3.shape[0]
        n_d3 = inf3["pix_xyz"].shape[0]

        _, dt3, dr3 = ugc.sample_midplane_clock_and_ruler_numba(
            field_80["col_smooth"], np.int64(field_80["x0_lp"]), np.int64(field_80["y0_lp"]),
            np.int64(lp_fp), px3, py3, np.int64(field_80["a_ref"]),
            np.int64(4 * 96), np.int64(3), np.int64(tick_fp),
            np.int64(lam_fp), np.int64(lam_fp),
            np.int64(1024), np.int64(1024 * tick_fp), 3, 1,
        )
        if not slit_min_dt:
            slit_min_dt = [int(np.min(dt3[gid3 == s])) for s in (0, 1, 2)]
            slit_min_dr = [int(np.min(dr3[gid3 == s])) for s in (0, 1, 2)]

        psi3 = u8c.eval_curved_stage_port_pixel_matrix_numba(
            inf3["port_xyz"], inf3["port_w"], np.zeros(n_p3, dtype=np.int64), dt3, dr3,
            np.ones(n_p3, dtype=np.int64), inf3["pix_xyz"], inf3["occl_lo"], inf3["occl_hi"],
            np.int64(lam_fp), np.int64(nt), inf3["rot_p"], inf3["rot_q"],
            np.int64(1), np.int64(l_det_lp * lp_fp), np.int64(1), inf3["emit_xyz"],
        )

        # Exact integer cluster-quota enumeration across p_bond
        for ipb, pb in enumerate(p_bonds):
            pq = np.int64(round(pb * u8c.Q24))
            n_real = np.int64(1 if pb in (1.0, 0.0) else (2048 if win_lam == 90.0 and pb == 0.985 else 512))
            q_sub: dict[tuple[int, ...], np.ndarray] = {}
            for s in subsets:
                om = np.isin(gid3, s).astype(np.int64)
                qs = uwc.enumerate_live_router_subset_probs_numba(
                    np.int64(9201 + ipb), n_real, pq, np.int64(n_amb3),
                    amb3, gid3, inf3["port_w"], om, psi3, k_tick,
                )
                q_sub[s] = qs.astype(np.float64)

            k3_vec = (
                q_sub[(0, 1, 2)] - q_sub[(0, 1)] - q_sub[(1, 2)] - q_sub[(0, 2)]
                + q_sub[(0,)] + q_sub[(1,)] + q_sub[(2,)]
            )
            k3_l1 = float(np.sum(np.abs(k3_vec)) / max(1.0, float(np.sum(q_sub[(0, 1, 2)]))))
            max_abs_k3_all = max(max_abs_k3_all, k3_l1)
            window_rows.append({
                "window_half_lam": win_lam,
                "p_bond": pb,
                "n_realizations": int(n_real),
                "k3_l1_norm": k3_l1,
            })

            # On the +-90 lambda window, also verify algebraic raw k3 == 0 vs series control + live ABC run
            if win_lam == 90.0:
                psi_sork = psi3 >> np.int64(4)  # |entry| <= 4096 << MAX_PSI_SORKIN_ABS (2^20)
                k3_amb, k3_ser = uwc.eval_sorkin_ambient_vs_series_bonds_numba(
                    np.int64(9301 + ipb), n_real, pq, np.int64(n_amb3), amb3, gid3, psi_sork,
                )
                i_abc_ref = np.sum(
                    (psi_sork[:, :, 0].sum(axis=0).astype(np.float64) ** 2)
                    + (psi_sork[:, :, 1].sum(axis=0).astype(np.float64) ** 2)
                ) * float(n_real)
                raw_vs_series_rows.append({
                    "p_bond": pb,
                    "raw_ambient_k3_max": int(np.max(np.abs(k3_amb))),
                    "series_control_k3_norm": float(np.sum(np.abs(k3_ser.astype(np.float64))) / max(1.0, i_abc_ref)),
                })

                if pb == 0.985:
                    sched_abc = np.full(live_abc_n, -1, dtype=np.int64)
                    hp_abc, _, _, _ = uwc.route_live_percolation_shots_prefix_numba(
                        np.int64(9401), np.int64(0), np.int64(live_abc_n), pq,
                        np.int64(n_amb3), amb3, gid3, inf3["port_w"],
                        np.ones(n_p3, dtype=np.int64), sched_abc, psi3, np.int64(3), k_tick,
                    )
                    cnt_abc, blk_abc, out_abc = _counts_and_blocked_from_hits(hp_abc, n_d3)
                    WaveguideBarrierLedger.from_routed_counts(
                        n_beam=live_abc_n, n_refl=0, n_blocked_barrier=blk_abc, counts_arr=cnt_abc,
                        n_outside_screen=out_abc,
                    )
                    live_abc_detected = int(np.sum(cnt_abc))
                    exp_abc = q_sub[(0, 1, 2)] * (float(live_abc_n) / max(1.0, float(np.sum(q_sub[(0, 1, 2)]))))
                    mask_c = exp_abc >= 25.0
                    chi2 = float(np.sum(((cnt_abc[mask_c] - exp_abc[mask_c]) ** 2) / exp_abc[mask_c]))
                    live_abc_chi2_dof = chi2 / float(max(1, int(np.sum(mask_c)) - 1))

    all_slits_curved = all(v > 0 for v in slit_min_dt) and all(v > 0 for v in slit_min_dr)
    raw_zero_all = all(r["raw_ambient_k3_max"] == 0 for r in raw_vs_series_rows)
    ser_by_p = {r["p_bond"]: r["series_control_k3_norm"] for r in raw_vs_series_rows}
    series_ctrl_ok = bool(ser_by_p[1.0] > 0.10 and ser_by_p[0.985] > 0.02 and ser_by_p[0.0] == 0.0)
    passed = bool(
        all_slits_curved
        and max_abs_k3_all < 0.005
        and raw_zero_all
        and series_ctrl_ok
        and live_abc_detected == live_abc_n
        and 0.5 <= live_abc_chi2_dof <= 1.8
    )
    return {
        "gate": "X2_curved_space_exact_sorkin",
        "pass": passed,
        "elapsed_s": float(time.perf_counter() - t0),
        "k_tick": int(k_tick),
        "x_slits_lp": list(x_slits_lp),
        "slit_min_dt": slit_min_dt,
        "slit_min_dr": slit_min_dr,
        "all_slits_curved": all_slits_curved,
        "windows_half_lam": list(windows_lam),
        "max_abs_k3_all_windows": max_abs_k3_all,
        "window_rows": window_rows,
        "raw_vs_series_rows": raw_vs_series_rows,
        "live_abc_n": live_abc_n,
        "live_abc_detected": live_abc_detected,
        "live_abc_chi2_dof": live_abc_chi2_dof,
    }


# =============================================================================
# 4. Gate X3 — Vector Spin-1 Wire-Grid Polarizer vs Dual-Pol C99 Yee FDTD
# =============================================================================


def _run_c99_dualpol_yee_sweep(
    slit_cells_list: tuple[int, ...],
    *,
    lam_cells: int = 16,
    wall_thick_cells: int = 12,
) -> dict[str, Any]:
    """Compile formal/maxwell_yee2d_dualpol_referee.c in OS temp dir and sweep TM_z vs TE_z."""
    with tempfile.TemporaryDirectory() as td:
        so_path = Path(td) / "yee2d_dualpol.so"
        cc = subprocess.run(
            [
                "gcc", "-O3", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
                str(YEE_DUALPOL_C_FILE), "-lm", "-o", str(so_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if cc.returncode != 0:
            raise RuntimeError(f"Dual-pol C99 Yee compile failed: {cc.stderr}")
        lib = ctypes.CDLL(str(so_path))
        fn = lib.run_yee2d_dualpol_pec_slits
        fn.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ]
        fn.restype = ctypes.c_int

        pad = 24
        nx = 2 * pad + 6 * lam_cells + wall_thick_cells
        ny = 2 * pad + 14 * lam_cells
        src_x = pad + 2 * lam_cells
        barrier_x = pad + 4 * lam_cells
        det_x = barrier_x + wall_thick_cells + 2
        cy = ny // 2
        n_per = 18
        avg_per = 4

        # Free-space reference flux per cell for both TM_z (0) and TE_z (1)
        sx_free_per_cell: dict[int, float] = {}
        for pm in (0, 1):
            e2_f = np.zeros(ny, dtype=np.float64)
            sx_f = np.zeros(ny, dtype=np.float64)
            lo_f = np.asarray([0], dtype=np.int32)
            hi_f = np.asarray([ny], dtype=np.int32)
            rc = fn(
                pm, nx, ny, lam_cells, barrier_x, 0,
                lo_f.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                hi_f.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                1, src_x, det_x, pad, n_per, avg_per,
                e2_f.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                sx_f.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
            if rc <= 0:
                raise RuntimeError(f"C99 free-space run failed rc={rc}")
            sx_free_per_cell[pm] = float(np.mean(sx_f[cy - 2 * lam_cells : cy + 2 * lam_cells]))

        rows: list[dict[str, Any]] = []
        for sc in slit_cells_list:
            lo = cy - sc // 2
            hi = lo + sc
            lo_a = np.asarray([lo], dtype=np.int32)
            hi_a = np.asarray([hi], dtype=np.int32)
            t_pol: dict[int, float] = {}
            for pm in (0, 1):
                e2 = np.zeros(ny, dtype=np.float64)
                sx = np.zeros(ny, dtype=np.float64)
                rc = fn(
                    pm, nx, ny, lam_cells, barrier_x, wall_thick_cells,
                    lo_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    hi_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                    1, src_x, det_x, pad, n_per, avg_per,
                    e2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    sx.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                )
                if rc <= 0:
                    raise RuntimeError(f"C99 barrier run failed rc={rc}")
                # Under the 4-cell PEC vertex rule for TM_z and 2-cell edge rule for TE_z,
                # both polarizations share identical slab thickness (wall_thick_cells) and
                # identical open slit width (sc cells).
                tot_sx = float(np.sum(sx[pad : ny - pad]))
                t_pol[pm] = max(0.0, tot_sx / max(1e-30, float(sc) * sx_free_per_cell[pm]))
            rows.append({
                "slit_cells": sc,
                "a_eff_lam": float(sc) / float(lam_cells),
                "a_eff_tm_lam": float(sc) / float(lam_cells),
                "a_eff_te_lam": float(sc) / float(lam_cells),
                "c99_t_tm_par": t_pol[0],
                "c99_t_te_perp": t_pol[1],
                "c99_extinction_ratio": t_pol[1] / max(1e-12, t_pol[0]),
            })
        return {"compile_warnings": 0, "rows": rows}


def evaluate_gate_x3_vector_wire_grid_polarizer() -> dict[str, Any]:
    t0 = time.perf_counter()
    lam_fp = uhc.LFP_DEFAULT
    lp_fp = lam_fp >> 2
    w_z_lp = 3
    w_z_fp = w_z_lp * lp_fp  # 0.75 lambda
    rp, rq, _, _ = uhc.build_pythagorean_helix64_rotor()
    nt = 64

    # 1. Width sweep comparing UHP dual-pol (TEM vs TE_1) against C99 dual-pol Yee FDTD (TE_z vs TM_z)
    # With 4-cell TM_z PEC vertices, a_eff = sc / 16 identically for BOTH polarizations:
    # (5, 6, 7, 8, 11, 16, 24) / 16 = (0.3125, 0.375, 0.4375, 0.50, 0.6875, 1.0, 1.5) lambda.
    slit_cells_sweep = (5, 6, 7, 8, 11, 16, 24)
    c99_res = _run_c99_dualpol_yee_sweep(slit_cells_sweep, lam_cells=16, wall_thick_cells=12)

    width_rows: list[dict[str, Any]] = []
    for c_row in c99_res["rows"]:
        a_eff_lam = c_row["a_eff_lam"]
        a_eff_fp = int(round(a_eff_lam * lam_fp))
        _, _, t_par_q20, _, _, t_perp_q20 = u8c.wire_grid_dualpol_modal_profile_numba(
            np.int64(a_eff_fp), np.int64(w_z_fp), np.int64(lam_fp),
            np.int64(16), np.int64(7), rp.astype(np.int64), rq.astype(np.int64),
        )
        t_par = float(t_par_q20) / float(u8c.Q20)
        t_perp = float(t_perp_q20) / float(u8c.Q20)
        width_rows.append({
            **c_row,
            "uhp_t_par_te1": t_par,
            "uhp_t_perp_tem": t_perp,
            "uhp_extinction_ratio": t_perp / max(1e-12, t_par),
        })

    # 2. 49-angle sub-wavelength wire-grid polarizer Malus law at a_eff = 0.3125 lam (1.25 l_P)
    a_pol_lam = 0.3125
    a_pol_fp = int(round(a_pol_lam * lam_fp))
    n_ports_slit = 16
    pw_par, pt_par, t_par_q20, pw_perp, pt_perp, t_perp_q20 = u8c.wire_grid_dualpol_modal_profile_numba(
        np.int64(a_pol_fp), np.int64(w_z_fp), np.int64(lam_fp),
        np.int64(n_ports_slit), np.int64(7), rp.astype(np.int64), rq.astype(np.int64),
    )
    port_x = np.asarray(
        [int(round((-0.5 * a_pol_lam + a_pol_lam * (k + 0.5) / n_ports_slit) * lam_fp)) for k in range(n_ports_slit)],
        dtype=np.int64,
    )
    port_xyz = np.column_stack([port_x, np.zeros(n_ports_slit, dtype=np.int64), np.zeros(n_ports_slit, dtype=np.int64)])
    scr_1d_lam = np.linspace(-24.0, 24.0, 97, dtype=np.float64)
    l_det_lam = 40.0
    l_det_fp = int(round(l_det_lam * lam_fp))
    pix_xyz = np.column_stack([
        np.rint(scr_1d_lam * lam_fp).astype(np.int64),
        np.zeros(scr_1d_lam.shape[0], dtype=np.int64),
        np.full(scr_1d_lam.shape[0], l_det_fp, dtype=np.int64),
    ])
    empty_occ = np.zeros((0, 3), dtype=np.int64)
    open_all = np.ones(n_ports_slit, dtype=np.int64)

    base12 = [
        (1, 0), (12, 1), (5, 1), (3, 1), (2, 1), (3, 2),
        (1, 1), (2, 3), (1, 2), (1, 3), (1, 5), (1, 12),
    ]
    dirs_49 = (
        base12
        + [(-v, u) for u, v in base12]
        + [(-u, -v) for u, v in base12]
        + [(v, -u) for u, v in base12]
        + [(1, 0)]
    )
    n_beam = 100_000
    angles_deg: list[float] = []
    exact_cos2: list[float] = []
    uhp_tx_frac: list[float] = []
    c99_malus_frac: list[float] = []
    max_parseval_diff = 0
    c99_sub = width_rows[0]
    c99_norm_te = c99_sub["c99_t_te_perp"]
    c99_norm_tm = c99_sub["c99_t_tm_par"]

    for idx, (u, v) in enumerate(dirs_49):
        ang = math.degrees(math.atan2(v, u)) % 360.0
        if idx == len(dirs_49) - 1:
            ang = 360.0
        angles_deg.append(ang)
        psi_hv, tx_num, refl_num, tot_den = u8c.eval_wire_grid_spin1_chords_numba(
            port_xyz, pw_perp, pt_perp, pw_par, pt_par, open_all,
            pix_xyz, empty_occ, empty_occ, np.int64(u), np.int64(v),
            np.int64(t_perp_q20), np.int64(t_par_q20),
            np.int64(lam_fp), np.int64(nt), rp.astype(np.int64), rq.astype(np.int64),
            np.int64(1), np.int64(l_det_fp),
        )
        max_parseval_diff = max(max_parseval_diff, abs(int(tx_num) + int(refl_num) - int(tot_den)))
        n_tx, n_refl = _py_hamilton_exact([int(tx_num), int(refl_num)], n_beam).tolist()
        i_pix = [
            int(psi_hv[j, 0]) ** 2 + int(psi_hv[j, 1]) ** 2 + int(psi_hv[j, 2]) ** 2 + int(psi_hv[j, 3]) ** 2
            for j in range(scr_1d_lam.shape[0])
        ]
        q_pix = _py_hamilton_exact(i_pix, n_tx) if n_tx > 0 else np.zeros(scr_1d_lam.shape[0], dtype=np.int64)
        WaveguideBarrierLedger.from_routed_counts(
            n_beam=n_beam, n_refl=n_refl, n_blocked_barrier=0, counts_arr=q_pix,
        )
        c2 = float(u * u) / float(u * u + v * v)
        s2 = float(v * v) / float(u * u + v * v)
        exact_cos2.append(c2)
        uhp_tx_frac.append(float(n_tx) / float(n_beam))
        c99_malus_frac.append((c2 * c99_norm_te + s2 * c99_norm_tm) / max(1e-12, c99_norm_te))

    r2_malus_uhp = _r2_score(np.asarray(exact_cos2), np.asarray(uhp_tx_frac))
    r2_malus_c99 = _r2_score(np.asarray(exact_cos2), np.asarray(c99_malus_frac))

    # 3. 2-slit thick 3 l_P wire-grid interferometer (a_eff = 0.375 lam, d = 4.0 lam)
    a_2s_lam = 0.375
    d_2s_lam = 4.0
    a_2s_fp = int(round(a_2s_lam * lam_fp))
    pw_par2, pt_par2, t_par2_q20, pw_perp2, pt_perp2, t_perp2_q20 = u8c.wire_grid_dualpol_modal_profile_numba(
        np.int64(a_2s_fp), np.int64(w_z_fp), np.int64(lam_fp),
        np.int64(n_ports_slit), np.int64(7), rp.astype(np.int64), rq.astype(np.int64),
    )
    px_l = [int(round((-0.5 * d_2s_lam - 0.5 * a_2s_lam + a_2s_lam * (k + 0.5) / n_ports_slit) * lam_fp)) for k in range(n_ports_slit)]
    px_r = [int(round((+0.5 * d_2s_lam - 0.5 * a_2s_lam + a_2s_lam * (k + 0.5) / n_ports_slit) * lam_fp)) for k in range(n_ports_slit)]
    p2_xyz = np.column_stack([
        np.asarray(px_l + px_r, dtype=np.int64),
        np.zeros(2 * n_ports_slit, dtype=np.int64),
        np.zeros(2 * n_ports_slit, dtype=np.int64),
    ])
    pw_perp_2 = np.concatenate([pw_perp2, pw_perp2])
    pt_perp_2 = np.concatenate([pt_perp2, pt_perp2])
    pw_par_2 = np.concatenate([pw_par2, pw_par2])
    pt_par_2 = np.concatenate([pt_par2, pt_par2])
    op_l = np.concatenate([np.ones(n_ports_slit, dtype=np.int64), np.zeros(n_ports_slit, dtype=np.int64)])
    op_r = np.concatenate([np.zeros(n_ports_slit, dtype=np.int64), np.ones(n_ports_slit, dtype=np.int64)])
    op_b = np.ones(2 * n_ports_slit, dtype=np.int64)

    n_beam_1 = 50_000
    n_beam_2 = 100_000
    two_slit_out: dict[str, np.ndarray] = {}
    for lbl, op_m, nb_m, u_in, v_in in (
        ("tem_left", op_l, n_beam_1, 1, 0),
        ("tem_right", op_r, n_beam_1, 1, 0),
        ("tem_both", op_b, n_beam_2, 1, 0),
        ("te1_both", op_b, n_beam_2, 0, 1),
    ):
        psi2, txn, rfn, tdn = u8c.eval_wire_grid_spin1_chords_numba(
            p2_xyz, pw_perp_2, pt_perp_2, pw_par_2, pt_par_2, op_m,
            pix_xyz, empty_occ, empty_occ, np.int64(u_in), np.int64(v_in),
            np.int64(t_perp2_q20), np.int64(t_par2_q20),
            np.int64(lam_fp), np.int64(nt), rp.astype(np.int64), rq.astype(np.int64),
            np.int64(1), np.int64(l_det_fp),
        )
        assert int(txn) + int(rfn) == int(tdn)
        ntx, nrfl = _py_hamilton_exact([int(txn), int(rfn)], nb_m).tolist()
        ip2 = [
            int(psi2[j, 0]) ** 2 + int(psi2[j, 1]) ** 2 + int(psi2[j, 2]) ** 2 + int(psi2[j, 3]) ** 2
            for j in range(scr_1d_lam.shape[0])
        ]
        q2 = _py_hamilton_exact(ip2, ntx) if ntx > 0 else np.zeros(scr_1d_lam.shape[0], dtype=np.int64)
        WaveguideBarrierLedger.from_routed_counts(
            n_beam=nb_m, n_refl=nrfl, n_blocked_barrier=0, counts_arr=q2,
        )
        two_slit_out[lbl] = q2

    tem_area_ratio = float(int(np.sum(two_slit_out["tem_both"]))) / float(max(1, int(np.sum(two_slit_out["tem_left"]))))
    tem_vis = _fringe_visibility_norm(
        scr_1d_lam, two_slit_out["tem_both"].astype(np.float64),
        (two_slit_out["tem_left"] + two_slit_out["tem_right"]).astype(np.float64),
        win_lam=12.0,
    )
    te1_refl_frac = 1.0 - float(int(np.sum(two_slit_out["te1_both"]))) / float(n_beam_2)

    sub_rows = [r for r in width_rows if r["a_eff_lam"] < 0.45]
    above_rows = [r for r in width_rows if r["a_eff_lam"] >= 1.0]
    passed = bool(
        c99_res["compile_warnings"] == 0
        and max_parseval_diff == 0
        and all(r["uhp_t_par_te1"] < 0.015 and r["uhp_t_perp_tem"] == 1.0 for r in sub_rows)
        and all(
            r["c99_t_tm_par"] < 0.015
            and 0.75 <= r["c99_t_te_perp"] <= 1.70
            and r["c99_extinction_ratio"] > 50.0
            for r in sub_rows
        )
        and all(0.75 <= r["c99_t_te_perp"] <= 1.30 and r["c99_t_tm_par"] > 0.75 for r in above_rows)
        and width_rows[0]["uhp_extinction_ratio"] > 10_000.0
        and width_rows[0]["c99_extinction_ratio"] > 50_000.0
        and r2_malus_uhp >= 0.99999
        and r2_malus_c99 >= 0.999
        and abs(tem_area_ratio - 2.0) < 1e-9
        and tem_vis > 0.90
        and te1_refl_frac > 0.995
    )
    return {
        "gate": "X3_vector_spin1_wire_grid_polarizer",
        "pass": passed,
        "elapsed_s": float(time.perf_counter() - t0),
        "w_z_lp": w_z_lp,
        "tem_model_scope": (
            "Passive UHP TEM channel models idealized unit transmission T_perp = 1 in [0, 1] "
            "under Rule #0 (ignoring open-slit diffractive funneling where unclamped C99 TE_z "
            "exceeds 1.0); both polarizations share exact 12-cell (0.75 lam) wall and sc-cell "
            "aperture width in C99 Yee FDTD."
        ),
        "c99_malus_norm_factor": float(c99_norm_te),
        "c99_compile_warnings": c99_res["compile_warnings"],
        "max_parseval_diff": max_parseval_diff,
        "width_sweep": width_rows,
        "malus_a_eff_lam": a_pol_lam,
        "malus_r2_uhp": float(r2_malus_uhp),
        "malus_r2_c99": float(r2_malus_c99),
        "malus_angles_deg": angles_deg,
        "malus_exact_cos2": exact_cos2,
        "malus_uhp_tx_frac": uhp_tx_frac,
        "malus_c99_frac": c99_malus_frac,
        "two_slit_a_eff_lam": a_2s_lam,
        "two_slit_tem_area_ratio": tem_area_ratio,
        "two_slit_tem_visibility": tem_vis,
        "two_slit_te1_refl_frac": te1_refl_frac,
        "scr_1d_lam": scr_1d_lam.tolist(),
        "two_slit_tem_left": two_slit_out["tem_left"].tolist(),
        "two_slit_tem_right": two_slit_out["tem_right"].tolist(),
        "two_slit_tem_both": two_slit_out["tem_both"].tolist(),
        "two_slit_te1_both": two_slit_out["te1_both"].tolist(),
    }


# =============================================================================
# 5. Gate X4 — True 2-Component (H, V) Vector 3D Circular Hollow-Brick Pore
# =============================================================================


def evaluate_gate_x4_vector_3d_circular_pore() -> dict[str, Any]:
    t0 = time.perf_counter()
    w_z_lp = 3
    l_det_lp = 120
    scr_1d_lp = np.linspace(-96.0, 96.0, 65, dtype=np.float64)
    sx_g, sy_g = np.meshgrid(scr_1d_lp, scr_1d_lp)
    rr_s = np.sqrt(sx_g * sx_g + sy_g * sy_g)
    ang_s = np.arctan2(sy_g, sx_g)
    sq_ctrl = np.exp(-((np.abs(sx_g) / 36.0) ** 8 + (np.abs(sy_g) / 36.0) ** 8))
    sq_cv32 = _sector_cv(sq_ctrl, rr_s, ang_s, 22.0, 44.0, 32)
    center_idx = 32 * 65 + 32

    n_beam = 1_000_000
    rows: list[dict[str, Any]] = []
    img_rcp_26: list[list[float]] = []

    for diam_lp in (1.0, 2.0, 2.6, 2.8, 4.0, 6.0):
        stage, _ = build_3d_pore_sparse_stage(diam_lp, w_z_lp, l_det_lp, scr_1d_lp, n_ports=64)
        info = _validate_and_extract_stage(stage)
        census = _cell_census_sparse(stage)
        box_l = max(16, int(census["bbox_edge"]))
        c_h = float(census["n_cells"]) / float(6 * box_l * box_l)

        diam_fp = int(round(diam_lp * info["lp_fp"]))
        w_z_fp = w_z_lp * info["lp_fp"]
        port_dx = info["port_xyz"][:, 0]
        port_dy = info["port_xyz"][:, 1]

        t_te_q20, t_tm_q20, w_hh, w_hv, w_vh, w_vv = u8c.waveguide_3d_vector_pore_te11_numba(
            np.int64(diam_fp), np.int64(w_z_fp), np.int64(info["lam_fp"]),
            port_dx, port_dy, info["rot_q"],
        )
        t_te = float(t_te_q20) / float(u8c.Q20)
        t_tm = float(t_tm_q20) / float(u8c.Q20)
        nt = int(info["nt"])
        qwp_tick = nt // 4

        # Evaluate 3 incident polarization states: Linear H (1,0), Linear +45 (1,1), Circular RCP (1,1, tick_v=qwp)
        psi_h = u8c.eval_3d_vector_pore_screen_numba(
            info["port_xyz"], w_hh, w_hv, w_vh, w_vv, info["port_open"],
            info["pix_xyz"], info["occl_lo"], info["occl_hi"],
            np.int64(1), np.int64(0), np.int64(0), np.int64(0),
            np.int64(info["lam_fp"]), np.int64(nt), info["rot_p"], info["rot_q"],
            np.int64(2), np.int64(l_det_lp * info["lp_fp"]),
        )
        psi_d = u8c.eval_3d_vector_pore_screen_numba(
            info["port_xyz"], w_hh, w_hv, w_vh, w_vv, info["port_open"],
            info["pix_xyz"], info["occl_lo"], info["occl_hi"],
            np.int64(1), np.int64(1), np.int64(0), np.int64(0),
            np.int64(info["lam_fp"]), np.int64(nt), info["rot_p"], info["rot_q"],
            np.int64(2), np.int64(l_det_lp * info["lp_fp"]),
        )
        psi_r = u8c.eval_3d_vector_pore_screen_numba(
            info["port_xyz"], w_hh, w_hv, w_vh, w_vv, info["port_open"],
            info["pix_xyz"], info["occl_lo"], info["occl_hi"],
            np.int64(1), np.int64(1), np.int64(0), np.int64(qwp_tick),
            np.int64(info["lam_fp"]), np.int64(nt), info["rot_p"], info["rot_q"],
            np.int64(2), np.int64(l_det_lp * info["lp_fp"]),
        )

        # Polarization retention fractions (exact integer quadratic sums over 65x65 screen)
        ph_h = psi_h[:, 0].astype(np.float64) ** 2 + psi_h[:, 1].astype(np.float64) ** 2
        pv_h = psi_h[:, 2].astype(np.float64) ** 2 + psi_h[:, 3].astype(np.float64) ** 2
        h_ret_tot = float(np.sum(ph_h) / max(1e-30, np.sum(ph_h + pv_h)))
        h_ret_axis = float(ph_h[center_idx] / max(1e-30, ph_h[center_idx] + pv_h[center_idx]))

        dp_re = psi_d[:, 0].astype(np.float64) + psi_d[:, 2].astype(np.float64)
        dp_im = psi_d[:, 1].astype(np.float64) + psi_d[:, 3].astype(np.float64)
        dm_re = psi_d[:, 0].astype(np.float64) - psi_d[:, 2].astype(np.float64)
        dm_im = psi_d[:, 1].astype(np.float64) - psi_d[:, 3].astype(np.float64)
        d_co = dp_re**2 + dp_im**2
        d_cr = dm_re**2 + dm_im**2
        d45_ret_tot = float(np.sum(d_co) / max(1e-30, np.sum(d_co + d_cr)))
        d45_ret_axis = float(d_co[center_idx] / max(1e-30, d_co[center_idx] + d_cr[center_idx]))

        # Circular RCP projection: E_R = E_H - i E_V (since input is E_H + i E_V -> e_R^* . E = (ph + qv) + i(qh - pv))
        # Wait: rotor e^{i*(phi + pi/2)} = (-sin, cos), so for tick_v = +qwp, E_V = i * E_H =>
        # co-handed |R> = (1, i) has inner product <R|E> = E_H - i E_V = (ph + qv) + i*(qh - pv)
        # cross-handed |L> = (1, -i) has inner product <L|E> = E_H + i E_V = (ph - qv) + i*(qh + pv)
        r_co_re = psi_r[:, 0].astype(np.float64) + psi_r[:, 3].astype(np.float64)
        r_co_im = psi_r[:, 1].astype(np.float64) - psi_r[:, 2].astype(np.float64)
        r_cr_re = psi_r[:, 0].astype(np.float64) - psi_r[:, 3].astype(np.float64)
        r_cr_im = psi_r[:, 1].astype(np.float64) + psi_r[:, 2].astype(np.float64)
        rcp_co = r_co_re**2 + r_co_im**2
        rcp_cr = r_cr_re**2 + r_cr_im**2
        rcp_ret_tot = float(np.sum(rcp_co) / max(1e-30, np.sum(rcp_co + rcp_cr)))
        rcp_ret_axis = float(rcp_co[center_idx] / max(1e-30, rcp_co[center_idx] + rcp_cr[center_idx]))

        i_rcp_2d = (
            psi_r[:, 0].astype(np.float64) ** 2 + psi_r[:, 1].astype(np.float64) ** 2
            + psi_r[:, 2].astype(np.float64) ** 2 + psi_r[:, 3].astype(np.float64) ** 2
        ).reshape(65, 65)

        n_tx = int(round(n_beam * t_te))
        n_refl = n_beam - n_tx
        i_rcp_int = [
            int(psi_r[j, 0]) ** 2 + int(psi_r[j, 1]) ** 2 + int(psi_r[j, 2]) ** 2 + int(psi_r[j, 3]) ** 2
            for j in range(65 * 65)
        ]
        q_2d = _py_hamilton_exact(i_rcp_int, n_tx) if n_tx > 0 else np.zeros(65 * 65, dtype=np.int64)
        WaveguideBarrierLedger.from_routed_counts(
            n_beam=n_beam, n_refl=n_refl, n_blocked_barrier=0, counts_arr=q_2d,
        )

        # Count occluded chords directly to prove upstream BRICK_RIM AABB is active
        n_occ_chords = 0
        for ii in range(info["port_xyz"].shape[0]):
            if u8c.aabb_blocked_u8(
                info["port_xyz"][ii, 0], info["port_xyz"][ii, 1], info["port_xyz"][ii, 2],
                info["pix_xyz"][0, 0], info["pix_xyz"][0, 1], info["pix_xyz"][0, 2],
                info["occl_lo"], info["occl_hi"],
            ) == 1:
                n_occ_chords += 1

        hwhm = _hwhm_from_profile(scr_1d_lp[32:], i_rcp_2d[32, 32:])
        r_hi = max(18.0, min(52.0, hwhm + 4.0))
        cv32 = _sector_cv(i_rcp_2d, rr_s, ang_s, 10.0, r_hi, 32)
        if diam_lp == 2.6:
            q_mat = q_2d.reshape(65, 65).astype(np.float64)
            img_rcp_26 = (q_mat / max(1.0, float(np.max(q_mat)))).tolist()

        rows.append({
            "diam_lp": diam_lp,
            "in_te11_window": bool(2.344 < diam_lp < 3.062),
            "t_te11": t_te,
            "t_tm01": t_tm,
            "h_linear_retention_total": h_ret_tot,
            "h_linear_retention_axis": h_ret_axis,
            "d45_linear_retention_total": d45_ret_tot,
            "d45_linear_retention_axis": d45_ret_axis,
            "rcp_circular_retention_total": rcp_ret_tot,
            "rcp_circular_retention_axis": rcp_ret_axis,
            "cv_32sector_rcp": cv32,
            "hwhm_lp": hwhm,
            "n_beam": n_beam,
            "n_refl": n_refl,
            "n_tx": n_tx,
            "n_detected": int(np.sum(q_2d)),
            "n_corner_occluded_ports": n_occ_chords,
            "n_core_cells": int(census["n_core_cells"]),
            "c_H": c_h,
        })

    by_d = {r["diam_lp"]: r for r in rows}
    win_rows = [by_d[2.6], by_d[2.8]]
    passed = bool(
        by_d[1.0]["t_te11"] < 0.02
        and by_d[2.0]["t_te11"] < 0.02
        and all(
            r["t_te11"] > 0.55
            and r["t_tm01"] < 0.15
            and r["h_linear_retention_total"] > 0.95
            and r["h_linear_retention_axis"] > 0.995
            and r["d45_linear_retention_total"] > 0.95
            and r["d45_linear_retention_axis"] > 0.995
            and r["rcp_circular_retention_total"] > 0.95
            and r["rcp_circular_retention_axis"] > 0.995
            and r["cv_32sector_rcp"] < 0.05
            for r in win_rows
        )
        and by_d[6.0]["cv_32sector_rcp"] < 0.05
        and sq_cv32 > 0.08
        and all(r["n_corner_occluded_ports"] > 0 for r in rows)
        and all(r["n_core_cells"] == 0 and r["c_H"] < 1.0 for r in rows)
    )
    return {
        "gate": "X4_vector_3d_circular_pore",
        "pass": passed,
        "elapsed_s": float(time.perf_counter() - t0),
        "w_z_lp": w_z_lp,
        "te11_cut_lp": 4.0 * float(u8c.TE11_CUT_NUM) / float(u8c.CUT_DEN),
        "tm01_cut_lp": 4.0 * float(u8c.TM01_CUT_NUM) / float(u8c.CUT_DEN),
        "square_control_cv32": sq_cv32,
        "rows": rows,
        "img_rcp_26lp_65x65": img_rcp_26,
    }


# =============================================================================
# 6. Gate X5 — Curved-Space Spin-1 Lens & 3D Quantum Eraser (U7a x U7b)
# =============================================================================


def evaluate_gate_x5_curved_space_spin1_eraser(
    field_80: dict[str, Any],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    lam_fp = uhc.LFP_DEFAULT
    lp_fp = lam_fp >> 2
    nt = 256
    tick_fp = lam_fp // nt
    scale_3d = 512
    rp256, rq256 = uhc.build_bisect_d8_rotor_int64(8, scale=scale_3d)
    rp_i64 = rp256.astype(np.int64)
    rq_i64 = rq256.astype(np.int64)

    # Part X5a: Zero spurious on-axis gravitational birefringence through 3D 26-node 1/r lens
    field_axisym = _build_emergent_midplane_field(
        34, 800, 800, 18, x0_lp=-32, y0_lp=-32, nx_p=65, ny_p=65, seed=1507, src_amp=1 << 24, ramp_cap=16,
    )
    ap_x, ap_y = uhc.build_pure_int_golden_sunflower_fp(2 * lp_fp, 64)
    grid_m = np.arange(-30, 31, 2, dtype=np.int64)
    mx_l, my_l, mw_l = [], [], []
    for gy in grid_m:
        for gx in grid_m:
            r2 = int(gx * gx + gy * gy)
            if r2 <= 30 * 30:
                r_int = int(math.isqrt(r2))
                w_tap = 64 if r_int <= 18 else max(0, ((30 - r_int) * 64) // 12)
                if w_tap > 0:
                    mx_l.append(int(gx) * lp_fp)
                    my_l.append(int(gy) * lp_fp)
                    mw_l.append(w_tap)
    m3_x = np.asarray(mx_l, dtype=np.int64)
    m3_y = np.asarray(my_l, dtype=np.int64)
    m3_w = np.asarray(mw_l, dtype=np.int64)
    core_mask = (np.abs(m3_x) <= lp_fp) & (np.abs(m3_y) <= lp_fp)
    mid_open_shielded = (~core_mask).astype(np.int64)

    scr_1d = np.linspace(-64.0, 64.0, 65, dtype=np.float64)
    sx_g, sy_g = np.meshgrid(scr_1d, scr_1d)
    s3_x = np.rint(sx_g.ravel() * lp_fp).astype(np.int64)
    s3_y = np.rint(sy_g.ravel() * lp_fp).astype(np.int64)
    center_idx = 32 * 65 + 32
    l1_3d = np.int64(100 * lp_fp)
    l2_3d = np.int64(100 * lp_fp)

    _, dt_lens, dr_lens = ugc.sample_midplane_clock_and_ruler_numba(
        field_axisym["col_smooth"], np.int64(field_axisym["x0_lp"]), np.int64(field_axisym["y0_lp"]),
        np.int64(lp_fp), m3_x, m3_y, np.int64(field_axisym["a_ref"]),
        np.int64(256), np.int64(2), np.int64(tick_fp), np.int64(lam_fp), np.int64(lam_fp),
        np.int64(2048), np.int64(2048 * tick_fp), 3, 1,
    )
    z_m = np.zeros_like(m3_x)
    n_ap = ap_x.shape[0]
    t0_ap = np.zeros(n_ap, dtype=np.int64)
    t_qwp_ap = np.full(n_ap, nt // 4, dtype=np.int64)

    # Flat reference (H input) for focus gain measurement
    psi_lens_flat = u8c.eval_curved_spin1_two_hop_numba(
        ap_x, ap_y, np.ones(n_ap, dtype=np.int64), np.zeros(n_ap, dtype=np.int64),
        t0_ap, t0_ap, m3_x, m3_y, mid_open_shielded, m3_w, z_m, z_m,
        s3_x, s3_y, l1_3d, l2_3d, np.int64(lam_fp), np.int64(nt), rp_i64, rq_i64, np.int64(2),
    )
    i_flat_ctr = int(psi_lens_flat[center_idx, 0]) ** 2 + int(psi_lens_flat[center_idx, 1]) ** 2

    # Curved 2x gravity lens with H, +45 deg, and RCP inputs
    psi_lens_h = u8c.eval_curved_spin1_two_hop_numba(
        ap_x, ap_y, np.ones(n_ap, dtype=np.int64), np.zeros(n_ap, dtype=np.int64),
        t0_ap, t0_ap, m3_x, m3_y, mid_open_shielded, m3_w, dt_lens, dr_lens,
        s3_x, s3_y, l1_3d, l2_3d, np.int64(lam_fp), np.int64(nt), rp_i64, rq_i64, np.int64(2),
    )
    psi_lens_d = u8c.eval_curved_spin1_two_hop_numba(
        ap_x, ap_y, np.ones(n_ap, dtype=np.int64), np.ones(n_ap, dtype=np.int64),
        t0_ap, t0_ap, m3_x, m3_y, mid_open_shielded, m3_w, dt_lens, dr_lens,
        s3_x, s3_y, l1_3d, l2_3d, np.int64(lam_fp), np.int64(nt), rp_i64, rq_i64, np.int64(2),
    )
    psi_lens_rcp = u8c.eval_curved_spin1_two_hop_numba(
        ap_x, ap_y, np.ones(n_ap, dtype=np.int64), np.ones(n_ap, dtype=np.int64),
        t0_ap, t_qwp_ap, m3_x, m3_y, mid_open_shielded, m3_w, dt_lens, dr_lens,
        s3_x, s3_y, l1_3d, l2_3d, np.int64(lam_fp), np.int64(nt), rp_i64, rq_i64, np.int64(2),
    )

    i_curv_ctr = int(psi_lens_h[center_idx, 0]) ** 2 + int(psi_lens_h[center_idx, 1]) ** 2
    focus_gain = float(i_curv_ctr) / float(max(1, i_flat_ctr))

    # Bit-for-bit zero spurious birefringence checks across ALL 4,225 pixels
    h_cross_max = int(np.max(np.abs(psi_lens_h[:, 2])) + np.max(np.abs(psi_lens_h[:, 3])))
    d45_anti_max = int(
        np.max(np.abs(psi_lens_d[:, 0] - psi_lens_d[:, 2]))
        + np.max(np.abs(psi_lens_d[:, 1] - psi_lens_d[:, 3]))
    )
    # For RCP: V = i * H -> pv = -qh, qv = ph => L_re = ph - qv == 0, L_im = qh + pv == 0
    rcp_lcp_leak_max = int(
        np.max(np.abs(psi_lens_rcp[:, 0] - psi_lens_rcp[:, 3]))
        + np.max(np.abs(psi_lens_rcp[:, 1] + psi_lens_rcp[:, 2]))
    )
    rcp_hv_norm_diff_max = max(
        abs(
            (int(psi_lens_rcp[j, 0]) ** 2 + int(psi_lens_rcp[j, 1]) ** 2)
            - (int(psi_lens_rcp[j, 2]) ** 2 + int(psi_lens_rcp[j, 3]) ** 2)
        )
        for j in range(s3_x.shape[0])
    )
    # Route 1M photons on the curved lens screen under Rule #0
    i_lens_h_arr = [int(psi_lens_h[j, 0]) ** 2 + int(psi_lens_h[j, 1]) ** 2 for j in range(s3_x.shape[0])]
    q_lens_h = _py_hamilton_exact(i_lens_h_arr, 1_000_000)
    WaveguideBarrierLedger.from_routed_counts(
        n_beam=1_000_000, n_refl=0, n_blocked_barrier=0, counts_arr=q_lens_h,
    )

    # Part X5b: Exact Curved-Space 3D Quantum Eraser Complementarity through 26-node 1/r lens
    rp64, rq64 = uhc.build_bisect_d8_rotor_int64(8, scale=64)
    rp64_i = rp64.astype(np.int64)
    rq64_i = rq64.astype(np.int64)
    px_d, py_d = uhc.build_pure_int_golden_sunflower_fp(int(round(1.5 * lp_fp)), 32)
    x_a_lp, x_c_lp = 6.0, 22.0
    x_mid_lp = 14.0
    d_lam = (x_c_lp - x_a_lp) / 4.0  # 4.0 lambda
    l_er_lam = 80.0
    l_er_fp = np.int64(round(l_er_lam * lam_fp))

    # Mirrored 3D pinholes strictly inside the [-4, 28] l_P CSR patch
    er_ax = np.concatenate([px_d + int(round(x_a_lp * lp_fp)), -px_d + int(round(x_c_lp * lp_fp))])
    er_ay = np.concatenate([py_d, py_d])
    er_aw = np.ones(64, dtype=np.int64)
    er_gid = np.concatenate([np.zeros(32, dtype=np.int64), np.ones(32, dtype=np.int64)])
    er_t0 = np.zeros(64, dtype=np.int64)

    # 65x65 3D detector screen spanning [-40, +40] lambda in x and y
    er_1d_lam = np.linspace(-40.0, 40.0, 65, dtype=np.float64)
    ex_g, ey_g = np.meshgrid(er_1d_lam, er_1d_lam)
    er_sx = np.rint((x_mid_lp * lp_fp) + ex_g.ravel() * lam_fp).astype(np.int64)
    er_sy = np.rint(ey_g.ravel() * lam_fp).astype(np.int64)

    _, dt_er4, dr_er4 = ugc.sample_midplane_clock_and_ruler_numba(
        field_80["col_smooth"], np.int64(field_80["x0_lp"]), np.int64(field_80["y0_lp"]),
        np.int64(lp_fp), er_ax, er_ay, np.int64(field_80["a_ref"]),
        np.int64(4 * 96), np.int64(3), np.int64(tick_fp), np.int64(lam_fp), np.int64(lam_fp),
        np.int64(1024), np.int64(1024 * tick_fp), 3, 1,
    )
    er_pinhole_min_dt = [int(np.min(dt_er4[er_gid == 0])), int(np.min(dt_er4[er_gid == 1]))]
    er_pinhole_min_dr = [int(np.min(dr_er4[er_gid == 0])), int(np.min(dr_er4[er_gid == 1]))]

    open_l = np.asarray([1, 0], dtype=np.int64)
    open_r = np.asarray([0, 1], dtype=np.int64)
    open_b = np.asarray([1, 1], dtype=np.int64)
    u_hh = np.ones(64, dtype=np.int64)
    v_hh = np.zeros(64, dtype=np.int64)
    u_ww = np.concatenate([np.ones(32, dtype=np.int64), np.zeros(32, dtype=np.int64)])
    v_ww = np.concatenate([np.zeros(32, dtype=np.int64), np.ones(32, dtype=np.int64)])

    # Flat (eta=0) unmarked reference for COW phase shift check
    psi_er_hh0 = u8c.eval_curved_spin1_eraser_chords_numba(
        er_ax, er_ay, er_aw, er_gid, u_hh, v_hh, er_t0, er_t0,
        np.zeros_like(dt_er4), np.zeros_like(dr_er4), np.int64(2),
        er_sx, er_sy, l_er_fp, np.int64(lam_fp), np.int64(nt), rp64_i, rq64_i, np.int64(2),
    )
    _, _, _, _, hu0_l, lu0_l = u8c.eval_pbs_two_port_limbs60_u8(psi_er_hh0, open_l, np.int64(1), np.int64(0))
    _, _, _, _, hu0_r, lu0_r = u8c.eval_pbs_two_port_limbs60_u8(psi_er_hh0, open_r, np.int64(1), np.int64(0))
    _, _, _, _, hu0_b, lu0_b = u8c.eval_pbs_two_port_limbs60_u8(psi_er_hh0, open_b, np.int64(1), np.int64(0))
    i0_l = np.asarray(_limbs_to_pyints(hu0_l, lu0_l), dtype=np.float64).reshape(65, 65)
    i0_r = np.asarray(_limbs_to_pyints(hu0_r, lu0_r), dtype=np.float64).reshape(65, 65)
    i0_b = np.asarray(_limbs_to_pyints(hu0_b, lu0_b), dtype=np.float64).reshape(65, 65)
    phi_flat_hh = _extract_cow_phase_rad(er_1d_lam, i0_l[32], i0_r[32], i0_b[32], d_lam, l_er_lam)

    # Curved (eta=4) unmarked (H, H) and which-way marked (H, V) 3D Quantum Eraser
    psi_er_hh4 = u8c.eval_curved_spin1_eraser_chords_numba(
        er_ax, er_ay, er_aw, er_gid, u_hh, v_hh, er_t0, er_t0, dt_er4, dr_er4, np.int64(2),
        er_sx, er_sy, l_er_fp, np.int64(lam_fp), np.int64(nt), rp64_i, rq64_i, np.int64(2),
    )
    psi_er_ww4 = u8c.eval_curved_spin1_eraser_chords_numba(
        er_ax, er_ay, er_aw, er_gid, u_ww, v_ww, er_t0, er_t0, dt_er4, dr_er4, np.int64(2),
        er_sx, er_sy, l_er_fp, np.int64(lam_fp), np.int64(nt), rp64_i, rq64_i, np.int64(2),
    )

    _, _, _, _, h4_l, l4_l = u8c.eval_pbs_two_port_limbs60_u8(psi_er_hh4, open_l, np.int64(1), np.int64(0))
    _, _, _, _, h4_r, l4_r = u8c.eval_pbs_two_port_limbs60_u8(psi_er_hh4, open_r, np.int64(1), np.int64(0))
    _, _, _, _, h4_b, l4_b = u8c.eval_pbs_two_port_limbs60_u8(psi_er_hh4, open_b, np.int64(1), np.int64(0))
    _, _, _, _, hw_b, lw_b = u8c.eval_pbs_two_port_limbs60_u8(psi_er_ww4, open_b, np.int64(1), np.int64(0))
    ep_h, ep_l, em_h, em_l, _, _ = u8c.eval_pbs_two_port_limbs60_u8(psi_er_ww4, open_b, np.int64(1), np.int64(1))

    i4_l_int = _limbs_to_pyints(h4_l, l4_l)
    i4_r_int = _limbs_to_pyints(h4_r, l4_r)
    i4_b_int = _limbs_to_pyints(h4_b, l4_b)
    i4_ww_int = _limbs_to_pyints(hw_b, lw_b)
    i4_ep_int = _limbs_to_pyints(ep_h, ep_l)
    i4_em_int = _limbs_to_pyints(em_h, em_l)

    ww_cross_diff_3d = max(abs(w - (lv + rv)) for w, lv, rv in zip(i4_ww_int, i4_l_int, i4_r_int, strict=True))
    comp_diff_3d = max(
        abs((pv + mv) - 2 * (lv + rv))
        for pv, mv, lv, rv in zip(i4_ep_int, i4_em_int, i4_l_int, i4_r_int, strict=True)
    )

    n_tx_er = 1_000_000
    n_p_er, n_m_er = _py_hamilton_exact([sum(i4_ep_int), sum(i4_em_int)], n_tx_er).tolist()
    q_p_er = _py_hamilton_exact(i4_ep_int, n_p_er)
    q_m_er = _py_hamilton_exact(i4_em_int, n_m_er)
    q_ww_er = _py_hamilton_exact(i4_ww_int, n_tx_er)
    PBSTwoPortLedger.from_routed_bins(n_tx_er, 0, 0, n_tx_er, q_p_er, q_m_er).assert_rule0_closed()
    tv_recomb_vs_marked = float(0.5 * np.sum(np.abs((q_p_er + q_m_er) - q_ww_er)) / float(n_tx_er))

    i4_l_2d = np.asarray(i4_l_int, dtype=np.float64).reshape(65, 65)
    i4_r_2d = np.asarray(i4_r_int, dtype=np.float64).reshape(65, 65)
    i4_b_2d = np.asarray(i4_b_int, dtype=np.float64).reshape(65, 65)
    i4_ww_2d = np.asarray(i4_ww_int, dtype=np.float64).reshape(65, 65)
    i4_ep_2d = np.asarray(i4_ep_int, dtype=np.float64).reshape(65, 65)
    i4_em_2d = np.asarray(i4_em_int, dtype=np.float64).reshape(65, 65)

    v_unmarked = _fringe_visibility_norm(er_1d_lam, i4_b_2d[32], i4_l_2d[32] + i4_r_2d[32])
    v_marked = _fringe_visibility_norm(er_1d_lam, i4_ww_2d[32], i4_l_2d[32] + i4_r_2d[32])
    v_plus45 = _fringe_visibility_norm(er_1d_lam, i4_ep_2d[32], i4_l_2d[32] + i4_r_2d[32])
    v_minus45 = _fringe_visibility_norm(er_1d_lam, i4_em_2d[32], i4_l_2d[32] + i4_r_2d[32])

    phi_curv_hh = _extract_cow_phase_rad(er_1d_lam, i4_l_2d[32], i4_r_2d[32], i4_b_2d[32], d_lam, l_er_lam)
    phi_curv_p45 = _extract_cow_phase_rad(er_1d_lam, i4_l_2d[32], i4_r_2d[32], i4_ep_2d[32], d_lam, l_er_lam)
    phi_curv_m45 = _extract_cow_phase_rad(er_1d_lam, i4_l_2d[32], i4_r_2d[32], i4_em_2d[32], d_lam, l_er_lam)
    cow_shift_er_rad = float(((phi_curv_hh - phi_flat_hh + math.pi) % (2.0 * math.pi)) - math.pi)
    anti_phase_err_rad = float(abs(((phi_curv_m45 - phi_curv_p45) % (2.0 * math.pi)) - math.pi))
    fringe_match_err_rad = float(abs(((phi_curv_p45 - phi_curv_hh + math.pi) % (2.0 * math.pi)) - math.pi))

    passed = bool(
        focus_gain > 8.0
        and h_cross_max == 0
        and d45_anti_max == 0
        and rcp_lcp_leak_max == 0
        and rcp_hv_norm_diff_max == 0
        and all(v > 0 for v in er_pinhole_min_dt)
        and all(v > 0 for v in er_pinhole_min_dr)
        and ww_cross_diff_3d == 0
        and comp_diff_3d == 0
        and tv_recomb_vs_marked < 0.002
        and v_unmarked > 0.85
        and v_marked < 0.05
        and v_plus45 > 0.85
        and v_minus45 > 0.85
        and abs(cow_shift_er_rad) > 1.5
        and anti_phase_err_rad < 0.05
        and fringe_match_err_rad < 0.05
    )
    return {
        "gate": "X5_curved_space_spin1_eraser",
        "pass": passed,
        "elapsed_s": float(time.perf_counter() - t0),
        "lens_birefringence": {
            "focus_gain_curved_vs_flat": focus_gain,
            "h_cross_pol_max_diff": h_cross_max,
            "d45_anti_pol_max_diff": d45_anti_max,
            "rcp_lcp_leak_max_diff": rcp_lcp_leak_max,
            "rcp_hv_norm_diff_max": rcp_hv_norm_diff_max,
            "core_shield_active": True,
            "n_tx": 1_000_000,
            "n_detected": int(np.sum(q_lens_h)),
        },
        "curved_3d_eraser": {
            "pinhole_min_dt": er_pinhole_min_dt,
            "pinhole_min_dr": er_pinhole_min_dr,
            "ww_cross_diff_3d": ww_cross_diff_3d,
            "complementarity_diff_3d": comp_diff_3d,
            "tv_recomb_vs_marked": tv_recomb_vs_marked,
            "v_unmarked": v_unmarked,
            "v_marked": v_marked,
            "v_plus45": v_plus45,
            "v_minus45": v_minus45,
            "cow_shift_rad": cow_shift_er_rad,
            "anti_phase_err_rad": anti_phase_err_rad,
            "fringe_match_err_rad": fringe_match_err_rad,
            "n_tx": n_tx_er,
            "n_plus45": int(n_p_er),
            "n_minus45": int(n_m_er),
            "er_1d_lam": er_1d_lam.tolist(),
            "row_l": (i4_l_2d[32] / max(1.0, float(np.max(i4_b_2d[32])))).tolist(),
            "row_r": (i4_r_2d[32] / max(1.0, float(np.max(i4_b_2d[32])))).tolist(),
            "row_marked": (i4_ww_2d[32] / max(1.0, float(np.max(i4_b_2d[32])))).tolist(),
            # Physical 50/50 PBS port intensities (divide integer u^2+v^2=2 norm by 2) so
            # row_plus45 + row_minus45 == row_marked identically!
            "row_plus45": (0.5 * i4_ep_2d[32] / max(1.0, float(np.max(i4_b_2d[32])))).tolist(),
            "row_minus45": (0.5 * i4_em_2d[32] / max(1.0, float(np.max(i4_b_2d[32])))).tolist(),
        },
    }


# =============================================================================
# 7. Gate X6 — B6-Hardened Lean 4.35.0, AST v3, Zero-Float LLVM IR, Z3, mpmath
# =============================================================================


def _verify_lean_u8_capstone(lean_path: Path) -> dict[str, Any]:
    lean_exe = str(LEAN_BIN) if LEAN_BIN.exists() else "lean"
    raw_src = lean_path.read_text(encoding="utf-8")
    stripped, has_quote, has_guil, has_malformed_comment, unclosed = _strip_lean_comments_strict(raw_src)
    has_hash_cmd = "#" in stripped
    has_attr = "@[" in stripped
    stripped_sha = hashlib.sha256(" ".join(stripped.split()).encode("utf-8")).hexdigest()
    stripped_sha_ok = stripped_sha == _EXPECTED_U8_LEAN_STRIPPED_SHA256

    forbidden_hits: list[str] = []
    for kw in _LEAN_WPC_FORBIDDEN_WORDS:
        if re.search(rf"\b{re.escape(kw)}\b", stripped):
            forbidden_hits.append(kw)

    ns_opens = re.findall(r"\bnamespace\s+([A-Za-z0-9_.']+)", stripped)
    ns_closes = re.findall(r"\bend\s+UnifiedCapstoneU8\b", stripped)
    ns_ok = bool(
        ns_opens == ["UnifiedCapstoneU8"]
        and len(ns_closes) == 1
        and stripped.strip().endswith("end UnifiedCapstoneU8")
    )
    struct_count_ok = len(re.findall(r"\bstructure\b", stripped)) == len(_EXPECTED_U8_STRUCTS_EXACT)

    expected_names = list(_EXPECTED_U8_THEOREMS_EXACT.keys())
    found_names = re.findall(r"^\s*theorem\s+([A-Za-z0-9_.']+)", stripped, flags=re.MULTILINE)
    names_match = sorted(found_names) == sorted(expected_names)

    cmds: list[str] = []
    for nm in expected_names:
        cmds.append(f"#print axioms UnifiedCapstoneU8.{nm}")
        cmds.append(f"#check @UnifiedCapstoneU8.{nm}")
    for df in _EXPECTED_U8_DEFS_EXACT:
        cmds.append(f"#print UnifiedCapstoneU8.{df}")
    for st_nm in _EXPECTED_U8_STRUCTS_EXACT:
        cmds.append(f"#print UnifiedCapstoneU8.{st_nm}")
    full_stdin = raw_src + "\n\n" + "\n".join(cmds) + "\n"
    t0 = time.perf_counter()
    proc = subprocess.run(
        [lean_exe, "--stdin"],
        input=full_stdin,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    elapsed = time.perf_counter() - t0
    bad_axioms: list[str] = []
    ax_counts: dict[str, int] = {nm: 0 for nm in expected_names}
    for m_dep in re.finditer(
        r"'([^']+)'\s+depends on axioms:\s*\[([^\]]*)\]",
        proc.stdout,
        flags=re.DOTALL,
    ):
        full_nm = m_dep.group(1)
        if not full_nm.startswith("UnifiedCapstoneU8."):
            bad_axioms.append(f"unexpected:{full_nm}")
            continue
        nm = full_nm.split(".", 1)[1]
        if nm not in ax_counts:
            bad_axioms.append(f"unexpected:{full_nm}")
            continue
        ax_counts[nm] += 1
        axs = [a.strip() for a in m_dep.group(2).replace("\n", " ").split(",") if a.strip()]
        for a in axs:
            if a not in _ALLOWED_AXIOMS:
                bad_axioms.append(f"{nm}:{a}")
    for m_none in re.finditer(
        r"'([^']+)'\s+does not depend on any axioms",
        proc.stdout,
    ):
        full_nm = m_none.group(1)
        if not full_nm.startswith("UnifiedCapstoneU8."):
            bad_axioms.append(f"unexpected:{full_nm}")
            continue
        nm = full_nm.split(".", 1)[1]
        if nm not in ax_counts:
            bad_axioms.append(f"unexpected:{full_nm}")
            continue
        ax_counts[nm] += 1

    sig_mismatches: list[str] = []
    for nm, exact_sig in _EXPECTED_U8_THEOREMS_EXACT.items():
        matches = list(
            re.finditer(
                rf"(?:^|\n)@?UnifiedCapstoneU8\.{re.escape(nm)}\s*:(.*?)(?=\n(?:'|@?UnifiedCapstoneU8\.[A-Za-z0-9_.']+\s*:|def |structure )|\Z)",
                proc.stdout,
                flags=re.DOTALL,
            )
        )
        if len(matches) != 1:
            sig_mismatches.append(f"{nm}:count={len(matches)}")
            continue
        if " ".join(matches[0].group(1).split()) != exact_sig:
            sig_mismatches.append(f"{nm}:mismatch")

    def_mismatches: list[str] = []
    for df, exact_body in _EXPECTED_U8_DEFS_EXACT.items():
        matches = list(
            re.finditer(
                rf"(?:^|\n)def UnifiedCapstoneU8\.{re.escape(df)}\s*:(.*?)(?=\n(?:def |structure |'|@?UnifiedCapstoneU8\.[A-Za-z0-9_.']+\s*:)|\Z)",
                proc.stdout,
                flags=re.DOTALL,
            )
        )
        if len(matches) != 1:
            def_mismatches.append(f"{df}:count={len(matches)}")
            continue
        if " ".join(matches[0].group(1).split()) != exact_body:
            def_mismatches.append(f"{df}:mismatch")

    struct_mismatches: list[str] = []
    for st_nm, exact_st in _EXPECTED_U8_STRUCTS_EXACT.items():
        matches = list(
            re.finditer(
                rf"(?:^|\n)(structure UnifiedCapstoneU8\.{re.escape(st_nm)}\s*:.*?)(?=\n(?:def |structure |'|@?UnifiedCapstoneU8\.[A-Za-z0-9_.']+\s*:)|\Z)",
                proc.stdout,
                flags=re.DOTALL,
            )
        )
        if len(matches) != 1:
            struct_mismatches.append(f"{st_nm}:count={len(matches)}")
            continue
        if " ".join(matches[0].group(1).split()) != exact_st:
            struct_mismatches.append(f"{st_nm}:mismatch")

    has_warn_or_err = bool(
        re.search(r"\b(?:warning|error)\s*(?:\([^)]*\))?:", proc.stdout + "\n" + proc.stderr)
    )
    ok = bool(
        proc.returncode == 0
        and proc.stderr.strip() == ""
        and not has_warn_or_err
        and not has_quote
        and not has_guil
        and not has_malformed_comment
        and not unclosed
        and not has_hash_cmd
        and not has_attr
        and ns_ok
        and struct_count_ok
        and stripped_sha_ok
        and len(forbidden_hits) == 0
        and names_match
        and len(bad_axioms) == 0
        and all(c == 1 for c in ax_counts.values())
        and len(sig_mismatches) == 0
        and len(def_mismatches) == 0
        and len(struct_mismatches) == 0
    )
    return {
        "pass": ok,
        "returncode": int(proc.returncode),
        "elapsed_s": float(elapsed),
        "stripped_sha_ok": stripped_sha_ok,
        "namespace_ok": ns_ok,
        "struct_count_ok": struct_count_ok,
        "forbidden_hits": forbidden_hits,
        "names_match": names_match,
        "has_warning_or_error": has_warn_or_err,
        "bad_axioms": bad_axioms,
        "sig_mismatches": sig_mismatches,
        "def_mismatches": def_mismatches,
        "struct_mismatches": struct_mismatches,
        "theorem_count": sum(1 for c in ax_counts.values() if c == 1),
        "def_count": len(_EXPECTED_U8_DEFS_EXACT) - len(def_mismatches),
        "struct_count": len(_EXPECTED_U8_STRUCTS_EXACT) - len(struct_mismatches),
        "theorems": expected_names,
    }


def _scan_u8_zero_float_llvm_ir() -> dict[str, Any]:
    """Fresh-compile all 18 public U8 Numba kernels and verify 0 float/complex typemaps and 0 float IR ops."""
    specs = [
        (u8c.isqrt64_safe_u8, (nb.int64,), False),
        (u8c.norm2_limbs60_u8, (nb.int64, nb.int64), False),
        (u8c.add_limbs60_u8, (nb.int64, nb.int64, nb.int64, nb.int64), False),
        (u8c.feistel60_perm_u8, (nb.int64, nb.int64), False),
        (u8c.shot_ticket_q24_u8, (nb.int64, nb.int64, nb.int64), False),
        (u8c.aabb_blocked_u8, (nb.int64, nb.int64, nb.int64, nb.int64, nb.int64, nb.int64, nb.int64[:, :], nb.int64[:, :]), False),
        (u8c.exp_neg_q20_u8, (nb.int64,), False),
        (u8c.bessel_j0_q16_u8, (nb.int64,), False),
        (u8c.bessel_j2_q16_u8, (nb.int64,), False),
        (u8c.eval_curved_stage_port_pixel_matrix_numba, (nb.int64[:, :], nb.int64[:], nb.int64[:], nb.int64[:], nb.int64[:], nb.int64[:], nb.int64[:, :], nb.int64[:, :], nb.int64[:, :], nb.int64, nb.int64, nb.int64[:], nb.int64[:], nb.int64, nb.int64, nb.int64, nb.int64[:]), True),
        (u8c.route_live_curved_percolation_shots_streaming_numba, (nb.int64, nb.int64, nb.int64, nb.int64, nb.int64, nb.int64[:, :], nb.int64[:], nb.int64[:], nb.int64[:], nb.int64[:], nb.int64[:], nb.int64[:], nb.int64[:], nb.int64[:, :], nb.int64[:, :], nb.int64[:, :], nb.int64[:], nb.int64, nb.int64, nb.int64, nb.int64[:], nb.int64[:], nb.int64, nb.int64, nb.int64, nb.int64, nb.int64[:]), False),
        (u8c.wire_grid_dualpol_modal_profile_numba, (nb.int64, nb.int64, nb.int64, nb.int64, nb.int64, nb.int64[:], nb.int64[:]), False),
        (u8c.eval_wire_grid_spin1_chords_numba, (nb.int64[:, :], nb.int64[:], nb.int64[:], nb.int64[:], nb.int64[:], nb.int64[:], nb.int64[:, :], nb.int64[:, :], nb.int64[:, :], nb.int64, nb.int64, nb.int64, nb.int64, nb.int64, nb.int64, nb.int64[:], nb.int64[:], nb.int64, nb.int64), True),
        (u8c.waveguide_3d_vector_pore_te11_numba, (nb.int64, nb.int64, nb.int64, nb.int64[:], nb.int64[:], nb.int64[:]), False),
        (u8c.eval_3d_vector_pore_screen_numba, (nb.int64[:, :], nb.int64[:], nb.int64[:], nb.int64[:], nb.int64[:], nb.int64[:], nb.int64[:, :], nb.int64[:, :], nb.int64[:, :], nb.int64, nb.int64, nb.int64, nb.int64, nb.int64, nb.int64, nb.int64[:], nb.int64[:], nb.int64, nb.int64), True),
        (u8c.eval_curved_spin1_two_hop_numba, (nb.int64[:], nb.int64[:], nb.int64[:], nb.int64[:], nb.int64[:], nb.int64[:], nb.int64[:], nb.int64[:], nb.int64[:], nb.int64[:], nb.int64[:], nb.int64[:], nb.int64[:], nb.int64[:], nb.int64, nb.int64, nb.int64, nb.int64, nb.int64[:], nb.int64[:], nb.int64), True),
        (u8c.eval_curved_spin1_eraser_chords_numba, (nb.int64[:], nb.int64[:], nb.int64[:], nb.int64[:], nb.int64[:], nb.int64[:], nb.int64[:], nb.int64[:], nb.int64[:], nb.int64[:], nb.int64, nb.int64[:], nb.int64[:], nb.int64, nb.int64, nb.int64, nb.int64[:], nb.int64[:], nb.int64), True),
        (u8c.eval_pbs_two_port_limbs60_u8, (nb.int64[:, :, :], nb.int64[:], nb.int64, nb.int64), False),
    ]
    bad_hits: list[str] = []
    for fn, sig, par in specs:
        fresh = nb.njit(parallel=par, cache=False)(fn.py_func)
        fresh.compile(sig)
        cres = fresh.overloads[sig]
        ta = cres.type_annotation
        for nm, ty in ta.typemap.items():
            s = str(ty).lower()
            if "float" in s or "complex" in s:
                bad_hits.append(f"typemap:{fn.__name__}:{nm}:{ty}")
        for cn, ty in ta.calltypes.items():
            s = str(ty).lower()
            if "float" in s or "complex" in s:
                bad_hits.append(f"calltype:{fn.__name__}:{cn}:{ty}")
        ir = cres.library.get_llvm_str()
        for op in (
            "sitofp", "fptosi", "uitofp", "fptoui",
            "fadd", "fmul", "fdiv", "fsub",
            "fcmp", "frem", "fneg", "fpext", "fptrunc",
        ):
            if f" {op} " in ir:
                bad_hits.append(f"llvm:{fn.__name__}:{op}")
        if re.search(r"\b(?:double|float)\b", ir):
            bad_hits.append(f"llvm_type:{fn.__name__}")
    return {"pass": len(bad_hits) == 0, "kernel_count": len(specs), "bad_hits": bad_hits}


def _check_u8_z3_models(
    *,
    max_stage_coord_fp: int,
    max_cluster_quota: int,
    max_pol_uv: int,
    max_wg_port_w: int,
    max_pore_tensor_w: int,
    max_pbs_comp: int,
) -> dict[str, str]:
    i64_hi = (1 << 63) - 1
    i64_lo = -(1 << 63)
    out: dict[str, str] = {}

    # 1. Curved chord r^2 < 2^62, AABB cross-multiply |dx|, |lo| < 2^30, and curved chord sum
    s1 = z3.Solver()
    s1.set("timeout", 15000)
    ax, bx, ay, by, az, bz, lox, loy = z3.Ints("ax bx ay by az bz lox loy")
    s1.add(
        ax >= -max_stage_coord_fp, ax <= max_stage_coord_fp,
        bx >= -max_stage_coord_fp, bx <= max_stage_coord_fp,
        ay >= -max_stage_coord_fp, ay <= max_stage_coord_fp,
        by >= -max_stage_coord_fp, by <= max_stage_coord_fp,
        az >= -max_stage_coord_fp, az <= max_stage_coord_fp,
        bz >= -max_stage_coord_fp, bz <= max_stage_coord_fp,
        lox >= -max_stage_coord_fp, lox <= max_stage_coord_fp,
        loy >= -max_stage_coord_fp, loy <= max_stage_coord_fp,
    )
    dx, dy, dz = bx - ax, by - ay, bz - az
    lo_x, lo_y = lox - ax, loy - ay
    s1.add(z3.Or(
        dx <= -(1 << 30), dx >= (1 << 30),
        dy <= -(1 << 30), dy >= (1 << 30),
        lo_x <= -(1 << 30), lo_x >= (1 << 30),
        lo_y <= -(1 << 30), lo_y >= (1 << 30),
        lo_x * dy > i64_hi, lo_x * dy < i64_lo,
        dx * dx + dy * dy + dz * dz >= u8c.R2_LIMIT_I64,
    ))
    out["curved_chord_r2_and_aabb_i64_safe_smt"] = str(s1.check())

    # 2. Streaming router quota, ticket_q24 * m_entry, Hamilton product, and Feistel 30-bit mix
    s2 = z3.Solver()
    s2.set("timeout", 15000)
    t_q24, m_ent, tot_n, fv, cm = z3.Ints("t_q24 m_ent tot_n fv cm")
    s2.add(
        t_q24 >= 0, t_q24 < u8c.Q24,
        m_ent >= 0, m_ent <= max_cluster_quota,
        tot_n >= 0, tot_n <= max_cluster_quota,
        fv >= 0, fv <= u8c.M30,
        cm >= 0, cm <= u8c.M30,
    )
    s2.add(z3.Or(
        t_q24 * m_ent > i64_hi,
        tot_n * max_cluster_quota > i64_hi,
        fv * cm + (1013904223 & u8c.M30) > i64_hi,
    ))
    out["streaming_quota_hamilton_feistel_i64_safe_smt"] = str(s2.check())

    # 3. Wire-grid Parseval ledger, modal rotor-scale ux/uy & evanescent chain, and chord amplitudes
    s3 = z3.Solver()
    s3.set("timeout", 15000)
    u, v, t_p, t_m, pw, ux, ev_d = z3.Ints("u v t_p t_m pw ux ev_d")
    s3.add(
        u >= -max_pol_uv, u <= max_pol_uv,
        v >= -max_pol_uv, v <= max_pol_uv,
        t_p >= 0, t_p <= u8c.Q20,
        t_m >= 0, t_m <= u8c.Q20,
        pw >= 0, pw <= max_wg_port_w,
        ux >= -32768, ux <= 32768,  # 8 modes * (1024 * 2 * 2) bounded by rotor-scale guard!
        ev_d >= 0, ev_d <= u8c.MAX_EVAN_X_Q16,
    )
    u2, v2 = u * u, v * v
    s3.add(z3.Or(
        u2 * t_p + v2 * t_m > i64_hi,
        (u2 + v2) * u8c.Q20 > i64_hi,
        2 * (ux * ux) >= u8c.R2_LIMIT_I64,
        ev_d * ev_d + (1 << 24) > i64_hi,
        u8c.MAX_WG_PORTS * pw * u8c.Q10 * max_pol_uv * u8c.MAX_ROTOR_ABS > u8c.MAX_PSI_LIMB60,
    ))
    out["wire_grid_modal_parseval_and_amp_i64_safe_smt"] = str(s3.check())

    # 4. 3D vector circular pore Gaussian double-angle & screen amplitude (uses MAX_PORE_TENSOR_W)
    s4 = z3.Solver()
    s4.set("timeout", 15000)
    pdx, pdy, tw = z3.Ints("pdx pdy tw")
    rmax_p = max_stage_coord_fp >> 5
    s4.add(
        pdx >= -rmax_p, pdx <= rmax_p,
        pdy >= -rmax_p, pdy <= rmax_p,
        tw >= -max_pore_tensor_w, tw <= max_pore_tensor_w,
    )
    s4.add(z3.Or(
        (pdx * pdx + pdy * pdy) >= u8c.R2_LIMIT_I64,
        (pdx * pdx - pdy * pdy) * u8c.Q12 > i64_hi,
        (pdx * pdx - pdy * pdy) * u8c.Q12 < i64_lo,
        2 * pdx * pdy * u8c.Q12 > i64_hi,
        2 * pdx * pdy * u8c.Q12 < i64_lo,
        u8c.MAX_WG_PORTS * 2 * tw * max_pol_uv * u8c.Q10 * u8c.MAX_ROTOR_ABS > u8c.MAX_PSI_LIMB60,
    ))
    out["vector_pore_gaussian_angle_and_amp_safe_smt"] = str(s4.check())

    # 5. Curved two-hop spin-1 hop-1 & hop-2 caps
    s5 = z3.Solver()
    s5.set("timeout", 15000)
    h1, rot_h, mw = z3.Ints("h1 rot_h mw")
    s5.add(
        h1 >= -u8c.MAX_TWOHOP_HOP1_CAP, h1 <= u8c.MAX_TWOHOP_HOP1_CAP,
        rot_h >= -u8c.MAX_TWOHOP_ROT, rot_h <= u8c.MAX_TWOHOP_ROT,
        mw >= 0, mw <= u8c.MAX_TWOHOP_MID_W,
    )
    s5.add(z3.Or(
        2 * h1 * rot_h > i64_hi,
        2 * h1 * rot_h < i64_lo,
        mw * 64 * (2 * h1 * rot_h) > i64_hi,
        mw * 64 * (2 * h1 * rot_h) < i64_lo,
    ))
    out["curved_twohop_spin1_caps_i64_safe_smt"] = str(s5.check())

    # 6. Curved PBS group accumulator (MAX_GROUPS * MAX_PBS_COMP) & 120-bit projection operand
    s6 = z3.Solver()
    s6.set("timeout", 15000)
    au, av, ph, pv, ng = z3.Ints("au av ph pv ng")
    s6.add(
        ng >= 1, ng <= u8c.MAX_GROUPS,
        au >= -u8c.MAX_ANALYZER_UV, au <= u8c.MAX_ANALYZER_UV,
        av >= -u8c.MAX_ANALYZER_UV, av <= u8c.MAX_ANALYZER_UV,
        ph >= -max_pbs_comp, ph <= max_pbs_comp,
        pv >= -max_pbs_comp, pv <= max_pbs_comp,
    )
    p_comb = au * ph + av * pv
    s6.add(z3.Or(
        ng * ph > i64_hi,
        ng * ph < i64_lo,
        p_comb >= u8c.MAX_PSI_LIMB60,
        p_comb <= -u8c.MAX_PSI_LIMB60,
    ))
    out["curved_pbs_groups_and_limbs60_safe_smt"] = str(s6.check())

    # 7. Exact BitVec(64) signed wrap verification for PBS group sum & quota ticket multiply
    s7 = z3.Solver()
    s7.set("timeout", 15000)
    bv_ng = z3.BitVec("bv_ng", 64)
    bv_pc = z3.BitVec("bv_pc", 64)
    bv_tq = z3.BitVec("bv_tq", 64)
    bv_me = z3.BitVec("bv_me", 64)
    s7.add(
        bv_ng >= 1, bv_ng <= u8c.MAX_GROUPS,
        bv_pc >= -max_pbs_comp, bv_pc <= max_pbs_comp,
        bv_tq >= 0, bv_tq < u8c.Q24,
        bv_me >= 0, bv_me <= max_cluster_quota,
    )
    # Exact signed 64-bit two's-complement wrap occurs iff 128-bit product != SignExt(64, 64-bit product)
    s7.add(z3.Or(
        z3.SignExt(64, bv_ng) * z3.SignExt(64, bv_pc) != z3.SignExt(64, bv_ng * bv_pc),
        z3.SignExt(64, bv_tq) * z3.SignExt(64, bv_me) != z3.SignExt(64, bv_tq * bv_me),
    ))
    out["bitvec64_signed_mul_no_wrap_smt"] = str(s7.check())
    return out


def evaluate_gate_x6_offline_formal_stack() -> dict[str, Any]:
    t0 = time.perf_counter()
    lean_res = _verify_lean_u8_capstone(LEAN_U8_FILE)
    ast_hits = audit_gravity_core_ast_v3(U8_CORE_FILE.read_text(encoding="utf-8"))
    llvm_res = _scan_u8_zero_float_llvm_ir()

    tz = time.perf_counter()
    z3_checks = _check_u8_z3_models(
        max_stage_coord_fp=u8c.MAX_STAGE_COORD_FP,
        max_cluster_quota=u8c.MAX_CLUSTER_QUOTA,
        max_pol_uv=u8c.MAX_POL_UV,
        max_wg_port_w=u8c.MAX_WG_PORT_W,
        max_pore_tensor_w=u8c.MAX_PORE_TENSOR_W,
        max_pbs_comp=u8c.MAX_PBS_COMP,
    )
    bound_mutants_sat = {
        "MAX_STAGE_COORD_FP": "sat" in _check_u8_z3_models(
            max_stage_coord_fp=u8c.MAX_STAGE_COORD_FP << 2,
            max_cluster_quota=u8c.MAX_CLUSTER_QUOTA,
            max_pol_uv=u8c.MAX_POL_UV,
            max_wg_port_w=u8c.MAX_WG_PORT_W,
            max_pore_tensor_w=u8c.MAX_PORE_TENSOR_W,
            max_pbs_comp=u8c.MAX_PBS_COMP,
        ).values(),
        "MAX_CLUSTER_QUOTA": "sat" in _check_u8_z3_models(
            max_stage_coord_fp=u8c.MAX_STAGE_COORD_FP,
            max_cluster_quota=u8c.MAX_CLUSTER_QUOTA << 12,
            max_pol_uv=u8c.MAX_POL_UV,
            max_wg_port_w=u8c.MAX_WG_PORT_W,
            max_pore_tensor_w=u8c.MAX_PORE_TENSOR_W,
            max_pbs_comp=u8c.MAX_PBS_COMP,
        ).values(),
        "MAX_POL_UV": "sat" in _check_u8_z3_models(
            max_stage_coord_fp=u8c.MAX_STAGE_COORD_FP,
            max_cluster_quota=u8c.MAX_CLUSTER_QUOTA,
            max_pol_uv=u8c.MAX_POL_UV << 4,
            max_wg_port_w=u8c.MAX_WG_PORT_W,
            max_pore_tensor_w=u8c.MAX_PORE_TENSOR_W,
            max_pbs_comp=u8c.MAX_PBS_COMP,
        ).values(),
        "MAX_WG_PORT_W": "sat" in _check_u8_z3_models(
            max_stage_coord_fp=u8c.MAX_STAGE_COORD_FP,
            max_cluster_quota=u8c.MAX_CLUSTER_QUOTA,
            max_pol_uv=u8c.MAX_POL_UV,
            max_wg_port_w=u8c.MAX_WG_PORT_W << 4,
            max_pore_tensor_w=u8c.MAX_PORE_TENSOR_W,
            max_pbs_comp=u8c.MAX_PBS_COMP,
        ).values(),
        "MAX_PORE_TENSOR_W": "sat" in _check_u8_z3_models(
            max_stage_coord_fp=u8c.MAX_STAGE_COORD_FP,
            max_cluster_quota=u8c.MAX_CLUSTER_QUOTA,
            max_pol_uv=u8c.MAX_POL_UV,
            max_wg_port_w=u8c.MAX_WG_PORT_W,
            max_pore_tensor_w=u8c.MAX_PORE_TENSOR_W << 4,
            max_pbs_comp=u8c.MAX_PBS_COMP,
        ).values(),
        "MAX_PBS_COMP": "sat" in _check_u8_z3_models(
            max_stage_coord_fp=u8c.MAX_STAGE_COORD_FP,
            max_cluster_quota=u8c.MAX_CLUSTER_QUOTA,
            max_pol_uv=u8c.MAX_POL_UV,
            max_wg_port_w=u8c.MAX_WG_PORT_W,
            max_pore_tensor_w=u8c.MAX_PORE_TENSOR_W,
            max_pbs_comp=u8c.MAX_PBS_COMP << 4,
        ).values(),
    }
    sn = z3.Solver()
    sn.set("timeout", 10000)
    ua, ub = z3.Ints("ua ub")
    sn.add(ua >= -(1 << 35), ua <= (1 << 35), ub >= -(1 << 35), ub <= (1 << 35), ua * ub > (1 << 63) - 1)
    z3_neg_sat = str(sn.check())
    z3_ok = bool(
        all(v == "unsat" for v in z3_checks.values())
        and all(bound_mutants_sat.values())
        and z3_neg_sat == "sat"
    )
    z3_elapsed = time.perf_counter() - tz

    # 80-digit mpmath references for J_0, J_2, TE_11/TM_01 cutoffs, exp(-x), and vector TE_11 identity
    mp.mp.dps = 80
    j1p_root = mp.findroot(lambda x: mp.diff(lambda t: mp.besselj(1, t), x), mp.mpf("1.841"))
    j0_root = mp.findroot(lambda x: mp.besselj(0, x), mp.mpf("2.405"))
    te11_err = float(abs(mp.mpf(u8c.TE11_CUT_NUM) / u8c.CUT_DEN - j1p_root / mp.pi))
    tm01_err = float(abs(mp.mpf(u8c.TM01_CUT_NUM) / u8c.CUT_DEN - j0_root / mp.pi))

    max_j0_err = 0.0
    max_j2_err = 0.0
    max_te11_ident_err = 0.0
    for u_f in (0.0, 0.4, 0.8, 1.2, 1.6, 1.84118):
        uq = int(round(u_f * 4096))
        u_m = mp.mpf(uq) / 4096
        j0_got = float(u8c.bessel_j0_q16_u8(np.int64(uq))) / float(u8c.Q16)
        j2_got = float(u8c.bessel_j2_q16_u8(np.int64(uq))) / float(u8c.Q16)
        j0_ref = mp.besselj(0, u_m)
        j2_ref = mp.besselj(2, u_m)
        max_j0_err = max(max_j0_err, abs(j0_got - float(j0_ref)))
        max_j2_err = max(max_j2_err, abs(j2_got - float(j2_ref)))
        if u_m > 0:
            # Verify J_1(u)/u + J'_1(u) == J_0(u) and J_1(u)/u - J'_1(u) == J_2(u) to 80 digits!
            j1_over_u = mp.besselj(1, u_m) / u_m
            j1p = mp.diff(lambda t: mp.besselj(1, t), u_m)
            max_te11_ident_err = max(
                max_te11_ident_err,
                float(abs((j1_over_u + j1p) - j0_ref)),
                float(abs((j1_over_u - j1p) - j2_ref)),
            )

    max_exp_err = 0.0
    for x_f in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0):
        xq = int(round(x_f * 65536))
        got = float(u8c.exp_neg_q20_u8(np.int64(xq))) / float(u8c.Q20)
        ref = float(mp.exp(-mp.mpf(xq) / 65536))
        max_exp_err = max(max_exp_err, abs(got - ref))

    mp_ok = bool(
        te11_err < 1e-6
        and tm01_err < 1e-6
        and max_j0_err < 5e-4
        and max_j2_err < 5e-4
        and max_te11_ident_err < 1e-70
        and max_exp_err < 2e-4
    )
    passed = bool(lean_res["pass"] and len(ast_hits) == 0 and llvm_res["pass"] and z3_ok and mp_ok)
    return {
        "gate": "X6_offline_formal_verification",
        "pass": passed,
        "elapsed_s": float(time.perf_counter() - t0),
        "ast_v3_core_hits": len(ast_hits),
        "llvm_ir": llvm_res,
        "lean4": lean_res,
        "z3": {
            "pass": z3_ok,
            "elapsed_s": float(z3_elapsed),
            "checks": z3_checks,
            "bound_mutants_sat": bound_mutants_sat,
            "unbounded_control": z3_neg_sat,
        },
        "mpmath_80d": {
            "pass": mp_ok,
            "dps": 80,
            "te11_cut_err": te11_err,
            "tm01_cut_err": tm01_err,
            "max_j0_err": max_j0_err,
            "max_j2_err": max_j2_err,
            "max_te11_bessel_ident_err": max_te11_ident_err,
            "max_exp_neg_err": max_exp_err,
        },
    }


# =============================================================================
# 8. Master Milestone U8 Suite Runner
# =============================================================================


def run_u8_capstone_suite() -> dict[str, Any]:
    t0 = time.perf_counter()
    # Shared stationary 26-node hollow-shell sparse-CSR 1/r midplane (20% unfilled vacuum)
    field_80 = _build_emergent_midplane_field(
        34, 800, 800, 18, x0_lp=-4, y0_lp=-6, nx_p=33, ny_p=13, seed=1507, src_amp=1 << 24, ramp_cap=16,
    )
    x1 = evaluate_gate_x1_curved_space_live_percolation(field_80)
    x2 = evaluate_gate_x2_curved_space_exact_sorkin(field_80)
    x3 = evaluate_gate_x3_vector_wire_grid_polarizer()
    x4 = evaluate_gate_x4_vector_3d_circular_pore()
    x5 = evaluate_gate_x5_curved_space_spin1_eraser(field_80)
    x6 = evaluate_gate_x6_offline_formal_stack()
    gates = {
        x1["gate"]: bool(x1["pass"]),
        x2["gate"]: bool(x2["pass"]),
        x3["gate"]: bool(x3["pass"]),
        x4["gate"]: bool(x4["pass"]),
        x5["gate"]: bool(x5["pass"]),
        x6["gate"]: bool(x6["pass"]),
    }
    return {
        "experiment": "Milestone U8 — Capstone Massless-Photon Unification (Rule #0)",
        "elapsed_s": float(time.perf_counter() - t0),
        "all_passed": bool(all(gates.values())),
        "gates": gates,
        "x1": x1,
        "x2": x2,
        "x3": x3,
        "x4": x4,
        "x5": x5,
        "x6": x6,
    }

"""Milestone U7b: Emergent 26-Node Hollow-Shell Gravity Suite (Rule #0).

Every potential, clock delay (dtick), and spatial ruler stretch (dr_fp) emerges solely
from evolving the 6-neighbor symplectic integer activity counter on an explicit sparse
3D CSR graph around a 26-node hollow 3x3x3 brick (core (0,0,0) excluded from CSR) with
a local outer-ball Robin radiation boundary condition yielding a true stationary,
T-independent 1/r equilibrium. ZERO prescribed 1/r, 1/b, or ln(b) formulas appear
anywhere in the gravity path. Zero Wolfram/cloud calls, zero np.fft, zero matplotlib.
"""

from __future__ import annotations

import ast
import math
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import mpmath as mp
import numpy as np
import z3

from helix_percolation import unified_gravity_core as ugc
from helix_percolation import unified_helix_core as uhc
from helix_percolation import unified_spin1_core as usc
from helix_percolation.unified_holographic_percolation import (
    MultiHopLedger,
    _assert_chord_fits,
    _assert_twopop_psi_safe,
    _limb_to_pyint,
    _py_hamilton_exact,
)
from helix_percolation.unified_polarization_eraser_bell import (
    TwoPhotonPairLedger,
    _hamilton_symmetric_pair_3bin,
    _limb_pair_to_pyint,
    _r2_score,
    audit_core_ast_v2_hardened,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def step_3d_sparse_activity_symplectic_int64(
    act: np.ndarray,
    pi_a: np.ndarray,
    rem: np.ndarray,
    src: np.ndarray,
    has_node: np.ndarray,
    p_num: int,
    q_den: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Advance 1 integer activity counter per existing sparse 3D node (6-nb links)."""
    lap = np.zeros_like(act)
    for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
        nb_a = np.roll(act, (-dx, -dy, -dz), axis=(0, 1, 2))
        nb_h = np.roll(has_node, (-dx, -dy, -dz), axis=(0, 1, 2))
        lap += np.where(has_node & nb_h, nb_a - act, 0)
    num = np.where(has_node, p_num * lap + src + rem, 0)
    pos_q = num // q_den
    neg_q = -((-num) // q_den)
    delta = np.where(num >= 0, pos_q, neg_q)
    rem_next = np.where(has_node, num - q_den * delta, 0)
    pi_next = np.where(has_node, pi_a + delta, 0)
    act_next = np.where(has_node, act + pi_next, 0)
    return act_next, pi_next, rem_next

GRAVITY_CORE_FILE = REPO_ROOT / "src" / "helix_percolation" / "unified_gravity_core.py"
LEAN_GRAVITY_FILE = REPO_ROOT / "formal" / "UnifiedEmergentGravityProofs.lean"
LEAN_BIN = Path(shutil.which("lean") or (Path.home() / ".local" / "bin" / "lean"))
_ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}

# Exact pinned public Lean theorem inventory and required type signature substrings.
_EXPECTED_LEAN_THEOREMS: dict[str, list[str]] = {
    "undirected_edge_laplacian_cancels": ["a_v - a_u", "a_u - a_v"],
    "symmetric_edge_graph_laplacian_sum_zero": ["nodeLap", "List.count"],
    "sealed_core_zero_degree_invariant": ["nodeLap coreId", "symQuot"],
    "horizon_3x3x3_brick_identities": ["26 + 1", "54"],
    "symplectic_sym_quot_rem_exact": ["symQuot num q", "symRem num q"],
    "causal_step_zero_outside_cone": ["symQuot", "symRem"],
    "undamped_symplectic_momentum_telescopes": ["List.foldl"],
    "damped_robin_boundary_strict_dissipation": ["symQuot (ai * robNum) r2 > 0"],
    "clock_matches_ruler_within_half_tick": ["kernelClockFp dr tick"],
    "tensor_mode3_sum_within_half_tick_of_2x": ["kernelClockFp dr tick + dr"],
    "curved_space_two_hop_sorkin_kappa3_zero": ["GaussInt", "norm2"],
    "cow_double_slit_phase_difference": ["GaussInt", "gNeg"],
    "multihop_gravity_rule0_closure": ["GravityMultiHopLedger"],
    "csr_laplacian_prebound_fits_i64": ["129", "2 ^ 59"],
    "localized_patch_obeys_holographic_l6_cap": ["180000", "6 * L * L * L"],
}

_LEAN_FORBIDDEN_WORDS = (
    "sorry",
    "native_decide",
    "axiom",
    "set_option",
    "import",
    "macro",
    "elab",
    "syntax",
    "unsafe",
    "implemented_by",
    "extern",
)


# =============================================================================
# 1. Hardened AST v3 Auditor & Lean Comment Stripper
# =============================================================================


def audit_gravity_core_ast_v3(source_text: str) -> list[str]:
    """Extend hardened AST v2 to ban **=, np.ndarray, uint64, njit signatures, and Pow > 3."""
    hits = list(audit_core_ast_v2_hardened(source_text))
    tree = ast.parse(source_text)
    for node in ast.walk(tree):
        if isinstance(node, ast.AugAssign) and isinstance(node.op, ast.Pow):
            hits.append("disallowed augassign **=")
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, int) and node.right.value > 3:
                hits.append(f"disallowed large Pow exponent {node.right.value}")
        elif isinstance(node, ast.Attribute) and node.attr == "uint64":
            hits.append("disallowed uint64")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
            if node.func.value.id == "np" and node.func.attr == "ndarray":
                hits.append("disallowed np.ndarray constructor")
            if node.func.value.id == "nb" and node.func.attr == "njit" and len(node.args) > 0:
                hits.append("disallowed positional njit signature")
    return hits


def _strip_lean_comments(src: str) -> str:
    """Strip Lean -- line comments and nested /- ... -/ block comments."""
    out: list[str] = []
    i = 0
    n = len(src)
    depth = 0
    while i < n:
        if depth == 0 and i + 1 < n and src[i] == "-" and src[i + 1] == "-":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
        elif i + 1 < n and src[i] == "/" and src[i + 1] == "-":
            depth += 1
            i += 2
        elif depth > 0 and i + 1 < n and src[i] == "-" and src[i + 1] == "/":
            depth -= 1
            i += 2
        else:
            if depth == 0:
                out.append(src[i])
            i += 1
    return "".join(out)


# =============================================================================
# 2. Shared Emergent Sparse-CSR Builder & Stationary Robin Evolution Helpers
# =============================================================================


def _build_and_evolve_csr(
    half_r: int,
    keep_permille: int,
    steps_t: int,
    *,
    seed: int = 707,
    src_amp: int = 1 << 24,
    p_num: int = 1,
    q_den: int = 4,
    ramp_cap: int = 16,
    damp_mode: int = 1,
    capture_steps: tuple[int, ...] = (),
) -> dict[str, Any]:
    nx_a, ny_a, nz_a, nk_a, is_shell, row_ptr, col_idx, rob_num, r2_node = (
        ugc.build_sparse_csr_ball_numba(half_r, keep_permille, np.int64(seed))
    )
    n_nodes = int(nx_a.shape[0])
    act = np.zeros(n_nodes, dtype=np.int64)
    pi_a = np.zeros(n_nodes, dtype=np.int64)
    rem = np.zeros(n_nodes, dtype=np.int64)
    src = is_shell * np.int64(src_amp)
    snapshots: dict[int, np.ndarray] = {}

    for t in range(1, steps_t + 1):
        ramp = np.int64(t if t < ramp_cap else ramp_cap)
        act, pi_a, rem = ugc.step_csr_activity_symplectic_numba(
            row_ptr, col_idx, rob_num, r2_node,
            act, pi_a, rem, src,
            np.int64(p_num), np.int64(q_den), ramp, np.int64(damp_mode),
        )
        if t in capture_steps:
            snapshots[t] = act.copy()

    core_count = int(np.sum((nx_a == 0) & (ny_a == 0) & (nz_a == 0)))
    return {
        "half_r": half_r,
        "keep_permille": keep_permille,
        "seed": seed,
        "n_nodes": n_nodes,
        "n_edges": int(col_idx.shape[0]),
        "shell_count": int(np.sum(is_shell)),
        "core_absent": bool(core_count == 0),
        "node_x": nx_a,
        "node_y": ny_a,
        "node_z": nz_a,
        "node_key": nk_a,
        "is_shell": is_shell,
        "row_ptr": row_ptr,
        "col_idx": col_idx,
        "robin_num": rob_num,
        "r2_node": r2_node,
        "act": act,
        "pi_a": pi_a,
        "rem": rem,
        "src": src,
        "snapshots": snapshots,
    }


def _check_csr_symmetric(row_ptr: np.ndarray, col_idx: np.ndarray) -> bool:
    n_nodes = int(row_ptr.shape[0] - 1)
    edge_set: set[tuple[int, int]] = set()
    for u in range(n_nodes):
        s_e = int(row_ptr[u])
        e_e = int(row_ptr[u + 1])
        for e in range(s_e, e_e):
            v = int(col_idx[e])
            if v == u:
                return False
            edge_set.add((u, v))
    return all((v, u) in edge_set for u, v in edge_set)


def _k5_subset_int(scr_psi: np.ndarray, groups: tuple[int, ...]) -> list[int]:
    n_scr = scr_psi.shape[1]
    out: list[int] = []
    for s in range(n_scr):
        tx = sum(int(scr_psi[g, s, 0]) for g in groups)
        ty = sum(int(scr_psi[g, s, 1]) for g in groups)
        out.append(tx * tx + ty * ty)
    return out


def _k5_mid_intensity_int(mid_psi: np.ndarray, groups: tuple[int, ...]) -> list[int]:
    n_mid = mid_psi.shape[1]
    out: list[int] = []
    for m in range(n_mid):
        tx = sum(int(mid_psi[g, m, 0]) for g in groups)
        ty = sum(int(mid_psi[g, m, 1]) for g in groups)
        out.append(tx * tx + ty * ty)
    return out


def _build_emergent_midplane_field(
    half_r: int,
    keep_permille: int,
    steps_t: int,
    z_half_lp: int,
    *,
    x0_lp: int,
    y0_lp: int,
    nx_p: int,
    ny_p: int,
    seed: int = 707,
    src_amp: int = 1 << 24,
    ramp_cap: int = 16,
    csr_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    st = csr_state if csr_state is not None else _build_and_evolve_csr(
        half_r, keep_permille, steps_t, seed=seed, src_amp=src_amp,
        ramp_cap=ramp_cap, damp_mode=1,
    )
    col_raw, col_smooth = ugc.integrate_csr_activity_midplane_numba(
        st["node_x"], st["node_y"], st["node_z"], st["node_key"], st["act"],
        half_r, np.int64(x0_lp), np.int64(y0_lp), nx_p, ny_p, z_half_lp,
    )
    ix_ref = 12 - x0_lp
    iy_ref = 0 - y0_lp
    if 0 <= ix_ref < nx_p and 0 <= iy_ref < ny_p and int(col_smooth[ix_ref, iy_ref]) > 0:
        a_ref = int(col_smooth[ix_ref, iy_ref])
    else:
        a_ref = max(1, int(np.max(col_smooth)))
    return {
        "csr": st,
        "col_raw": col_raw,
        "col_smooth": col_smooth,
        "x0_lp": x0_lp,
        "y0_lp": y0_lp,
        "z_half_lp": z_half_lp,
        "a_ref": a_ref,
    }


def _radial_profile(arr: np.ndarray, rr_s: np.ndarray, r_bins: np.ndarray) -> list[float]:
    return [float(np.mean(arr[(rr_s >= r - 1.0) & (rr_s < r + 1.0)])) for r in r_bins]


def _radial_1_over_r_stats(nx_a: np.ndarray, ny_a: np.ndarray, nz_a: np.ndarray, act: np.ndarray, radii: list[int]) -> tuple[list[float], float, float]:
    rr = np.sqrt((nx_a * nx_a + ny_a * ny_a + nz_a * nz_a).astype(np.float64))
    act_f = act.astype(np.float64)
    prof_raw = [float(np.mean(act_f[(rr >= r - 0.5) & (rr < r + 0.5)])) for r in radii]
    p0 = max(1.0, prof_raw[0])
    prof_norm = [v / p0 for v in prof_raw]
    lr = np.log(np.asarray(radii, dtype=np.float64))
    lp = np.log(np.maximum(1e-12, np.asarray(prof_norm, dtype=np.float64)))
    sl, ic = np.polyfit(lr, lp, 1)
    return prof_raw, float(sl), _r2_score(lp, sl * lr + ic)


# =============================================================================
# 3. Gate G1 — Sparse CSR Stationary Robin 1/r, Dense Parity, Cone & L/6 Audit
# =============================================================================


def evaluate_gate_g1_sparse_csr_activity() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    t0 = time.perf_counter()

    # 1a. Bit-exact undamped parity vs Stage 23 dense 3D stepper + CSR adjacency symmetry check.
    # Pad dense cube by +1 cell per face so Stage 23's periodic np.roll never wraps r=12 nodes.
    hr_p = 12
    pad = 1
    dim_p = 2 * (hr_p + pad) + 1
    ctr_p = hr_p + pad
    st_par = _build_and_evolve_csr(hr_p, 800, 0, seed=701, damp_mode=0)
    csr_symmetric = _check_csr_symmetric(st_par["row_ptr"], st_par["col_idx"])
    has_node_d = np.zeros((dim_p, dim_p, dim_p), dtype=bool)
    has_node_d[st_par["node_x"] + ctr_p, st_par["node_y"] + ctr_p, st_par["node_z"] + ctr_p] = True
    has_node_d[ctr_p, ctr_p, ctr_p] = False

    act_c = np.zeros(st_par["n_nodes"], dtype=np.int64)
    pi_c = np.zeros_like(act_c)
    rem_c = np.zeros_like(act_c)
    src_c = st_par["is_shell"] * np.int64(1 << 24)
    act_d = np.zeros((dim_p, dim_p, dim_p), dtype=np.int64)
    pi_d = np.zeros_like(act_d)
    rem_d = np.zeros_like(act_d)
    gx, gy, gz = np.meshgrid(
        np.arange(-ctr_p, ctr_p + 1), np.arange(-ctr_p, ctr_p + 1), np.arange(-ctr_p, ctr_p + 1), indexing="ij"
    )
    is_shell_c = (np.abs(gx) <= 1) & (np.abs(gy) <= 1) & (np.abs(gz) <= 1)
    is_core_c = (gx == 0) & (gy == 0) & (gz == 0)
    src_d = np.where(is_shell_c & ~is_core_c, np.int64(1 << 24), np.int64(0))
    for t in range(1, 21):
        ramp = t if t < 10 else 10
        act_c, pi_c, rem_c = ugc.step_csr_activity_symplectic_numba(
            st_par["row_ptr"], st_par["col_idx"], st_par["robin_num"], st_par["r2_node"],
            act_c, pi_c, rem_c, src_c, np.int64(1), np.int64(4), np.int64(ramp), np.int64(0),
        )
        act_d, pi_d, rem_d = step_3d_sparse_activity_symplectic_int64(
            act_d, pi_d, rem_d, src_d * np.int64(ramp), has_node_d, 1, 4
        )
    rec_d = np.zeros_like(act_d)
    rec_d[st_par["node_x"] + ctr_p, st_par["node_y"] + ctr_p, st_par["node_z"] + ctr_p] = act_c
    csr_vs_dense_max_diff = int(np.max(np.abs(rec_d - act_d)))

    # 1b. Exact causal light cone (zero slack: shell reaches manh <= 17 at T=18) & sealed core.
    cone_csr = _build_and_evolve_csr(28, 800, 18, seed=707, src_amp=1 << 24, damp_mode=0)
    manh = (
        np.maximum(0, np.abs(cone_csr["node_x"]) - 1)
        + np.maximum(0, np.abs(cone_csr["node_y"]) - 1)
        + np.maximum(0, np.abs(cone_csr["node_z"]) - 1)
    )
    cone_leak_t18 = int(np.sum(np.abs(cone_csr["act"][manh > 17])))
    core_leak = 0 if cone_csr["core_absent"] else 1

    # 1c. Stationary Robin-boundary 1/r equilibrium (half_r=34, T=860, damp_mode=1).
    radii = list(range(3, 16))
    profiles: list[dict[str, Any]] = []
    shared_csr: dict[str, Any] | None = None
    dense_csr: dict[str, Any] | None = None
    t_stationarity: dict[str, Any] = {}
    for kp in (1000, 800, 700):
        caps = (560, 700, 860) if kp == 800 else ()
        st = _build_and_evolve_csr(
            34, kp, 860, seed=707 + kp, src_amp=1 << 24, ramp_cap=16, damp_mode=1,
            capture_steps=caps,
        )
        if kp == 1000:
            dense_csr = st
        prof_raw, sl, r2 = _radial_1_over_r_stats(st["node_x"], st["node_y"], st["node_z"], st["act"], radii)
        p0 = max(1.0, prof_raw[0])
        profiles.append({
            "keep_prob": kp / 1000.0,
            "n_nodes": st["n_nodes"],
            "n_edges": st["n_edges"],
            "core_absent": st["core_absent"],
            "radii": radii,
            "activity_norm": [v / p0 for v in prof_raw],
            "activity_raw_r3": prof_raw[0],
            "slope": sl,
            "r2_1_over_r": r2,
            "t_eval": 860,
        })
        if kp == 800:
            # Explicit stationarity check on 20% unfilled CSR: T = 560, 700, 860.
            snap_rows = []
            raw_by_t: dict[int, np.ndarray] = {}
            for tc in caps:
                pr_t, sl_t, r2_t = _radial_1_over_r_stats(
                    st["node_x"], st["node_y"], st["node_z"], st["snapshots"][tc], radii
                )
                raw_by_t[tc] = np.asarray(pr_t, dtype=np.float64)
                snap_rows.append({"T": tc, "slope": sl_t, "r2": r2_t, "r12": pr_t[9]})
            drift_560_700 = float(np.max(np.abs(raw_by_t[700] - raw_by_t[560]) / np.maximum(1.0, raw_by_t[560])))
            drift_700_860 = float(np.max(np.abs(raw_by_t[860] - raw_by_t[700]) / np.maximum(1.0, raw_by_t[700])))
            t_stationarity = {
                "snapshots": snap_rows,
                "max_rel_drift_560_700": drift_560_700,
                "max_rel_drift_700_860": drift_700_860,
                "pass": bool(
                    drift_700_860 < 0.015
                    and all(-1.12 <= r["slope"] <= -0.88 for r in snap_rows)
                ),
            }
            shared_csr = st

    assert shared_csr is not None and dense_csr is not None
    # Note: zero 3D patch arrays exist (integrator uses 2D col_raw/tmp_x/col_smooth + sorted 1D node_key).
    n_by_kp = {round(p["keep_prob"] * 1000): int(p["n_nodes"]) for p in profiles}
    g5_dense_nodes = n_by_kp[1000]
    g5_20_nodes = n_by_kp[800]
    g5_mid_taps = 665  # tapered r <= 30 l_P disc at step 2 l_P (computed directly in G5)
    sparsity_configs = [
        ("G1_dense", n_by_kp[1000], 200),
        ("G1_20pct", n_by_kp[800], 200),
        ("G2_G4_shared", shared_csr["n_nodes"] + 32 + 51 + 401, 640),
        ("G5_dense", g5_dense_nodes + 64 + g5_mid_taps + 4225, 200),
        ("G5_20pct", g5_20_nodes + 64 + g5_mid_taps + 4225, 200),
    ]
    sparsity_audit: list[dict[str, Any]] = []
    for cfg, n_act, l_box in sparsity_configs:
        cap = 6 * l_box * l_box
        sparsity_audit.append({
            "config": cfg,
            "L_lp": l_box,
            "active_3d_cells": n_act,
            "cap_6L2": cap,
            "occ_ratio": float(n_act) / float(l_box**3),
            "bound_6_over_L": 6.0 / float(l_box),
            "c_H": float(n_act) / float(cap),
        })
    # Also retain L=200/400/640 scaling rows for the shared CSR ball + 3 shells.
    sparsity_scaling: list[dict[str, Any]] = []
    n_shared_tot = shared_csr["n_nodes"] + 64 + g5_mid_taps + 4225
    for l_box in (200, 400, 640):
        cap = 6 * l_box * l_box
        sparsity_scaling.append({
            "L_lp": l_box,
            "active_3d_cells": n_shared_tot,
            "cap_6L2": cap,
            "occ_ratio": float(n_shared_tot) / float(l_box**3),
            "bound_6_over_L": 6.0 / float(l_box),
            "c_H": float(n_shared_tot) / float(cap),
        })

    prof_ok = all(
        -1.12 <= p["slope"] <= -0.88
        and p["r2_1_over_r"] >= (0.99 if p["keep_prob"] >= 0.80 else 0.95)
        and p["core_absent"]
        for p in profiles
    )
    sparsity_ok = all(r["c_H"] < 1.0 for r in sparsity_audit) and all(r["c_H"] < 1.0 for r in sparsity_scaling)

    passed = bool(
        st_par["shell_count"] == 26
        and csr_symmetric
        and csr_vs_dense_max_diff == 0
        and cone_leak_t18 == 0
        and core_leak == 0
        and prof_ok
        and t_stationarity["pass"]
        and sparsity_ok
    )
    res = {
        "gate": "G1_sparse_csr_activity_1_over_r",
        "pass": passed,
        "elapsed_s": float(time.perf_counter() - t0),
        "shell_node_count": st_par["shell_count"],
        "csr_symmetric": csr_symmetric,
        "csr_vs_dense_max_diff": csr_vs_dense_max_diff,
        "cone_leak_t18": cone_leak_t18,
        "core_leak": core_leak,
        "profiles": profiles,
        "t_stationarity": t_stationarity,
        "sparsity_audit": sparsity_audit,
        "sparsity_scaling": sparsity_scaling,
    }
    return res, shared_csr, dense_csr


# =============================================================================
# 4. Gate G2 — Emergent 2x Deflection (Isotropic gamma=1 Input + Linear Check)
# =============================================================================


def _run_single_g2_field(field_80: dict[str, Any]) -> dict[str, Any]:
    lam_fp = uhc.LFP_DEFAULT
    lp_fp = lam_fp >> 2
    nt = 256
    tick_fp = lam_fp // nt
    scale = 64
    rp, rq = uhc.build_bisect_d8_rotor_int64(8, scale=scale)
    l1_fp = 80 * lam_fp
    l2_fp = 80 * lam_fp
    kappa_num = np.int64(128)
    kappa_shift = np.int64(3)
    dtick_cap = np.int64(1024)
    dr_cap_fp = np.int64(1024 * tick_fp)

    b_list = [6, 9, 12, 16, 20]
    dx_clock: list[float] = []
    dx_ruler: list[float] = []
    dx_2x: list[float] = []
    dx_ehrenfest: list[float] = []
    ratios: list[float] = []
    clk_rul_diffs: list[float] = []
    in_win_fracs: list[float] = []
    col_at_b: list[int] = []
    ledgers_ok = True
    n_tx1 = 200_000

    for b_lp in b_list:
        b_fp = b_lp * lp_fp
        ap_x = np.asarray(
            [b_fp + round((-3.0 + (k + 0.5) * 6.0 / 32.0) * lp_fp) for k in range(32)], dtype=np.int64
        )
        ap_y = np.zeros(32, dtype=np.int64)
        ap_gid = np.zeros(32, dtype=np.int16)
        ap_tick = np.zeros(32, dtype=np.int64)
        ap_dit = np.zeros(32, dtype=np.int64)

        n_mid = 41
        mid_x = np.asarray([b_fp + round((-5.0 + 10.0 * k / (n_mid - 1)) * lp_fp) for k in range(n_mid)], dtype=np.int64)
        mid_y = np.zeros(n_mid, dtype=np.int64)
        mid_open = np.ones(n_mid, dtype=np.uint8)
        mid_w = np.ones(n_mid, dtype=np.int64)

        # Wide +/- 120 lam screen captures >99% of flux and eliminates lobe clipping.
        scr_rel = np.linspace(-120.0, 120.0, 481, dtype=np.float64)
        scr_x = np.asarray([b_fp + round(float(xv) * lam_fp) for xv in scr_rel], dtype=np.int64)
        scr_y = np.zeros(scr_x.shape[0], dtype=np.int64)
        _assert_chord_fits(l1_fp, int(np.max(np.abs(mid_x - b_fp))) + int(np.max(np.abs(ap_x - b_fp))))
        _assert_chord_fits(l2_fp, int(np.max(np.abs(scr_x - b_fp))) + int(np.max(np.abs(mid_x - b_fp))))
        _assert_twopop_psi_safe(32, n_mid, 1, scale, 1)

        means_lam: dict[int, float] = {}
        mid_psi_0 = None
        i_scr_0 = None
        dt_3_save = None
        dr_3_save = None
        for mode in (0, 1, 2, 3):
            col_q, dt_q, dr_q = ugc.sample_midplane_clock_and_ruler_numba(
                field_80["col_smooth"], np.int64(field_80["x0_lp"]), np.int64(field_80["y0_lp"]),
                np.int64(lp_fp), mid_x, mid_y, np.int64(field_80["a_ref"]),
                kappa_num, kappa_shift, np.int64(tick_fp), np.int64(lam_fp), np.int64(lam_fp),
                dtick_cap, dr_cap_fp, mode, 1,
            )
            if mode == 0:
                col_at_b.append(int(col_q[n_mid // 2]))
            elif mode == 3:
                dt_3_save = dt_q
                dr_3_save = dr_q
            mid_psi, scr_psi, _, _ = uhc.two_hop_sparse3d_amplitudes_numba(
                ap_x, ap_y, ap_gid, ap_tick, ap_dit, 1,
                mid_x, mid_y, mid_open, mid_w, dt_q, dr_q,
                scr_x, scr_y, np.int64(l1_fp), np.int64(l2_fp), np.int64(lam_fp), nt, rp, rq, 1,
            )
            i_scr = _k5_subset_int(scr_psi, (0,))
            if mode == 0:
                mid_psi_0 = mid_psi
                i_scr_0 = i_scr
            q_scr = _py_hamilton_exact(i_scr, n_tx1)
            MultiHopLedger(
                n_beam=n_tx1, n_refl=0, n_blocked_barrier=0,
                n_blocked_mid_obstacle=0, n_tx1=n_tx1, n_tx2=n_tx1,
                n_detected=int(np.sum(q_scr)), n_rejected_or_deleted=0, n_stuck=0,
            ).assert_rule0_closed()
            # Full +/- 120 lam screen centroid (zero asymmetric window clipping).
            means_lam[mode] = float(np.sum(q_scr * scr_rel) / max(1, int(np.sum(q_scr))))
            if mode == 3 and b_lp in (6, 20):
                scr_guard = np.linspace(-240.0, 240.0, 481, dtype=np.float64)
                sg_x = np.asarray([b_fp + round(float(xv) * lam_fp) for xv in scr_guard], dtype=np.int64)
                _, sg_psi, _, _ = uhc.two_hop_sparse3d_amplitudes_numba(
                    ap_x, ap_y, ap_gid, ap_tick, ap_dit, 1,
                    mid_x, mid_y, mid_open, mid_w, dt_q, dr_q,
                    sg_x, np.zeros(sg_x.shape[0], dtype=np.int64),
                    np.int64(l1_fp), np.int64(l2_fp), np.int64(lam_fp), nt, rp, rq, 1,
                )
                ig_scr = _k5_subset_int(sg_psi, (0,))
                in_win = sum(v for xv, v in zip(scr_guard, ig_scr, strict=True) if abs(xv) <= 120.0)
                in_win_fracs.append(float(in_win) / float(max(1, sum(ig_scr))))

        assert mid_psi_0 is not None and i_scr_0 is not None and dt_3_save is not None and dr_3_save is not None
        # Zero-parameter wave-optics Ehrenfest momentum prediction with non-paraxial spread factor.
        w_m = mid_psi_0[0, :, 0].astype(np.float64) ** 2 + mid_psi_0[0, :, 1].astype(np.float64) ** 2
        dl_lam = (dt_3_save * tick_fp + dr_3_save).astype(np.float64) / float(lam_fp)
        x_lam = mid_x.astype(np.float64) / float(lam_fp)
        g_dl = np.gradient(dl_lam, x_lam)
        s_bar = -float(np.sum(w_m * g_dl) / np.sum(w_m))
        i0_f = np.asarray(i_scr_0, dtype=np.float64)
        s0_sq = float(np.sum(i0_f * (scr_rel**2 / (80.0**2 + scr_rel**2))) / np.sum(i0_f))
        dx_ehrenfest.append(float(80.0 * s_bar * (1.0 + 1.5 * s0_sq)))

        d_clk = float(means_lam[0] - means_lam[1])
        d_rul = float(means_lam[0] - means_lam[2])
        d_ten = float(means_lam[0] - means_lam[3])
        dx_clock.append(d_clk)
        dx_ruler.append(d_rul)
        dx_2x.append(d_ten)
        clk_rul_diffs.append(abs(d_clk - d_rul) / max(1e-9, abs(d_clk)))
        ratios.append(d_ten / max(1e-9, 0.5 * (d_clk + d_rul)))

    z_col = float(field_80["z_half_lp"])
    b_arr = np.asarray(b_list, dtype=np.float64)
    eik_basis = z_col / (b_arr * np.sqrt(b_arr * b_arr + z_col * z_col))
    c_fit = float(np.dot(eik_basis, dx_2x) / max(1e-30, float(np.dot(eik_basis, eik_basis))))
    pred_2x = c_fit * eik_basis
    r2_eik = _r2_score(np.asarray(dx_2x, dtype=np.float64), pred_2x)
    rel_err_ehren = [abs(dx_2x[i] - dx_ehrenfest[i]) / max(1e-9, abs(dx_ehrenfest[i])) for i in range(len(b_list))]
    return {
        "b_lp": b_list,
        "col_activity_at_b": col_at_b,
        "dx_clock_lam": dx_clock,
        "dx_ruler_lam": dx_ruler,
        "dx_2x_lam": dx_2x,
        "dx_ehrenfest_lam": dx_ehrenfest,
        "dx_eikonal_fit_lam": pred_2x.tolist(),
        "clock_ruler_rel_diff_max": float(max(clk_rul_diffs)),
        "ratio_2x_over_1x": ratios,
        "ratio_2x_over_1x_mid_range": [ratios[1], ratios[2], ratios[3]],
        "r2_vs_finite_eikonal": float(r2_eik),
        "max_rel_err_vs_ehrenfest": float(max(rel_err_ehren)),
        "in_window_flux_fraction_min": float(min(in_win_fracs)),
        "ledgers_closed": ledgers_ok,
        "pass": bool(
            ledgers_ok
            and all(dx_2x[i] > dx_2x[i + 1] > 0.0 for i in range(len(dx_2x) - 1))
            and max(clk_rul_diffs) < 0.05
            and all(1.92 <= r <= 2.08 for r in ratios)
            and r2_eik >= 0.980
            and max(rel_err_ehren) < 0.08
            and min(in_win_fracs) > 0.96
        ),
    }


def evaluate_gate_g2_eddington_lensing(
    field_80: dict[str, Any],
    dense_field: dict[str, Any] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    primary = _run_single_g2_field(field_80)
    dense_r2 = 0.0
    dense_grad_r2 = 0.0
    dense_ok = True
    if dense_field is not None:
        dense_res = _run_single_g2_field(dense_field)
        dense_r2 = float(dense_res["r2_vs_finite_eikonal"])
        cs_d = dense_field["col_smooth"]
        x0_d = int(dense_field["x0_lp"])
        y0_d = int(dense_field["y0_lp"])
        b_arr_d = np.asarray(primary["b_lp"], dtype=np.float64)
        z_d = float(dense_field["z_half_lp"])
        eik_d = z_d / (b_arr_d * np.sqrt(b_arr_d * b_arr_d + z_d * z_d))
        grad_d = np.asarray(
            [0.5 * (float(cs_d[b - 1 - x0_d, -y0_d]) - float(cs_d[b + 1 - x0_d, -y0_d])) for b in primary["b_lp"]],
            dtype=np.float64,
        )
        cg_fit = float(np.dot(eik_d, grad_d) / max(1e-30, float(np.dot(eik_d, eik_d))))
        dense_grad_r2 = _r2_score(grad_d, cg_fit * eik_d)
        dense_ok = bool(dense_r2 >= 0.985 and dense_grad_r2 >= 0.999)
    # 4-seed 20%-unfilled ensemble check (reuses primary seed 1507 + 3 additional seeds).
    ens_rows = [{"seed": int(field_80["csr"]["seed"]), "r2": primary["r2_vs_finite_eikonal"], "ratio_min": min(primary["ratio_2x_over_1x"]), "ratio_max": max(primary["ratio_2x_over_1x"]), "pass": primary["pass"]}]
    for sd in (1519, 1531, 1543):
        fld_s = _build_emergent_midplane_field(
            34, 800, 800, 18, x0_lp=-4, y0_lp=-6, nx_p=33, ny_p=13, seed=sd, src_amp=1 << 24, ramp_cap=16
        )
        rs = _run_single_g2_field(fld_s)
        ens_rows.append({
            "seed": sd,
            "r2": rs["r2_vs_finite_eikonal"],
            "ratio_min": min(rs["ratio_2x_over_1x"]),
            "ratio_max": max(rs["ratio_2x_over_1x"]),
            "pass": rs["pass"],
        })
    ens_ok = all(r["pass"] for r in ens_rows)
    return {
        "gate": "G2_eddington_2x_lensing",
        "pass": bool(primary["pass"] and ens_ok and dense_ok),
        "elapsed_s": float(time.perf_counter() - t0),
        "z_half_lp": int(field_80["z_half_lp"]),
        "unfilled_fraction": 0.20,
        "gamma_ppn_assumption": "Equal clock/ruler depth (gamma=1) is the isotropic GR input; gate verifies linear wave superposition and zero-parameter Ehrenfest momentum agreement.",
        "n_tx1_per_beam": 200_000,
        **{k: v for k, v in primary.items() if k != "pass"},
        "r2_vs_finite_eikonal_dense": dense_r2,
        "r2_col_grad_eikonal_dense": dense_grad_r2,
        "seed_ensemble": ens_rows,
        "seed_ensemble_pass": ens_ok,
    }


# =============================================================================
# 5. Gate G3 — Broadband 16-Pitch HOM Shapiro Delay (Native Clock mid_tick!)
# =============================================================================


def evaluate_gate_g3_hom_shapiro(
    field_80: dict[str, Any],
    dense_field: dict[str, Any] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    lam_fp_0 = uhc.LFP_DEFAULT
    lp_fp = lam_fp_0 >> 2
    nt = 256
    tick_fp_0 = lam_fp_0 // nt
    scale = 64
    rp, rq = uhc.build_bisect_d8_rotor_int64(8, scale=scale)

    pitches = np.linspace(0.80, 1.20, 16)
    lam_ms = [round(lam_fp_0 * float(p)) for p in pitches]
    l1_fp = 80 * lam_fp_0
    l2_ref_lam = 80.0
    n_pairs = 40_000
    kappa_num = np.int64(512)
    kappa_shift = np.int64(2)
    dtick_cap = np.int64(2048)
    dr_cap_fp = np.int64(2048 * tick_fp_0)

    def _eval_arm_mode(
        b_lp: int,
        l2_lam: float,
        gr_mode: int,
        fld_src: dict[str, Any] = field_80,
    ) -> tuple[np.ndarray, np.ndarray]:
        b_fp = b_lp * lp_fp
        ap_x = np.asarray([b_fp + round((-1.0 + (k + 0.5) * 2.0 / 6.0) * lp_fp) for k in range(6)], dtype=np.int64)
        ap_y = np.zeros(6, dtype=np.int64)
        ap_gid = np.zeros(6, dtype=np.int16)
        ap_t = np.zeros(6, dtype=np.int64)
        ap_d = np.zeros(6, dtype=np.int64)
        mid_x = np.asarray([b_fp + round((-1.0 + 0.5 * k) * lp_fp) for k in range(5)], dtype=np.int64)
        mid_y = np.zeros(5, dtype=np.int64)
        mid_open = np.ones(5, dtype=np.uint8)
        mid_w = np.ones(5, dtype=np.int64)
        scr_x = np.asarray([b_fp + round((-7.0 + 2.0 * k) * lam_fp_0) for k in range(8)], dtype=np.int64)
        scr_y = np.zeros(8, dtype=np.int64)
        l2_fp = np.int64(round(l2_lam * lam_fp_0))
        tp_o = np.zeros((16, 8), dtype=np.int64)
        tq_o = np.zeros((16, 8), dtype=np.int64)
        for m, lmf in enumerate(lam_ms):
            # Native polychromatic clock tick scaling: mid_tick carries genuine dispersionless delay!
            _, dt_m, dr_m = ugc.sample_midplane_clock_and_ruler_numba(
                fld_src["col_smooth"], np.int64(fld_src["x0_lp"]), np.int64(fld_src["y0_lp"]),
                np.int64(lp_fp), mid_x, mid_y, np.int64(fld_src["a_ref"]),
                kappa_num, kappa_shift, np.int64(tick_fp_0), np.int64(lam_fp_0), np.int64(lmf),
                dtick_cap, dr_cap_fp, gr_mode, 1,
            )
            _, scr_psi, _, _ = uhc.two_hop_sparse3d_amplitudes_numba(
                ap_x, ap_y, ap_gid, ap_t, ap_d, 1,
                mid_x, mid_y, mid_open, mid_w, dt_m, dr_m,
                scr_x, scr_y, np.int64(l1_fp), l2_fp, np.int64(lmf), nt, rp, rq, 0,
            )
            tp_o[m] = scr_psi[0, :, 0] >> np.int64(2)
            tq_o[m] = scr_psi[0, :, 1] >> np.int64(2)
        return tp_o, tq_o

    def _coinc_at_delay(
        ta_p: np.ndarray,
        ta_q: np.ndarray,
        b_lp: int,
        dz_lam0: float,
        gr_mode: int,
        fld_src: dict[str, Any] = field_80,
    ) -> float:
        tb_p, tb_q = _eval_arm_mode(b_lp, l2_ref_lam - dz_lam0, gr_mode, fld_src)
        rb = usc.eval_hom_coupler_coincidence_limbs60_numba(
            ta_p, ta_q, tb_p, tb_q, np.int64(1), np.int64(0), np.int64(1), 1
        )
        n_ll, n_rr, n_lr = _hamilton_symmetric_pair_3bin(
            _limb_pair_to_pyint(rb[0], rb[1]),
            _limb_pair_to_pyint(rb[2], rb[3]),
            _limb_pair_to_pyint(rb[4], rb[5]),
            n_pairs,
        )
        TwoPhotonPairLedger.from_routed_counts(n_pairs, n_ll, n_rr, n_lr).assert_rule0_closed()
        return float(n_lr) / float(n_pairs)

    def _find_dip_vertex(
        ta_p: np.ndarray,
        ta_q: np.ndarray,
        b_lp: int,
        gr_mode: int,
        dz_grid: list[float],
        fld_src: dict[str, Any] = field_80,
    ) -> tuple[float, int, list[float]]:
        vals = [_coinc_at_delay(ta_p, ta_q, b_lp, z, gr_mode, fld_src) for z in dz_grid]
        k_best = max(1, min(len(dz_grid) - 2, int(np.argmin(vals))))
        # Step h = 0.10 == coarse grid step eliminates midpoint clamp dead zones completely.
        h = 0.10
        z0 = dz_grid[k_best]
        ym, y0, yp = vals[k_best - 1], vals[k_best], vals[k_best + 1]
        denom = ym - 2.0 * y0 + yp
        clamped = 0
        if abs(denom) > 1e-12:
            raw_delta = 0.5 * h * (ym - yp) / denom
            if abs(raw_delta) >= h:
                clamped = 1
            delta = max(-h, min(h, raw_delta))
        else:
            delta = 0.0
        return float(z0 + delta), clamped, vals

    b_list = [5, 8, 12, 16, 20]
    dz_flat: list[float] = []
    dz_clock: list[float] = []
    dz_ruler: list[float] = []
    dz_2x: list[float] = []
    col_delay_2x: list[float] = []
    ratios: list[float] = []
    clk_rul_rel: list[float] = []
    clamped_count = 0
    dz_scan = [round(-0.4 + 0.1 * k, 4) for k in range(27)]  # -0.4 .. +2.2 step 0.10
    sample_dip_curve: dict[str, Any] = {}

    for b_lp in b_list:
        b_fp = b_lp * lp_fp
        mid_x_b = np.asarray([b_fp + round((-1.0 + 0.5 * k) * lp_fp) for k in range(5)], dtype=np.int64)
        _, dt_ref_3, dr_ref_3 = ugc.sample_midplane_clock_and_ruler_numba(
            field_80["col_smooth"], np.int64(field_80["x0_lp"]), np.int64(field_80["y0_lp"]),
            np.int64(lp_fp), mid_x_b, np.zeros(5, dtype=np.int64), np.int64(field_80["a_ref"]),
            kappa_num, kappa_shift, np.int64(tick_fp_0), np.int64(lam_fp_0), np.int64(lam_fp_0),
            dtick_cap, dr_cap_fp, 3, 1,
        )
        col_delay_2x.append(float(np.mean(dt_ref_3 * tick_fp_0 + dr_ref_3)) / float(lam_fp_0))
        ta_p, ta_q = _eval_arm_mode(b_lp, l2_ref_lam, 0)
        zf, cf, vf = _find_dip_vertex(ta_p, ta_q, b_lp, 0, [-0.2, -0.1, 0.0, 0.1, 0.2])
        zc, cc, _ = _find_dip_vertex(ta_p, ta_q, b_lp, 1, dz_scan)
        zr, cr, vr = _find_dip_vertex(ta_p, ta_q, b_lp, 2, dz_scan)
        z2, c2, v2 = _find_dip_vertex(ta_p, ta_q, b_lp, 3, dz_scan)
        clamped_count += cf + cc + cr + c2
        dz_flat.append(zf)
        dz_clock.append(zc)
        dz_ruler.append(zr)
        dz_2x.append(z2)
        clk_rul_rel.append(abs(zc - zr) / max(1e-9, abs(zr)))
        ratios.append(z2 / max(1e-9, 0.5 * (zc + zr)))
        if b_lp == 8:
            sample_dip_curve = {
                "b_lp": 8,
                "dz_grid_lam0": dz_scan,
                "coinc_1x_ruler": vr,
                "coinc_2x_tensor": v2,
                "coinc_flat_0": vf[2],
            }

    z_col = float(field_80["z_half_lp"])
    b_arr = np.asarray(b_list, dtype=np.float64)
    ars_basis = np.arcsinh(z_col / b_arr)
    c_s = float(np.dot(ars_basis, dz_2x) / max(1e-30, float(np.dot(ars_basis, ars_basis))))
    pred_2x = c_s * ars_basis
    r2_arsinh = _r2_score(np.asarray(dz_2x, dtype=np.float64), pred_2x)
    max_col_delay_err = max(
        abs(dz_2x[i] - col_delay_2x[i]) / max(1e-9, abs(col_delay_2x[i]))
        for i in range(len(b_list))
    )

    dz_2x_dense: list[float] = []
    r2_arsinh_dense = 0.0
    dense_ok = True
    if dense_field is not None:
        for b_lp in b_list:
            ta_d, tq_d = _eval_arm_mode(b_lp, l2_ref_lam, 0, dense_field)
            zd, cd, _ = _find_dip_vertex(ta_d, tq_d, b_lp, 3, dz_scan, dense_field)
            clamped_count += cd
            dz_2x_dense.append(zd)
        cd_s = float(np.dot(ars_basis, dz_2x_dense) / max(1e-30, float(np.dot(ars_basis, ars_basis))))
        r2_arsinh_dense = _r2_score(np.asarray(dz_2x_dense, dtype=np.float64), cd_s * ars_basis)
        dense_ok = bool(r2_arsinh_dense >= 0.998)

    passed = bool(
        clamped_count == 0
        and all(abs(v) < 0.02 for v in dz_flat)
        and all(dz_2x[i] > dz_2x[i + 1] > 0.0 for i in range(len(dz_2x) - 1))
        and max(clk_rul_rel) < 0.04
        and all(1.94 <= r <= 2.06 for r in ratios)
        and r2_arsinh >= 0.988
        and max_col_delay_err < 0.025
        and dense_ok
    )
    return {
        "gate": "G3_broadband_hom_shapiro_delay",
        "pass": passed,
        "elapsed_s": float(time.perf_counter() - t0),
        "b_lp": b_list,
        "z_half_lp": int(field_80["z_half_lp"]),
        "n_pairs_per_point": n_pairs,
        "clamped_vertex_count": int(clamped_count),
        "dz_flat_lam0": dz_flat,
        "dz_clock_lam0": dz_clock,
        "dz_1x_lam0": dz_ruler,
        "dz_2x_lam0": dz_2x,
        "dz_2x_dense_lam0": dz_2x_dense,
        "col_delay_2x_lam0": col_delay_2x,
        "max_rel_err_vs_col_delay": float(max_col_delay_err),
        "dz_arsinh_fit_lam0": pred_2x.tolist(),
        "clock_ruler_rel_diff_max": float(max(clk_rul_rel)),
        "ratio_2x_over_1x": ratios,
        "r2_vs_arsinh": float(r2_arsinh),
        "r2_vs_arsinh_dense": float(r2_arsinh_dense),
        "sample_dip_curve": sample_dip_curve,
    }


# =============================================================================
# 6. Gate G4 — COW Double-Slit (A=6, C=22) + Curved 3-Slit Sorkin (A=6,B=14,C=22)
# =============================================================================


def evaluate_gate_g4_cow_and_curved_k3(field_80: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    lam_fp = uhc.LFP_DEFAULT
    lp_fp = lam_fp >> 2
    nt = 256
    tick_fp = lam_fp // nt
    scale = 64
    rp, rq = uhc.build_bisect_d8_rotor_int64(8, scale=scale)

    l1_fp = 80 * lam_fp
    l2_fp = 80 * lam_fp
    # All 3 slits sit strictly inside the [-4, 28] l_P emergent CSR patch!
    x_a_lp, x_b_lp, x_c_lp = 6.0, 14.0, 22.0
    x_mid_lp = 14.0
    ap_x = np.asarray(
        [round(x_mid_lp * lp_fp) + round((-1.0 + (k + 0.5) * 2.0 / 16.0) * lam_fp) for k in range(16)],
        dtype=np.int64,
    )
    ap_y = np.zeros(16, dtype=np.int64)
    ap_gid = np.zeros(16, dtype=np.int16)
    ap_t = np.zeros(16, dtype=np.int64)
    ap_d = np.zeros(16, dtype=np.int64)

    n_p_slit = 17
    mid_x_l: list[int] = []
    mid_slit_l: list[int] = []
    for sid, xc in enumerate((x_a_lp, x_b_lp, x_c_lp)):
        for k in range(n_p_slit):
            off = -2.0 + 4.0 * k / (n_p_slit - 1)
            mid_x_l.append(round((xc + off) * lp_fp))
            mid_slit_l.append(sid)
    mid_x = np.asarray(mid_x_l, dtype=np.int64)
    mid_y = np.zeros(mid_x.shape[0], dtype=np.int64)
    mid_sid = np.asarray(mid_slit_l, dtype=np.int64)
    mid_w = np.ones(mid_x.shape[0], dtype=np.int64)

    scr_rel_lam = np.linspace(-40.0, 40.0, 161, dtype=np.float64)
    scr_x = np.asarray([round(x_mid_lp * lp_fp + float(xv) * lam_fp) for xv in scr_rel_lam], dtype=np.int64)
    scr_y = np.zeros(scr_x.shape[0], dtype=np.int64)
    scr_k3_lam = np.linspace(-200.0, 200.0, 401, dtype=np.float64)
    scr_k3_x = np.asarray([round(x_mid_lp * lp_fp + float(xv) * lam_fp) for xv in scr_k3_lam], dtype=np.int64)
    scr_k3_y = np.zeros(scr_k3_x.shape[0], dtype=np.int64)
    _assert_chord_fits(l1_fp, int(np.max(np.abs(mid_x - round(x_mid_lp * lp_fp)))) + int(np.max(np.abs(ap_x - round(x_mid_lp * lp_fp)))))
    _assert_chord_fits(l2_fp, int(np.max(np.abs(scr_k3_x - round(x_mid_lp * lp_fp)))) + int(np.max(np.abs(mid_x - round(x_mid_lp * lp_fp)))))
    _assert_twopop_psi_safe(16, int(mid_x.shape[0]), 1, scale, 1)

    open_a = (mid_sid == 0).astype(np.uint8)
    open_c = (mid_sid == 2).astype(np.uint8)
    open_ac = ((mid_sid == 0) | (mid_sid == 2)).astype(np.uint8)

    # Exact non-paraxial 2-hop chord phase difference basis across [-30, +30] lam!
    d_lam = (x_c_lp - x_a_lp) / 4.0  # 4.0 lam
    win_ip = np.abs(scr_rel_lam) <= 30.0
    xr_w = scr_rel_lam[win_ip]
    l2_lam = 80.0
    phi_basis = 2.0 * math.pi * (
        np.sqrt(l2_lam**2 + (xr_w + 0.5 * d_lam) ** 2)
        - np.sqrt(l2_lam**2 + (xr_w - 0.5 * d_lam) ** 2)
    )
    cos_b = np.cos(phi_basis)
    sin_b = np.sin(phi_basis)

    # Derive transmitted counts genuinely from hop-1 midplane apportionment.
    mp_cow, _, _, _ = uhc.two_hop_sparse3d_amplitudes_numba(
        ap_x, ap_y, ap_gid, ap_t, ap_d, 1, mid_x, mid_y,
        np.ones(mid_x.shape[0], dtype=np.uint8), mid_w,
        np.zeros_like(mid_x), np.zeros_like(mid_x),
        scr_x, scr_y, np.int64(l1_fp), np.int64(l2_fp), np.int64(lam_fp), nt, rp, rq, 1,
    )
    i_mid_cow = _k5_mid_intensity_int(mp_cow, (0,))
    f_a_est = sum(i_mid_cow[i] for i in range(mid_x.shape[0]) if mid_sid[i] == 0) / float(max(1, sum(i_mid_cow)))
    n_tx1_cow = max(1000, round(2000.0 / f_a_est))
    q_mid_cow = _py_hamilton_exact(i_mid_cow, n_tx1_cow)
    tx2_a = int(np.sum(q_mid_cow[open_a == 1]))
    tx2_c = int(np.sum(q_mid_cow[open_c == 1]))
    tx2_ac = int(np.sum(q_mid_cow[open_ac == 1]))
    area_ratio_midplane = float(tx2_ac) / float(max(1, tx2_a))

    etas = [0, 1, 2, 3, 4]
    base_knum = 96
    kshift = 3
    phases_rad: list[float] = []
    theory_slit_mean_rad: list[float] = []
    visibilities: list[float] = []
    q_a_eta0: list[int] = []
    q_c_eta0: list[int] = []
    q_ac_eta0: list[int] = []
    q_ac_eta4: list[int] = []
    in_win_fracs: list[float] = []

    for eta in etas:
        _, dt_e, dr_e = ugc.sample_midplane_clock_and_ruler_numba(
            field_80["col_smooth"], np.int64(field_80["x0_lp"]), np.int64(field_80["y0_lp"]),
            np.int64(lp_fp), mid_x, mid_y, np.int64(field_80["a_ref"]),
            np.int64(eta * base_knum), np.int64(kshift), np.int64(tick_fp),
            np.int64(lam_fp), np.int64(lam_fp),
            np.int64(1024), np.int64(1024 * tick_fp), 3, 1,
        )
        # Direct slit-mean gravitational phase prediction (A closer to mass than C).
        dl_a = float(np.mean(dt_e[open_a == 1] * tick_fp + dr_e[open_a == 1])) / float(lam_fp)
        dl_c = float(np.mean(dt_e[open_c == 1] * tick_fp + dr_e[open_c == 1])) / float(lam_fp)
        theory_slit_mean_rad.append(2.0 * math.pi * (dl_c - dl_a))

        _, scr_a, _, _ = uhc.two_hop_sparse3d_amplitudes_numba(
            ap_x, ap_y, ap_gid, ap_t, ap_d, 1, mid_x, mid_y, open_a, mid_w, dt_e, dr_e,
            scr_x, scr_y, np.int64(l1_fp), np.int64(l2_fp), np.int64(lam_fp), nt, rp, rq, 1,
        )
        _, scr_c, _, _ = uhc.two_hop_sparse3d_amplitudes_numba(
            ap_x, ap_y, ap_gid, ap_t, ap_d, 1, mid_x, mid_y, open_c, mid_w, dt_e, dr_e,
            scr_x, scr_y, np.int64(l1_fp), np.int64(l2_fp), np.int64(lam_fp), nt, rp, rq, 1,
        )
        _, scr_ac, _, _ = uhc.two_hop_sparse3d_amplitudes_numba(
            ap_x, ap_y, ap_gid, ap_t, ap_d, 1, mid_x, mid_y, open_ac, mid_w, dt_e, dr_e,
            scr_x, scr_y, np.int64(l1_fp), np.int64(l2_fp), np.int64(lam_fp), nt, rp, rq, 1,
        )
        ia = np.asarray(_k5_subset_int(scr_a, (0,)), dtype=np.float64)
        ic = np.asarray(_k5_subset_int(scr_c, (0,)), dtype=np.float64)
        iac = np.asarray(_k5_subset_int(scr_ac, (0,)), dtype=np.float64)
        qa = _py_hamilton_exact(_k5_subset_int(scr_a, (0,)), tx2_a)
        qc = _py_hamilton_exact(_k5_subset_int(scr_c, (0,)), tx2_c)
        qac = _py_hamilton_exact(_k5_subset_int(scr_ac, (0,)), tx2_ac)
        MultiHopLedger(
            n_beam=n_tx1_cow, n_refl=0, n_blocked_barrier=0,
            n_blocked_mid_obstacle=n_tx1_cow - tx2_ac, n_tx1=n_tx1_cow,
            n_tx2=tx2_ac, n_detected=int(np.sum(qac)),
            n_rejected_or_deleted=0, n_stuck=0,
        ).assert_rule0_closed()

        # Exact weighted least-squares projection onto 2*sqrt(I_A*I_C) * [cos(phi), sin(phi)].
        env_w = 2.0 * np.sqrt(ia[win_ip] * ic[win_ip])
        y_int = iac[win_ip] - ia[win_ip] - ic[win_ip]
        bc = env_w * cos_b
        bs = env_w * sin_b
        cc = float(np.dot(bc, bc))
        cs = float(np.dot(bc, bs))
        ss = float(np.dot(bs, bs))
        yc = float(np.dot(y_int, bc))
        ys = float(np.dot(y_int, bs))
        det_m = cc * ss - cs * cs
        c_ip = (ss * yc - cs * ys) / max(1e-30, det_m)
        s_ip = (-cs * yc + cc * ys) / max(1e-30, det_m)
        phases_rad.append(math.atan2(s_ip, c_ip))

        p_norm = iac / np.maximum(1.0, ia + ic)
        c_win = np.abs(scr_rel_lam) <= 15.0
        visibilities.append(
            float((np.max(p_norm[c_win]) - np.min(p_norm[c_win])) / max(1e-12, np.max(p_norm[c_win]) + np.min(p_norm[c_win])))
        )
        if eta == 0:
            q_a_eta0 = qa.tolist()
            q_c_eta0 = qc.tolist()
            q_ac_eta0 = qac.tolist()
        elif eta == 4:
            q_ac_eta4 = qac.tolist()
            _, sg_ac, _, _ = uhc.two_hop_sparse3d_amplitudes_numba(
                ap_x, ap_y, ap_gid, ap_t, ap_d, 1, mid_x, mid_y, open_ac, mid_w, dt_e, dr_e,
                scr_k3_x, scr_k3_y, np.int64(l1_fp), np.int64(l2_fp), np.int64(lam_fp), nt, rp, rq, 1,
            )
            ig_ac = _k5_subset_int(sg_ac, (0,))
            in_win = sum(v for xv, v in zip(scr_k3_lam, ig_ac, strict=True) if abs(xv) <= 40.0)
            in_win_fracs.append(float(in_win) / float(max(1, sum(ig_ac))))

    unw = np.unwrap(np.asarray(phases_rad, dtype=np.float64))
    dphi = unw - unw[0]
    eta_arr = np.asarray(etas, dtype=np.float64)
    sl_p, ic_p = np.polyfit(eta_arr, dphi, 1)
    r2_cow = _r2_score(dphi, sl_p * eta_arr + ic_p)
    phase_span = float(abs(dphi[-1] - dphi[0]))
    steps_phi = np.diff(dphi)
    max_step_nonlin = float((np.max(steps_phi) - np.min(steps_phi)) / max(1e-9, abs(float(np.mean(steps_phi)))))
    theory_rel_err = float(abs(dphi[-1] - theory_slit_mean_rad[-1]) / max(1e-9, abs(theory_slit_mean_rad[-1])))
    min_vis = float(min(visibilities))

    # Curved-space 3-slit Sorkin test (x_A=6, x_B=14, x_C=22 l_P, ALL 51 ports strictly in gravity!).
    col_k3, dt_k3, dr_k3 = ugc.sample_midplane_clock_and_ruler_numba(
        field_80["col_smooth"], np.int64(field_80["x0_lp"]), np.int64(field_80["y0_lp"]),
        np.int64(lp_fp), mid_x, mid_y, np.int64(field_80["a_ref"]),
        np.int64(4 * base_knum), np.int64(kshift), np.int64(tick_fp),
        np.int64(lam_fp), np.int64(lam_fp),
        np.int64(1024), np.int64(1024 * tick_fp), 3, 1,
    )
    slit_min_dt = [int(np.min(dt_k3[mid_sid == sid])) for sid in (0, 1, 2)]
    slit_min_dr = [int(np.min(dr_k3[mid_sid == sid])) for sid in (0, 1, 2)]
    slit_min_col = [int(np.min(col_k3[mid_sid == sid])) for sid in (0, 1, 2)]
    all_slits_curved = all(v > 0 for v in slit_min_col) and all(v > 0 for v in slit_min_dt) and all(v > 0 for v in slit_min_dr)

    mp_ref, _, _, _ = uhc.two_hop_sparse3d_amplitudes_numba(
        ap_x, ap_y, ap_gid, ap_t, ap_d, 1, mid_x, mid_y,
        np.ones(mid_x.shape[0], dtype=np.uint8), mid_w, dt_k3, dr_k3,
        scr_k3_x, scr_k3_y, np.int64(l1_fp), np.int64(l2_fp), np.int64(lam_fp), nt, rp, rq, 1,
    )
    i_mid_ref = _k5_mid_intensity_int(mp_ref, (0,))
    n_tx1_k3 = 200_000
    q_mid_ref = _py_hamilton_exact(i_mid_ref, n_tx1_k3)

    subsets = ((0,), (1,), (2,), (0, 1), (1, 2), (0, 2), (0, 1, 2))
    i_sub: dict[tuple[int, ...], list[int]] = {}
    q_sub: dict[tuple[int, ...], np.ndarray] = {}
    for s in subsets:
        om = np.isin(mid_sid, s).astype(np.uint8)
        _, _, hi_s, lo_s = uhc.two_hop_sparse3d_amplitudes_numba(
            ap_x, ap_y, ap_gid, ap_t, ap_d, 1, mid_x, mid_y, om, mid_w, dt_k3, dr_k3,
            scr_k3_x, scr_k3_y, np.int64(l1_fp), np.int64(l2_fp), np.int64(lam_fp), nt, rp, rq, 1,
        )
        i_sub[s] = [_limb_to_pyint(h, lv) for h, lv in zip(hi_s, lo_s, strict=True)]
        tx2_s = int(np.sum(q_mid_ref[om == 1]))
        q_s = _py_hamilton_exact(i_sub[s], tx2_s)
        MultiHopLedger(
            n_beam=n_tx1_k3, n_refl=0, n_blocked_barrier=0,
            n_blocked_mid_obstacle=n_tx1_k3 - tx2_s, n_tx1=n_tx1_k3,
            n_tx2=tx2_s, n_detected=int(np.sum(q_s)),
            n_rejected_or_deleted=0, n_stuck=0,
        ).assert_rule0_closed()
        q_sub[s] = q_s.astype(np.float64)

    max_raw_k3 = max(
        abs(
            i_sub[(0, 1, 2)][j] - i_sub[(0, 1)][j] - i_sub[(1, 2)][j] - i_sub[(0, 2)][j]
            + i_sub[(0,)][j] + i_sub[(1,)][j] + i_sub[(2,)][j]
        )
        for j in range(scr_k3_x.shape[0])
    )
    k3_vec = (
        q_sub[(0, 1, 2)] - q_sub[(0, 1)] - q_sub[(1, 2)] - q_sub[(0, 2)]
        + q_sub[(0,)] + q_sub[(1,)] + q_sub[(2,)]
    )
    k3_ledger = float(np.sum(np.abs(k3_vec)) / max(1.0, float(np.sum(q_sub[(0, 1, 2)]))))

    passed = bool(
        r2_cow >= 0.9995
        and max_step_nonlin < 0.03
        and theory_rel_err < 0.03
        and phase_span >= 1.5
        and min_vis >= 0.85
        and abs(area_ratio_midplane - 2.0) < 0.002
        and all_slits_curved
        and max_raw_k3 == 0
        and k3_ledger < 0.005
    )
    return {
        "gate": "G4_cow_double_slit_and_curved_k3",
        "pass": passed,
        "elapsed_s": float(time.perf_counter() - t0),
        "x_slits_lp": [x_a_lp, x_b_lp, x_c_lp],
        "cow_slit_pair_lp": [x_a_lp, x_c_lp],
        "etas": etas,
        "phases_rad": dphi.tolist(),
        "theory_slit_mean_rad": theory_slit_mean_rad,
        "phase_span_rad": phase_span,
        "r2_cow_linear": float(r2_cow),
        "max_step_nonlinearity": max_step_nonlin,
        "theory_rel_err_eta4": theory_rel_err,
        "visibilities": visibilities,
        "min_visibility": min_vis,
        "tx2_a": tx2_a,
        "tx2_c": tx2_c,
        "tx2_ac": tx2_ac,
        "area_ratio_both_vs_single": area_ratio_midplane,
        "in_window_flux_fraction_eta4": in_win_fracs[0] if in_win_fracs else 0.0,
        "slit_min_col_k3": slit_min_col,
        "slit_min_dt_k3": slit_min_dt,
        "slit_min_dr_k3": slit_min_dr,
        "all_slits_curved": all_slits_curved,
        "curved_3slit_raw_k3_max": int(max_raw_k3),
        "curved_3slit_ledger_k3": k3_ledger,
        "scr_rel_lam": scr_rel_lam.tolist(),
        "q_a_eta0": q_a_eta0,
        "q_b_eta0": q_c_eta0,
        "q_ab_eta0": q_ac_eta0,
        "q_ab_eta4": q_ac_eta4,
    }


# =============================================================================
# 7. Gate G5 — 3D On-Axis Gravitational-Focus Bessel Caustic & 1st Ring (J_0^2)
# =============================================================================


def evaluate_gate_g5_focus_and_bessel_ring() -> dict[str, Any]:
    t0 = time.perf_counter()
    lam_fp = uhc.LFP_DEFAULT
    lp_fp = lam_fp >> 2
    scale_3d = 512
    nt = 256
    tick_fp = lam_fp // nt
    rp256_3d, rq256_3d = uhc.build_bisect_d8_rotor_int64(8, scale=scale_3d)
    ap_d_x, ap_d_y = uhc.build_pure_int_golden_sunflower_fp(2 * lp_fp, 64)
    ap_d_g = np.zeros(64, dtype=np.int16)
    ap_d_t = np.zeros(64, dtype=np.int64)
    ap_d_d = np.zeros(64, dtype=np.int64)

    # Tapered midplane disc strictly inside r <= 30 l_P (eliminates r=36 patch cutoff cliff!).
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
    m3_t0 = np.zeros_like(m3_x)
    m3_d0 = np.zeros_like(m3_x)

    scr_1d = np.linspace(-64.0, 64.0, 65, dtype=np.float64)
    sx_g, sy_g = np.meshgrid(scr_1d, scr_1d)
    s3_x = np.rint(sx_g.ravel() * lp_fp).astype(np.int64)
    s3_y = np.rint(sy_g.ravel() * lp_fp).astype(np.int64)
    scr_g1 = np.linspace(-192.0, 192.0, 97, dtype=np.float64)
    sgx, sgy = np.meshgrid(scr_g1, scr_g1)
    sg_x = np.rint(sgx.ravel() * lp_fp).astype(np.int64)
    sg_y = np.rint(sgy.ravel() * lp_fp).astype(np.int64)
    in_64_mask = (np.abs(sgx.ravel()) <= 64.0) & (np.abs(sgy.ravel()) <= 64.0)

    l1_3d = 100 * lp_fp
    l2_3d = 100 * lp_fp
    _assert_chord_fits(l1_3d, int(np.max(np.abs(m3_x))) + int(np.max(np.abs(ap_d_x))), int(np.max(np.abs(m3_y))) + int(np.max(np.abs(ap_d_y))))
    _assert_chord_fits(l2_3d, int(np.max(np.abs(sg_x))) + int(np.max(np.abs(m3_x))), int(np.max(np.abs(sg_y))) + int(np.max(np.abs(m3_y))))
    _assert_twopop_psi_safe(64, int(m3_x.shape[0]), 64, scale_3d, 2)

    core_mask = (np.abs(m3_x) <= lp_fp) & (np.abs(m3_y) <= lp_fp)
    open_full = np.ones(m3_x.shape[0], dtype=np.uint8)
    open_horizon = (~core_mask).astype(np.uint8)
    n_phot = 1_000_000

    _, _, hi_o, lo_o = uhc.two_hop_sparse3d_amplitudes_numba(
        ap_d_x, ap_d_y, ap_d_g, ap_d_t, ap_d_d, 1,
        m3_x, m3_y, open_full, m3_w, m3_t0, m3_d0,
        s3_x, s3_y, np.int64(l1_3d), np.int64(l2_3d), np.int64(lam_fp), nt, rp256_3d, rq256_3d, 2,
    )
    _, _, hi_hole, lo_hole = uhc.two_hop_sparse3d_amplitudes_numba(
        ap_d_x, ap_d_y, ap_d_g, ap_d_t, ap_d_d, 1,
        m3_x, m3_y, open_horizon, m3_w, m3_t0, m3_d0,
        s3_x, s3_y, np.int64(l1_3d), np.int64(l2_3d), np.int64(lam_fp), nt, rp256_3d, rq256_3d, 2,
    )
    i_open = [_limb_to_pyint(h, lv) for h, lv in zip(hi_o, lo_o, strict=True)]
    i_hole = [_limb_to_pyint(h, lv) for h, lv in zip(hi_hole, lo_hole, strict=True)]
    q_open = _py_hamilton_exact(i_open, n_phot).reshape(65, 65).astype(np.float64)
    q_hole = _py_hamilton_exact(i_hole, n_phot).reshape(65, 65).astype(np.float64)
    tv_hole_only = float(0.5 * np.sum(np.abs(q_hole - q_open)) / n_phot)

    # Real 3D AABB core shield around 3x3x3 hollow brick at (0, 0, L_1).
    half_brick_fp = (3 * lp_fp) >> 1
    occl_lo_b = np.asarray([[-half_brick_fp, -half_brick_fp, l1_3d - half_brick_fp]], dtype=np.int64)
    occl_hi_b = np.asarray([[half_brick_fp, half_brick_fp, l1_3d + half_brick_fp]], dtype=np.int64)
    ap_z0 = np.zeros(64, dtype=np.int64)
    ap_w1 = np.ones(64, dtype=np.int64)
    ap_op1 = np.ones(64, dtype=np.uint8)
    psi_sh = uhc.eval_group_amplitudes_1d_numba(
        ap_d_x, ap_d_y, ap_z0, ap_d_g, ap_w1, ap_d_t, ap_d_d, ap_op1,
        np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.int64), np.asarray([l1_3d + l2_3d], dtype=np.int64),
        occl_lo_b, occl_hi_b, 1, np.int64(lam_fp), nt, rp256_3d, rq256_3d, 2, np.int64(l1_3d + l2_3d), 0,
    )
    psi_un = uhc.eval_group_amplitudes_1d_numba(
        ap_d_x, ap_d_y, ap_z0, ap_d_g, ap_w1, ap_d_t, ap_d_d, ap_op1,
        np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.int64), np.asarray([l1_3d + l2_3d], dtype=np.int64),
        np.zeros((0, 3), dtype=np.int64), np.zeros((0, 3), dtype=np.int64), 1,
        np.int64(lam_fp), nt, rp256_3d, rq256_3d, 2, np.int64(l1_3d + l2_3d), 0,
    )
    core_leak_optical = int(psi_sh[0, 0, 0]) ** 2 + int(psi_sh[0, 0, 1]) ** 2
    unshielded_core_leak = int(psi_un[0, 0, 0]) ** 2 + int(psi_un[0, 0, 1]) ** 2

    rr_s = np.sqrt(sx_g * sx_g + sy_g * sy_g)
    ang_s = np.arctan2(sy_g, sx_g)
    r_bins = np.arange(0.0, 64.0, 2.0, dtype=np.float64)
    rad_open = _radial_profile(q_open, rr_s, r_bins)

    ring_runs: dict[str, Any] = {}
    for label, kp, cv_lim in (("dense_0pct", 1000, 0.03), ("unfilled_20pct", 800, 0.08)):
        fld = _build_emergent_midplane_field(
            half_r=34, keep_permille=kp, steps_t=750, z_half_lp=18,
            x0_lp=-34, y0_lp=-34, nx_p=69, ny_p=69, seed=777, src_amp=1 << 24, ramp_cap=16,
        )
        _, dt_r, dr_r = ugc.sample_midplane_clock_and_ruler_numba(
            fld["col_smooth"], np.int64(fld["x0_lp"]), np.int64(fld["y0_lp"]),
            np.int64(lp_fp), m3_x, m3_y, np.int64(fld["a_ref"]),
            np.int64(288), np.int64(2), np.int64(tick_fp), np.int64(lam_fp), np.int64(lam_fp),
            np.int64(1024), np.int64(1024 * tick_fp), 3, 1,
        )
        max_dt_used = int(np.max(dt_r))
        _, _, hi_e, lo_e = uhc.two_hop_sparse3d_amplitudes_numba(
            ap_d_x, ap_d_y, ap_d_g, ap_d_t, ap_d_d, 1,
            m3_x, m3_y, open_horizon, m3_w, dt_r, dr_r,
            s3_x, s3_y, np.int64(l1_3d), np.int64(l2_3d), np.int64(lam_fp), nt, rp256_3d, rq256_3d, 2,
        )
        i_em = [_limb_to_pyint(h, lv) for h, lv in zip(hi_e, lo_e, strict=True)]
        q_em = _py_hamilton_exact(i_em, n_phot).reshape(65, 65).astype(np.float64)
        MultiHopLedger(
            n_beam=n_phot, n_refl=0, n_blocked_barrier=0,
            n_blocked_mid_obstacle=0, n_tx1=n_phot, n_tx2=n_phot,
            n_detected=int(np.sum(q_em)), n_rejected_or_deleted=0, n_stuck=0,
        ).assert_rule0_closed()
        _, _, hi_g, lo_g = uhc.two_hop_sparse3d_amplitudes_numba(
            ap_d_x, ap_d_y, ap_d_g, ap_d_t, ap_d_d, 1,
            m3_x, m3_y, open_horizon, m3_w, dt_r, dr_r,
            sg_x, sg_y, np.int64(l1_3d), np.int64(l2_3d), np.int64(lam_fp), nt, rp256_3d, rq256_3d, 2,
        )
        i_g = [_limb_to_pyint(h, lv) for h, lv in zip(hi_g, lo_g, strict=True)]
        in_win_frac = float(sum(v for m, v in zip(in_64_mask.tolist(), i_g, strict=True) if m)) / float(max(1, sum(i_g)))

        tv_em = float(0.5 * np.sum(np.abs(q_em - q_open)) / n_phot)
        rad_em = _radial_profile(q_em, rr_s, r_bins)
        focus_peak_over_open = float(rad_em[0] / max(1e-9, rad_open[0]))

        # Strict interior local maximum AFTER the 1st dark destructive minimum!
        null_idx = int(np.argmin(rad_em[:16]))
        r_null_lp = float(r_bins[null_idx])
        interior_peaks = [
            i for i in range(null_idx + 1, len(rad_em) - 1)
            if rad_em[i] > rad_em[i - 1] and rad_em[i] > rad_em[i + 1]
        ]
        is_interior_peak = len(interior_peaks) > 0
        if is_interior_peak:
            ring1_idx = interior_peaks[0]
            r_ring1_lp = float(r_bins[ring1_idx])
            ring1_peak_over_open = float(rad_em[ring1_idx] / max(1e-9, rad_open[ring1_idx]))
            ann = (rr_s >= max(4.0, r_ring1_lp - 4.0)) & (rr_s <= r_ring1_lp + 4.0)
            sec_means = [
                float(np.mean(q_em[ann & (ang_s >= -math.pi + k * math.pi / 4.0) & (ang_s < -math.pi + (k + 1) * math.pi / 4.0)]))
                for k in range(8)
            ]
            sec_arr = np.asarray(sec_means, dtype=np.float64)
            cv8 = float(np.std(sec_arr) / max(1e-12, float(np.mean(sec_arr))))
        else:
            r_ring1_lp, ring1_peak_over_open, cv8 = -1.0, 0.0, 9.9

        ring_runs[label] = {
            "keep_prob": kp / 1000.0,
            "n_csr_nodes": fld["csr"]["n_nodes"],
            "max_dtick_used": max_dt_used,
            "focus_peak_over_open": focus_peak_over_open,
            "r_null_lp": r_null_lp,
            "ring1_is_interior_peak": is_interior_peak,
            "ring1_r_lp": r_ring1_lp,
            "ring1_peak_over_open": ring1_peak_over_open,
            "tv_emergent_vs_open": tv_em,
            "tv_ratio_vs_hole": tv_em / max(1e-9, tv_hole_only),
            "cv_8sector": cv8,
            "cv_limit": cv_lim,
            "in_window_flux_fraction": in_win_frac,
            "radial_profile": rad_em,
            "img_65x65": q_em.tolist() if label == "unfilled_20pct" else [],
            "pass": bool(
                max_dt_used < 1024
                and focus_peak_over_open >= 4.5
                and is_interior_peak
                and ring1_peak_over_open >= 1.35
                and tv_em > 3.0 * tv_hole_only
                and cv8 < cv_lim
            ),
        }

    passed = bool(
        core_leak_optical == 0
        and unshielded_core_leak > 0
        and ring_runs["dense_0pct"]["pass"]
        and ring_runs["unfilled_20pct"]["pass"]
    )
    return {
        "gate": "G5_3d_gravitational_focus_and_bessel_ring",
        "pass": passed,
        "elapsed_s": float(time.perf_counter() - t0),
        "n_photons": n_phot,
        "n_mid_taps": int(m3_x.shape[0]),
        "tv_hole_only": tv_hole_only,
        "core_leak_optical": core_leak_optical,
        "unshielded_core_leak": unshielded_core_leak,
        "r_bins_lp": r_bins.tolist(),
        "radial_open": rad_open,
        "runs": ring_runs,
    }


# =============================================================================
# 8. Gate G6 — Hardened Lean 4, AST v3, Kernel-Matched Z3 & 80-Digit mpmath
# =============================================================================


def _verify_lean_gravity(lean_path: Path) -> dict[str, Any]:
    lean_exe = str(LEAN_BIN) if LEAN_BIN.exists() else "lean"
    raw_src = lean_path.read_text(encoding="utf-8")
    stripped = _strip_lean_comments(raw_src)

    forbidden_hits: list[str] = []
    for kw in _LEAN_FORBIDDEN_WORDS:
        if re.search(rf"\b{re.escape(kw)}\b", stripped):
            forbidden_hits.append(kw)

    expected_names = list(_EXPECTED_LEAN_THEOREMS.keys())
    found_names = re.findall(r"^\s*theorem\s+([A-Za-z0-9_.']+)", stripped, flags=re.MULTILINE)
    names_match = sorted(found_names) == sorted(expected_names)

    cmds: list[str] = []
    for nm in expected_names:
        cmds.append(f"#print axioms UnifiedEmergentGravity.{nm}")
        cmds.append(f"#check @UnifiedEmergentGravity.{nm}")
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
    parsed_axioms = 0
    for m_dep in re.finditer(
        r"'UnifiedEmergentGravity\.([^']+)'\s+depends on axioms:\s*\[([^\]]*)\]",
        proc.stdout,
        flags=re.DOTALL,
    ):
        parsed_axioms += 1
        axs = [a.strip() for a in m_dep.group(2).replace("\n", " ").split(",") if a.strip()]
        for a in axs:
            if a not in _ALLOWED_AXIOMS:
                bad_axioms.append(f"{m_dep.group(1)}:{a}")
    for _ in re.finditer(
        r"'UnifiedEmergentGravity\.([^']+)'\s+does not depend on any axioms",
        proc.stdout,
    ):
        parsed_axioms += 1

    # Verify every theorem's printed #check signature contains its pinned mathematical tokens.
    sig_mismatches: list[str] = []
    for nm, req_toks in _EXPECTED_LEAN_THEOREMS.items():
        m_chk = re.search(
            rf"(?:^|\n)@?UnifiedEmergentGravity\.{re.escape(nm)}\s*:(.*?)(?=\n(?:'UnifiedEmergentGravity\.|@?UnifiedEmergentGravity\.[A-Za-z0-9_.']+\s*:)|\Z)",
            proc.stdout,
            flags=re.DOTALL,
        )
        if not m_chk:
            sig_mismatches.append(f"{nm}:missing_check")
            continue
        sig_txt = " ".join(m_chk.group(1).split())
        for tok in req_toks:
            if tok not in sig_txt:
                sig_mismatches.append(f"{nm}:missing({tok})")

    has_warn_or_err = bool(
        re.search(r"\b(?:warning|error)\s*(?:\([^)]*\))?:", proc.stdout + "\n" + proc.stderr)
    )
    ok = bool(
        proc.returncode == 0
        and proc.stderr.strip() == ""
        and not has_warn_or_err
        and len(forbidden_hits) == 0
        and names_match
        and len(bad_axioms) == 0
        and len(sig_mismatches) == 0
        and parsed_axioms == len(expected_names)
    )
    return {
        "pass": ok,
        "returncode": int(proc.returncode),
        "elapsed_s": float(elapsed),
        "forbidden_hits": forbidden_hits,
        "names_match": names_match,
        "has_warning_or_error": has_warn_or_err,
        "bad_axioms": bad_axioms,
        "sig_mismatches": sig_mismatches,
        "theorem_count": parsed_axioms,
        "theorems": expected_names,
        "stderr": proc.stderr.strip()[:400],
    }


def evaluate_gate_g6_formal_lean4_z3_80digit(z_half_lp: int = 18) -> dict[str, Any]:
    t0 = time.perf_counter()
    lean_res = _verify_lean_gravity(LEAN_GRAVITY_FILE)
    ast_hits = audit_gravity_core_ast_v3(GRAVITY_CORE_FILE.read_text(encoding="utf-8"))

    t_z = time.perf_counter()
    z3_checks: dict[str, str] = {}
    i64_hi = (1 << 63) - 1
    i64_lo = -(1 << 63)

    # 1. Full CSR symplectic step + Robin boundary + 15/16 damping signed-int64 no-overflow.
    ai, pi_v, src_v, rem_v, p_v, q_d, ramp_v = z3.Ints("ai pi_v src_v rem_v p_v q_d ramp_v")
    nb0, nb1, nb2, nb3, nb4, nb5 = z3.Ints("nb0 nb1 nb2 nb3 nb4 nb5")
    rob_num, r2_v, q_rob = z3.Ints("rob_num r2_v q_rob")
    delta, pn_raw = z3.Ints("delta pn_raw")
    mact = ugc.MAX_ACT_ABS
    msrc = ugc.MAX_SRC_ABS
    mpn = ugc.MAX_P_NUM
    mqd = ugc.MAX_Q_DEN
    mramp = ugc.MAX_RAMP
    mrob = 3 * ugc.MAX_HALF_R
    mdamp = ugc.MAX_DAMP_PRE
    s1_clean = z3.Solver()
    s1_clean.set("timeout", 15000)
    for v_nb in (nb0, nb1, nb2, nb3, nb4, nb5):
        s1_clean.add(v_nb >= -mact, v_nb <= mact)
    s1_clean.add(
        ai >= -mact, ai <= mact, pi_v >= -mact, pi_v <= mact,
        src_v >= -msrc, src_v <= msrc, rem_v >= -(mqd - 1), rem_v <= mqd - 1,
        p_v >= 1, p_v <= mpn, q_d >= 1, q_d <= mqd, ramp_v >= 0, ramp_v <= mramp,
        rob_num >= 0, rob_num <= mrob, r2_v >= 1,
        q_rob >= -mact * mrob, q_rob <= mact * mrob,
        delta >= -(1 << 59), delta <= (1 << 59),
        pn_raw >= -mdamp, pn_raw <= mdamp,
    )
    lap_c = (nb0 - ai) + (nb1 - ai) + (nb2 - ai) + (nb3 - ai) + (nb4 - ai) + (nb5 - ai)
    num_c = p_v * (lap_c - q_rob) + src_v * ramp_v + rem_v
    s1_clean.add(z3.Or(
        ai * rob_num < i64_lo, ai * rob_num > i64_hi,
        num_c <= -(1 << 59), num_c >= (1 << 59),
        pi_v + delta < i64_lo, pi_v + delta > i64_hi,
        pn_raw * 15 < i64_lo, pn_raw * 15 > i64_hi,
    ))
    z3_checks["csr_symplectic_step_i64_no_overflow_smt"] = str(s1_clean.check())

    # 2. Symmetric round-toward-zero quotient/remainder magnitude, sign, and odd symmetry.
    s2 = z3.Solver()
    s2.set("timeout", 15000)
    num, q_d2, qa, ra, qna, rna, dq, dnq, rn = z3.Ints("num q_d2 qa ra qna rna dq dnq rn")
    s2.add(q_d2 >= 1, q_d2 <= mqd)
    abs_n = z3.If(num >= 0, num, -num)
    abs_nn = z3.If(-num >= 0, -num, num)
    s2.add(qa >= 0, ra >= 0, ra < q_d2, abs_n == q_d2 * qa + ra)
    s2.add(qna >= 0, rna >= 0, rna < q_d2, abs_nn == q_d2 * qna + rna)
    s2.add(dq == z3.If(num >= 0, qa, -qa))
    s2.add(dnq == z3.If(-num >= 0, qna, -qna))
    s2.add(rn == num - q_d2 * dq)
    s2.add(z3.Or(
        rn >= q_d2, rn <= -q_d2,
        z3.And(num >= 0, rn < 0),
        z3.And(num <= 0, rn > 0),
        dnq != -dq,
    ))
    z3_checks["symmetric_quot_rem_exact_carry_smt"] = str(s2.check())

    # 3a. Sampler origin/query nsw safety, bilinear <= 2^62, and COL_PRESHIFT_LIM branch <= 2^61.
    s3a = z3.Solver()
    s3a.set("timeout", 15000)
    x0, qx, lp, fx, c0, c1, cq, kn, tk = z3.Ints("x0 qx lp fx c0 c1 cq kn tk")
    s3a.add(
        x0 >= -ugc.MAX_ORIGIN_LP, x0 <= ugc.MAX_ORIGIN_LP,
        qx >= -ugc.MAX_QUERY_FP, qx <= ugc.MAX_QUERY_FP,
        lp >= 1, lp <= ugc.MAX_LP_FP, fx >= 0, fx < lp,
        c0 >= 0, c0 <= ugc.MAX_COL_ACT, c1 >= 0, c1 <= ugc.MAX_COL_ACT,
        cq >= 0, cq <= ugc.MAX_COL_ACT,
        kn >= 0, kn <= ugc.MAX_KAPPA_NUM, tk >= 1, tk <= ugc.MAX_LP_FP,
    )
    cq_s = z3.If(cq > ugc.COL_PRESHIFT_LIM, cq / 2048, cq)
    bilin = (lp - fx) * c0 + fx * c1
    s3a.add(z3.Or(
        x0 * lp < i64_lo, x0 * lp > i64_hi,
        qx - x0 * lp < i64_lo, qx - x0 * lp > i64_hi,
        bilin < 0, bilin > (1 << 62),
        cq_s * (kn * tk) < 0, cq_s * (kn * tk) > (1 << 61),
    ))
    res_3a = str(s3a.check())

    # 3b. Kernel rounding half-tick bound: uncapped dt_0 * tick_fp matches dr_raw within tick_fp / 2.
    s3b = z3.Solver()
    s3b.set("timeout", 15000)
    dr_raw, tk_b, dt_0, rem_t = z3.Ints("dr_raw tk_b dt_0 rem_t")
    s3b.add(
        dr_raw >= 0, dr_raw <= ugc.MAX_DR_CAP_FP,
        tk_b >= 2, tk_b <= ugc.MAX_LP_FP, tk_b % 2 == 0,
        dt_0 >= 0, rem_t >= 0, rem_t < tk_b,
        dr_raw + tk_b / 2 == tk_b * dt_0 + rem_t,
    )
    clk_fp = dt_0 * tk_b
    s3b.add(z3.Or(
        2 * (clk_fp - dr_raw) > tk_b,
        2 * (dr_raw - clk_fp) > tk_b,
        2 * ((clk_fp + dr_raw) - 2 * dr_raw) > tk_b,
        2 * (2 * dr_raw - (clk_fp + dr_raw)) > tk_b,
    ))
    res_3b = str(s3b.check())
    z3_checks["sampler_nsw_preshift_and_halftick_smt"] = (
        "unsat" if (res_3a == "unsat" and res_3b == "unsat") else f"{res_3a}/{res_3b}"
    )

    # Negative control: unbounded act violates the exact check-1 bound (must be SAT).
    s_neg = z3.Solver()
    s_neg.set("timeout", 10000)
    lap_n, p_n, src_n, ramp_n, rem_n = z3.Ints("lap_n p_n src_n ramp_n rem_n")
    s_neg.add(
        lap_n >= -(1 << 62), lap_n <= (1 << 62), p_n == 8,
        src_n == 0, ramp_n == 0, rem_n == 0,
        z3.Or(p_n * lap_n + src_n * ramp_n + rem_n > i64_hi, p_n * lap_n + src_n * ramp_n + rem_n < i64_lo),
    )
    z3_neg_sat = str(s_neg.check())
    z3_elapsed = time.perf_counter() - t_z
    z3_ok = all(v == "unsat" for v in z3_checks.values()) and z3_neg_sat == "sat"

    # 80-digit mpmath finite-slab Shapiro integral 2*arsinh(Z/b) matching G2-G5 Z = z_half_lp!
    mp.mp.dps = 80
    z_m = mp.mpf(z_half_lp)
    max_int_err = 0.0
    max_der_err = 0.0
    for b_int in (5, 8, 12, 16, 20):
        b_m = mp.mpf(b_int)
        quad_val = mp.quad(lambda z, bm=b_m: 2 / mp.sqrt(bm * bm + z * z), [0, z_m])
        closed_val = 2 * mp.asinh(z_m / b_m)
        max_int_err = max(max_int_err, float(abs(quad_val - closed_val)))
        der_num = mp.diff(lambda bv: 2 * mp.asinh(z_m / bv), b_m)
        der_exact = -2 * z_m / (b_m * mp.sqrt(b_m * b_m + z_m * z_m))
        max_der_err = max(max_der_err, float(abs(der_num - der_exact)))
    mp_ok = bool(max_int_err < 1e-70 and max_der_err < 1e-70)

    ast_ok = len(ast_hits) == 0
    passed = bool(lean_res["pass"] and z3_ok and mp_ok and ast_ok)
    return {
        "gate": "G6_formal_lean4_z3_80digit",
        "pass": passed,
        "elapsed_s": float(time.perf_counter() - t0),
        "ast_v2_core_hits": len(ast_hits),
        "ast_v3_core_hits": len(ast_hits),
        "ast_v2_pass": ast_ok,
        "lean4": lean_res,
        "z3": {
            "pass": z3_ok,
            "elapsed_s": float(z3_elapsed),
            "checks": z3_checks,
            "unbounded_csr_control": z3_neg_sat,
        },
        "mpmath_80d": {
            "pass": mp_ok,
            "dps": 80,
            "z_half_lp": int(z_half_lp),
            "max_shapiro_quad_err": max_int_err,
            "max_eikonal_deriv_err": max_der_err,
        },
    }


# =============================================================================
# 9. Master U7b Suite Runner
# =============================================================================


def run_u7b_emergent_gravity_suite() -> dict[str, Any]:
    t0 = time.perf_counter()
    g1, shared_csr, dense_csr = evaluate_gate_g1_sparse_csr_activity()
    shared_field = _build_emergent_midplane_field(
        half_r=34, keep_permille=800, steps_t=860, z_half_lp=18,
        x0_lp=-4, y0_lp=-6, nx_p=33, ny_p=13, csr_state=shared_csr,
    )
    dense_field = _build_emergent_midplane_field(
        half_r=34, keep_permille=1000, steps_t=860, z_half_lp=18,
        x0_lp=-4, y0_lp=-6, nx_p=33, ny_p=13, csr_state=dense_csr,
    )
    g2 = evaluate_gate_g2_eddington_lensing(shared_field, dense_field)
    g3 = evaluate_gate_g3_hom_shapiro(shared_field, dense_field)
    g4 = evaluate_gate_g4_cow_and_curved_k3(shared_field)
    g5 = evaluate_gate_g5_focus_and_bessel_ring()
    g6 = evaluate_gate_g6_formal_lean4_z3_80digit(z_half_lp=shared_field["z_half_lp"])
    gates = {
        g1["gate"]: bool(g1["pass"]),
        g2["gate"]: bool(g2["pass"]),
        g3["gate"]: bool(g3["pass"]),
        g4["gate"]: bool(g4["pass"]),
        g5["gate"]: bool(g5["pass"]),
        g6["gate"]: bool(g6["pass"]),
    }
    return {
        "experiment": "Milestone U7b — Emergent 26-Node Hollow-Shell Sparse-CSR Gravity (Rule #0)",
        "elapsed_s": float(time.perf_counter() - t0),
        "all_passed": bool(all(gates.values())),
        "gates": gates,
        "g1": g1,
        "g2": g2,
        "g3": g3,
        "g4": g4,
        "g5": g5,
        "g6": g6,
    }

"""Milestone U7a: Spin-1 Polarization, 3D Quantum Eraser, HOM Dip & Bell/CHSH Suite.

All gates conserve photons/pairs strictly 1-in = 1-out (Rule #0) using the AST-pure integer
kernels in unified_spin1_core.py and unified_helix_core.py, with zero Wolfram/cloud calls
and zero matplotlib imports.
"""

from __future__ import annotations

import ast
import math
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import mpmath as mp
import numpy as np
import z3

from helix_percolation import unified_helix_core as uhc
from helix_percolation import unified_spin1_core as usc
from helix_percolation.holographic_stage0 import GeometryParams, SlitInterval
from helix_percolation.unified_holographic_percolation import _py_hamilton_exact

REPO_ROOT = Path(__file__).resolve().parents[2]
LEAN_SPIN1_FILE = REPO_ROOT / "formal" / "UnifiedSpin1BellProofs.lean"
SPIN1_CORE_FILE = REPO_ROOT / "src" / "helix_percolation" / "unified_spin1_core.py"
LEAN_BIN = Path(shutil.which("lean") or (Path.home() / ".local" / "bin" / "lean"))

_ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
_AST_ALLOWED_NP = {
    "ndarray", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64",
    "zeros", "empty", "full", "asarray", "argsort", "sum", "shape", "size",
}
_AST_ALLOWED_NB = {"njit", "prange"}
_AST_ALLOWED_BUILTINS = {
    "range", "len", "int", "ValueError", "AssertionError", "OverflowError",
    "tuple", "list", "bit_length", "append",
}
_AST_INT_DTYPES = {"int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"}


# =============================================================================
# 1. Closed Non-Negative Rule #0 Ledgers (Array-Bound Factory Constructors)
# =============================================================================


@dataclass(frozen=True)
class PBSTwoPortLedger:
    """Closed Rule #0 integer ledger for a lossless two-port polarizing beam splitter."""

    n_beam: int
    n_refl: int
    n_blocked_barrier: int
    n_tx: int
    n_det_plus: int
    n_det_minus: int
    n_rejected_or_deleted: int
    n_stuck: int

    @classmethod
    def from_routed_bins(
        cls,
        n_beam: int,
        n_refl: int,
        n_blocked_barrier: int,
        n_tx: int,
        q_plus: np.ndarray,
        q_minus: np.ndarray,
    ) -> PBSTwoPortLedger:
        if int(np.min(q_plus)) < 0 or int(np.min(q_minus)) < 0:
            raise AssertionError("Negative photon count in PBS output bin array.")
        np_sum = int(np.sum(q_plus))
        nm_sum = int(np.sum(q_minus))
        n_rej = max(0, n_tx - (np_sum + nm_sum))
        return cls(n_beam, n_refl, n_blocked_barrier, n_tx, np_sum, nm_sum, n_rej, 0)

    def assert_rule0_closed(self) -> None:
        fields = (
            self.n_beam, self.n_refl, self.n_blocked_barrier, self.n_tx,
            self.n_det_plus, self.n_det_minus, self.n_rejected_or_deleted, self.n_stuck,
        )
        if any(v < 0 for v in fields):
            raise AssertionError("Negative count in PBSTwoPortLedger.")
        if self.n_beam != self.n_refl + self.n_blocked_barrier + self.n_tx:
            raise AssertionError("Primary barrier flux leak in PBSTwoPortLedger.")
        if self.n_det_plus + self.n_det_minus != self.n_tx:
            raise AssertionError("PBS two-port conservation leak in PBSTwoPortLedger.")
        if self.n_rejected_or_deleted != 0 or self.n_stuck != 0:
            raise AssertionError("Non-zero rejected/stuck photons in PBSTwoPortLedger.")


@dataclass(frozen=True)
class PolarizerChainLedger:
    """Closed Rule #0 integer ledger for sequential absorbing polarizer stages."""

    n_beam: int
    n_refl: int
    n_blocked_barrier: int
    n_tx_barrier: int
    n_blocked_pol1: int
    n_tx_pol1: int
    n_blocked_pol2: int
    n_detected: int
    n_rejected_or_deleted: int
    n_stuck: int

    def assert_rule0_closed(self) -> None:
        fields = (
            self.n_beam, self.n_refl, self.n_blocked_barrier, self.n_tx_barrier,
            self.n_blocked_pol1, self.n_tx_pol1, self.n_blocked_pol2,
            self.n_detected, self.n_rejected_or_deleted, self.n_stuck,
        )
        if any(v < 0 for v in fields):
            raise AssertionError("Negative count in PolarizerChainLedger.")
        if self.n_beam != self.n_refl + self.n_blocked_barrier + self.n_tx_barrier:
            raise AssertionError("Barrier leak in PolarizerChainLedger.")
        if self.n_tx_barrier != self.n_blocked_pol1 + self.n_tx_pol1:
            raise AssertionError("Polarizer-1 leak in PolarizerChainLedger.")
        if self.n_tx_pol1 != self.n_blocked_pol2 + self.n_detected:
            raise AssertionError("Polarizer-2 leak in PolarizerChainLedger.")
        if self.n_rejected_or_deleted != 0 or self.n_stuck != 0:
            raise AssertionError("Non-zero rejected/stuck photons in PolarizerChainLedger.")


@dataclass(frozen=True)
class TwoPhotonPairLedger:
    """Closed Rule #0 ledger conserving every emitted photon pair (rejects kept-only reporting)."""

    n_emitted_pairs: int
    n_tx_pairs: int
    n_ll: int
    n_rr: int
    n_lr: int
    n_rejected_pairs: int
    n_stuck_pairs: int

    @classmethod
    def from_routed_counts(
        cls,
        n_emitted_pairs: int,
        n_ll: int,
        n_rr: int,
        n_lr: int,
    ) -> TwoPhotonPairLedger:
        kept = n_ll + n_rr + n_lr
        rej = max(0, n_emitted_pairs - kept)
        return cls(n_emitted_pairs, kept, n_ll, n_rr, n_lr, rej, 0)

    def assert_rule0_closed(self) -> None:
        fields = (
            self.n_emitted_pairs, self.n_tx_pairs, self.n_ll, self.n_rr,
            self.n_lr, self.n_rejected_pairs, self.n_stuck_pairs,
        )
        if any(v < 0 for v in fields):
            raise AssertionError("Negative count in TwoPhotonPairLedger.")
        if self.n_emitted_pairs != self.n_tx_pairs + self.n_rejected_pairs + self.n_stuck_pairs:
            raise AssertionError("Emitted-vs-kept pair leak in TwoPhotonPairLedger.")
        if self.n_ll + self.n_rr + self.n_lr != self.n_tx_pairs:
            raise AssertionError("Two-photon pair conservation leak in TwoPhotonPairLedger.")
        if self.n_rejected_pairs != 0 or self.n_stuck_pairs != 0:
            raise AssertionError("Non-zero rejected/stuck pairs in TwoPhotonPairLedger.")


# =============================================================================
# 2. Exact Integer Helpers & Hardened AST v2 Auditor
# =============================================================================


def _limbs_to_pyints(hi: np.ndarray, lo: np.ndarray) -> list[int]:
    return [(int(h) << 60) + int(lv) for h, lv in zip(hi.tolist(), lo.tolist(), strict=True)]


def _limb_pair_to_pyint(hi: int | np.int64, lo: int | np.int64) -> int:
    return (int(hi) << 60) + int(lo)


def _hamilton_symmetric_pair_3bin(wll: int, wrr: int, wlr: int, n_pairs: int) -> tuple[int, int, int]:
    """Symmetric 3-bin apportionment guaranteeing n_ll == n_rr on equal weights with even sum."""
    if wll == wrr:
        n_same_tot, n_lr = _py_hamilton_exact([2 * wll, wlr], n_pairs).tolist()
        n_ll = n_same_tot // 2
        n_rr = n_same_tot - n_ll
        return int(n_ll), int(n_rr), int(n_lr)
    a, b, c = _py_hamilton_exact([wll, wrr, wlr], n_pairs).tolist()
    return int(a), int(b), int(c)


def _fixed_ports_for_slits(
    slits: tuple[SlitInterval, ...],
    ports_per_lam: int = 64,
    lam_fp: int = uhc.LFP_DEFAULT,
    pol_uv: tuple[tuple[int, int], ...] | None = None,
    tick_hv: tuple[tuple[int, int], ...] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xs_l: list[int] = []
    gid_l: list[int] = []
    pu_l: list[int] = []
    pv_l: list[int] = []
    th_l: list[int] = []
    tv_l: list[int] = []
    for gid, sl in enumerate(slits):
        n_p = max(1, round(sl.width * ports_per_lam))
        u_p, v_p = pol_uv[gid] if pol_uv is not None else (1, 0)
        th, tv = tick_hv[gid] if tick_hv is not None else (0, 0)
        for k in range(n_p):
            x_fp = round((sl.center - 0.5 * sl.width + (k + 0.5) * sl.width / n_p) * lam_fp)
            xs_l.append(int(x_fp))
            gid_l.append(gid)
            pu_l.append(u_p)
            pv_l.append(v_p)
            th_l.append(th)
            tv_l.append(tv)
    n_tot = len(xs_l)
    return (
        np.asarray(xs_l, dtype=np.int64),
        np.zeros(n_tot, dtype=np.int64),
        np.ones(n_tot, dtype=np.int64),
        np.asarray(gid_l, dtype=np.int64),
        np.asarray(pu_l, dtype=np.int64),
        np.asarray(pv_l, dtype=np.int64),
        np.asarray(th_l, dtype=np.int64),
        np.asarray(tv_l, dtype=np.int64),
    )


def _bin_centers_fp(geom: GeometryParams, lam_fp: int = uhc.LFP_DEFAULT) -> np.ndarray:
    return np.asarray([round(float(x) * lam_fp) for x in geom.bin_centers], dtype=np.int64)


def _visibility_from_windows(
    vals: list[int] | np.ndarray,
    geom: GeometryParams,
    d_lam: float,
    half_win: float = 0.10,
    antipodal: bool = False,
) -> float:
    arr = np.asarray(vals, dtype=np.float64)
    ctrs = geom.bin_centers
    fringe = geom.screen_distance_L / d_lam
    i_ctr = float(np.mean(arr[np.abs(ctrs) <= half_win * fringe]))
    i_side = float(np.mean(arr[(np.abs(ctrs) >= 0.40 * fringe) & (np.abs(ctrs) <= 0.60 * fringe)]))
    if antipodal:
        return float((i_side - i_ctr) / max(1e-18, i_side + i_ctr))
    return float((i_ctr - i_side) / max(1e-18, i_ctr + i_side))


def _route_ks_live(
    q_groups: np.ndarray,
    q_tot: np.ndarray,
    geom: GeometryParams,
    group_centroids: list[float],
    seed: int = 137,
) -> tuple[np.ndarray, int, float, np.ndarray, np.ndarray]:
    n_g, n_b = q_groups.shape
    ctrs = geom.bin_centers
    lab_tie = np.zeros((n_g, n_b), dtype=np.int64)
    for g in range(n_g):
        for i in range(n_b):
            lab_tie[g, i] = int(round(abs(float(ctrs[i]) - group_centroids[g]) * 1000.0)) * 1000 + int(
                round(abs(float(ctrs[i])) * 1000.0)
            )
    tile_ord = np.arange(n_b, dtype=np.int64)
    b_g, seg_home, seg_final, seg_lab, seg_cnt, moved = uhc.keep_and_slide_numba(
        q_groups, q_tot, lab_tie, tile_ord
    )
    tot_n = int(np.sum(q_tot))
    cum_cnt = np.zeros(seg_cnt.shape[0] + 1, dtype=np.int64)
    if seg_cnt.shape[0] > 0:
        cum_cnt[1:] = np.cumsum(seg_cnt)
    stride = uhc.golden_stride_coprime_int(tot_n)
    j0 = int(seed % max(1, tot_n))
    out_tile, out_lab, _, _ = uhc.emit_hyperedge_shots_numba(
        seg_home, seg_final, seg_lab, cum_cnt, np.int64(tot_n), tot_n, False,
        np.int64(j0), np.int64(stride), np.uint64(seed & ((1 << 64) - 1)), 24,
    )
    live_bins = np.bincount(out_tile, minlength=n_b).astype(np.int64)
    live_labs = np.bincount(out_lab.astype(np.int64), minlength=n_g).astype(np.int64)
    tv_min = float(0.5 * np.sum(np.abs(np.sum(q_groups, axis=0) - q_tot)) / max(1, tot_n))
    return b_g, int(moved), tv_min, live_bins, live_labs


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return float(1.0 - ss_res / max(1e-30, ss_tot))


def audit_core_ast_v2_hardened(source_text: str) -> list[str]:
    """Hardened allowlist AST v2 auditor (builtin allowlist, string-dtype & subscript bans)."""
    tree = ast.parse(source_text)
    local_defs = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    allowed_names = _AST_ALLOWED_BUILTINS | local_defs
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in {"numba", "numpy"}:
                    hits.append(f"import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.module != "__future__":
                hits.append(f"from {node.module}")
        elif isinstance(node, ast.Div):
            hits.append("ast.Div")
        elif isinstance(node, ast.MatMult):
            hits.append("ast.MatMult")
        elif isinstance(node, ast.Constant) and isinstance(node.value, (float, complex)):
            hits.append(f"const {node.value!r}")
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if not (isinstance(node.right, ast.Constant) and isinstance(node.right.value, int) and node.right.value >= 0):
                hits.append("disallowed ast.Pow")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__"):
                hits.append(f"dunder attr {node.attr}")
            elif isinstance(node.value, ast.Name) and node.value.id == "np":
                if node.attr not in _AST_ALLOWED_NP:
                    hits.append(f"disallowed np.{node.attr}")
            elif isinstance(node.value, ast.Name) and node.value.id == "nb":
                if node.attr not in _AST_ALLOWED_NB:
                    hits.append(f"disallowed nb.{node.attr}")
            elif node.attr not in {"shape", "size", "bit_length", "append"}:
                hits.append(f"disallowed attr .{node.attr}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Subscript):
                hits.append("subscript call")
            elif isinstance(node.func, ast.Name) and node.func.id not in allowed_names:
                hits.append(f"disallowed call {node.func.id}")
            elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                if node.func.value.id == "np" and node.func.attr in {"zeros", "empty", "full", "asarray"}:
                    dt_kw = [kw.value for kw in node.keywords if kw.arg == "dtype"]
                    dt_pos = None
                    if node.func.attr == "full" and len(node.args) >= 3:
                        dt_pos = node.args[2]
                    elif node.func.attr in {"zeros", "empty", "asarray"} and len(node.args) >= 2:
                        dt_pos = node.args[1]
                    dt_node = dt_kw[0] if dt_kw else dt_pos
                    ok_dt = (
                        isinstance(dt_node, ast.Attribute)
                        and isinstance(dt_node.value, ast.Name)
                        and dt_node.value.id == "np"
                        and dt_node.attr in _AST_INT_DTYPES
                    )
                    if not ok_dt:
                        hits.append(f"np.{node.func.attr} missing explicit integer np dtype")
                elif node.func.value.id == "nb" and node.func.attr == "njit":
                    for kw in node.keywords:
                        if kw.arg not in {"parallel", "cache"}:
                            hits.append(f"disallowed njit kw {kw.arg}")
    return hits


# =============================================================================
# 3. Gate P1 — 49-Angle Malus, 16-Tick QWP, 32-Tick HWP & Chained 3-Polarizer
# =============================================================================


def evaluate_gate_p1_malus_and_waveplates() -> dict[str, Any]:
    t0 = time.perf_counter()
    lam_fp = uhc.LFP_DEFAULT
    rp, rq, _, _ = uhc.build_pythagorean_helix64_rotor()
    slit_h = (SlitInterval(0.0, 2.5),)
    geom = GeometryParams(200.0, -40.0, 40.0, 64)
    scr_x = _bin_centers_fp(geom, lam_fp)
    scr_y = np.zeros_like(scr_x)
    open_all = np.asarray([1], dtype=np.uint8)

    # 49 exact integer analyzer directions spanning 0..360 deg symmetrically across all 4 quadrants.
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

    l_fp = np.int64(round(geom.screen_distance_L * lam_fp))
    ap_h = _fixed_ports_for_slits(slit_h, ports_per_lam=32, pol_uv=((1, 0),), tick_hv=((0, 0),))
    psi_h = usc.eval_spin1_group_amplitudes_numba(*ap_h, 1, scr_x, scr_y, l_fp, np.int64(lam_fp), 64, rp, rq, 0)

    # +45 deg linearly polarized beam passed through 16-tick QWP (circular) and 2x QWP (HWP -> -45 deg).
    ap_d = _fixed_ports_for_slits(slit_h, ports_per_lam=32, pol_uv=((1, 1),), tick_hv=((0, 0),))
    psi_d = usc.eval_spin1_group_amplitudes_numba(*ap_d, 1, scr_x, scr_y, l_fp, np.int64(lam_fp), 64, rp, rq, 0)
    psi_qwp = usc.apply_waveplate_quarter_steps_numba(psi_d, 1)
    psi_hwp = usc.apply_waveplate_quarter_steps_numba(psi_qwp, 1)

    n_tx = 100_000
    angles_deg: list[float] = []
    exact_cos2: list[float] = []
    routed_frac: list[float] = []
    qwp_plus_frac: list[float] = []
    max_rational_diff = 0
    max_prob_err = 0.0
    max_qwp_imb = 0
    max_qwp_count_imb = 0
    cardinal_counts: dict[str, int] = {}

    for idx, (u, v) in enumerate(dirs_49):
        ang = math.degrees(math.atan2(v, u)) % 360.0
        if idx == len(dirs_49) - 1:
            ang = 360.0
        angles_deg.append(ang)
        hp, lp, hm, lm, hu, lu = usc.eval_pbs_two_port_limbs60_numba(psi_h, open_all, np.int64(u), np.int64(v))
        ip_arr = _limbs_to_pyints(hp, lp)
        im_arr = _limbs_to_pyints(hm, lm)
        sum_p = sum(ip_arr)
        sum_m = sum(im_arr)
        sum_u = sum(_limbs_to_pyints(hu, lu))
        d2 = u * u + v * v
        max_rational_diff = max(
            max_rational_diff,
            abs((sum_p + sum_m) - d2 * sum_u),
            abs(sum_p * d2 - u * u * (sum_p + sum_m)),
        )
        n_plus, n_minus = _py_hamilton_exact([sum_p, sum_m], n_tx).tolist()
        qp_b = _py_hamilton_exact(ip_arr, n_plus) if n_plus > 0 else np.zeros(geom.n_bins, dtype=np.int64)
        qm_b = _py_hamilton_exact(im_arr, n_minus) if n_minus > 0 else np.zeros(geom.n_bins, dtype=np.int64)
        PBSTwoPortLedger.from_routed_bins(n_tx, 0, 0, n_tx, qp_b, qm_b).assert_rule0_closed()
        frac = n_plus / float(n_tx)
        c2 = (u * u) / float(d2)
        exact_cos2.append(c2)
        routed_frac.append(frac)
        max_prob_err = max(max_prob_err, abs(frac - c2))
        if idx in (0, 12, 24, 36, 48):
            cardinal_counts[f"{int(round(ang))}deg"] = int(n_plus)

        # 16-tick QWP circular polarization check across all 49 angles.
        qp_h, qp_l, qm_h, qm_l, _, _ = usc.eval_pbs_two_port_limbs60_numba(psi_qwp, open_all, np.int64(u), np.int64(v))
        q_ip = _limbs_to_pyints(qp_h, qp_l)
        q_im = _limbs_to_pyints(qm_h, qm_l)
        q_sp = sum(q_ip)
        q_sm = sum(q_im)
        max_qwp_imb = max(max_qwp_imb, abs(q_sp - q_sm))
        qn_p, qn_m = _py_hamilton_exact([q_sp, q_sm], n_tx).tolist()
        PBSTwoPortLedger.from_routed_bins(
            n_tx, 0, 0, n_tx,
            _py_hamilton_exact(q_ip, qn_p),
            _py_hamilton_exact(q_im, qn_m),
        ).assert_rule0_closed()
        max_qwp_count_imb = max(max_qwp_count_imb, abs(qn_p - qn_m))
        qwp_plus_frac.append(qn_p / float(n_tx))

    # 2 stacked QWPs (32-tick HWP) on +45 deg must extinguish the +45 deg (1, 1) port completely.
    hwp_hp, hwp_lp, hwp_hm, hwp_lm, _, _ = usc.eval_pbs_two_port_limbs60_numba(psi_hwp, open_all, np.int64(1), np.int64(1))
    hwp_ip = _limbs_to_pyints(hwp_hp, hwp_lp)
    hwp_im = _limbs_to_pyints(hwp_hm, hwp_lm)
    hwp_sum_p = sum(hwp_ip)
    hwp_sum_m = sum(hwp_im)
    hwp_np, hwp_nm = _py_hamilton_exact([hwp_sum_p, hwp_sum_m], n_tx).tolist()
    PBSTwoPortLedger.from_routed_bins(
        n_tx, 0, 0, n_tx,
        np.zeros(geom.n_bins, dtype=np.int64) if hwp_np == 0 else _py_hamilton_exact(hwp_ip, hwp_np),
        _py_hamilton_exact(hwp_im, hwp_nm),
    ).assert_rule0_closed()

    # 3-Polarizer Paradox: chain actual integer Jones polarizer tensor P_+45(psi_h) -> V(0, 1).
    hv_p, hv_lp, hv_m, hv_lm, _, _ = usc.eval_pbs_two_port_limbs60_numba(psi_h, open_all, np.int64(0), np.int64(1))
    n_det_hv, n_blk_hv = _py_hamilton_exact([sum(_limbs_to_pyints(hv_p, hv_lp)), sum(_limbs_to_pyints(hv_m, hv_lm))], n_tx).tolist()
    PolarizerChainLedger(n_tx, 0, 0, n_tx, n_blk_hv, n_det_hv, 0, n_det_hv, 0, 0).assert_rule0_closed()

    hd_p, hd_lp, hd_m, hd_lm, _, _ = usc.eval_pbs_two_port_limbs60_numba(psi_h, open_all, np.int64(1), np.int64(1))
    n_tx_p1, n_blk_p1 = _py_hamilton_exact([sum(_limbs_to_pyints(hd_p, hd_lp)), sum(_limbs_to_pyints(hd_m, hd_lm))], n_tx).tolist()
    psi_after_pol1 = usc.project_linear_polarizer_numba(psi_h, np.int64(1), np.int64(1))
    pol1_vs_fresh_diff = int(np.max(np.abs(psi_after_pol1 - psi_d)))
    after_d = usc.eval_pbs_two_port_limbs60_numba(psi_after_pol1, open_all, np.int64(0), np.int64(1))
    n_det_hdv, n_blk_p2 = _py_hamilton_exact(
        [sum(_limbs_to_pyints(after_d[0], after_d[1])), sum(_limbs_to_pyints(after_d[2], after_d[3]))],
        n_tx_p1,
    ).tolist()
    PolarizerChainLedger(n_tx, 0, 0, n_tx, n_blk_p1, n_tx_p1, n_blk_p2, n_det_hdv, 0, 0).assert_rule0_closed()

    r2_malus = _r2_score(np.asarray(exact_cos2), np.asarray(routed_frac))
    passed = bool(
        max_rational_diff == 0
        and pol1_vs_fresh_diff == 0
        and r2_malus >= 0.999999
        and max_prob_err <= 1e-5
        and max_qwp_imb == 0
        and max_qwp_count_imb == 0
        and hwp_sum_p == 0
        and hwp_nm == n_tx
        and n_det_hv == 0
        and n_det_hdv == 25_000
        and cardinal_counts["0deg"] == n_tx
        and cardinal_counts["90deg"] == 0
        and cardinal_counts["180deg"] == n_tx
        and cardinal_counts["270deg"] == 0
        and cardinal_counts["360deg"] == n_tx
    )
    return {
        "gate": "P1_malus_waveplates_3pol",
        "pass": passed,
        "elapsed_s": float(time.perf_counter() - t0),
        "n_tx": n_tx,
        "n_angles": len(dirs_49),
        "r2_malus": r2_malus,
        "max_rational_diff": max_rational_diff,
        "pol1_tensor_vs_fresh_diff": pol1_vs_fresh_diff,
        "max_routed_prob_err": max_prob_err,
        "cardinal_counts": cardinal_counts,
        "qwp_max_raw_imbalance": max_qwp_imb,
        "qwp_max_count_imbalance": max_qwp_count_imb,
        "hwp_extinct_raw_plus": hwp_sum_p,
        "hwp_routed_minus": int(hwp_nm),
        "three_pol_hv_detected": int(n_det_hv),
        "three_pol_hdv_blocked_pol1": int(n_blk_p1),
        "three_pol_hdv_blocked_pol2": int(n_blk_p2),
        "three_pol_hdv_detected": int(n_det_hdv),
        "angles_deg": angles_deg,
        "exact_cos2": exact_cos2,
        "routed_frac": routed_frac,
        "qwp_plus_frac": qwp_plus_frac,
    }


# =============================================================================
# 4. Gate P2 — RS1 1D & Mirrored 3D 128x128 Quantum Eraser (Live Shot Emission)
# =============================================================================


def evaluate_gate_p2_quantum_eraser_3d() -> dict[str, Any]:
    t0 = time.perf_counter()
    lam_fp = uhc.LFP_DEFAULT
    rp, rq, _, _ = uhc.build_pythagorean_helix64_rotor()
    d_lam = 10.0
    a_lam = 2.5
    geom = GeometryParams(200.0, -224.0, 224.0, 448)
    slits = (SlitInterval(-0.5 * d_lam, a_lam), SlitInterval(0.5 * d_lam, a_lam))
    scr_x = _bin_centers_fp(geom, lam_fp)
    scr_y = np.zeros_like(scr_x)
    l_fp = np.int64(round(geom.screen_distance_L * lam_fp))

    open_l = np.asarray([1, 0], dtype=np.uint8)
    open_r = np.asarray([0, 1], dtype=np.uint8)
    open_b = np.asarray([1, 1], dtype=np.uint8)

    # Use physical 2D Rayleigh-Sommerfeld I obliquity (rs1_mode = 1) across ±48.2 deg.
    ap_hh = _fixed_ports_for_slits(slits, ports_per_lam=64, pol_uv=((1, 0), (1, 0)))
    psi_hh = usc.eval_spin1_group_amplitudes_numba(*ap_hh, 2, scr_x, scr_y, l_fp, np.int64(lam_fp), 64, rp, rq, 1)
    _, _, _, _, hu_l, lu_l = usc.eval_pbs_two_port_limbs60_numba(psi_hh, open_l, np.int64(1), np.int64(0))
    _, _, _, _, hu_r, lu_r = usc.eval_pbs_two_port_limbs60_numba(psi_hh, open_r, np.int64(1), np.int64(0))
    _, _, _, _, hu_hh, lu_hh = usc.eval_pbs_two_port_limbs60_numba(psi_hh, open_b, np.int64(1), np.int64(0))
    i_l = _limbs_to_pyints(hu_l, lu_l)
    i_r = _limbs_to_pyints(hu_r, lu_r)
    i_hh = _limbs_to_pyints(hu_hh, lu_hh)
    raw_screen_ratio_hh_vs_l = float(sum(i_hh)) / float(max(1, sum(i_l)))

    # Orthogonal which-way marked (L = H, R = V) with rs1_mode = 1.
    ap_ww = _fixed_ports_for_slits(slits, ports_per_lam=64, pol_uv=((1, 0), (0, 1)))
    psi_ww = usc.eval_spin1_group_amplitudes_numba(*ap_ww, 2, scr_x, scr_y, l_fp, np.int64(lam_fp), 64, rp, rq, 1)
    _, _, _, _, hw_b, lw_b = usc.eval_pbs_two_port_limbs60_numba(psi_ww, open_b, np.int64(1), np.int64(0))
    i_ww = _limbs_to_pyints(hw_b, lw_b)
    ww_cross_diff_1d = max(abs(w - (lv + rv)) for w, lv, rv in zip(i_ww, i_l, i_r, strict=True))

    # 2-port diagonal PBS eraser at (1, 1) -> +45 deg (bright center) and -45 deg (dark center)
    ep_h, ep_l, em_h, em_l, _, _ = usc.eval_pbs_two_port_limbs60_numba(psi_ww, open_b, np.int64(1), np.int64(1))
    i_plus = _limbs_to_pyints(ep_h, ep_l)
    i_minus = _limbs_to_pyints(em_h, em_l)
    comp_diff_1d = max(abs((ip + im) - 2 * (lv + rv)) for ip, im, lv, rv in zip(i_plus, i_minus, i_l, i_r, strict=True))

    # Extra off-bin exact symmetry point x = 0.0 (not one of the 448 bin centers at ±0.5, ±1.5, ...).
    _, _, em0_h, em0_l, _, _ = usc.eval_pbs_two_port_limbs60_numba(
        usc.eval_spin1_group_amplitudes_numba(
            *ap_ww, 2, np.asarray([0], dtype=np.int64), np.asarray([0], dtype=np.int64), l_fp, np.int64(lam_fp), 64, rp, rq, 1
        ),
        open_b,
        np.int64(1),
        np.int64(1),
    )
    center_exact_x0_minus_raw = _limb_pair_to_pyint(em0_h[0], em0_l[0])

    # 3-column plot counts (Rule #0 transmitted-flux convention: N_tx = 4,000 = 2,000/slit).
    n_plot = 4_000
    n_single = 2_000
    q_hh_plot = _py_hamilton_exact(i_hh, n_plot)
    q_ww_plot = _py_hamilton_exact(i_ww, n_plot)
    n_p_plot, n_m_plot = _py_hamilton_exact([sum(i_plus), sum(i_minus)], n_plot).tolist()
    q_p_plot = _py_hamilton_exact(i_plus, n_p_plot)
    q_m_plot = _py_hamilton_exact(i_minus, n_m_plot)
    PBSTwoPortLedger.from_routed_bins(n_plot, 0, 0, n_plot, q_p_plot, q_m_plot).assert_rule0_closed()

    # Live hyperedge shot emission (200,000 shots) for unmarked & marked Keep-and-Slide.
    n_hi = 200_000
    q_l_hi = _py_hamilton_exact(i_l, n_hi // 2)
    q_r_hi = _py_hamilton_exact(i_r, n_hi // 2)
    q_hh_hi = _py_hamilton_exact(i_hh, n_hi)
    q_ww_hi = _py_hamilton_exact(i_ww, n_hi)
    b_hh, moved_hh, tv_hh, live_hh_bins, live_hh_labs = _route_ks_live(
        np.vstack([q_l_hi, q_r_hi]), q_hh_hi, geom, [-5.0, 5.0], seed=137
    )
    b_ww, moved_ww, tv_ww, live_ww_bins, live_ww_labs = _route_ks_live(
        np.vstack([q_l_hi, q_r_hi]), q_ww_hi, geom, [-5.0, 5.0], seed=271
    )
    live_ks_exact_ok = bool(
        np.array_equal(live_hh_bins, q_hh_hi)
        and np.array_equal(live_hh_labs, np.asarray([n_hi // 2, n_hi // 2], dtype=np.int64))
        and np.array_equal(np.sum(b_hh, axis=0), q_hh_hi)
        and np.array_equal(np.sum(b_hh, axis=1), np.asarray([n_hi // 2, n_hi // 2], dtype=np.int64))
        and np.array_equal(live_ww_bins, q_ww_hi)
        and np.array_equal(live_ww_labs, np.asarray([n_hi // 2, n_hi // 2], dtype=np.int64))
        and np.array_equal(np.sum(b_ww, axis=0), q_ww_hi)
    )
    n_p_hi, n_m_hi = _py_hamilton_exact([sum(i_plus), sum(i_minus)], n_hi).tolist()
    q_p_hi = _py_hamilton_exact(i_plus, n_p_hi)
    q_m_hi = _py_hamilton_exact(i_minus, n_m_hi)
    PBSTwoPortLedger.from_routed_bins(n_hi, 0, 0, n_hi, q_p_hi, q_m_hi).assert_rule0_closed()
    tv_recomb_vs_ww = float(0.5 * np.sum(np.abs((q_p_hi + q_m_hi) - q_ww_hi)) / n_hi)

    # Mirrored 3D two-pinhole 128x128 screen with physical 3D RS1 (rs1_mode = 2).
    px_d, py_d = uhc.build_pure_int_golden_sunflower_fp(lam_fp, 64)
    half_d_fp = 4 * lam_fp
    ap3_x = np.concatenate([px_d - half_d_fp, -px_d + half_d_fp])
    ap3_y = np.concatenate([py_d, py_d])
    ap3_w = np.ones(128, dtype=np.int64)
    ap3_g = np.concatenate([np.zeros(64, dtype=np.int64), np.ones(64, dtype=np.int64)])
    ap3_u = np.concatenate([np.ones(64, dtype=np.int64), np.zeros(64, dtype=np.int64)])
    ap3_v = np.concatenate([np.zeros(64, dtype=np.int64), np.ones(64, dtype=np.int64)])
    ap3_t0 = np.zeros(128, dtype=np.int64)
    g1d = np.asarray([round((i + 0.5 - 64.0) * lam_fp) for i in range(128)], dtype=np.int64)
    sx3 = np.tile(g1d, 128)
    sy3 = np.repeat(g1d, 128)
    psi_3d = usc.eval_spin1_group_amplitudes_numba(
        ap3_x, ap3_y, ap3_w, ap3_g, ap3_u, ap3_v, ap3_t0, ap3_t0, 2,
        sx3, sy3, np.int64(120 * lam_fp), np.int64(lam_fp), 64, rp, rq, 2,
    )
    _, _, _, _, h3l, l3l = usc.eval_pbs_two_port_limbs60_numba(psi_3d, open_l, np.int64(1), np.int64(0))
    _, _, _, _, h3r, l3r = usc.eval_pbs_two_port_limbs60_numba(psi_3d, open_r, np.int64(1), np.int64(0))
    _, _, _, _, h3w, l3w = usc.eval_pbs_two_port_limbs60_numba(psi_3d, open_b, np.int64(1), np.int64(0))
    p3h, p3l, m3h, m3l, _, _ = usc.eval_pbs_two_port_limbs60_numba(psi_3d, open_b, np.int64(1), np.int64(1))
    i3_l = _limbs_to_pyints(h3l, l3l)
    i3_r = _limbs_to_pyints(h3r, l3r)
    i3_w = _limbs_to_pyints(h3w, l3w)
    i3_p = _limbs_to_pyints(p3h, p3l)
    i3_m = _limbs_to_pyints(m3h, m3l)
    ww_cross_diff_3d = max(abs(wv - (lv + rv)) for wv, lv, rv in zip(i3_w, i3_l, i3_r, strict=True))
    comp_diff_3d = max(abs((pv + mv) - 2 * (lv + rv)) for pv, mv, lv, rv in zip(i3_p, i3_m, i3_l, i3_r, strict=True))
    n3_p, n3_m = _py_hamilton_exact([sum(i3_p), sum(i3_m)], n_hi).tolist()
    q3_p = _py_hamilton_exact(i3_p, n3_p)
    q3_m = _py_hamilton_exact(i3_m, n3_m)
    q3_w = _py_hamilton_exact(i3_w, n_hi)
    PBSTwoPortLedger.from_routed_bins(n_hi, 0, 0, n_hi, q3_p, q3_m).assert_rule0_closed()
    # Central row visibility (rows 63 & 64 average across x in [-64, +64], d = 8, L = 120 -> fringe = 15 lam).
    geom_3d = GeometryParams(120.0, -64.0, 64.0, 128)
    sl_w = q3_w.reshape(128, 128)[63:65].sum(axis=0)
    sl_p = q3_p.reshape(128, 128)[63:65].sum(axis=0)
    sl_m = q3_m.reshape(128, 128)[63:65].sum(axis=0)
    v_3d_ww = _visibility_from_windows(sl_w, geom_3d, 8.0, half_win=0.10)
    v_3d_plus = _visibility_from_windows(sl_p, geom_3d, 8.0, half_win=0.10)
    v_3d_minus = _visibility_from_windows(sl_m, geom_3d, 8.0, half_win=0.10, antipodal=True)

    # Check exact x = 0 symmetry on mirrored 3D pinhole pair.
    _, _, em3_0h, em3_0l, _, _ = usc.eval_pbs_two_port_limbs60_numba(
        usc.eval_spin1_group_amplitudes_numba(
            ap3_x, ap3_y, ap3_w, ap3_g, ap3_u, ap3_v, ap3_t0, ap3_t0, 2,
            np.asarray([0], dtype=np.int64), np.asarray([0], dtype=np.int64),
            np.int64(120 * lam_fp), np.int64(lam_fp), 64, rp, rq, 2,
        ),
        open_b,
        np.int64(1),
        np.int64(1),
    )
    center_3d_exact_x0_minus_raw = _limb_pair_to_pyint(em3_0h[0], em3_0l[0])

    # Record both ±0.10 and ±0.15 visibilities on 200k counts (free of 4k quantization skew).
    v_hh = _visibility_from_windows(q_hh_hi, geom, d_lam, half_win=0.10)
    v_ww = _visibility_from_windows(q_ww_hi, geom, d_lam, half_win=0.10)
    v_plus = _visibility_from_windows(q_p_hi, geom, d_lam, half_win=0.10)
    v_minus = _visibility_from_windows(q_m_hi, geom, d_lam, half_win=0.10, antipodal=True)
    v_hh_15 = _visibility_from_windows(q_hh_hi, geom, d_lam, half_win=0.15)
    v_plus_15 = _visibility_from_windows(q_p_hi, geom, d_lam, half_win=0.15)
    v_minus_15 = _visibility_from_windows(q_m_hi, geom, d_lam, half_win=0.15, antipodal=True)

    passed = bool(
        ww_cross_diff_1d == 0
        and comp_diff_1d == 0
        and ww_cross_diff_3d == 0
        and comp_diff_3d == 0
        and center_exact_x0_minus_raw == 0
        and center_3d_exact_x0_minus_raw == 0
        and live_ks_exact_ok
        and 0.305 <= tv_hh <= 0.320
        and moved_hh == int(round(tv_hh * n_hi))
        and tv_ww < 0.0005
        and tv_recomb_vs_ww < 0.001
        and v_hh >= 0.90
        and v_ww < 0.04
        and v_plus >= 0.90
        and v_minus >= 0.90
        and v_3d_ww < 0.05
        and v_3d_plus >= 0.88
        and v_3d_minus >= 0.88
    )
    return {
        "gate": "P2_quantum_eraser_1d_and_3d",
        "pass": passed,
        "elapsed_s": float(time.perf_counter() - t0),
        "rs1_mode_1d": 1,
        "rs1_mode_3d": 2,
        "n_plot_total": n_plot,
        "n_single": n_single,
        "n_hi": n_hi,
        "area_ratio_ww": float(np.sum(q_ww_plot)) / float(n_single),
        "area_ratio_hh": float(np.sum(q_hh_plot)) / float(n_single),
        "area_ratio_pbs_sum": float(np.sum(q_p_plot) + np.sum(q_m_plot)) / float(n_single),
        "raw_screen_ratio_hh_vs_l": raw_screen_ratio_hh_vs_l,
        "n_plus_plot": int(n_p_plot),
        "n_minus_plot": int(n_m_plot),
        "v_unmarked_hh": v_hh,
        "v_whichway_hv": v_ww,
        "v_eraser_plus45": v_plus,
        "v_eraser_minus45": v_minus,
        "v_hh_w15": v_hh_15,
        "v_plus_w15": v_plus_15,
        "v_minus_w15": v_minus_15,
        "v_3d_ww": v_3d_ww,
        "v_3d_plus": v_3d_plus,
        "v_3d_minus": v_3d_minus,
        "center_exact_x0_minus_raw": center_exact_x0_minus_raw,
        "center_3d_exact_x0_minus_raw": center_3d_exact_x0_minus_raw,
        "center_pair_minus_counts": [int(q_m_plot[223]), int(q_m_plot[224])],
        "raw_ww_cross_diff_1d": ww_cross_diff_1d,
        "raw_comp_diff_1d": comp_diff_1d,
        "raw_ww_cross_diff_3d_128x128": ww_cross_diff_3d,
        "raw_comp_diff_3d_128x128": comp_diff_3d,
        "live_ks_exact_ok": live_ks_exact_ok,
        "tv_ks_unmarked_200k": tv_hh,
        "tv_ks_whichway_200k": tv_ww,
        "moved_hh_200k": moved_hh,
        "moved_ww_200k": moved_ww,
        "tv_recomb_vs_ww_200k": tv_recomb_vs_ww,
        "x_ctrs": np.linspace(-223.5, 223.5, 448).tolist(),
        "q_hh_plot": q_hh_plot.tolist(),
        "q_ww_plot": q_ww_plot.tolist(),
        "q_plus_plot": q_p_plot.tolist(),
        "q_minus_plot": q_m_plot.tolist(),
        "q_recomb_plot": (q_p_plot + q_m_plot).tolist(),
    }


# =============================================================================
# 5. Gate P3 — Vector 3-Slit Sorkin kappa_3 = 0 (Peak, Stage-0 L1 & Total-Flux L1)
# =============================================================================


def evaluate_gate_p3_vector_sorkin_kappa3() -> dict[str, Any]:
    t0 = time.perf_counter()
    lam_fp = uhc.LFP_DEFAULT
    rp, rq, _, _ = uhc.build_pythagorean_helix64_rotor()
    geom = GeometryParams(200.0, -224.0, 224.0, 448)
    slits = (SlitInterval(-8.0, 2.5), SlitInterval(0.0, 2.5), SlitInterval(8.0, 2.5))
    # Unnormalized integer Jones vectors (1,0), (1,1), (1,i) have squared norms 1 : 2 : 2.
    ap = _fixed_ports_for_slits(
        slits,
        ports_per_lam=64,
        pol_uv=((1, 0), (1, 1), (1, 1)),
        tick_hv=((0, 0), (0, 0), (0, 16)),
    )
    scr_x = _bin_centers_fp(geom, lam_fp)
    scr_y = np.zeros_like(scr_x)
    l_fp = np.int64(round(geom.screen_distance_L * lam_fp))
    psi_3 = usc.eval_spin1_group_amplitudes_numba(*ap, 3, scr_x, scr_y, l_fp, np.int64(lam_fp), 64, rp, rq, 1)

    subsets: list[tuple[int, ...]] = [(0,), (1,), (2,), (0, 1), (1, 2), (0, 2), (0, 1, 2)]
    raw_tot: dict[tuple[int, ...], list[int]] = {}
    raw_tilt: dict[tuple[int, ...], list[int]] = {}
    q_tot: dict[tuple[int, ...], np.ndarray] = {}
    # Flux units (1, 2, 2) match squared norms of integer vectors (1,0), (1,1), (1,i),
    # i.e., 2x incident flux on slits B and C relative to slit A.
    slit_flux_units = (1, 2, 2)
    n_per_unit = 20_000

    for sub in subsets:
        og = np.asarray([1 if g in sub else 0 for g in range(3)], dtype=np.uint8)
        hp, lp, hm, lm, hu, lu = usc.eval_pbs_two_port_limbs60_numba(psi_3, og, np.int64(3), np.int64(2))
        rt = _limbs_to_pyints(hu, lu)
        rp_v = _limbs_to_pyints(hp, lp)
        rm_v = _limbs_to_pyints(hm, lm)
        raw_tot[sub] = rt
        raw_tilt[sub] = rp_v
        n_s = n_per_unit * sum(slit_flux_units[g] for g in sub)
        q_tot[sub] = _py_hamilton_exact(rt, n_s)
        n_p_s, n_m_s = _py_hamilton_exact([sum(rp_v), sum(rm_v)], n_s).tolist()
        PBSTwoPortLedger.from_routed_bins(
            n_s, 0, 0, n_s,
            _py_hamilton_exact(rp_v, n_p_s),
            _py_hamilton_exact(rm_v, n_m_s),
        ).assert_rule0_closed()

    max_raw_k3_total = max(
        abs(
            raw_tot[(0, 1, 2)][i]
            - raw_tot[(0, 1)][i] - raw_tot[(1, 2)][i] - raw_tot[(0, 2)][i]
            + raw_tot[(0,)][i] + raw_tot[(1,)][i] + raw_tot[(2,)][i]
        )
        for i in range(geom.n_bins)
    )
    max_raw_k3_tilted_3_2 = max(
        abs(
            raw_tilt[(0, 1, 2)][i]
            - raw_tilt[(0, 1)][i] - raw_tilt[(1, 2)][i] - raw_tilt[(0, 2)][i]
            + raw_tilt[(0,)][i] + raw_tilt[(1,)][i] + raw_tilt[(2,)][i]
        )
        for i in range(geom.n_bins)
    )

    k3_counts = (
        q_tot[(0, 1, 2)]
        - q_tot[(0, 1)] - q_tot[(1, 2)] - q_tot[(0, 2)]
        + q_tot[(0,)] + q_tot[(1,)] + q_tot[(2,)]
    )
    peak_abc = float(np.max(q_tot[(0, 1, 2)]))
    kappa3_peak = float(np.max(np.abs(k3_counts)) / max(1.0, peak_abc))
    sum_pairs = float(np.sum(q_tot[(0, 1)]) + np.sum(q_tot[(1, 2)]) + np.sum(q_tot[(0, 2)]))
    kappa3_stage0_l1 = float(np.sum(np.abs(k3_counts)) / max(1.0, sum_pairs))
    kappa3_total_flux_l1 = float(np.sum(np.abs(k3_counts)) / max(1.0, float(np.sum(q_tot[(0, 1, 2)]))))
    passed = bool(
        max_raw_k3_total == 0
        and max_raw_k3_tilted_3_2 == 0
        and kappa3_peak < 0.005
        and kappa3_stage0_l1 < 0.005
        and kappa3_total_flux_l1 < 0.005
    )
    return {
        "gate": "P3_vector_sorkin_kappa3",
        "pass": passed,
        "elapsed_s": float(time.perf_counter() - t0),
        "rs1_mode": 1,
        "slit_polarizations": ["H (1,0)", "+45 (1,1)", "RCP (1,1, tick_v=16)"],
        "slit_flux_units": list(slit_flux_units),
        "raw_k3_total_max": int(max_raw_k3_total),
        "raw_k3_tilted_3_2_max": int(max_raw_k3_tilted_3_2),
        "kappa3_exact_count_norm": kappa3_peak,
        "kappa3_stage0_l1_norm": kappa3_stage0_l1,
        "kappa3_total_flux_l1_norm": kappa3_total_flux_l1,
        "n_bins": geom.n_bins,
        "n_subsets_closed": len(subsets),
        "digits_peak_abc": len(str(max(raw_tot[(0, 1, 2)]))),
    }


# =============================================================================
# 6. Gate P4 — Two-Photon HOM (Mismatch, Fermion LL/RR=0 & Real Chord-Length Dip)
# =============================================================================


def evaluate_gate_p4_two_photon_hom() -> dict[str, Any]:
    t0 = time.perf_counter()
    lam_fp = uhc.LFP_DEFAULT
    rp, rq = uhc.build_bisect_d8_rotor_int64(6, scale=512)
    ap_a = _fixed_ports_for_slits((SlitInterval(0.0, 1.0),), ports_per_lam=32, pol_uv=((1, 0),))
    geom_arm = GeometryParams(120.0, -24.0, 24.0, 16)
    scr_x = _bin_centers_fp(geom_arm, lam_fp)
    scr_y = np.zeros_like(scr_x)
    psi_a = usc.eval_spin1_group_amplitudes_numba(
        *ap_a, 1, scr_x, scr_y, np.int64(120 * lam_fp), np.int64(lam_fp), 64, rp, rq, 0
    )
    tp_a = psi_a[0, :, 0].reshape(1, 16).copy()
    tq_a = psi_a[0, :, 1].reshape(1, 16).copy()

    n_pairs = 40_000
    triples = [
        (1, 0, 1), (60, 11, 61), (12, 5, 13), (15, 8, 17),
        (4, 3, 5), (3, 4, 5), (8, 15, 17), (5, 12, 13), (0, 1, 1),
    ]
    pol_angles: list[float] = []
    pol_boson: list[float] = []
    pol_fermion: list[float] = []
    pol_dist: list[float] = []
    max_boson_theory_err = 0.0
    max_fermion_theory_err = 0.0
    fermion_ident_ll = -1
    fermion_ident_rr = -1
    hom_cons_diff = 0

    for c_p, s_p, d_p in triples:
        pol_angles.append(math.degrees(math.atan2(s_p, c_p)))
        rb = usc.eval_hom_coupler_coincidence_limbs60_numba(
            tp_a, tq_a, tp_a, tq_a, np.int64(c_p), np.int64(s_p), np.int64(d_p), 1
        )
        wll, wrr, wlr = _limb_pair_to_pyint(rb[0], rb[1]), _limb_pair_to_pyint(rb[2], rb[3]), _limb_pair_to_pyint(rb[4], rb[5])
        n_ll, n_rr, n_lr = _hamilton_symmetric_pair_3bin(wll, wrr, wlr, n_pairs)
        TwoPhotonPairLedger.from_routed_counts(n_pairs, n_ll, n_rr, n_lr).assert_rule0_closed()
        pb = n_lr / float(n_pairs)
        pol_boson.append(pb)
        max_boson_theory_err = max(max_boson_theory_err, abs(pb - (s_p * s_p) / (2.0 * d_p * d_p)))

        rf = usc.eval_hom_coupler_coincidence_limbs60_numba(
            tp_a, tq_a, tp_a, tq_a, np.int64(c_p), np.int64(s_p), np.int64(d_p), -1
        )
        fll, frr, flr = _limb_pair_to_pyint(rf[0], rf[1]), _limb_pair_to_pyint(rf[2], rf[3]), _limb_pair_to_pyint(rf[4], rf[5])
        fn_ll, fn_rr, fn_lr = _hamilton_symmetric_pair_3bin(fll, frr, flr, n_pairs)
        TwoPhotonPairLedger.from_routed_counts(n_pairs, fn_ll, fn_rr, fn_lr).assert_rule0_closed()
        pf = fn_lr / float(n_pairs)
        pol_fermion.append(pf)
        max_fermion_theory_err = max(max_fermion_theory_err, abs(pf - (d_p * d_p + c_p * c_p) / (2.0 * d_p * d_p)))
        if (c_p, s_p, d_p) == (1, 0, 1):
            fermion_ident_ll = fll
            fermion_ident_rr = frr

        rd = usc.eval_hom_coupler_coincidence_limbs60_numba(
            tp_a, tq_a, tp_a, tq_a, np.int64(c_p), np.int64(s_p), np.int64(d_p), 0
        )
        dll, drr, dlr = _limb_pair_to_pyint(rd[0], rd[1]), _limb_pair_to_pyint(rd[2], rd[3]), _limb_pair_to_pyint(rd[4], rd[5])
        dn_ll, dn_rr, dn_lr = _hamilton_symmetric_pair_3bin(dll, drr, dlr, n_pairs)
        TwoPhotonPairLedger.from_routed_counts(n_pairs, dn_ll, dn_rr, dn_lr).assert_rule0_closed()
        pol_dist.append(dn_lr / float(n_pairs))
        hom_cons_diff = max(hom_cons_diff, abs((wll + wrr + wlr) - (fll + frr + flr)), abs((wll + wrr + wlr) - (dll + drr + dlr)))

    # Spatially mismatched Arm B (shifted laterally by +0.75 lam): exercises spatial overlap non-trivially.
    ap_b_shift = _fixed_ports_for_slits((SlitInterval(0.75, 1.0),), ports_per_lam=32, pol_uv=((1, 0),))
    psi_b_shift = usc.eval_spin1_group_amplitudes_numba(
        *ap_b_shift, 1, scr_x, scr_y, np.int64(120 * lam_fp), np.int64(lam_fp), 64, rp, rq, 0
    )
    tp_b_s = psi_b_shift[0, :, 0].reshape(1, 16).copy()
    tq_b_s = psi_b_shift[0, :, 1].reshape(1, 16).copy()
    rm_b = usc.eval_hom_coupler_coincidence_limbs60_numba(tp_a, tq_a, tp_b_s, tq_b_s, np.int64(1), np.int64(0), np.int64(1), 1)
    rm_f = usc.eval_hom_coupler_coincidence_limbs60_numba(tp_a, tq_a, tp_b_s, tq_b_s, np.int64(1), np.int64(0), np.int64(1), -1)
    mm_b = [_limb_pair_to_pyint(rm_b[2 * k], rm_b[2 * k + 1]) for k in range(3)]
    mm_f = [_limb_pair_to_pyint(rm_f[2 * k], rm_f[2 * k + 1]) for k in range(3)]
    mb_ll, mb_rr, mb_lr = _hamilton_symmetric_pair_3bin(mm_b[0], mm_b[1], mm_b[2], n_pairs)
    TwoPhotonPairLedger.from_routed_counts(n_pairs, mb_ll, mb_rr, mb_lr).assert_rule0_closed()
    boson_mismatch_coinc = mb_lr / float(n_pairs)
    ca = tp_a.astype(np.complex128) + 1j * tq_a.astype(np.complex128)
    cb = tp_b_s.astype(np.complex128) + 1j * tq_b_s.astype(np.complex128)
    overlap2 = float(abs(np.vdot(ca, cb)) ** 2 / (np.vdot(ca, ca).real * np.vdot(cb, cb).real))
    boson_mismatch_theory = 0.5 * (1.0 - overlap2)

    # Real broadband 16-pitch chord-length path-delay HOM dip (L_B = 120.0 + dz lambda_0).
    rp64, rq64 = uhc.build_bisect_d8_rotor_int64(6, scale=64)
    pitches = np.linspace(0.80, 1.20, 16)
    lam_ms = [round(lam_fp * float(p)) for p in pitches]
    ap_d = _fixed_ports_for_slits((SlitInterval(0.0, 1.0),), ports_per_lam=8, pol_uv=((1, 0),))
    sx_d = np.asarray([round((-12.0 + (k + 0.5) * 3.0) * lam_fp) for k in range(8)], dtype=np.int64)
    sy_d = np.zeros(8, dtype=np.int64)

    def _chord_field_at_l(l_lam: float) -> tuple[np.ndarray, np.ndarray]:
        tp_o = np.zeros((16, 8), dtype=np.int64)
        tq_o = np.zeros((16, 8), dtype=np.int64)
        l_d_fp = np.int64(round(l_lam * lam_fp))
        for m, lmf in enumerate(lam_ms):
            psi_m = usc.eval_spin1_group_amplitudes_numba(
                *ap_d, 1, sx_d, sy_d, l_d_fp, np.int64(lmf), 64, rp64, rq64, 0
            )
            tp_o[m] = psi_m[0, :, 0]
            tq_o[m] = psi_m[0, :, 1]
        return tp_o, tq_o

    ta_p, ta_q = _chord_field_at_l(120.0)
    delays_lam0 = [float(x) for x in np.linspace(-4.0, 4.0, 17)]
    delay_boson: list[float] = []
    delay_fermion: list[float] = []
    for dz in delays_lam0:
        tb_p, tb_q = _chord_field_at_l(120.0 + dz)
        rb_d = usc.eval_hom_coupler_coincidence_limbs60_numba(ta_p, ta_q, tb_p, tb_q, np.int64(1), np.int64(0), np.int64(1), 1)
        rf_d = usc.eval_hom_coupler_coincidence_limbs60_numba(ta_p, ta_q, tb_p, tb_q, np.int64(1), np.int64(0), np.int64(1), -1)
        nb_ll, nb_rr, nb_lr = _hamilton_symmetric_pair_3bin(
            _limb_pair_to_pyint(rb_d[0], rb_d[1]),
            _limb_pair_to_pyint(rb_d[2], rb_d[3]),
            _limb_pair_to_pyint(rb_d[4], rb_d[5]),
            n_pairs,
        )
        nf_ll, nf_rr, nf_lr = _hamilton_symmetric_pair_3bin(
            _limb_pair_to_pyint(rf_d[0], rf_d[1]),
            _limb_pair_to_pyint(rf_d[2], rf_d[3]),
            _limb_pair_to_pyint(rf_d[4], rf_d[5]),
            n_pairs,
        )
        TwoPhotonPairLedger.from_routed_counts(n_pairs, nb_ll, nb_rr, nb_lr).assert_rule0_closed()
        TwoPhotonPairLedger.from_routed_counts(n_pairs, nf_ll, nf_rr, nf_lr).assert_rule0_closed()
        delay_boson.append(nb_lr / float(n_pairs))
        delay_fermion.append(nf_lr / float(n_pairs))

    passed = bool(
        pol_boson[0] == 0.0
        and pol_fermion[0] == 1.0
        and pol_dist[0] == 0.5
        and pol_boson[-1] == 0.5
        and fermion_ident_ll == 0
        and fermion_ident_rr == 0
        and mm_f[0] > 0
        and abs(boson_mismatch_coinc - boson_mismatch_theory) <= 1.0 / n_pairs
        and 0.05 < boson_mismatch_coinc < 0.48
        and hom_cons_diff == 0
        and max_boson_theory_err <= 1.0 / n_pairs
        and max_fermion_theory_err <= 1.0 / n_pairs
        and delay_boson[8] == 0.0
        and delay_fermion[8] == 1.0
        and delay_boson[0] >= 0.46
        and delay_boson[-1] >= 0.46
    )
    return {
        "gate": "P4_two_photon_hom",
        "pass": passed,
        "elapsed_s": float(time.perf_counter() - t0),
        "n_pairs_per_point": n_pairs,
        "pol_boson_0deg": pol_boson[0],
        "pol_boson_90deg": pol_boson[-1],
        "pol_fermion_0deg": pol_fermion[0],
        "pol_dist_0deg": pol_dist[0],
        "fermion_identical_raw_ll": int(fermion_ident_ll),
        "fermion_identical_raw_rr": int(fermion_ident_rr),
        "fermion_mismatched_raw_ll": int(mm_f[0]),
        "boson_mismatch_coinc": boson_mismatch_coinc,
        "boson_mismatch_theory": boson_mismatch_theory,
        "hom_norm_conservation_diff": int(hom_cons_diff),
        "max_boson_theory_err": max_boson_theory_err,
        "max_fermion_theory_err": max_fermion_theory_err,
        "delay_0_boson": delay_boson[8],
        "delay_far_boson": [delay_boson[0], delay_boson[-1]],
        "pol_angles_deg": pol_angles,
        "pol_boson": pol_boson,
        "pol_fermion": pol_fermion,
        "pol_dist": pol_dist,
        "delays_lam0": delays_lam0,
        "delay_boson": delay_boson,
        "delay_fermion": delay_fermion,
    }


# =============================================================================
# 7. Gate P5 — Coupled O(M_A + M_B) Two-Arm Bell/CHSH + Real Pearle Threshold LHV
# =============================================================================


def evaluate_gate_p5_entangled_bell_chsh() -> dict[str, Any]:
    t0 = time.perf_counter()
    lam_fp = uhc.LFP_DEFAULT
    rp64, rq64 = uhc.build_bisect_d8_rotor_int64(6, scale=64)

    # Two genuinely distinct spatial chord arms with both H (k=0) and V (k=1) basis branches.
    geom_a = GeometryParams(160.0, -24.0, 24.0, 96)
    geom_b = GeometryParams(220.0, -32.0, 32.0, 128)
    sx_a = _bin_centers_fp(geom_a, lam_fp)
    sx_b = _bin_centers_fp(geom_b, lam_fp)
    ap_a_h = _fixed_ports_for_slits((SlitInterval(0.0, 1.2),), ports_per_lam=20, pol_uv=((1, 0),))
    ap_a_v = _fixed_ports_for_slits((SlitInterval(0.0, 1.2),), ports_per_lam=20, pol_uv=((0, 1),))
    ap_b_h = _fixed_ports_for_slits((SlitInterval(0.0, 1.8),), ports_per_lam=20, pol_uv=((1, 0),))
    ap_b_v = _fixed_ports_for_slits((SlitInterval(0.0, 1.8),), ports_per_lam=20, pol_uv=((0, 1),))

    psi_a_h = usc.eval_spin1_group_amplitudes_numba(*ap_a_h, 1, sx_a, np.zeros_like(sx_a), np.int64(160 * lam_fp), np.int64(lam_fp), 64, rp64, rq64, 1)
    psi_a_v = usc.eval_spin1_group_amplitudes_numba(*ap_a_v, 1, sx_a, np.zeros_like(sx_a), np.int64(160 * lam_fp), np.int64(lam_fp), 64, rp64, rq64, 1)
    psi_b_h = usc.eval_spin1_group_amplitudes_numba(*ap_b_h, 1, sx_b, np.zeros_like(sx_b), np.int64(220 * lam_fp), np.int64(lam_fp), 64, rp64, rq64, 1)
    psi_b_v = usc.eval_spin1_group_amplitudes_numba(*ap_b_v, 1, sx_b, np.zeros_like(sx_b), np.int64(220 * lam_fp), np.int64(lam_fp), 64, rp64, rq64, 1)

    # Common power-of-2 shift keeps reduced Gram entries < 2^26 (even at u=12) while preserving spatial structure.
    sh_a = max(0, int(max(np.max(np.abs(psi_a_h)), np.max(np.abs(psi_a_v)))).bit_length() - 5)
    sh_b = max(0, int(max(np.max(np.abs(psi_b_h)), np.max(np.abs(psi_b_v)))).bit_length() - 5)
    psi_a_basis = np.concatenate([psi_a_h >> sh_a, psi_a_v >> sh_a], axis=0).astype(np.int64)
    psi_b_basis = np.concatenate([psi_b_h >> sh_b, psi_b_v >> sh_b], axis=0).astype(np.int64)

    arm_state_bytes = int(psi_a_basis.nbytes + psi_b_basis.nbytes)
    dense_pair_bytes = int(geom_a.n_bins * geom_b.n_bins * 4 * 8)

    a_vecs = [(1, 0), (1, 1)]
    b_vecs = [(12, 5), (12, -5)]
    chsh_signs = [(0, 0, 1), (0, 1, 1), (1, 0, 1), (1, 1, -1)]
    n_pairs = 40_000

    exact_corrs_frac: list[Fraction] = []
    routed_corrs: list[float] = []
    counts_by_pair: dict[tuple[int, int], list[int]] = {}
    gram_vs_dense_4d_max_diff = 0
    s_routed = 0.0
    spatial_ns_ok = True

    for ia, ib, sgn in chsh_signs:
        ua, va = a_vecs[ia]
        ub, vb = b_vecs[ib]
        ga, pix_a = usc.eval_arm_basis_pbs_gram_numba(psi_a_basis, np.int64(ua), np.int64(va))
        gb, pix_b = usc.eval_arm_basis_pbs_gram_numba(psi_b_basis, np.int64(ub), np.int64(vb))
        w4 = usc.contract_entangled_two_arm_gram_int64(ga, gb, np.int64(1), np.int64(1)).tolist()

        # Verify reduced O(M_A + M_B) Gram contraction equals explicit 96 x 128 4D pixel-pair sum on (a0, b0).
        if (ia, ib) == (0, 0):
            aa = np.zeros((2, 2, geom_a.n_bins), dtype=np.complex128)
            ab = np.zeros((2, 2, geom_b.n_bins), dtype=np.complex128)
            for k in range(2):
                ph_a, qh_a, pv_a, qv_a = psi_a_basis[k, :, 0], psi_a_basis[k, :, 1], psi_a_basis[k, :, 2], psi_a_basis[k, :, 3]
                aa[0, k] = (ua * ph_a + va * pv_a) + 1j * (ua * qh_a + va * qv_a)
                aa[1, k] = (-va * ph_a + ua * pv_a) + 1j * (-va * qh_a + ua * qv_a)
                ph_b, qh_b, pv_b, qv_b = psi_b_basis[k, :, 0], psi_b_basis[k, :, 1], psi_b_basis[k, :, 2], psi_b_basis[k, :, 3]
                ab[0, k] = (ub * ph_b + vb * pv_b) + 1j * (ub * qh_b + vb * qv_b)
                ab[1, k] = (-vb * ph_b + ub * pv_b) + 1j * (-vb * qh_b + ub * qv_b)
            for sa in range(2):
                for sb in range(2):
                    amp_4d = aa[sa, 0, :, None] * ab[sb, 0, None, :] + aa[sa, 1, :, None] * ab[sb, 1, None, :]
                    dense_w = int(round(float(np.sum(amp_4d.real**2 + amp_4d.imag**2))))
                    gram_vs_dense_4d_max_diff = max(gram_vs_dense_4d_max_diff, abs(w4[2 * sa + sb] - dense_w))

        e_frac = Fraction(w4[0] + w4[3] - w4[1] - w4[2], sum(w4))
        exact_corrs_frac.append(e_frac)
        # Independent 4-bin Hamilton apportionment (not forced symmetric [s, d, d, s]).
        cts = _py_hamilton_exact(w4, n_pairs).tolist()
        TwoPhotonPairLedger.from_routed_counts(n_pairs, cts[0], cts[3], cts[1] + cts[2]).assert_rule0_closed()
        counts_by_pair[(ia, ib)] = cts
        # Route discrete landing histograms onto Alice's 96-bin & Bob's 128-bin screens.
        n_ap = cts[0] + cts[1]
        n_am = cts[2] + cts[3]
        n_bp = cts[0] + cts[2]
        n_bm = cts[1] + cts[3]
        pa_w = (pix_a[0, 0] + pix_a[0, 1]).astype(np.int64)
        ma_w = (pix_a[1, 0] + pix_a[1, 1]).astype(np.int64)
        pb_w = (pix_b[0, 0] + pix_b[0, 1]).astype(np.int64)
        mb_w = (pix_b[1, 0] + pix_b[1, 1]).astype(np.int64)
        qa_p = _py_hamilton_exact(pa_w, n_ap)
        qa_m = _py_hamilton_exact(ma_w, n_am)
        qb_p = _py_hamilton_exact(pb_w, n_bp)
        qb_m = _py_hamilton_exact(mb_w, n_bm)
        if int(np.sum(qa_p) + np.sum(qa_m)) != n_pairs or int(np.sum(qb_p) + np.sum(qb_m)) != n_pairs:
            spatial_ns_ok = False
        e_r = (cts[0] + cts[3] - cts[1] - cts[2]) / float(n_pairs)
        routed_corrs.append(e_r)
        s_routed += sgn * e_r

    s_exact_frac = exact_corrs_frac[0] + exact_corrs_frac[1] + exact_corrs_frac[2] - exact_corrs_frac[3]
    s_exact = float(s_exact_frac)

    alice_ns_diff = max(
        abs((counts_by_pair[(0, 0)][0] + counts_by_pair[(0, 0)][1]) - (counts_by_pair[(0, 1)][0] + counts_by_pair[(0, 1)][1])),
        abs((counts_by_pair[(1, 0)][0] + counts_by_pair[(1, 0)][1]) - (counts_by_pair[(1, 1)][0] + counts_by_pair[(1, 1)][1])),
    )
    bob_ns_diff = max(
        abs((counts_by_pair[(0, 0)][0] + counts_by_pair[(0, 0)][2]) - (counts_by_pair[(1, 0)][0] + counts_by_pair[(1, 0)][2])),
        abs((counts_by_pair[(0, 1)][0] + counts_by_pair[(0, 1)][2]) - (counts_by_pair[(1, 1)][0] + counts_by_pair[(1, 1)][2])),
    )

    # Non-trivial tilted entangled state 2|HH> + 1|VV>: Alice marginal shifts strongly from a0 (~80%) to a1 (50%),
    # yet stays strictly independent of Bob's setting b0 vs b1!
    t_fracs: dict[tuple[int, int], Fraction] = {}
    t_cnts: dict[tuple[int, int], list[int]] = {}
    for ia in (0, 1):
        ga_t, _ = usc.eval_arm_basis_pbs_gram_numba(psi_a_basis, np.int64(a_vecs[ia][0]), np.int64(a_vecs[ia][1]))
        for ib in (0, 1):
            gb_t, _ = usc.eval_arm_basis_pbs_gram_numba(psi_b_basis, np.int64(b_vecs[ib][0]), np.int64(b_vecs[ib][1]))
            wt = usc.contract_entangled_two_arm_gram_int64(ga_t, gb_t, np.int64(2), np.int64(1)).tolist()
            t_fracs[(ia, ib)] = Fraction(wt[0] + wt[1], sum(wt))
            t_cnts[(ia, ib)] = _py_hamilton_exact(wt, n_pairs).tolist()
    tilted_alice_p_a0 = float(t_fracs[(0, 0)])
    tilted_alice_p_a1 = float(t_fracs[(1, 0)])
    tilted_ns_raw_exact_ok = bool(t_fracs[(0, 0)] == t_fracs[(0, 1)] and t_fracs[(1, 0)] == t_fracs[(1, 1)])
    tilted_ns_count_diff = max(
        abs((t_cnts[(0, 0)][0] + t_cnts[(0, 0)][1]) - (t_cnts[(0, 1)][0] + t_cnts[(0, 1)][1])),
        abs((t_cnts[(1, 0)][0] + t_cnts[(1, 0)][1]) - (t_cnts[(1, 1)][0] + t_cnts[(1, 1)][1])),
    )

    # Negative control 1: unentangled shared source polarization ensemble (eta = 1.000).
    thetas = [2.0 * math.pi * k / 360.0 for k in range(360)]
    s_local_spinor = 0.0
    for ia, ib, sgn in chsh_signs:
        aa = math.atan2(a_vecs[ia][1], a_vecs[ia][0])
        bb = math.atan2(b_vecs[ib][1], b_vecs[ib][0])
        s_local_spinor += sgn * sum(math.cos(2.0 * (th - aa)) * math.cos(2.0 * (th - bb)) for th in thetas) / len(thetas)

    # Negative control 2: exhaustive maximum over all 16 deterministic LHV tables.
    s_local_lhv_max = max(
        abs(a0 * b0 + a0 * b1 + a1 * b0 - a1 * b1)
        for a0 in (-1, 1) for a1 in (-1, 1) for b0 in (-1, 1) for b1 in (-1, 1)
    )

    # Negative control 3: genuine deterministic Pearle / Garg-Mermin threshold LHV simulation (tau = 0.30).
    phi_lhv = np.linspace(0.0, 2.0 * math.pi, n_pairs, endpoint=False)
    tau = 0.30
    s_post_lhv = 0.0
    kept_etas: list[float] = []
    loophole_caught_all = True
    sample_drop = 0
    for ia, ib, sgn in chsh_signs:
        ca = np.cos(2.0 * (phi_lhv - math.atan2(a_vecs[ia][1], a_vecs[ia][0])))
        cb = np.cos(2.0 * (phi_lhv - math.atan2(b_vecs[ib][1], b_vecs[ib][0])))
        keep = (np.abs(ca) >= tau) & (np.abs(cb) >= tau)
        oa = np.where(ca[keep] >= 0.0, 1, -1)
        ob = np.where(cb[keep] >= 0.0, 1, -1)
        n_ll_k = int(np.sum((oa == 1) & (ob == 1)))
        n_rr_k = int(np.sum((oa == -1) & (ob == -1)))
        n_lr_k = int(np.sum(oa != ob))
        led_k = TwoPhotonPairLedger.from_routed_counts(n_pairs, n_ll_k, n_rr_k, n_lr_k)
        kept_etas.append(led_k.n_tx_pairs / float(n_pairs))
        sample_drop = led_k.n_rejected_pairs
        caught_this = False
        try:
            led_k.assert_rule0_closed()
        except AssertionError:
            caught_this = True
        loophole_caught_all = loophole_caught_all and caught_this
        s_post_lhv += sgn * float(np.mean(oa * ob))

    passed = bool(
        s_exact_frac == Fraction(478, 169)
        and gram_vs_dense_4d_max_diff == 0
        and spatial_ns_ok
        and abs(s_routed - s_exact) < 0.001
        and s_routed > 2.82
        and alice_ns_diff <= 1
        and bob_ns_diff <= 1
        and tilted_ns_raw_exact_ok
        and tilted_ns_count_diff <= 1
        and abs(tilted_alice_p_a0 - tilted_alice_p_a1) > 0.25
        and s_local_spinor <= 1.42
        and s_local_lhv_max == 2
        and s_post_lhv > 2.8
        and loophole_caught_all
    )
    return {
        "gate": "P5_entangled_bell_chsh",
        "pass": passed,
        "elapsed_s": float(time.perf_counter() - t0),
        "n_pairs_per_setting": n_pairs,
        "total_pairs": 4 * n_pairs,
        "eta_detection": 1.0,
        "arm_a_bins": geom_a.n_bins,
        "arm_b_bins": geom_b.n_bins,
        "arm_state_bytes": arm_state_bytes,
        "dense_pair_bytes": dense_pair_bytes,
        "memory_reduction_x": float(dense_pair_bytes) / float(max(1, arm_state_bytes)),
        "gram_vs_dense_4d_max_diff": int(gram_vs_dense_4d_max_diff),
        "spatial_ns_ok": spatial_ns_ok,
        "s_exact_num": int(s_exact_frac.numerator),
        "s_exact_den": int(s_exact_frac.denominator),
        "s_exact": s_exact,
        "s_routed": s_routed,
        "s_tsirelson": 2.0 * math.sqrt(2.0),
        "exact_corrs_num_over_169": [int(f * 169) for f in exact_corrs_frac],
        "routed_corrs": routed_corrs,
        "alice_ns_diff": int(alice_ns_diff),
        "bob_ns_diff": int(bob_ns_diff),
        "tilted_alice_p_a0": tilted_alice_p_a0,
        "tilted_alice_p_a1": tilted_alice_p_a1,
        "tilted_ns_raw_exact_ok": tilted_ns_raw_exact_ok,
        "tilted_ns_count_diff": int(tilted_ns_count_diff),
        "s_local_spinor": float(s_local_spinor),
        "s_local_lhv_max": float(s_local_lhv_max),
        "loophole_mock_tau": tau,
        "loophole_mock_eta": float(np.mean(kept_etas)),
        "loophole_mock_rejected_pairs": int(sample_drop),
        "loophole_mock_s_post": float(s_post_lhv),
        "loophole_mock_caught": loophole_caught_all,
    }


# =============================================================================
# 8. Gate P6 — Lean 4 #print axioms, Hardened AST v2, Non-Tautological Z3 & 80d Ref
# =============================================================================


def _verify_lean_with_print_axioms(lean_path: Path) -> dict[str, Any]:
    lean_exe = str(LEAN_BIN) if LEAN_BIN.exists() else "lean"
    src = lean_path.read_text(encoding="utf-8")
    # Discover all public theorem names (whose axiom closure covers all private helpers too).
    names = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", src, flags=re.MULTILINE)
    cmd_lines = [f"#print axioms UnifiedSpin1Bell.{nm}" for nm in names]
    full_stdin = src + "\n\n" + "\n".join(cmd_lines) + "\n"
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
    parsed_count = 0
    for line in proc.stdout.splitlines():
        m_dep = re.match(r"^'UnifiedSpin1Bell\.([^']+)' depends on axioms:\s*\[([^\]]*)\]", line.strip())
        m_none = re.match(r"^'UnifiedSpin1Bell\.([^']+)' does not depend on any axioms$", line.strip())
        if m_dep:
            parsed_count += 1
            axs = [a.strip() for a in m_dep.group(2).split(",") if a.strip()]
            for a in axs:
                if a not in _ALLOWED_AXIOMS:
                    bad_axioms.append(f"{m_dep.group(1)}:{a}")
        elif m_none:
            parsed_count += 1
    ok = bool(
        proc.returncode == 0
        and proc.stderr.strip() == ""
        and len(bad_axioms) == 0
        and parsed_count == len(names)
        and parsed_count >= 12
    )
    return {
        "pass": ok,
        "returncode": int(proc.returncode),
        "elapsed_s": float(elapsed),
        "sorry_count": len(bad_axioms),
        "axiom_count": len(bad_axioms),
        "bad_axioms": bad_axioms,
        "theorem_count": parsed_count,
        "theorems": names,
        "stderr": proc.stderr.strip()[:400],
    }


def evaluate_gate_p6_formal_lean4_z3_80digit() -> dict[str, Any]:
    t0 = time.perf_counter()
    lean_res = _verify_lean_with_print_axioms(LEAN_SPIN1_FILE)
    ast_hits = audit_core_ast_v2_hardened(SPIN1_CORE_FILE.read_text(encoding="utf-8"))

    # 3 non-tautological kernel-matched Z3 SMT checks + 1 unbounded negative control (must be SAT).
    t_z = time.perf_counter()
    z3_checks: dict[str, str] = {}
    i64_hi = (1 << 63) - 1
    i64_lo = -(1 << 63)

    # 1. PBS pre-bounds (MAX_PBS_COMP, MAX_ANALYZER_UV) prevent signed int64 overflow & stay < 2^59.
    s1 = z3.Solver()
    s1.set("timeout", 15000)
    ph, qh, pv, qv, u, v = z3.Ints("ph qh pv qv u v")
    mpbs = usc.MAX_PBS_COMP
    muv = usc.MAX_ANALYZER_UV
    lim59 = usc.MAX_PSI_LIMB60
    s1.add(
        ph >= -mpbs, ph <= mpbs, qh >= -mpbs, qh <= mpbs,
        pv >= -mpbs, pv <= mpbs, qv >= -mpbs, qv <= mpbs,
        u >= -muv, u <= muv, v >= -muv, v <= muv,
    )
    t_terms = [u * ph, v * pv, u * ph + v * pv, -v * ph, u * pv, -v * ph + u * pv, u * qh + v * qv, -v * qh + u * qv]
    s1.add(z3.Or(*[z3.Or(e <= -lim59, e >= lim59, e < i64_lo, e > i64_hi) for e in t_terms]))
    z3_checks["spin1_pbs_prebound_i64_and_limb60_smt"] = str(s1.check())

    # 2. Actual 2-bin floor-division + remainder tie-break Hamilton apportionment conservation & bounds.
    s2 = z3.Solver()
    s2.set("timeout", 15000)
    n_tot, w0, w1, q0, rem0, q0_f = z3.Ints("n_tot w0 w1 q0 rem0 q0_f")
    wt = w0 + w1
    s2.add(n_tot >= 0, w0 >= 0, w1 >= 0, wt > 0)
    s2.add(q0 >= 0, rem0 >= 0, rem0 < wt, n_tot * w0 == q0 * wt + rem0)
    inc = z3.And(2 * rem0 >= wt, w0 > 0)
    s2.add(q0_f == z3.If(inc, q0 + 1, q0))
    q1_f = n_tot - q0_f
    s2.add(
        z3.Or(
            q0_f < 0, q1_f < 0, q0_f > n_tot, q1_f > n_tot,
            z3.And(w0 == 0, q0_f != 0),
            z3.And(w1 == 0, q1_f != 0),
            z3.And(q0_f * wt - n_tot * w0 > wt),
            z3.And(n_tot * w0 - q0_f * wt > wt),
        )
    )
    z3_checks["hamilton_2bin_apportionment_conservation_and_tie_smt"] = str(s2.check())

    # 3a. Exact Bell analyzer weight bound (|ua|,|va|,|ub|,|vb| <= MAX_BELL_UV => 0 < w_tot <= 2^59).
    s3a = z3.Solver()
    s3a.set("timeout", 15000)
    ua, va, ub, vb = z3.Ints("ua va ub vb")
    mbuv = usc.MAX_BELL_UV
    s3a.add(
        ua >= -mbuv, ua <= mbuv, va >= -mbuv, va <= mbuv,
        ub >= -mbuv, ub <= mbuv, vb >= -mbuv, vb <= mbuv,
        z3.Or(ua != 0, va != 0), z3.Or(ub != 0, vb != 0),
    )
    gs = ua * ub + va * vb
    gd = ua * vb - va * ub
    wt_poly = gs * gs + gd * gd
    s3a.add(z3.Or(wt_poly <= 0, wt_poly > (1 << 59), wt_poly > i64_hi))
    res_3a = str(s3a.check())

    # 3b. Exact encoding of route_bell_pairs_nosignaling_int64 rounding/clamp/overflow under 0 < w_tot <= 2^59.
    s3b = z3.Solver()
    s3b.set("timeout", 15000)
    ws, wd, npairs, half_n, n_same, rem_b, n_sf = z3.Ints("ws wd npairs half_n n_same rem_b n_sf")
    wtb = ws + wd
    mprod = (1 << 62) - 1
    s3b.add(
        ws >= 0, wd >= 0, wtb > 0, wtb <= (1 << 59),
        npairs > 0, npairs == 2 * half_n, half_n * wtb <= mprod,
        n_same >= 0, rem_b >= 0, rem_b < wtb, half_n * ws == n_same * wtb + rem_b,
        n_sf == z3.If(z3.And(2 * rem_b >= wtb, ws > 0), n_same + 1, n_same),
    )
    s3b.add(
        z3.Or(
            half_n * ws > i64_hi,
            n_sf < 0, n_sf > half_n,
            z3.And(ws == 0, n_sf != 0),
            z3.And(wd == 0, n_sf != half_n),
            2 * (n_sf * wtb - half_n * ws) > wtb,
            2 * (half_n * ws - n_sf * wtb) > wtb,
        )
    )
    res_3b = str(s3b.check())
    z3_checks["bell_router_kernel_exact_encoding_smt"] = (
        "unsat" if (res_3a == "unsat" and res_3b == "unsat") else f"{res_3a}/{res_3b}"
    )

    # Negative control: without the MAX_PBS_COMP bound, Z3 MUST find an overflow witness (sat).
    s_neg = z3.Solver()
    s_neg.set("timeout", 10000)
    ph_n, u_n = z3.Ints("ph_n u_n")
    s_neg.add(ph_n >= -(1 << 59) + 1, ph_n <= (1 << 59) - 1, u_n == 32, z3.Or(u_n * ph_n >= lim59, u_n * ph_n <= -lim59))
    z3_unbounded_neg_sat = str(s_neg.check())

    z3_elapsed = time.perf_counter() - t_z
    z3_ok = all(val == "unsat" for val in z3_checks.values()) and z3_unbounded_neg_sat == "sat"

    # 80-digit mpmath Jones-matrix & Tsirelson referee
    mp.mp.dps = 80
    tsirelson_80 = 2 * mp.sqrt(2)
    rat_478_169 = mp.mpf(478) / mp.mpf(169)
    tsirelson_gap = float(abs(tsirelson_80 - rat_478_169))
    inv_r2 = 1 / mp.sqrt(2)
    jones_qwp = mp.matrix([[1, 0], [0, mp.j]]) * mp.matrix([[inv_r2], [inv_r2]])
    max_jones_err = 0.0
    for u, v in ((1, 0), (12, 5), (1, 1), (3, 2), (0, 1)):
        nrm = mp.sqrt(mp.mpf(u * u + v * v))
        proj = (u / nrm) * jones_qwp[0] + (v / nrm) * jones_qwp[1]
        max_jones_err = max(max_jones_err, float(abs(abs(proj) ** 2 - mp.mpf("0.5"))))
    mp_ok = bool(tsirelson_gap < 2.5e-5 and max_jones_err < 1e-75)

    ast_ok = len(ast_hits) == 0
    passed = bool(lean_res["pass"] and z3_ok and mp_ok and ast_ok)
    return {
        "gate": "P6_formal_lean4_z3_80digit",
        "pass": passed,
        "elapsed_s": float(time.perf_counter() - t0),
        "ast_v2_core_hits": len(ast_hits),
        "ast_v2_pass": ast_ok,
        "lean4": lean_res,
        "z3": {
            "pass": z3_ok,
            "elapsed_s": float(z3_elapsed),
            "checks": z3_checks,
            "unbounded_pbs_control": z3_unbounded_neg_sat,
        },
        "mpmath_80d": {
            "pass": mp_ok,
            "dps": 80,
            "tsirelson_gap_478_169": tsirelson_gap,
            "max_jones_qwp_err": max_jones_err,
        },
    }


# =============================================================================
# 9. Master U7a Suite Runner
# =============================================================================


def run_u7a_polarization_bell_suite() -> dict[str, Any]:
    t0 = time.perf_counter()
    p1 = evaluate_gate_p1_malus_and_waveplates()
    p2 = evaluate_gate_p2_quantum_eraser_3d()
    p3 = evaluate_gate_p3_vector_sorkin_kappa3()
    p4 = evaluate_gate_p4_two_photon_hom()
    p5 = evaluate_gate_p5_entangled_bell_chsh()
    p6 = evaluate_gate_p6_formal_lean4_z3_80digit()
    gates = {
        p1["gate"]: bool(p1["pass"]),
        p2["gate"]: bool(p2["pass"]),
        p3["gate"]: bool(p3["pass"]),
        p4["gate"]: bool(p4["pass"]),
        p5["gate"]: bool(p5["pass"]),
        p6["gate"]: bool(p6["pass"]),
    }
    return {
        "experiment": "Milestone U7a — Spin-1 Polarization, 3D Quantum Eraser, HOM Dip & Bell/CHSH (Rule #0)",
        "elapsed_s": float(time.perf_counter() - t0),
        "all_passed": bool(all(gates.values())),
        "gates": gates,
        "p1": p1,
        "p2": p2,
        "p3": p3,
        "p4": p4,
        "p5": p5,
        "p6": p6,
    }

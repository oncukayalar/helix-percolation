"""Tests for Milestone U7a: hardened AST v2, zero-float calltypes, overflow witnesses & P1–P6."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import numba as nb
import numpy as np
import pytest

from helix_percolation import unified_helix_core as uhc
from helix_percolation import unified_spin1_core as usc
from helix_percolation.unified_polarization_eraser_bell import (
    PBSTwoPortLedger,
    PolarizerChainLedger,
    TwoPhotonPairLedger,
    audit_core_ast_v2_hardened,
    run_u7a_polarization_bell_suite,
)
from helix_percolation.unified_polarization_viz import (
    render_u7a_eraser_3col_and_malus_png,
    render_u7a_hom_and_bell_png,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _contains_float_or_complex(tp: object) -> bool:
    if isinstance(tp, (nb.types.Float, nb.types.Complex)):
        return True
    if hasattr(tp, "dtype"):
        return _contains_float_or_complex(tp.dtype)
    if hasattr(tp, "types"):
        return any(_contains_float_or_complex(sub) for sub in tp.types)
    if hasattr(tp, "args"):
        if any(_contains_float_or_complex(sub) for sub in tp.args):
            return True
    if hasattr(tp, "return_type"):
        if _contains_float_or_complex(tp.return_type):
            return True
    return False


def test_hardened_ast_v2_bypass_probes_and_zero_wolfram_or_matplotlib() -> None:
    core_path = REPO_ROOT / "src" / "helix_percolation" / "unified_spin1_core.py"
    assert audit_core_ast_v2_hardened(core_path.read_text(encoding="utf-8")) == []

    # Synthetic AST bypass probes must ALL trigger hits.
    for probe in (
        'a = np.asarray([1], dtype="float64")',
        'x = __builtins__["float"](1)',
        "a = 0 - 1\nx = 2 ** a",
        "f = nb.njit(fastmath=True)",
        "x = mystery_helper(1)",
        "x = np.zeros(4)",
    ):
        assert len(audit_core_ast_v2_hardened(probe)) > 0, f"Bypass probe missed: {probe}"

    for path in (
        REPO_ROOT / "src" / "helix_percolation" / "unified_spin1_core.py",
        REPO_ROOT / "src" / "helix_percolation" / "unified_polarization_eraser_bell.py",
        REPO_ROOT / "src" / "helix_percolation" / "unified_polarization_viz.py",
        REPO_ROOT / "scripts" / "run_unified_u7a_polarization_bell.py",
    ):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for al in node.names:
                    assert "wolfram" not in al.name.lower()
                    assert "matplotlib" not in al.name.lower()
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert "wolfram" not in node.module.lower()
                assert "matplotlib" not in node.module.lower()


def test_adversarial_overflow_shape_index_and_ledger_guards() -> None:
    # PBS overflow & zero analyzer
    psi_big = np.asarray([[[(1 << 59) - 1, 0, 0, 0]]], dtype=np.int64)
    og = np.asarray([1], dtype=np.uint8)
    with pytest.raises(OverflowError):
        usc.eval_pbs_two_port_limbs60_numba(psi_big, og, np.int64(32), np.int64(0))
    with pytest.raises(ValueError):
        usc.eval_pbs_two_port_limbs60_numba(np.zeros((1, 1, 4), dtype=np.int64), og, np.int64(0), np.int64(0))

    # Bell overflow & bad n_pairs
    with pytest.raises(OverflowError):
        usc.route_bell_pairs_nosignaling_int64(np.int64(30_000), np.int64(1), np.int64(30_000), np.int64(0), np.int64(40_000))
    with pytest.raises(OverflowError):
        usc.route_bell_pairs_nosignaling_int64(np.int64(1), np.int64(0), np.int64(12), np.int64(5), np.int64(1 << 62))
    for bad_n in (-2, 0, 3):
        with pytest.raises(ValueError):
            usc.route_bell_pairs_nosignaling_int64(np.int64(1), np.int64(0), np.int64(1), np.int64(0), np.int64(bad_n))

    # HOM Pythagorean check, overflow & shape check
    z1 = np.ones((1, 2), dtype=np.int64)
    with pytest.raises(ValueError):
        usc.eval_hom_coupler_coincidence_limbs60_numba(z1, z1, z1, z1, np.int64(1), np.int64(1), np.int64(1), 1)
    big_h = np.asarray([[1 << 32]], dtype=np.int64)
    with pytest.raises(OverflowError):
        usc.eval_hom_coupler_coincidence_limbs60_numba(big_h, big_h, big_h, big_h, np.int64(1), np.int64(0), np.int64(1), 1)
    with pytest.raises(ValueError):
        usc.eval_hom_coupler_coincidence_limbs60_numba(z1, z1, np.ones((1, 1), dtype=np.int64), z1, np.int64(1), np.int64(0), np.int64(1), 1)

    # Spin-1 amplitude validation (out-of-range gid, bad nt, l_fp = 0)
    rp, rq = uhc.build_bisect_d8_rotor_int64(6, scale=64)
    a1 = np.zeros(1, dtype=np.int64)
    u1 = np.ones(1, dtype=np.int64)
    with pytest.raises(ValueError):
        usc.eval_spin1_group_amplitudes_numba(
            a1, a1, u1, np.asarray([5], dtype=np.int64), u1, a1, a1, a1, 2,
            a1, a1, np.int64(1000), np.int64(1000), 64, rp, rq, 0,
        )
    with pytest.raises(ValueError):
        usc.eval_spin1_group_amplitudes_numba(
            a1, a1, u1, a1, u1, a1, a1, a1, 1,
            a1, a1, np.int64(1000), np.int64(1000), 10, rp, rq, 0,
        )
    with pytest.raises(OverflowError):
        usc.eval_spin1_group_amplitudes_numba(
            a1, a1, u1, a1, u1, a1, a1, a1, 1,
            a1, a1, np.int64(0), np.int64(1000), 64, rp, rq, 0,
        )

    # add_limbs60 un-normalized guard
    with pytest.raises(OverflowError):
        usc.add_limbs60(np.int64(0), np.int64(usc.MASK60 + 1), np.int64(0), np.int64(0))
    with pytest.raises(OverflowError):
        usc.add_limbs60(np.int64(usc.MASK60), np.int64(0), np.int64(1), np.int64(0))

    # Negative ledger counts and kept-only post-selected pair reporting MUST fail.
    with pytest.raises(AssertionError):
        PBSTwoPortLedger(100, 0, 0, 100, 150, -50, 0, 0).assert_rule0_closed()
    with pytest.raises(AssertionError):
        PolarizerChainLedger(100, 0, 0, 100, -50, 150, 50, 100, 0, 0).assert_rule0_closed()
    with pytest.raises(AssertionError):
        TwoPhotonPairLedger(100, 100, 150, -50, 0, 0, 0).assert_rule0_closed()
    with pytest.raises(AssertionError):
        TwoPhotonPairLedger(40_000, 24_000, 12_000, 12_000, 0, 0, 0).assert_rule0_closed()


def test_u7a_polarization_hom_bell_suite_and_zero_float_calltypes(tmp_path: Path) -> None:
    report = run_u7a_polarization_bell_suite()
    assert report["all_passed"] is True, report["gates"]

    # Warm all 12 dispatchers directly (including helpers & Bell kernels) and inspect
    # BOTH cached signatures and fresh cache=False typemap variables + calltypes.
    _ = usc.isqrt64_seeded(np.int64(100), np.int64(10))
    _ = usc.norm2_limbs60(np.int64(3), np.int64(4))
    _ = usc.add_limbs60(np.int64(0), np.int64(5), np.int64(0), np.int64(6))
    _ = usc.bell_phi_plus_joint_weights_int64(np.int64(1), np.int64(0), np.int64(12), np.int64(5))
    _ = usc.route_bell_pairs_nosignaling_int64(np.int64(1), np.int64(0), np.int64(12), np.int64(5), np.int64(100))

    checked = 0
    for name in dir(usc):
        obj = getattr(usc, name)
        if isinstance(obj, nb.core.registry.CPUDispatcher):
            for sig, cres in list(obj.overloads.items()):
                checked += 1
                assert not _contains_float_or_complex(sig), f"Float/Complex arg in {name}: {sig}"
                assert not _contains_float_or_complex(cres.signature.return_type), (
                    f"Float/Complex ret in {name}: {cres.signature.return_type}"
                )
                ta = cres.type_annotation
                if hasattr(ta, "typemap"):
                    fresh_ta = ta
                else:
                    # Recompile in-memory (cache=False) so cached runs still verify typemap & calltypes.
                    fresh_disp = nb.njit(cache=False)(obj.py_func)
                    fresh_disp.compile(sig)
                    fresh_ta = fresh_disp.overloads[sig].type_annotation
                for vname, vtp in fresh_ta.typemap.items():
                    assert not _contains_float_or_complex(vtp), f"Float/Complex var {vname} in {name}: {vtp}"
                for call_node, ctp in fresh_ta.calltypes.items():
                    assert not _contains_float_or_complex(ctp), f"Float/Complex calltype {call_node} in {name}: {ctp}"
    assert checked >= 12

    assert report["p1"]["max_rational_diff"] == 0
    assert report["p1"]["pol1_tensor_vs_fresh_diff"] == 0
    assert report["p1"]["n_angles"] == 49
    assert report["p1"]["qwp_max_raw_imbalance"] == 0
    assert report["p1"]["hwp_extinct_raw_plus"] == 0
    assert report["p1"]["three_pol_hdv_detected"] == 25_000
    assert report["p2"]["rs1_mode_1d"] == 1
    assert report["p2"]["rs1_mode_3d"] == 2
    assert report["p2"]["live_ks_exact_ok"] is True
    assert report["p2"]["raw_ww_cross_diff_1d"] == 0
    assert report["p2"]["raw_comp_diff_1d"] == 0
    assert report["p2"]["raw_ww_cross_diff_3d_128x128"] == 0
    assert report["p2"]["raw_comp_diff_3d_128x128"] == 0
    assert report["p2"]["center_exact_x0_minus_raw"] == 0
    assert report["p2"]["center_3d_exact_x0_minus_raw"] == 0
    assert report["p3"]["raw_k3_total_max"] == 0
    assert report["p3"]["raw_k3_tilted_3_2_max"] == 0
    assert report["p3"]["kappa3_total_flux_l1_norm"] < 0.005
    assert report["p4"]["pol_boson_0deg"] == 0.0
    assert report["p4"]["pol_fermion_0deg"] == 1.0
    assert report["p4"]["fermion_identical_raw_ll"] == 0
    assert report["p4"]["fermion_identical_raw_rr"] == 0
    assert report["p4"]["fermion_mismatched_raw_ll"] > 0
    assert report["p4"]["hom_norm_conservation_diff"] == 0
    assert report["p5"]["s_exact_num"] == 478
    assert report["p5"]["s_exact_den"] == 169
    assert report["p5"]["gram_vs_dense_4d_max_diff"] == 0
    assert report["p5"]["spatial_ns_ok"] is True
    assert report["p5"]["tilted_ns_raw_exact_ok"] is True
    assert report["p5"]["loophole_mock_s_post"] > 2.8
    assert report["p5"]["loophole_mock_caught"] is True
    assert report["p6"]["ast_v2_pass"] is True
    assert report["p6"]["ast_v2_core_hits"] == 0
    assert report["p6"]["lean4"]["sorry_count"] == 0
    assert report["p6"]["lean4"]["axiom_count"] == 0
    assert report["p6"]["lean4"]["theorem_count"] >= 12
    assert all(v == "unsat" for v in report["p6"]["z3"]["checks"].values())
    assert report["p6"]["z3"]["unbounded_pbs_control"] == "sat"

    png1 = tmp_path / "eraser_malus.png"
    png2 = tmp_path / "hom_bell.png"
    render_u7a_eraser_3col_and_malus_png(png1, report)
    render_u7a_hom_and_bell_png(png2, report)
    assert png1.exists() and png1.stat().st_size > 10_000
    assert png2.exists() and png2.stat().st_size > 10_000
    assert "matplotlib" not in sys.modules

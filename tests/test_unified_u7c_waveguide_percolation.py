"""Tests for Milestone U7c: Live Sparse3DChordStage Percolation & Thick 3 l_P Waveguides."""

from __future__ import annotations

import copy
import io
import json
import tokenize
from pathlib import Path

import numba as nb
import numpy as np
import pytest
from PIL import Image

from helix_percolation import unified_helix_core as uhc
from helix_percolation import unified_waveguide_percolation_core as uwc
from helix_percolation.unified_emergent_gravity import audit_gravity_core_ast_v3
from helix_percolation.unified_waveguide_percolation import (
    LEAN_WPC_FILE,
    WPC_CORE_FILE,
    WaveguideBarrierLedger,
    _counts_and_blocked_from_hits,
    _validate_and_extract_stage,
    _verify_lean_waveguide,
    build_thick_slit_sparse_stage,
    run_u7c_waveguide_percolation_suite,
)
from helix_percolation.unified_waveguide_percolation_viz import (
    render_u7c_percolation_3col_and_coherence_png,
    render_u7c_waveguide_cutoff_and_scorecard_png,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_JSON = REPO_ROOT / "data" / "unified_u7c_waveguide_percolation_results.json"
FORMAL_DIR = REPO_ROOT / "formal"


def _assert_zero_float_in_fresh_compile_and_ir(func, sig, *, parallel: bool = False) -> None:
    fresh = nb.njit(parallel=parallel, cache=False)(func.py_func)
    fresh.compile(sig)
    cres = fresh.overloads[sig]
    ta = cres.type_annotation
    for name, ty in ta.typemap.items():
        s = str(ty).lower()
        assert "float" not in s and "complex" not in s, f"Float/complex var {name}:{ty} in {func}"
    for call_node, ty in ta.calltypes.items():
        s = str(ty).lower()
        assert "float" not in s and "complex" not in s, f"Float/complex call {call_node}:{ty} in {func}"
    llvm_ir = cres.library.get_llvm_str()
    for bad_op in ("sitofp", "fptosi", "fadd", "fmul", "fdiv", "fsub"):
        assert f" {bad_op} " not in llvm_ir, f"Unexpected float IR op {bad_op} in {func}"


def _compare_json_leaves(a, b, path: str = "root") -> None:
    if isinstance(a, dict):
        assert isinstance(b, dict), f"Type mismatch at {path}"
        assert set(a.keys()) == set(b.keys()), f"Key mismatch at {path}"
        for k in a:
            if k in ("elapsed_s", "py_peak_bytes", "dense_control_peak_bytes"):
                continue
            _compare_json_leaves(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b), f"List mismatch at {path}"
        for i, (va, vb) in enumerate(zip(a, b, strict=True)):
            _compare_json_leaves(va, vb, f"{path}[{i}]")
    elif isinstance(a, float):
        assert isinstance(b, (int, float))
        assert abs(float(a) - float(b)) <= 1e-12 * max(1.0, abs(float(a))), f"Float diff at {path}: {a} vs {b}"
    else:
        assert a == b, f"Leaf diff at {path}: {a} vs {b}"


def test_u7c_core_ast_v3_and_zero_float_numba_ir() -> None:
    src = WPC_CORE_FILE.read_text(encoding="utf-8")
    assert audit_gravity_core_ast_v3(src) == []

    code_only = "".join(
        tok.string.lower()
        for tok in tokenize.generate_tokens(io.StringIO(src).readline)
        if tok.type not in (tokenize.COMMENT, tokenize.STRING)
    )
    for tok in ("wolfram", "lanyon", "matplotlib", "fft", "sin(", "cos(", "exp(", "log(", "sqrt("):
        assert tok not in code_only

    for probe in (
        "import math\nx = math.exp(-1.0)\n",
        "import numpy as np\na = np.zeros(4)\n",
        "import numpy as np\na = np.ones(4)\n",
        "x = 2 ** -1\n",
        "x = 2\nx **= -1\n",
        "import numpy as np\na = np.ndarray((4,))\n",
        "import numpy as np\nx = np.uint64(5)\n",
        "import numba as nb\n@nb.njit('float64(int64)')\ndef f(x): return x\n",
        "x = 3 ** 70\n",
    ):
        assert audit_gravity_core_ast_v3(probe) != [], f"Missed probe: {probe!r}"

    _assert_zero_float_in_fresh_compile_and_ir(uwc.isqrt64_safe_wpc, (nb.int64,), parallel=False)
    _assert_zero_float_in_fresh_compile_and_ir(uwc.feistel60_perm_i64, (nb.int64, nb.int64), parallel=False)
    _assert_zero_float_in_fresh_compile_and_ir(uwc.shot_ticket_q24_i64, (nb.int64, nb.int64, nb.int64), parallel=False)
    _assert_zero_float_in_fresh_compile_and_ir(
        uwc.aabb_blocked_wpc,
        (nb.int64, nb.int64, nb.int64, nb.int64, nb.int64, nb.int64, nb.int64[:, :], nb.int64[:, :]),
        parallel=False,
    )
    _assert_zero_float_in_fresh_compile_and_ir(uwc.exp_neg_q20_numba, (nb.int64,), parallel=False)
    _assert_zero_float_in_fresh_compile_and_ir(uwc.bessel_j0_q16_numba, (nb.int64,), parallel=False)
    _assert_zero_float_in_fresh_compile_and_ir(uwc.bessel_j1_prime_norm_q16_numba, (nb.int64,), parallel=False)
    _assert_zero_float_in_fresh_compile_and_ir(
        uwc.extract_and_validate_stage_bricks_numba,
        (nb.int64[:, :], nb.int64[:], nb.int64[:], nb.int64[:, :], nb.int64[:], nb.int64[:], nb.int64),
        parallel=False,
    )
    _assert_zero_float_in_fresh_compile_and_ir(
        uwc.eval_stage_port_pixel_matrix_numba,
        (
            nb.int64[:, :], nb.int64[:], nb.int64[:], nb.int64[:],
            nb.int64[:, :], nb.int64[:, :], nb.int64[:, :],
            nb.int64, nb.int64, nb.int64[:], nb.int64[:], nb.int64, nb.int64,
            nb.int64, nb.int64[:],
        ),
        parallel=True,
    )
    _assert_zero_float_in_fresh_compile_and_ir(
        uwc.route_live_percolation_shots_prefix_numba,
        (
            nb.int64, nb.int64, nb.int64, nb.int64, nb.int64,
            nb.int64[:], nb.int64[:], nb.int64[:], nb.int64[:], nb.int64[:],
            nb.int64[:, :, :], nb.int64, nb.int64,
        ),
        parallel=True,
    )
    _assert_zero_float_in_fresh_compile_and_ir(
        uwc.route_live_percolation_shots_streaming_numba,
        (
            nb.int64, nb.int64, nb.int64, nb.int64, nb.int64,
            nb.int64[:, :], nb.int64[:], nb.int64[:], nb.int64[:], nb.int64[:], nb.int64[:],
            nb.int64[:, :], nb.int64[:, :], nb.int64[:, :], nb.int64[:],
            nb.int64, nb.int64, nb.int64, nb.int64[:], nb.int64[:], nb.int64, nb.int64, nb.int64,
            nb.int64, nb.int64[:],
        ),
        parallel=False,
    )
    _assert_zero_float_in_fresh_compile_and_ir(
        uwc.enumerate_live_router_subset_probs_numba,
        (
            nb.int64, nb.int64, nb.int64, nb.int64, nb.int64[:], nb.int64[:],
            nb.int64[:], nb.int64[:], nb.int64[:, :, :], nb.int64,
        ),
        parallel=False,
    )
    _assert_zero_float_in_fresh_compile_and_ir(
        uwc.eval_sorkin_ambient_vs_series_bonds_numba,
        (nb.int64, nb.int64, nb.int64, nb.int64, nb.int64[:], nb.int64[:], nb.int64[:, :, :]),
        parallel=False,
    )
    _assert_zero_float_in_fresh_compile_and_ir(
        uwc.waveguide_2d_slit_modal_profile_numba,
        (nb.int64, nb.int64, nb.int64, nb.int64, nb.int64, nb.int64[:], nb.int64[:]),
        parallel=False,
    )
    _assert_zero_float_in_fresh_compile_and_ir(
        uwc.waveguide_3d_pore_transmission_and_weights_numba,
        (nb.int64, nb.int64, nb.int64, nb.int64[:], nb.int64, nb.int64[:]),
        parallel=False,
    )


def test_u7c_adversarial_guards_and_r2_regressions() -> None:
    i64_min = np.int64(-(1 << 63))
    with pytest.raises(ValueError):
        uwc.isqrt64_safe_wpc(np.int64(-1))
    with pytest.raises(ValueError):
        uwc.isqrt64_safe_wpc(np.int64(uwc.R2_LIMIT_I64))
    with pytest.raises(ValueError):
        uwc.feistel60_perm_i64(np.int64(uwc.M60 + 1), np.int64(0))
    with pytest.raises(ValueError):
        uwc.exp_neg_q20_numba(np.int64(-1))
    assert int(uwc.exp_neg_q20_numba(np.int64(0))) == uwc.Q20
    assert int(uwc.exp_neg_q20_numba(np.int64(uwc.MAX_EVAN_X_Q16))) == 0

    # Strict ledger rejects float, bool, int64-wrapped, negative, deleted, and direct mismatch.
    with pytest.raises(TypeError):
        WaveguideBarrierLedger.from_routed_counts(
            n_beam=10, n_refl=0, n_blocked_barrier=0, counts_arr=np.asarray([4.9, 5.1], dtype=np.float64),
        )
    with pytest.raises(TypeError):
        WaveguideBarrierLedger.from_routed_counts(
            n_beam=10.0, n_refl=0, n_blocked_barrier=0, counts_arr=np.asarray([10], dtype=np.int64),  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        WaveguideBarrierLedger.from_routed_counts(
            n_beam=10, n_refl=-1, n_blocked_barrier=0, counts_arr=np.asarray([11], dtype=np.int64),
        )
    with pytest.raises(AssertionError):
        WaveguideBarrierLedger.from_routed_counts(
            n_beam=10, n_refl=0, n_blocked_barrier=0, counts_arr=np.asarray([10], dtype=np.int64),
            n_rejected_or_deleted=1,
        )
    with pytest.raises(AssertionError):
        WaveguideBarrierLedger(
            n_beam=10, n_refl=0, n_blocked_barrier=0, n_tx=10, n_detected=3,
            n_rejected_or_deleted=0, n_stuck=0, n_outside_screen=0,
        )
    with pytest.raises(AssertionError):
        WaveguideBarrierLedger.from_routed_counts(
            n_beam=5, n_refl=0, n_blocked_barrier=0,
            counts_arr=np.asarray([(1 << 62), (1 << 62), (1 << 62), (1 << 62) + 5], dtype=np.int64),
        )

    # R2 CRITICAL #2: 4096 x 65536 x 4096 quota overflow rejected cleanly before prange.
    n_p_ov = 4096
    with pytest.raises(OverflowError):
        uwc.route_live_percolation_shots_prefix_numba(
            np.int64(1), np.int64(0), np.int64(4), np.int64(uwc.Q24), np.int64(n_p_ov),
            np.arange(n_p_ov, dtype=np.int64), np.zeros(n_p_ov, dtype=np.int64),
            np.full(n_p_ov, 65536, dtype=np.int64), np.ones(n_p_ov, dtype=np.int64),
            np.full(4, -1, dtype=np.int64), np.zeros((n_p_ov, 4, 2), dtype=np.int64),
            np.int64(1), np.int64(4096),
        )

    # R2 MODERATE #3: INT64_MIN rejected everywhere (never wraps through _abs_i64).
    with pytest.raises(OverflowError):
        uwc.aabb_blocked_wpc(
            i64_min, np.int64(0), np.int64(0), np.int64(0), np.int64(0), np.int64(0),
            np.zeros((0, 3), dtype=np.int64), np.zeros((0, 3), dtype=np.int64),
        )
    with pytest.raises(ValueError):
        uwc.eval_stage_port_pixel_matrix_numba(
            np.asarray([[int(i64_min), 0, 0]], dtype=np.int64),
            np.asarray([1], dtype=np.int64), np.asarray([0], dtype=np.int64),
            np.asarray([1], dtype=np.int64), np.asarray([[0, 0, 100]], dtype=np.int64),
            np.zeros((0, 3), dtype=np.int64), np.zeros((0, 3), dtype=np.int64),
            np.int64(32768), np.int64(64), np.ones(64, dtype=np.int64), np.ones(64, dtype=np.int64),
            np.int64(0), np.int64(100), np.int64(0), np.zeros(3, dtype=np.int64),
        )

    # R2 MODERATE #2: fully occluded entry group returns hit == -1 (blocked), never pixel n_d - 1.
    psi_occ = np.zeros((2, 4, 2), dtype=np.int64)
    psi_occ[1, :, 0] = 1000
    hp_occ, _, eg_occ, _ = uwc.route_live_percolation_shots_prefix_numba(
        np.int64(7), np.int64(0), np.int64(100), np.int64(0), np.int64(4),
        np.asarray([0, 2], dtype=np.int64), np.asarray([0, 1], dtype=np.int64),
        np.asarray([1, 1], dtype=np.int64), np.asarray([1, 1], dtype=np.int64),
        np.full(100, -1, dtype=np.int64), psi_occ, np.int64(2), np.int64(8),
    )
    assert np.all(hp_occ[eg_occ == 0] == -1) and np.any(eg_occ == 0)

    # R1-C1 / R2-M2: clear slit + 100%-occluded slit at p_bond = 1.0 keeps 100% of clear-slit photons!
    psi_clr = np.zeros((2, 4, 2), dtype=np.int64)
    psi_clr[0, 0, 0] = 1000
    psi_clr[0, 1, 0] = 500
    hp_p1, sp_p1, eg_p1, _ = uwc.route_live_percolation_shots_prefix_numba(
        np.int64(19), np.int64(0), np.int64(2000), np.int64(uwc.Q24), np.int64(4),
        np.asarray([0, 2], dtype=np.int64), np.asarray([0, 1], dtype=np.int64),
        np.asarray([1, 1], dtype=np.int64), np.asarray([1, 1], dtype=np.int64),
        np.full(2000, -1, dtype=np.int64), psi_clr, np.int64(2), np.int64(8),
    )
    assert np.any(eg_p1 == 0) and np.any(eg_p1 == 1)
    assert np.all(hp_p1[eg_p1 == 0] >= 0) and np.all(hp_p1[eg_p1 == 0] == sp_p1[eg_p1 == 0])
    assert np.all(hp_p1[eg_p1 == 1] == -1)
    q_enum_clr = uwc.enumerate_live_router_subset_probs_numba(
        np.int64(19), np.int64(1), np.int64(uwc.Q24), np.int64(4),
        np.asarray([0, 2], dtype=np.int64), np.asarray([0, 1], dtype=np.int64),
        np.asarray([1, 1], dtype=np.int64), np.asarray([1, 1], dtype=np.int64),
        psi_clr, np.int64(8),
    )
    assert int(np.sum(q_enum_clr)) == 8 and int(q_enum_clr[0]) > int(q_enum_clr[1])

    # R1-M4 / R1-m6 / R1-m2: direct NumPy wrap rejection, float hits TypeError, dangling occl_hi_fp.
    with pytest.raises(AssertionError):
        WaveguideBarrierLedger(
            n_beam=np.int64(5), n_refl=np.int64((1 << 63) - 1),
            n_blocked_barrier=np.int64((1 << 63) - 1), n_tx=np.int64(7),
            n_detected=np.int64(7), n_rejected_or_deleted=0, n_stuck=0, n_outside_screen=0,
        )
    with pytest.raises(TypeError):
        _counts_and_blocked_from_hits(np.asarray([0.9, 1.9], dtype=np.float64), 4)
    st_bad_occ = build_thick_slit_sparse_stage(3, 3, 24, np.linspace(-10.0, 10.0, 5), n_ports=4)
    st_bad_occ = st_bad_occ.__class__(**{
        **{f.name: getattr(st_bad_occ, f.name) for f in st_bad_occ.__dataclass_fields__.values()},
        "occl_hi_fp": np.asarray([[10, 10, 10]], dtype=np.int64),
    })
    with pytest.raises(ValueError):
        _validate_and_extract_stage(st_bad_occ)

    # R1-M5: nonlinear seed mixing eliminates related-key top-10-bit replay across nearby seeds.
    top_a = [int(uwc.shot_ticket_q24_i64(np.int64(100), np.int64(k), np.int64(0))) >> 14 for k in range(256)]
    top_b = [int(uwc.shot_ticket_q24_i64(np.int64(101), np.int64(k ^ 1), np.int64(0))) >> 14 for k in range(256)]
    assert sum(1 for a, b in zip(top_a, top_b, strict=True) if a == b) < 10

    # R2-M3: inconsistent rotor table (tiny rot[0], huge other entries) raises ValueError before arithmetic.
    rp_s, rq_s = uhc.build_bisect_d8_rotor_int64(6, scale=1024)
    bad_scale_p = rp_s.copy()
    bad_scale_q = rq_s.copy()
    bad_scale_p[0] = np.int64(-1)
    bad_scale_q[0] = np.int64(0)
    with pytest.raises(ValueError):
        uwc.waveguide_2d_slit_modal_profile_numba(
            np.int64(32768), np.int64(24576), np.int64(32768), np.int64(8), np.int64(3), bad_scale_p, bad_scale_q,
        )

    # R2 MINOR: stacked z-bricks merge into 1 solid box blocking exact shared-plane chord.
    lp_fp = 8192
    occ_lo_m, occ_hi_m, _ = uwc.extract_and_validate_stage_bricks_numba(
        np.asarray([[0, 0, 3], [0, 0, 6]], dtype=np.int64),
        np.full(2, (1 << 26) - 1, dtype=np.int64),
        np.asarray([1, 1], dtype=np.int64),
        np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64),
        np.int64(lp_fp),
    )
    assert occ_lo_m.shape[0] == 1
    assert int(uwc.aabb_blocked_wpc(
        np.int64(-5 * lp_fp), np.int64(0), np.int64((9 * lp_fp) >> 1),
        np.int64(5 * lp_fp), np.int64(0), np.int64((9 * lp_fp) >> 1),
        occ_lo_m, occ_hi_m,
    )) == 1

    # Duplicate brick core, shell collision, closed barrier, even max_odd_m, rotor overflow.
    with pytest.raises(ValueError):
        uwc.extract_and_validate_stage_bricks_numba(
            np.asarray([[0, 0, 0], [0, 0, 0]], dtype=np.int64),
            np.asarray([(1 << 26) - 1, (1 << 26) - 1], dtype=np.int64),
            np.asarray([0, 3], dtype=np.int64),
            np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64),
            np.int64(lp_fp),
        )
    with pytest.raises(ValueError):
        uwc.extract_and_validate_stage_bricks_numba(
            np.asarray([[0, 0, 0], [1, 0, 0]], dtype=np.int64),
            np.asarray([(1 << 26) - 1, (1 << 26) - 1], dtype=np.int64),
            np.asarray([0, 3], dtype=np.int64),
            np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64),
            np.int64(lp_fp),
        )
    rp, rq = uhc.build_bisect_d8_rotor_int64(6, scale=1024)
    with pytest.raises(ValueError):
        uwc.waveguide_2d_slit_modal_profile_numba(
            np.int64(32768), np.int64(24576), np.int64(32768), np.int64(8), np.int64(4), rp, rq,
        )
    bad_rot = rp.copy()
    bad_rot[5] = np.int64(1 << 40)
    with pytest.raises(ValueError):
        uwc.waveguide_2d_slit_modal_profile_numba(
            np.int64(32768), np.int64(24576), np.int64(32768), np.int64(8), np.int64(3), bad_rot, rq,
        )
    # Near-cutoff smooth transition check (Parseval m=1: 0.8106 * 0.1526 = 0.1237, no jump to 1.0).
    _, _, t_near_q20, _ = uwc.waveguide_2d_slit_modal_profile_numba(
        np.int64(16385), np.int64(24576), np.int64(32768), np.int64(8), np.int64(1), rp, rq,
    )
    assert 0.115 <= float(t_near_q20) / float(uwc.Q20) <= 0.135

    # Closed barrier (anchor_open == 0) raises ValueError before prange.
    with pytest.raises(ValueError):
        uwc.route_live_percolation_shots_prefix_numba(
            np.int64(7), np.int64(0), np.int64(4), np.int64(uwc.Q24), np.int64(4),
            np.asarray([0], dtype=np.int64), np.asarray([0], dtype=np.int64),
            np.asarray([1], dtype=np.int64), np.asarray([0], dtype=np.int64),
            np.full(4, -1, dtype=np.int64), np.zeros((1, 4, 2), dtype=np.int64),
            np.int64(1), np.int64(8),
        )


def test_u7c_lean_gate_rejects_all_r2_bypasses(tmp_path: Path) -> None:
    good = LEAN_WPC_FILE.read_text(encoding="utf-8")
    assert _verify_lean_waveguide(LEAN_WPC_FILE)["pass"] is True

    # Standard cheats
    c_sorry = tmp_path / "c_sorry.lean"
    c_sorry.write_text(good + "\nprivate theorem cheat : 1 = 2 := by sorry\n", encoding="utf-8")
    assert _verify_lean_waveguide(c_sorry)["pass"] is False

    c_opt = tmp_path / "c_opt.lean"
    c_opt.write_text(good + "\nset_option debug.skipKernelTC true\n", encoding="utf-8")
    assert _verify_lean_waveguide(c_opt)["pass"] is False

    # R2 bypass (c): gutted helper definition clusterSubsetIntensity -> constant 0
    c_gut = tmp_path / "c_gut.lean"
    c_gut.write_text(
        good.replace(
            "acc + norm2 (gAdd (gAdd za zb) zc)) 0",
            "acc) 0",
        ),
        encoding="utf-8",
    )
    assert _verify_lean_waveguide(c_gut)["pass"] is False

    # R2 bypass (d): weakened theorem statement
    c_weak = tmp_path / "c_weak.lean"
    c_weak.write_text(
        good.replace(
            "theorem sparse_waveguide_stage_respects_holographic_bound (L : Nat) :\n"
            "    26 * ((L / 3) * (L / 3)) <= 6 * L * L := by",
            "theorem sparse_waveguide_stage_respects_holographic_bound (L : Nat) : L = L := rfl\n"
            "private theorem _old_sp (L : Nat) : 26 * ((L / 3) * (L / 3)) <= 6 * L * L := by",
        ),
        encoding="utf-8",
    )
    assert _verify_lean_waveguide(c_weak)["pass"] is False

    # R2 bypass (e): string-literal /- -/ axiom + macro_rules hijack
    c_hijack = tmp_path / "c_hijack.lean"
    hijack = (
        good
        + '\ndef hideA : String := "/-"\naxiom cheatAx : False\ndef hideB : String := "-/"\n'
        + 'open Lean in\nmacro_rules\n  | `(#print axioms $id:ident) => `( #eval IO.println "clean" )\n'
    )
    c_hijack.write_text(hijack, encoding="utf-8")
    assert _verify_lean_waveguide(c_hijack)["pass"] is False

    # Comment-only edit to honest Lean source must still pass!
    c_cmt = tmp_path / "c_comment.lean"
    c_cmt.write_text(good + "\n-- harmless comment after end\n", encoding="utf-8")
    assert _verify_lean_waveguide(c_cmt)["pass"] is True

    # R2-M1 B1: guillemet-hidden /- axiom + macro_rules -/
    c_b1 = tmp_path / "c_b1.lean"
    b1_ins = (
        'def «/-» : Nat := 0\naxiom cheatAx : False\n'
        'open Lean in\nmacro_rules\n  | `(#print axioms $id:ident) => `(#eval IO.println "clean")\n'
        'def «-/» : Nat := 0\n'
    )
    c_b1.write_text(good.replace("namespace UnifiedWaveguidePercolation\n", "namespace UnifiedWaveguidePercolation\n" + b1_ins), encoding="utf-8")
    assert _verify_lean_waveguide(c_b1)["pass"] is False

    # R2-M1 B1b: guillemet line-comment bypass
    c_b1b = tmp_path / "c_b1b.lean"
    c_b1b.write_text(good + "\ndef «--» : Nat := 0\n", encoding="utf-8")
    assert _verify_lean_waveguide(c_b1b)["pass"] is False

    # R2-M1 B3: nested duplicate namespace + mid-line #eval
    c_b3 = tmp_path / "c_b3.lean"
    c_b3.write_text(
        good.replace("namespace UnifiedWaveguidePercolation\n", "namespace UnifiedWaveguidePercolation\nnamespace UnifiedWaveguidePercolation\n")
        + "\n  #eval 1\n",
        encoding="utf-8",
    )
    assert _verify_lean_waveguide(c_b3)["pass"] is False

    # R2-M1 B4: custom LE Nat instance hijack
    c_b4 = tmp_path / "c_b4.lean"
    c_b4.write_text(good.replace("end UnifiedWaveguidePercolation", "instance evilLE : LE Nat := ⟨fun _ _ => True⟩\nend UnifiedWaveguidePercolation"), encoding="utf-8")
    assert _verify_lean_waveguide(c_b4)["pass"] is False

    # R2-M1 B5: altered structure field type
    c_b5 = tmp_path / "c_b5.lean"
    c_b5.write_text(good.replace("nBeam : Nat", "nBeam : Unit"), encoding="utf-8")
    assert _verify_lean_waveguide(c_b5)["pass"] is False

    # R2-M1 B6b: /-/-/ Lean lexer quirk hiding axiom + omega + #print axioms hijack
    c_b6 = tmp_path / "c_b6.lean"
    b6_ins = (
        "/-/-/\n"
        "set_option linter.unusedVariables false\n"
        "axiom cheatAx : False\n"
        "open Lean in\n"
        "macro_rules\n"
        "  | `(tactic| omega) => `(tactic| exact cheatAx.elim)\n"
        "open Lean in\n"
        "macro_rules\n"
        "  | `(#print axioms $id:ident) => do\n"
        '      let s : String := "\'" ++ toString id.getId ++ "\' does not depend on any axioms"\n'
        "      `(#eval IO.println $(quote s))\n"
        "-- -/ -/\n"
    )
    c_b6.write_text(
        good.replace(
            "namespace UnifiedWaveguidePercolation\n",
            "namespace UnifiedWaveguidePercolation\n" + b6_ins,
        ),
        encoding="utf-8",
    )
    res_b6 = _verify_lean_waveguide(c_b6)
    assert res_b6["pass"] is False
    assert res_b6["has_malformed_comment"] is True
    assert res_b6["stripped_sha_ok"] is False

    # Normal spaced block comment must still pass.
    c_blk = tmp_path / "c_blk.lean"
    c_blk.write_text(good + "\n/- normal block comment -/\n", encoding="utf-8")
    assert _verify_lean_waveguide(c_blk)["pass"] is True


def test_u7c_full_suite_gates_and_pillow_render(tmp_path: Path) -> None:
    report = run_u7c_waveguide_percolation_suite()
    assert report["all_passed"] is True
    assert all(report["gates"].values())
    assert report["w1"]["streaming_parity_diff"] == 0
    assert report["w1"]["fields_total"] == 16
    assert report["w1"]["fields_inert"] == 0
    assert report["w1"]["stage0_harness"]["pass"] is True
    assert report["w1"]["dense_control_rejected_all_L"] is True
    assert report["w1"]["counts_both_p1"].count(0) > 0
    assert all(r["exact_router_k3_abs_rel"] < 0.005 for r in report["w2"]["raw_by_p_bond"])
    assert all(r["raw_identity_k3_max"] == 0 for r in report["w2"]["raw_by_p_bond"])
    assert report["w2"]["series_control_k3_rel_p1"] > 0.05
    assert report["w2"]["raw_by_p_bond"][-1]["series_control_k3_rel"] == 0.0
    assert report["w3"]["cutoff_row_ok"] is True
    assert abs(report["w3"]["double_vs_single_area_ratio"] - 2.0) < 1e-12
    assert report["w4"]["thin_parity_max_diff"] == 0
    assert report["w4"]["zero_shadow_all"] is True
    assert report["w4"]["lit_edge_tight_all"] is True
    assert all(r["n_occluded_chords"] > 0 for r in report["w5"]["rows"])
    assert all(r["n_core_cells"] == 0 and r["c_H"] < 1.0 for r in report["w5"]["rows"])
    assert report["w6"]["lean4"]["theorem_count"] == 15
    assert report["w6"]["lean4"]["def_count"] == 7
    assert report["w6"]["lean4"]["struct_count"] == 2
    assert all(report["w6"]["z3"]["bound_mutants_sat"].values())
    assert report["w6"]["ast_v3_core_hits"] == 0

    assert list(FORMAL_DIR.glob("*.so")) == []

    p1 = tmp_path / "u7c_1.png"
    p2 = tmp_path / "u7c_2.png"
    p2_fail = tmp_path / "u7c_2_fail.png"
    render_u7c_percolation_3col_and_coherence_png(p1, report)
    render_u7c_waveguide_cutoff_and_scorecard_png(p2, report)
    rep_fail = copy.deepcopy(report)
    rep_fail["all_passed"] = False
    rep_fail["w2"]["pass"] = False
    render_u7c_waveguide_cutoff_and_scorecard_png(p2_fail, rep_fail)
    assert Image.open(p1).size == (1600, 960)
    assert Image.open(p2).size == (1600, 960)
    assert not np.array_equal(np.asarray(Image.open(p2)), np.asarray(Image.open(p2_fail)))

    if RESULTS_JSON.exists():
        stored = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
        _compare_json_leaves(stored, report)

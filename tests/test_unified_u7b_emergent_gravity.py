"""Tests for Milestone U7b: Emergent 26-Node Hollow-Shell Sparse-CSR Gravity."""

from __future__ import annotations

import io
import json
import tokenize
from pathlib import Path

import numba as nb
import numpy as np
import pytest

from helix_percolation import unified_gravity_core as ugc
from helix_percolation.unified_emergent_gravity import (
    GRAVITY_CORE_FILE,
    LEAN_GRAVITY_FILE,
    _verify_lean_gravity,
    audit_gravity_core_ast_v3,
    run_u7b_emergent_gravity_suite,
)
from helix_percolation.unified_emergent_gravity_viz import (
    render_u7b_cow_3col_and_activity_png,
    render_u7b_lensing_and_shapiro_png,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_JSON = REPO_ROOT / "data" / "unified_u7b_emergent_gravity_results.json"


def _assert_zero_float_or_complex_in_fresh_compile(func, sig, *, parallel: bool = False) -> None:
    fresh = nb.njit(parallel=parallel, cache=False)(func.py_func)
    fresh.compile(sig)
    ta = fresh.overloads[sig].type_annotation
    for name, ty in ta.typemap.items():
        s = str(ty).lower()
        assert "float" not in s and "complex" not in s, f"Float/complex var {name}:{ty} in {func}"
    for call_node, ty in ta.calltypes.items():
        s = str(ty).lower()
        assert "float" not in s and "complex" not in s, f"Float/complex call {call_node}:{ty} in {func}"


def _compare_json_leaves(a, b, path: str = "root") -> None:
    if isinstance(a, dict):
        assert isinstance(b, dict), f"Type mismatch at {path}"
        assert set(a.keys()) == set(b.keys()), f"Key mismatch at {path}"
        for k in a:
            if k == "elapsed_s":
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


def test_u7b_gravity_core_ast_v3_and_zero_float_numba() -> None:
    src = GRAVITY_CORE_FILE.read_text(encoding="utf-8")
    assert audit_gravity_core_ast_v3(src) == []

    # Join executable tokens with empty string so "log(", "1/r", and "1.0/r" can fire.
    code_only = "".join(
        tok.string.lower()
        for tok in tokenize.generate_tokens(io.StringIO(src).readline)
        if tok.type not in (tokenize.COMMENT, tokenize.STRING)
    )
    for tok in ("wolfram", "lanyon", "matplotlib", "fft", "arcsinh", "log(", "1.0/r", "1/r"):
        assert tok not in code_only

    # Confirm AST v3 catches all legacy & newly identified bypass probes.
    for probe in (
        "import math\nx = math.sqrt(2)\n",
        "import numpy as np\na = np.zeros(4)\n",
        "x = 2 ** -1\n",
        "x = 2\nx **= -1\n",
        "import numpy as np\na = np.ndarray((4,))\n",
        "import numpy as np\nx = np.uint64(5)\n",
        "import numba as nb\n@nb.njit('float64(int64)')\ndef f(x): return x\n",
        "x = 3 ** 70\n",
    ):
        assert audit_gravity_core_ast_v3(probe) != [], f"Missed probe: {probe!r}"

    # Fresh cache=False compile preserving parallel=True on parallel dispatchers.
    _assert_zero_float_or_complex_in_fresh_compile(
        ugc.build_sparse_csr_ball_numba,
        (nb.int64, nb.int64, nb.int64),
        parallel=False,
    )
    _assert_zero_float_or_complex_in_fresh_compile(
        ugc.step_csr_activity_symplectic_numba,
        (
            nb.int64[:], nb.int64[:], nb.int64[:], nb.int64[:],
            nb.int64[:], nb.int64[:], nb.int64[:], nb.int64[:],
            nb.int64, nb.int64, nb.int64, nb.int64,
        ),
        parallel=True,
    )
    _assert_zero_float_or_complex_in_fresh_compile(
        ugc.integrate_csr_activity_midplane_numba,
        (
            nb.int64[:], nb.int64[:], nb.int64[:], nb.int64[:], nb.int64[:],
            nb.int64, nb.int64, nb.int64, nb.int64, nb.int64, nb.int64,
        ),
        parallel=True,
    )
    _assert_zero_float_or_complex_in_fresh_compile(
        ugc.sample_midplane_clock_and_ruler_numba,
        (
            nb.int64[:, :], nb.int64, nb.int64, nb.int64, nb.int64[:], nb.int64[:],
            nb.int64, nb.int64, nb.int64, nb.int64, nb.int64, nb.int64,
            nb.int64, nb.int64, nb.int64, nb.int64,
        ),
        parallel=False,
    )


def test_u7b_adversarial_guards_and_zero_source_null() -> None:
    nx_a, ny_a, nz_a, nk_a, sh, rp, ci, rn, r2 = ugc.build_sparse_csr_ball_numba(3, 1000, np.int64(7))
    assert int(np.sum((nx_a == 0) & (ny_a == 0) & (nz_a == 0))) == 0
    assert int(np.sum(sh)) == 26
    nn = nx_a.shape[0]
    z = np.zeros(nn, dtype=np.int64)

    # Zero-source null yields exact zero activity, column, clock, and ruler everywhere.
    act0, pi0, rem0 = ugc.step_csr_activity_symplectic_numba(
        rp, ci, rn, r2, z, z, z, z, np.int64(1), np.int64(4), np.int64(1), np.int64(1)
    )
    assert int(np.sum(np.abs(act0))) == 0 and int(np.sum(np.abs(pi0))) == 0 and int(np.sum(np.abs(rem0))) == 0
    _, cs0 = ugc.integrate_csr_activity_midplane_numba(nx_a, ny_a, nz_a, nk_a, act0, 3, np.int64(-3), np.int64(-3), 7, 7, 3)
    c0, dt0, dr0 = ugc.sample_midplane_clock_and_ruler_numba(
        cs0, np.int64(-3), np.int64(-3), np.int64(8192),
        np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.int64),
        np.int64(100), np.int64(16), np.int64(2), np.int64(128), np.int64(32768), np.int64(32768),
        np.int64(128), np.int64(128 * 128), 3, 1,
    )
    assert int(c0[0]) == 0 and int(dt0[0]) == 0 and int(dr0[0]) == 0

    with pytest.raises(ValueError):
        ugc.build_sparse_csr_ball_numba(1, 1000, np.int64(0))
    with pytest.raises(ValueError):
        ugc.build_sparse_csr_ball_numba(3, 1001, np.int64(0))

    bad_act = np.full(nn, np.int64(ugc.MAX_ACT_ABS + 1), dtype=np.int64)
    with pytest.raises(OverflowError):
        ugc.step_csr_activity_symplectic_numba(rp, ci, rn, r2, bad_act, z, z, z, np.int64(1), np.int64(4), np.int64(1), np.int64(0))

    bad_ci = ci.copy()
    bad_ci[0] = nn
    with pytest.raises(ValueError):
        ugc.step_csr_activity_symplectic_numba(rp, bad_ci, rn, r2, z, z, z, z, np.int64(1), np.int64(4), np.int64(1), np.int64(0))

    # Origin & query nsw guards, pre-shift small a_ref guard, and strict_inside patch guard.
    with pytest.raises(ValueError):
        ugc.integrate_csr_activity_midplane_numba(nx_a, ny_a, nz_a, nk_a, z, 3, np.int64(1 << 25), np.int64(0), 7, 7, 3)

    col = np.zeros((9, 9), dtype=np.int64)
    with pytest.raises(ValueError):
        ugc.sample_midplane_clock_and_ruler_numba(
            col, np.int64(1 << 25), np.int64(0), np.int64(8192),
            np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.int64),
            np.int64(100), np.int64(16), np.int64(2), np.int64(128), np.int64(32768), np.int64(32768),
            np.int64(128), np.int64(128 * 128), 3, 1,
        )
    with pytest.raises(ValueError):
        ugc.sample_midplane_clock_and_ruler_numba(
            col, np.int64(-4), np.int64(-4), np.int64(8192),
            np.asarray([1 << 45], dtype=np.int64), np.zeros(1, dtype=np.int64),
            np.int64(100), np.int64(16), np.int64(2), np.int64(128), np.int64(32768), np.int64(32768),
            np.int64(128), np.int64(128 * 128), 3, 1,
        )
    col_big = np.zeros((9, 9), dtype=np.int64)
    col_big[0, 0] = np.int64(ugc.COL_PRESHIFT_LIM + 1)
    with pytest.raises(ValueError):
        ugc.sample_midplane_clock_and_ruler_numba(
            col_big, np.int64(-4), np.int64(-4), np.int64(8192),
            np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.int64),
            np.int64(1000), np.int64(16), np.int64(2), np.int64(128), np.int64(32768), np.int64(32768),
            np.int64(128), np.int64(128 * 128), 3, 1,
        )
    with pytest.raises(ValueError):
        ugc.sample_midplane_clock_and_ruler_numba(
            col, np.int64(-4), np.int64(-4), np.int64(8192),
            np.asarray([100 * 8192], dtype=np.int64), np.zeros(1, dtype=np.int64),
            np.int64(100), np.int64(16), np.int64(2), np.int64(128), np.int64(32768), np.int64(32768),
            np.int64(128), np.int64(128 * 128), 3, 1,
        )


def test_u7b_lean_gate_rejects_cheat_variants(tmp_path: Path) -> None:
    good = LEAN_GRAVITY_FILE.read_text(encoding="utf-8")
    assert _verify_lean_gravity(LEAN_GRAVITY_FILE)["pass"] is True

    # Cheat 1: private theorem with sorry
    c1 = tmp_path / "c1.lean"
    c1.write_text(good + "\nprivate theorem cheat : 1 = 2 := by sorry\n", encoding="utf-8")
    assert _verify_lean_gravity(c1)["pass"] is False

    # Cheat 2: set_option debug.skipKernelTC
    c2 = tmp_path / "c2.lean"
    c2.write_text(good + "\nset_option debug.skipKernelTC true\n", encoding="utf-8")
    assert _verify_lean_gravity(c2)["pass"] is False

    # Cheat 3: theorem replaced with True := trivial
    c3 = tmp_path / "c3.lean"
    c3.write_text(
        good.replace(
            "theorem horizon_3x3x3_brick_identities :\n    3 * 3 * 3 = 26 + 1 ∧ 6 * 3 * 3 = 54 ∧ 54 > 27 ∧ 26 = 27 - 1 := by\n  decide",
            "theorem horizon_3x3x3_brick_identities : True := trivial",
        ),
        encoding="utf-8",
    )
    assert _verify_lean_gravity(c3)["pass"] is False


def test_u7b_full_suite_gates_and_pillow_render(tmp_path: Path) -> None:
    report = run_u7b_emergent_gravity_suite()
    assert report["all_passed"] is True
    assert all(report["gates"].values())
    assert report["g1"]["csr_vs_dense_max_diff"] == 0
    assert report["g1"]["csr_symmetric"] is True
    assert report["g1"]["cone_leak_t18"] == 0
    assert report["g1"]["core_leak"] == 0
    assert report["g1"]["t_stationarity"]["pass"] is True
    assert report["g1"]["t_stationarity"]["max_rel_drift_700_860"] < 0.015
    assert all(1.92 <= r <= 2.08 for r in report["g2"]["ratio_2x_over_1x"])
    assert report["g2"]["r2_vs_finite_eikonal_dense"] >= 0.985
    assert report["g2"]["r2_col_grad_eikonal_dense"] >= 0.999
    assert report["g2"]["seed_ensemble_pass"] is True
    assert report["g3"]["clamped_vertex_count"] == 0
    assert all(1.94 <= r <= 2.06 for r in report["g3"]["ratio_2x_over_1x"])
    assert report["g3"]["r2_vs_arsinh"] >= 0.988
    assert report["g3"]["r2_vs_arsinh_dense"] >= 0.998
    assert report["g4"]["all_slits_curved"] is True
    assert report["g4"]["curved_3slit_raw_k3_max"] == 0
    assert report["g4"]["curved_3slit_ledger_k3"] < 0.005
    assert report["g5"]["core_leak_optical"] == 0
    assert report["g5"]["unshielded_core_leak"] > 0
    assert report["g5"]["runs"]["dense_0pct"]["ring1_is_interior_peak"] is True
    assert report["g5"]["runs"]["unfilled_20pct"]["ring1_is_interior_peak"] is True
    assert report["g6"]["lean4"]["theorem_count"] == 15
    assert report["g6"]["z3"]["pass"] is True
    assert report["g6"]["ast_v3_core_hits"] == 0

    render_u7b_cow_3col_and_activity_png(tmp_path / "cow.png", report)
    render_u7b_lensing_and_shapiro_png(tmp_path / "lens.png", report)
    assert (tmp_path / "cow.png").stat().st_size > 20_000
    assert (tmp_path / "lens.png").stat().st_size > 20_000

    if RESULTS_JSON.exists():
        stored = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
        _compare_json_leaves(stored, report)

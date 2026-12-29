"""Tests for Milestone U8: Capstone Massless-Photon Unification (Rule #0)."""

from __future__ import annotations

import io
import json
import re
import tokenize
from pathlib import Path

import numba as nb
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from PIL import Image

from helix_percolation import unified_capstone_u8_core as u8c
from helix_percolation.unified_capstone_u8 import (
    LEAN_U8_FILE,
    U8_CORE_FILE,
    _verify_lean_u8_capstone,
    run_u8_capstone_suite,
)
from helix_percolation.unified_capstone_u8_viz import (
    render_u8_curved_percolation_3col_and_sorkin_png,
    render_u8_polarizer_pore_eraser_and_scorecard_png,
    render_u8_rules_and_geometry_png,
)
from helix_percolation.unified_emergent_gravity import audit_gravity_core_ast_v3

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_JSON = REPO_ROOT / "data" / "unified_u8_capstone_results.json"
FORMAL_DIR = REPO_ROOT / "formal"
U8_MODULES = [
    REPO_ROOT / "src" / "helix_percolation" / "unified_capstone_u8_core.py",
    REPO_ROOT / "src" / "helix_percolation" / "unified_capstone_u8.py",
    REPO_ROOT / "src" / "helix_percolation" / "unified_capstone_u8_viz.py",
    REPO_ROOT / "scripts" / "run_unified_u8_capstone.py",
]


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
    for bad_op in (
        "sitofp", "fptosi", "uitofp", "fptoui",
        "fadd", "fmul", "fdiv", "fsub",
        "fcmp", "frem", "fneg", "fpext", "fptrunc",
    ):
        assert f" {bad_op} " not in llvm_ir, f"Unexpected float IR op {bad_op} in {func}"
    assert not re.search(r"\b(?:double|float)\b", llvm_ir), f"Float/double LLVM type in {func}"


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
        assert abs(float(a) - float(b)) <= 1e-11 * max(1.0, abs(float(a))), f"Float diff at {path}: {a} vs {b}"
    else:
        assert a == b, f"Leaf diff at {path}: {a} vs {b}"


def test_u8_core_ast_v3_and_zero_float_numba_ir() -> None:
    src = U8_CORE_FILE.read_text(encoding="utf-8")
    assert audit_gravity_core_ast_v3(src) == []

    skip_toks = {
        tokenize.COMMENT,
        tokenize.STRING,
        getattr(tokenize, "FSTRING_START", -1),
        getattr(tokenize, "FSTRING_MIDDLE", -1),
        getattr(tokenize, "FSTRING_END", -1),
    }
    for mod_path in U8_MODULES:
        mod_src = mod_path.read_text(encoding="utf-8")
        code_only = "".join(
            tok.string.lower()
            for tok in tokenize.generate_tokens(io.StringIO(mod_src).readline)
            if tok.type not in skip_toks
        )
        for bad_tok in ("wolfram", "lanyon", "matplotlib", "np.fft"):
            assert bad_tok not in code_only, f"Forbidden token {bad_tok} in {mod_path}"

    for probe in (
        "import math\nx = math.cos(0.5)\n",
        "import numpy as np\na = np.zeros(4)\n",
        "x = 3 ** -1\n",
        "x = 2\nx **= 2\n",
        "import numpy as np\nx = np.uint64(1)\n",
        "import numba as nb\n@nb.njit('float64(int64)')\ndef f(x): return x\n",
    ):
        assert audit_gravity_core_ast_v3(probe) != [], f"Missed AST v3 probe: {probe!r}"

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
    for fn, sig, par in specs:
        _assert_zero_float_in_fresh_compile_and_ir(fn, sig, parallel=par)


def test_u8_adversarial_overflow_and_bounds_guards() -> None:
    i64_min = np.int64(-(1 << 63))
    with pytest.raises(ValueError):
        u8c.isqrt64_safe_u8(np.int64(-1))
    with pytest.raises(ValueError):
        u8c.isqrt64_safe_u8(np.int64(u8c.R2_LIMIT_I64))
    with pytest.raises(OverflowError):
        u8c.norm2_limbs60_u8(np.int64(u8c.MAX_PSI_LIMB60), np.int64(0))
    with pytest.raises(OverflowError):
        u8c.aabb_blocked_u8(
            i64_min, np.int64(0), np.int64(0), np.int64(0), np.int64(0), np.int64(0),
            np.zeros((0, 3), dtype=np.int64), np.zeros((0, 3), dtype=np.int64),
        )
    with pytest.raises(ValueError):
        u8c.bessel_j2_q16_u8(np.int64(-1))
    with pytest.raises(ValueError):
        u8c.bessel_j2_q16_u8(np.int64(20_000))

    # Zero polarization direction rejected in wire-grid and vector pore kernels
    p1 = np.zeros((1, 3), dtype=np.int64)
    w1 = np.ones(1, dtype=np.int64)
    z1 = np.zeros(1, dtype=np.int64)
    eo = np.zeros((0, 3), dtype=np.int64)
    rot8 = np.ones(8, dtype=np.int64)
    with pytest.raises(ValueError):
        u8c.eval_wire_grid_spin1_chords_numba(
            p1, w1, z1, w1, z1, w1, p1, eo, eo, np.int64(0), np.int64(0),
            np.int64(u8c.Q20), np.int64(0), np.int64(1024), np.int64(8), rot8, rot8, np.int64(0), np.int64(100),
        )
    with pytest.raises(ValueError):
        u8c.eval_3d_vector_pore_screen_numba(
            p1, w1, z1, z1, w1, w1, p1, eo, eo, np.int64(0), np.int64(0),
            np.int64(0), np.int64(0), np.int64(1024), np.int64(8), rot8, rot8, np.int64(0), np.int64(100),
        )
    with pytest.raises(ValueError):
        u8c.eval_pbs_two_port_limbs60_u8(np.zeros((1, 2, 4), dtype=np.int64), w1, np.int64(0), np.int64(0))
    with pytest.raises(OverflowError):
        u8c.eval_pbs_two_port_limbs60_u8(
            np.full((1, 2, 4), u8c.MAX_PBS_COMP + 1, dtype=np.int64), w1, np.int64(1), np.int64(0),
        )

    # R2-C1 regression: PBS group count > MAX_GROUPS rejected before sum can wrap int64
    ng_ov = u8c.MAX_GROUPS + 1
    with pytest.raises(ValueError):
        u8c.eval_pbs_two_port_limbs60_u8(
            np.full((ng_ov, 1, 4), u8c.MAX_PBS_COMP, dtype=np.int64),
            np.ones(ng_ov, dtype=np.int64), np.int64(1), np.int64(0),
        )

    # R2-C2 regression: dishonest rotor with rot[0]=(1,0) and 2^20 entries rejected cleanly
    r_big = 1 << 20
    rp_bad = np.asarray([1, 741455, 0, -741455, -r_big, -741455, 0, 741455], dtype=np.int64)
    rq_bad = np.asarray([0, 741455, r_big, 741455, 0, -741455, -r_big, -741455], dtype=np.int64)
    with pytest.raises(ValueError):
        u8c.wire_grid_dualpol_modal_profile_numba(
            np.int64(1 << 20), np.int64(513), np.int64(1024), np.int64(1), np.int64(1), rp_bad, rq_bad,
        )

    # R2-C3 regressions: 2-column & inverted occluders rejected BEFORE prange in AABB, wire-grid & pore
    lo_2col = np.asarray([[-5, -5]], dtype=np.int64)
    hi_2col = np.asarray([[5, 5]], dtype=np.int64)
    with pytest.raises(ValueError):
        u8c.aabb_blocked_u8(
            np.int64(-100), np.int64(0), np.int64(0), np.int64(100), np.int64(0), np.int64(0),
            lo_2col, hi_2col,
        )
    lo_inv = np.asarray([[10, 10, 10]], dtype=np.int64)
    hi_inv = np.asarray([[-10, -10, -10]], dtype=np.int64)
    with pytest.raises(ValueError):
        u8c.eval_wire_grid_spin1_chords_numba(
            p1, w1, z1, w1, z1, w1, p1, lo_2col, hi_2col, np.int64(1), np.int64(0),
            np.int64(u8c.Q20), np.int64(0), np.int64(1024), np.int64(8), rot8, rot8, np.int64(1), np.int64(100),
        )
    with pytest.raises(OverflowError):
        u8c.eval_wire_grid_spin1_chords_numba(
            p1, w1, z1, w1, z1, w1, p1, lo_inv, hi_inv, np.int64(1), np.int64(0),
            np.int64(u8c.Q20), np.int64(0), np.int64(1024), np.int64(8), rot8, rot8, np.int64(1), np.int64(100),
        )
    with pytest.raises(ValueError):
        u8c.eval_3d_vector_pore_screen_numba(
            p1, w1, z1, z1, w1, w1, p1, lo_2col, hi_2col, np.int64(1), np.int64(0),
            np.int64(0), np.int64(0), np.int64(1024), np.int64(8), rot8, rot8, np.int64(2), np.int64(100),
        )
    with pytest.raises(OverflowError):
        u8c.eval_3d_vector_pore_screen_numba(
            p1, w1, z1, z1, w1, w1, p1, lo_inv, hi_inv, np.int64(1), np.int64(0),
            np.int64(0), np.int64(0), np.int64(1024), np.int64(8), rot8, rot8, np.int64(2), np.int64(100),
        )

    # R2-M1 regression: streaming router rejects shutter group with zero open weight
    with pytest.raises(ValueError):
        u8c.route_live_curved_percolation_shots_streaming_numba(
            np.int64(7), np.int64(0), np.int64(2), np.int64(u8c.Q24), np.int64(8),
            np.zeros((4, 3), dtype=np.int64), np.asarray([0, 1, 2, 3], dtype=np.int64),
            np.asarray([0, 0, 1, 2], dtype=np.int64), np.ones(4, dtype=np.int64),
            np.zeros(4, dtype=np.int64), np.zeros(4, dtype=np.int64), np.zeros(4, dtype=np.int64),
            np.asarray([1, 1, 0, 1], dtype=np.int64), np.asarray([[0, 0, 100]], dtype=np.int64),
            eo, eo, np.asarray([1, 0], dtype=np.int64), np.int64(3),
            np.int64(1024), np.int64(8), rot8, rot8, np.int64(1), np.int64(100),
            np.int64(8), np.int64(0), np.zeros(3, dtype=np.int64),
        )

    # R2-M4 regression: rs1_mode == 0 wire-grid preserves nonzero amplitude (never shifts away!)
    psi_rs0, txn0, rfn0, tdn0 = u8c.eval_wire_grid_spin1_chords_numba(
        np.asarray([[0, 0, 0]], dtype=np.int64), np.asarray([1023], dtype=np.int64), z1,
        np.asarray([1023], dtype=np.int64), z1, w1, np.asarray([[0, 0, 1000]], dtype=np.int64),
        eo, eo, np.int64(1), np.int64(0), np.int64(u8c.Q20), np.int64(0),
        np.int64(1024), np.int64(8), rot8, rot8, np.int64(0), np.int64(1000),
    )
    assert int(txn0) == int(tdn0) and int(rfn0) == 0
    assert int(psi_rs0[0, 0]) ** 2 + int(psi_rs0[0, 1]) ** 2 > 0

    # Zero compiled shared libraries left inside formal/
    assert list(FORMAL_DIR.glob("*.so")) == []
    assert list(FORMAL_DIR.glob("*.o")) == []


@settings(max_examples=60, derandomize=True, deadline=None)
@given(
    u=st.integers(min_value=-32, max_value=32),
    v=st.integers(min_value=-32, max_value=32),
    ph=st.integers(min_value=-1_000_000, max_value=1_000_000),
    qh=st.integers(min_value=-1_000_000, max_value=1_000_000),
    pv=st.integers(min_value=-1_000_000, max_value=1_000_000),
    qv=st.integers(min_value=-1_000_000, max_value=1_000_000),
    dx=st.integers(min_value=-400, max_value=400),
    dy=st.integers(min_value=-400, max_value=400),
)
def test_u8_hypothesis_parseval_and_pore_tensor_symmetries(
    u: int, v: int, ph: int, qh: int, pv: int, qv: int, dx: int, dy: int,
) -> None:
    if u == 0 and v == 0:
        u = 1
    psi = np.asarray([[[ph, qh, pv, qv]]], dtype=np.int64)
    og = np.asarray([1], dtype=np.int64)
    hp, lp, hm, lm, hu, lu = u8c.eval_pbs_two_port_limbs60_u8(psi, og, np.int64(u), np.int64(v))
    ip = (int(hp[0]) << 60) | int(lp[0])
    im = (int(hm[0]) << 60) | int(lm[0])
    iu = (int(hu[0]) << 60) | int(lu[0])
    assert ip + im == (u * u + v * v) * iu

    # Verify symmetric truncation preserves exact TE_11 tensor mirror & swap symmetry
    if dx * dx + dy * dy <= 400 * 400:
        rq8 = np.asarray([0, 724, 1024, 724, 0, -724, -1024, -724], dtype=np.int64)
        _, _, hh1, hv1, vh1, vv1 = u8c.waveguide_3d_vector_pore_te11_numba(
            np.int64(800), np.int64(300), np.int64(400),
            np.asarray([dx, dy, -dx], dtype=np.int64),
            np.asarray([dy, dx, dy], dtype=np.int64),
            rq8,
        )
        assert int(hv1[0]) == int(vh1[0])
        assert int(hh1[0]) == int(vv1[1]) and int(vv1[0]) == int(hh1[1]) and int(hv1[0]) == int(hv1[1])
        assert int(hh1[0]) == int(hh1[2]) and int(vv1[0]) == int(vv1[2]) and int(hv1[0]) == -int(hv1[2])


def test_u8_lean4_b6_hardened_cheat_rejection(tmp_path: Path) -> None:
    res_real = _verify_lean_u8_capstone(LEAN_U8_FILE)
    assert res_real["pass"] is True
    assert res_real["theorem_count"] == 14
    assert res_real["def_count"] == 11
    assert res_real["struct_count"] == 3
    assert res_real["stripped_sha_ok"] is True

    base_src = LEAN_U8_FILE.read_text(encoding="utf-8")
    cheats = [
        base_src + "\n-- harmless comment\n",  # harmless comment still passes SHA! skip in cheat list
    ]
    # Verify harmless comment preserves stripped SHA-256
    c_ok = tmp_path / "comment_ok.lean"
    c_ok.write_text(cheats[0], encoding="utf-8")
    assert _verify_lean_u8_capstone(c_ok)["pass"] is True

    bad_variants = [
        ("sorry_cheat.lean", base_src.replace("omega\n\nend", "sorry\n\nend"), "forbidden_hits"),
        ("axiom_cheat.lean", base_src.replace("end UnifiedCapstoneU8", "axiom fake : False\nend UnifiedCapstoneU8"), "forbidden_hits"),
        ("quote_cheat.lean", base_src.replace("end UnifiedCapstoneU8", "def s := \"hi\"\nend UnifiedCapstoneU8"), "stripped_sha_ok"),
        ("guil_cheat.lean", base_src.replace("gZero", "«gZero»"), "stripped_sha_ok"),
        ("unclosed_comment.lean", base_src + "\n/- unclosed\n", "returncode"),
        ("malformed_comment.lean", base_src.replace("/-", "/-x", 1), "returncode"),
        ("tampered_def.lean", base_src.replace("a.re * a.re + a.im * a.im", "a.re * a.re + a.im * a.im + 0"), "stripped_sha_ok"),
    ]
    for fname, text, reason_key in bad_variants:
        p = tmp_path / fname
        p.write_text(text, encoding="utf-8")
        vr = _verify_lean_u8_capstone(p)
        assert vr["pass"] is False, f"Cheat bypassed verifier: {fname}"
        if reason_key == "forbidden_hits":
            assert len(vr["forbidden_hits"]) > 0, f"Expected forbidden_hits on {fname}"
        elif reason_key == "stripped_sha_ok":
            assert vr["stripped_sha_ok"] is False, f"Expected SHA rejection on {fname}"
        else:
            assert vr["pass"] is False


def test_u8_full_suite_saved_json_and_pillow_visuals(tmp_path: Path) -> None:
    assert RESULTS_JSON.exists(), "Saved U8 benchmark JSON missing; run scripts/run_unified_u8_capstone.py."
    saved = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    fresh = run_u8_capstone_suite()
    assert fresh["all_passed"] is True
    assert saved["all_passed"] is True
    assert all(fresh["gates"].values())
    _compare_json_leaves(saved, fresh)

    # Render all 3 Pillow PNGs into tmp_path and confirm 1600x960 dimensions and dynamic pixel response
    p_rules = tmp_path / "rules.png"
    p_1 = tmp_path / "x1_x2.png"
    p_2 = tmp_path / "x3_x6.png"
    render_u8_rules_and_geometry_png(p_rules, fresh)
    render_u8_curved_percolation_3col_and_sorkin_png(p_1, fresh)
    render_u8_polarizer_pore_eraser_and_scorecard_png(p_2, fresh)
    for pp in (p_rules, p_1, p_2):
        with Image.open(pp) as im:
            assert im.size == (1600, 960)

    # Dynamic check: mutating JSON counts changes rendered PNG bytes
    mut = json.loads(json.dumps(fresh))
    mut["x1"]["counts_ac_eta4"] = [0] * len(mut["x1"]["counts_ac_eta4"])
    p_1_mut = tmp_path / "x1_x2_mut.png"
    render_u8_curved_percolation_3col_and_sorkin_png(p_1_mut, mut)
    assert p_1.read_bytes() != p_1_mut.read_bytes()

    # Zero compiled shared libraries left in formal/ after suite run
    assert list(FORMAL_DIR.glob("*.so")) == []

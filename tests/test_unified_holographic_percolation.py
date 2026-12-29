"""Tests for Unified Holographic Percolation (allowlist AST v2, Numba typemaps, 17 gates & regressions)."""

from __future__ import annotations

import ast
import dataclasses
import math
import re
import sys
from pathlib import Path

import numba as nb
import numpy as np
import pytest

from helix_percolation import unified_helix_core as uhc
from helix_percolation.holographic_models import CBRRotorModel
from helix_percolation.holographic_stage0 import (
    GeometryParams,
    MaskSpec,
    SlitInterval,
    default_stage0_geometry,
    run_killer_diagnostics,
    run_stage0_evaluation,
)
from helix_percolation.holographic_surface_phase_and_guards import (
    BACKEND_DEVELOP,
    SurfaceDevelopmentClockModel,
)
from helix_percolation.unified_holographic_percolation import (
    BRICK_OBS,
    Sparse3DChordStage,
    UnifiedHolographicPercolationModel,
    _cell_census_sparse,
    evaluate_coherence_to_bell_crossover,
    evaluate_gate_0h_holographic_sparsity,
    evaluate_gate_k5_multihop_sparse3d,
    evaluate_live_tmin_audit,
    evaluate_unified_0f_and_0g,
    evaluate_unified_k3b_rs1_and_isotropy,
    run_unified_benchmark_suite,
)
from helix_percolation.unified_holographic_viz import (
    render_unified_3col_comparison_png,
    render_unified_rules_and_geometry_png,
    render_unified_slide_and_multihop_gif,
    render_unified_sparsity_and_airy_png,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

_ALLOWED_NP_ATTRS = {
    "ndarray", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64",
    "zeros", "empty", "full", "asarray", "argsort", "sum", "shape", "size",
}
_ALLOWED_NB_ATTRS = {"njit", "prange"}
_ALLOWED_BUILTINS = {
    "range", "len", "int", "ValueError", "AssertionError", "OverflowError",
    "tuple", "list", "bit_length", "append", "shape", "size", "dtype",
}
_INT_DTYPES = {"int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"}
_ALLOC_FUNCS = {"zeros", "empty", "full"}


def _is_int_dtype_expr(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "np"
        and node.attr in _INT_DTYPES
    )


def _whole_file_ast_v2_hits(source_text: str) -> list[str]:
    """Allowlist AST v2 auditor: rejects float/complex, true div, neg Pow, dunders, untyped allocs."""
    tree = ast.parse(source_text)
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
        elif isinstance(node, ast.Constant) and isinstance(node.value, (float, complex)):
            hits.append(f"const {node.value!r}")
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            # Allow strictly positive/non-negative integer exponent expressions only.
            if isinstance(node.right, ast.UnaryOp) and isinstance(node.right.op, ast.USub):
                hits.append("negative ast.Pow exponent")
            elif isinstance(node.right, ast.Constant) and not isinstance(node.right.value, int):
                hits.append(f"non-int ast.Pow {node.right.value!r}")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__"):
                hits.append(f"dunder attr {node.attr}")
            elif isinstance(node.value, ast.Name) and node.value.id == "np":
                if node.attr not in _ALLOWED_NP_ATTRS:
                    hits.append(f"disallowed np.{node.attr}")
            elif isinstance(node.value, ast.Name) and node.value.id == "nb":
                if node.attr not in _ALLOWED_NB_ATTRS:
                    hits.append(f"disallowed nb.{node.attr}")
            elif node.attr not in {"shape", "size", "bit_length", "append"}:
                hits.append(f"disallowed attr .{node.attr}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                if node.func.value.id == "np" and node.func.attr in _ALLOC_FUNCS:
                    dt_kw = [kw.value for kw in node.keywords if kw.arg == "dtype"]
                    dt_pos = node.args[2] if (node.func.attr == "full" and len(node.args) >= 3) else (
                        node.args[1] if (node.func.attr in {"zeros", "empty"} and len(node.args) >= 2) else None
                    )
                    dt_node = dt_kw[0] if dt_kw else dt_pos
                    if dt_node is None or not _is_int_dtype_expr(dt_node):
                        hits.append(f"np.{node.func.attr} missing explicit integer dtype")
            elif isinstance(node.func, ast.Name):
                if node.func.id in {
                    "float", "complex", "eval", "exec", "getattr", "setattr", "__import__",
                    "vars", "globals", "locals", "pow",
                }:
                    hits.append(f"banned call {node.func.id}")
    return hits


def test_whole_file_ast_v2_purity_and_bypass_probes() -> None:
    core_path = REPO_ROOT / "src" / "helix_percolation" / "unified_helix_core.py"
    assert _whole_file_ast_v2_hits(core_path.read_text(encoding="utf-8")) == []
    # Positive control: legacy holographic_models.py MUST trigger AST v2 heavily.
    legacy_path = REPO_ROOT / "src" / "helix_percolation" / "holographic_models.py"
    assert len(_whole_file_ast_v2_hits(legacy_path.read_text(encoding="utf-8"))) >= 10
    # Synthetic bypass probes must ALL be caught by the allowlist auditor.
    for probe in (
        "x = 2 ** -1",
        "a = np.zeros(8)",
        "x = np.double(1)",
        "with nb.objmode(): pass",
        "x = (1).__truediv__(2)",
        "x = np.mean([1, 2])",
        "x = pow(2, -1)",
    ):
        assert len(_whole_file_ast_v2_hits(probe)) > 0, f"Bypass missed: {probe}"


def _contains_float_or_complex(tp: object) -> bool:
    if isinstance(tp, (nb.types.Float, nb.types.Complex)):
        return True
    if hasattr(tp, "dtype"):
        return _contains_float_or_complex(tp.dtype)
    if hasattr(tp, "types"):
        return any(_contains_float_or_complex(sub) for sub in tp.types)
    return False


def test_numba_compiled_typemaps_have_zero_floats_or_complex() -> None:
    # Ensure core kernels are compiled before inspecting all overload typemaps.
    _ = run_unified_benchmark_suite(fast=True)
    _ = uhc.xy2hilbert_numba(np.int64(3), np.int64(5), 4)
    checked = 0
    for name in dir(uhc):
        obj = getattr(uhc, name)
        if hasattr(obj, "overloads") and isinstance(obj.overloads, dict):
            for ol in obj.overloads.values():
                checked += 1
                if hasattr(ol, "signature") and ol.signature is not None:
                    for atp in ol.signature.args:
                        assert not _contains_float_or_complex(atp), (
                            f"Float/complex arg {atp} in {name}"
                        )
                    if ol.signature.return_type is not None:
                        assert not _contains_float_or_complex(ol.signature.return_type), (
                            f"Float/complex return {ol.signature.return_type} in {name}"
                        )
                ta = getattr(ol, "type_annotation", None)
                if ta is not None and hasattr(ta, "typemap"):
                    for var_name, vtp in ta.typemap.items():
                        assert not _contains_float_or_complex(vtp), (
                            f"Float/complex variable {var_name}: {vtp} in {name}"
                        )
    assert checked >= 12


def test_pure_integer_rotor_tables_and_certificates() -> None:
    for nt_bits, scale in ((6, 10_000), (6, 1_024), (8, 1_024)):
        p, q = uhc.build_bisect_d8_rotor_int64(nt_bits, scale)
        nt = 1 << nt_bits
        ang = (np.arange(nt) + 0.5) * (2.0 * math.pi / nt)
        assert np.array_equal(p, np.rint(scale * np.cos(ang)).astype(np.int64))
        assert np.array_equal(q, np.rint(scale * np.sin(ang)).astype(np.int64))
    p64, q64, norm2, bprad = uhc.build_pythagorean_helix64_rotor()
    assert norm2 == 717_777_104_200
    assert bprad <= 1_600_000_000
    assert np.all(p64 * p64 + q64 * q64 == norm2)


def test_r0_legacy_bit_identity_1_2_and_3_slits() -> None:
    ml, mr, mb, geom = default_stage0_geometry()
    leg = UnifiedHolographicPercolationModel(rotor_profile="bisect_d8", legacy_1hop=True)
    cbr = CBRRotorModel()
    sdc = SurfaceDevelopmentClockModel(BACKEND_DEVELOP)
    m3 = MaskSpec("both", (SlitInterval(-10.0, 2.5), SlitInterval(0.0, 2.5), SlitInterval(10.0, 2.5)), 10.0, 2.5, 1.0)
    for mask in (ml, mr, mb, m3):
        a_u = leg.allowance_1d(mask, geom)
        assert np.array_equal(a_u, cbr.allowance_1d(mask, geom))
        assert np.array_equal(a_u, sdc.allowance_1d(mask, geom))


def test_alternating_shutter_schedules_negative_seeds_and_validation() -> None:
    _, _, mb, geom = default_stage0_geometry()
    m_alt = dataclasses.replace(mb, mode="alternating")
    mdl = UnifiedHolographicPercolationModel(rotor_profile="bisect_d8")
    r_alt = mdl.route_batch(m_alt, geom, 2000, -7)
    r_alt.ledger.assert_rule0_closed()
    assert r_alt.ledger.n_detected == 2000
    assert r_alt.ledger.n_beam == 4000
    assert r_alt.ledger.n_blocked == 2000

    sched = np.asarray([0] * 1400 + [1] * 600, dtype=np.int64)
    r_cust = mdl.route_batch(mb, geom, 2000, (1 << 64) - 1, active_slit_schedule=sched)
    r_cust.ledger.assert_rule0_closed()
    assert int(np.sum(r_cust.slit_ids == 0)) == 1400
    assert int(np.sum(r_cust.slit_ids == 1)) == 600

    with pytest.raises(ValueError, match="length"):
        mdl.route_batch(mb, geom, 4000, 0, active_slit_schedule=np.zeros(3000, dtype=np.int64))
    with pytest.raises(ValueError, match="slit ids"):
        mdl.route_batch(mb, geom, 100, 0, active_slit_schedule=np.full(100, 2, dtype=np.int64))
    with pytest.raises(ValueError, match="slit ids"):
        mdl.route_batch(mb, geom, 100, 0, active_slit_schedule=np.full(100, -1, dtype=np.int64))
    with pytest.raises(ValueError, match="markov_bits"):
        UnifiedHolographicPercolationModel(markov_bits=64)


def test_helix64_rs1_coherence_c1_wide_slits_and_slab_hilbert() -> None:
    _, _, mb, geom = default_stage0_geometry()
    mdl_ov = UnifiedHolographicPercolationModel(
        rotor_profile="helix64_exact_circle", obliquity_mode="rs1_2d", coherence_xi=50.0, ports_per_lam=48
    )
    w_ov = mdl_ov.allowance_1d(mb, geom)
    assert int(np.min(w_ov)) >= 0
    assert int(np.sum(w_ov)) > 0

    # Wide 12-lambda triple slit: mask-independent Contract C1 exact 120-bit raw kappa_3 == 0.
    mdl_h = UnifiedHolographicPercolationModel(rotor_profile="helix64_exact_circle", ports_per_lam=64)
    g_w = GeometryParams(400.0, -224.0, 224.0, 448)
    sa, sb, sc = SlitInterval(-30.0, 12.0), SlitInterval(0.0, 12.0), SlitInterval(30.0, 12.0)
    ms = {
        (0,): MaskSpec("left_only", (sa,), 30.0, 12.0, 1.0),
        (1,): MaskSpec("left_only", (sb,), 30.0, 12.0, 1.0),
        (2,): MaskSpec("left_only", (sc,), 30.0, 12.0, 1.0),
        (0, 1): MaskSpec("both", (sa, sb), 30.0, 12.0, 1.0),
        (1, 2): MaskSpec("both", (sb, sc), 30.0, 12.0, 1.0),
        (0, 2): MaskSpec("both", (sa, sc), 60.0, 12.0, 1.0),
        (0, 1, 2): MaskSpec("both", (sa, sb, sc), 30.0, 12.0, 1.0),
    }
    vals = {k: mdl_h.allowance_1d_exact_120bit(v, g_w) for k, v in ms.items()}
    max_k3 = max(
        abs(
            vals[(0, 1, 2)][i] - vals[(0, 1)][i] - vals[(1, 2)][i] - vals[(0, 2)][i]
            + vals[(0,)][i] + vals[(1,)][i] + vals[(2,)][i]
        )
        for i in range(448)
    )
    assert max_k3 == 0

    # AABB slab hit / miss / overflow guard + Hilbert curve bijection.
    lo = np.asarray([[-10, -10, 40]], dtype=np.int64)
    hi = np.asarray([[10, 10, 60]], dtype=np.int64)
    assert int(uhc.segment_hits_aabb_int64(0, 0, 0, 0, 0, 100, lo, hi)) == 1
    assert int(uhc.segment_hits_aabb_int64(25, 0, 0, 25, 0, 100, lo, hi)) == 0
    h_vals = [int(uhc.xy2hilbert_numba(x, y, 2)) for x in range(4) for y in range(4)]
    assert sorted(h_vals) == list(range(16))


def test_stage0_killers_tmin_and_fresh_chamber() -> None:
    mdl = UnifiedHolographicPercolationModel(rotor_profile="bisect_d8")
    s0 = run_stage0_evaluation(mdl, n_single=1000, b_null=120, seed=42)
    assert all(s0["gates"].values()), s0["gates"]

    killers = run_killer_diagnostics(mdl, seed=77)
    assert killers["k1_unequal_slits"]["pass"] is True
    assert killers["k2_sorkin_3slit"]["pass"] is True
    assert killers["k2_sorkin_3slit"]["sorkin_k3_exact"] < 0.005
    assert killers["k3_youngs_hair"]["pass"] is True

    tmin = evaluate_live_tmin_audit(n_single_values=(2000, 100_000))
    assert tmin["pass"] is True
    assert tmin["null_exact_quota_tv"] == 0.0
    assert tmin["null_live_tv"] < 0.002
    assert abs(tmin["by_n"]["2000"]["tv_left_live"] - tmin["by_n"]["2000"]["tv_min"]) < 1e-12
    assert tmin["by_n"]["2000"]["mirror_exact"] is True

    _, _, mb, geom = default_stage0_geometry()
    geom_f = type(geom)(
        geom.screen_distance_L, geom.screen_x_min, geom.screen_x_max, geom.n_bins, fresh_chamber=True
    )
    rf = mdl.route_batch(mb, geom_f, 25, 999)
    rf.ledger.assert_rule0_closed()
    assert rf.ledger.n_detected == 25


def test_gates_0f_0g_0h_and_exhaustive_solid_check() -> None:
    g0f, g0g = evaluate_unified_0f_and_0g()
    assert g0f["pass"] is True
    assert g0f["int_frame_roll_u_vs_z"]["pass"] is True
    assert g0g["physical_clock_passes"] is True
    assert g0g["uhp_direct_2x_homothety"]["pass"] is True
    assert g0g["gauss_bonnet_fails_0g"] is True
    assert g0g["geometry_locked_lambda_fails_0g"] is True

    g0h = evaluate_gate_0h_holographic_sparsity(
        l_list=(3, 4, 5, 6, 10, 11, 16, 32, 64, 128, 256), probe_vmhwm=False
    )
    assert g0h["pass"] is True
    assert g0h["negative_controls"]["dense_transient_rejected"] is True
    assert g0h["negative_controls"]["voxel_march_rejected"] is True
    assert all(not ctrl["pass"] for ctrl in g0h["dense_controls"].values())
    assert g0h["void_dilation_8x"]["pass"] is True

    # Exhaustive 5x5x5 solid-block detector must catch a lone solid cube anywhere.
    rp, rq = uhc.build_bisect_d8_rotor_int64(6, scale=1024)
    pts_5 = np.asarray([(x << 13, y << 13, z << 13) for x in range(5) for y in range(5) for z in range(5)], dtype=np.int64)
    solid_stage = Sparse3DChordStage(
        fp_bits=13, lam_fp=uhc.LFP_DEFAULT, nt_bits=6,
        brick_cell_lp=np.asarray([[10, 10, 10]], dtype=np.int32),
        brick_mask=np.asarray([np.uint32(0)], dtype=np.uint32),
        brick_kind=np.asarray([BRICK_OBS], dtype=np.uint8),
        anchor_xyz_fp=pts_5, anchor_brick=np.full(pts_5.shape[0], -1, dtype=np.int32),
        anchor_group=np.zeros(pts_5.shape[0], dtype=np.int16),
        anchor_role=np.zeros(pts_5.shape[0], dtype=np.uint8),
        anchor_open=np.ones(pts_5.shape[0], dtype=np.uint8),
        anchor_weight=np.ones(pts_5.shape[0], dtype=np.uint16),
        occl_lo_fp=np.zeros((0, 3), dtype=np.int64), occl_hi_fp=np.zeros((0, 3), dtype=np.int64),
        rot_p=rp, rot_q=rq,
    )
    assert _cell_census_sparse(solid_stage)["solid_5x5x5"] >= 1


def test_gate_k3b_rs1_isotropy_and_k5_multihop_and_coherence() -> None:
    k3b = evaluate_unified_k3b_rs1_and_isotropy(pinhole_grid_n=192, pinhole_n_points=1200)
    assert k3b["pass"] is True
    assert abs(k3b["rs1_2d_60deg"] - 0.125) < 0.001
    assert abs(k3b["rs1_3d_60deg"] - 0.0625) < 0.001
    assert k3b["int_sunflower_32sector"]["anisotropy_32_pct"] < 2.0
    assert k3b["planck_tiles_32sector"]["anisotropy_32_pct"] < 2.0

    k5 = evaluate_gate_k5_multihop_sparse3d()
    assert k5["pass"] is True
    assert k5["k5k_2hop_sorkin"]["max_raw_kappa3_120bit"] == 0
    assert k5["k5b_3d_arago_poisson"]["babinet_residual_int"] == 0
    assert k5["k5c_hollow_horizon_defect"]["core_leak"] == 0
    assert k5["k5c_hollow_horizon_defect"]["unshielded_core_amp_control"] > 0

    coh = evaluate_coherence_to_bell_crossover()
    assert coh["pass"] is True


def test_fast_suite_pillow_viz_and_portable_doc_links(tmp_path: Path) -> None:
    suite = run_unified_benchmark_suite(fast=True)
    assert suite["all_passed"] is True, suite["gates"]
    assert suite["raw_k3_1hop"] == 0

    p1 = tmp_path / "rules.png"
    p2 = tmp_path / "3col.png"
    p3 = tmp_path / "airy.png"
    p4 = tmp_path / "anim.gif"
    render_unified_rules_and_geometry_png(p1, suite)
    render_unified_3col_comparison_png(p2, suite)
    render_unified_sparsity_and_airy_png(p3, suite)
    render_unified_slide_and_multihop_gif(p4, suite)
    for p in (p1, p2, p3, p4):
        assert p.exists() and p.stat().st_size > 10_000
    assert "matplotlib" not in sys.modules

    link_re = re.compile(r"\]\((file://|/var/|/home/|[A-Za-z]:\\)")
    for md in [REPO_ROOT / "README.md", *(REPO_ROOT / "docs").glob("*.md")]:
        txt = md.read_text(encoding="utf-8")
        assert not link_re.search(txt), f"Non-portable absolute link in {md}"

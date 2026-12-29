"""Tests for Milestone 5: CBR-CYCLO, T_min minimal rerouting, audit fixes & visuals."""

from __future__ import annotations

import ast
import inspect
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from helix_percolation import holographic_cyclotomic_and_duality as hcd
from helix_percolation.holographic_cyclotomic_and_duality import (
    CYCLO_MODE_235,
    CYCLO_MODE_SIGNED,
    CBRCyclo23Model,
    CBRCycloModel,
    CBRCycloSignedModel,
    _cyclo_allowance_1d_numba,
    _cyclo_allowance_2d_numba,
    _cyclo_coset_cost,
    _cyclo_coset_residual,
    _cyclo_isqrt,
    _cyclo_unmatched,
    cyclo_unmatched_from_ticks,
    evaluate_minimal_vs_bohmian_rerouting,
    min_reroute_coupling,
)
from helix_percolation.holographic_duality_viz import (
    render_m5_cyclo_and_matrix_png,
    render_m5_duality_rules_png,
    render_m5_minimal_slide_gif,
)
from helix_percolation.holographic_models import (
    CBRMatch2Model,
    CBRRotorModel,
    _hamilton_quotas_symmetric,
)
from helix_percolation.holographic_optical_scaling import _extract_single_slit_metrics
from helix_percolation.holographic_stage0 import (
    GeometryParams,
    MaskSpec,
    SlitInterval,
    _compute_reroute_tv_exact,
    compute_m4_ledger_audit,
    default_stage0_geometry,
    route_alternating_batch,
    run_killer_diagnostics,
    run_stage0_evaluation,
)


def test_cbr_cyclo_numba_kernels_pure_integer_ast() -> None:
    """All 6 Numba kernels in CBR-CYCLO use strictly int64 ops (zero float/trig/complex)."""
    banned = {"float", "complex", "sin", "cos", "tan", "exp", "sqrt", "hypot", "fft", "rfft", "ifft"}
    for fn in (
        _cyclo_isqrt,
        _cyclo_coset_cost,
        _cyclo_coset_residual,
        _cyclo_unmatched,
        _cyclo_allowance_1d_numba,
        _cyclo_allowance_2d_numba,
    ):
        raw = getattr(fn, "py_func", fn)
        tree = ast.parse(textwrap.dedent(inspect.getsource(raw)))
        for node in ast.walk(tree):
            assert not isinstance(node, ast.Div), f"Float division '/' in {raw.__name__}"
            if isinstance(node, ast.Constant):
                assert not isinstance(node.value, (float, complex)), (
                    f"Non-integer constant {node.value!r} in {raw.__name__}"
                )
            if isinstance(node, ast.Name):
                assert node.id not in banned, f"Forbidden name {node.id!r} in {raw.__name__}"
            if isinstance(node, ast.Attribute):
                assert node.attr not in banned, f"Forbidden attr {node.attr!r} in {raw.__name__}"

    assert CBRCycloModel.category == "strict_zero_wave"
    assert CBRCyclo23Model.category == "strict_zero_wave"
    assert CBRCycloSignedModel.category == "wave_encoding_control"


def test_cbr_chord_overflow_guards_raise() -> None:
    """Excessively large L must raise OverflowError instead of wrapping int64 silently."""
    huge_geom = GeometryParams(150_000.0, -50.0, 50.0, 10)
    mask = MaskSpec("left_only", (SlitInterval(0.0, 2.0),), 0.0, 2.0, 1.0)
    with pytest.raises(OverflowError):
        CBRMatch2Model().allowance_1d(mask, huge_geom)
    with pytest.raises(OverflowError):
        CBRCycloModel().allowance_1d(mask, huge_geom)


def test_cyclo_exact_counterexamples_match_milp_truth() -> None:
    """Exact order-free reducer matches verified MILP optima on known counterexamples."""
    assert cyclo_unmatched_from_ticks(np.bincount([0, 20, 30, 40], minlength=60), CYCLO_MODE_235) == 1
    assert (
        cyclo_unmatched_from_ticks(
            np.bincount([0, 8, 10, 18, 28, 30, 48, 50, 58], minlength=60), CYCLO_MODE_235
        )
        == 2
    )
    # Minimal weight-6 vanishing sum of 60th roots with zero complete polygons:
    # non-borrowing cone gives 6; signed Z[zeta_60] lattice quotient gives 0!
    w6 = np.bincount([10, 12, 24, 36, 48, 50], minlength=60)
    assert cyclo_unmatched_from_ticks(w6, CYCLO_MODE_235) == 6
    assert cyclo_unmatched_from_ticks(w6, CYCLO_MODE_SIGNED) == 0


def test_cbr_cyclo_stage0_side_lobe_win_and_galois_ceiling() -> None:
    """CBR-CYCLO passes all 5 Stage-0 gates, halves lobe 1, hits FF 3-slit zero, yet fails K1/K2."""
    cyc = CBRCycloModel()
    m2 = CBRMatch2Model()

    s0_cyc = run_stage0_evaluation(cyc, n_single=1000, seed=42, b_null=120)
    assert all(s0_cyc["gates"].values()), f"Expected 5/5 Stage-0 pass: {s0_cyc['gates']}"
    assert s0_cyc["calibration_0d"]["analytic_v_mle"] >= 0.95

    k_cyc = run_killer_diagnostics(cyc, seed=77)
    assert not k_cyc["k1_unequal_slits"]["pass"]
    assert not k_cyc["k2_sorkin_3slit"]["pass"]
    assert k_cyc["k2_sorkin_3slit"]["zero_1_3_ratio"] < k_cyc["k2_sorkin_3slit"]["peak_ratio_vs_1slit"]
    assert k_cyc["k2_sorkin_3slit"]["sorkin_k3_exact"] is not None
    assert k_cyc["k2_sorkin_3slit"]["sorkin_k3_exact"] > 0.03

    # Single-slit a=6 side-lobe halving: CYCLO < 6.8% vs MATCH2 > 9.5%.
    geom_s2 = GeometryParams(600.0, -600.0, 600.0, 2400)
    mask_s2 = MaskSpec("left_only", (SlitInterval(0.0, 6.0),), 0.0, 6.0, 1.0)
    met_cyc = _extract_single_slit_metrics(
        geom_s2.bin_centers, cyc.route_batch(mask_s2, geom_s2, 30_000, 202).bin_counts, 100.0
    )
    met_m2 = _extract_single_slit_metrics(
        geom_s2.bin_centers, m2.route_batch(mask_s2, geom_s2, 30_000, 202).bin_counts, 100.0
    )
    assert met_cyc["lobe1_pct"] < 6.8
    assert met_m2["lobe1_pct"] > 9.5

    # Far-field 3-slit zero at x = 6.67 (1/3 fringe): CYCLO near 0 vs MATCH2 near 1.
    scan3 = hcd._fine_grating_notch_scan(
        [m2, cyc], 3, a_w=0.0125, d_p=0.05, l_eff=100.0, lam=0.01
    )
    assert scan3["models"]["CBR-CYCLO"]["zeros"][0]["min_ratio"] < 0.01
    assert scan3["models"]["CBR-MATCH2"]["zeros"][0]["at_target_ratio"] > 0.85


def test_min_reroute_coupling_tv_and_w1_optimality() -> None:
    """Exact integer T_min coupling conserves photons, mirrors symmetrically & hits ~31.2%."""
    mask_l, mask_r, mask_both, geom = default_stage0_geometry()
    rot = CBRRotorModel()
    q_l = _hamilton_quotas_symmetric(rot.allowance_1d(mask_l, geom), 20_000, seed=0)
    q_r = _hamilton_quotas_symmetric(rot.allowance_1d(mask_r, geom), 20_000, seed=0)
    q_b = _hamilton_quotas_symmetric(rot.allowance_1d(mask_both, geom), 40_000, seed=0)
    x = geom.bin_centers
    keep, keep_l, keep_r, moves = min_reroute_coupling(q_l, q_r, q_b, x < 0.0)
    ql_after = keep_l.copy()
    qr_after = keep_r.copy()
    shift_sum = 0.0
    moved = 0
    for i, lab, j, cnt in moves:
        (ql_after if lab == 0 else qr_after)[j] += cnt
        shift_sum += abs(float(x[j] - x[i])) * cnt
        moved += cnt
    assert int(np.sum(ql_after + qr_after)) == 40_000
    assert np.array_equal(ql_after + qr_after, q_b)
    assert np.array_equal(ql_after, qr_after[::-1])
    assert int(np.sum(keep)) + moved == 40_000

    rer = evaluate_minimal_vs_bohmian_rerouting(n_single_values=(20_000,))
    r_rot = rer["models"]["CBR-ROTOR (Wave Ctrl)"]["20000"]
    assert r_rot["rerouted_frac"] == pytest.approx(r_rot["tv_inc_vs_both"], abs=1e-12)
    assert r_rot["w1_cdf_match_err"] < 1e-6
    assert 0.29 <= r_rot["tv_left_min"] <= 0.34
    assert r_rot["bohmian"]["tv_left"] > 0.50


def test_m4_raw_bins_matches_exact_with_geom() -> None:
    """Fix F9: compute_m4_ledger_audit with geom matches _compute_reroute_tv_exact."""
    ml, mr, mb, geom = default_stage0_geometry()
    rot = CBRRotorModel()
    rl = rot.route_batch(ml, geom, 500, 1)
    rr = rot.route_batch(mr, geom, 500, 2)
    rb = rot.route_batch(mb, geom, 1000, 3)
    ra = route_alternating_batch(rot, ml, mr, geom, 1000, 4)
    m4 = compute_m4_ledger_audit(rl, rr, rb, ra, geom=geom)
    exact_tv = _compute_reroute_tv_exact(rl, rb, geom)
    assert m4["reroute_tv_left_raw_bins"] == pytest.approx(exact_tv, abs=1e-12)
    assert 0.25 <= m4["reroute_tv_min"] <= 0.40


def test_milestone5_pillow_visuals_without_matplotlib(tmp_path: Path) -> None:
    """All 3 Milestone 5 Pillow visuals render cleanly without matplotlib."""
    assert "matplotlib" not in sys.modules
    res = hcd.run_milestone5_duality_suite(
        n_single=400,
        b_null=40,
        pinhole_grid_n=64,
        pinhole_n_tx=10_000,
        pinhole_n_points=400,
    )
    p_rules = tmp_path / "m5_rules.png"
    p_mat = tmp_path / "m5_mat.png"
    p_gif = tmp_path / "m5_slide.gif"
    render_m5_duality_rules_png(p_rules, res)
    render_m5_cyclo_and_matrix_png(p_mat, res)
    render_m5_minimal_slide_gif(p_gif, res)
    assert Image.open(p_rules).size == (1760, 1020)
    assert Image.open(p_mat).size == (1820, 1180)
    assert Image.open(p_gif).size == (1440, 620)
    assert "matplotlib" not in sys.modules


def test_repo_markdown_portable_links_only() -> None:
    """Rule #8: zero absolute machine paths inside README.md and docs/*.md."""
    repo_root = Path(__file__).resolve().parents[1]
    banned = ("/home/", "/var/home/", "/tmp/", "file://")
    md_files = [repo_root / "README.md", *sorted((repo_root / "docs").glob("*.md"))]
    for path in md_files:
        text = path.read_text(encoding="utf-8")
        for token in banned:
            assert token not in text, f"Non-portable path token {token!r} found in {path.name}"

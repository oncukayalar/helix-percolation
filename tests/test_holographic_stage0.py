"""Tests for Milestone 2 Stage-0 (0a-0e, M1-M4) & Killer-Test (K1-K4) tournament."""

from __future__ import annotations

import ast
import inspect
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from helix_percolation import holographic_models as hm
from helix_percolation.holographic_models import (
    CBRMatch2Model,
    CBRMergeModel,
    CBRRotorModel,
    GaussianBellNullModel,
    build_tournament_models,
    menger_sierpinski_27bin_toy,
)
from helix_percolation.holographic_stage0 import (
    BatchResult,
    GeometryParams,
    MaskSpec,
    PushforwardLedger,
    compute_m3_fixed_windows,
    default_stage0_geometry,
    run_killer_diagnostics,
    run_stage0_evaluation,
    validate_batch_result,
)
from helix_percolation.holographic_stage0_viz import (
    render_3col_comparison_png,
    render_buildup_gif,
    render_killer_tournament_png,
    render_rules_and_geometry_png,
)


def test_m4_ledger_blocks_rejection_and_leaks() -> None:
    good = PushforwardLedger(100, 10, 50, 40, 40, 0, 0, 0)
    good.assert_rule0_closed()
    with pytest.raises(AssertionError, match="rejected"):
        PushforwardLedger(100, 10, 50, 40, 39, 1, 0, 0).assert_rule0_closed()
    with pytest.raises(AssertionError, match="stuck"):
        PushforwardLedger(100, 10, 50, 40, 39, 0, 1, 0).assert_rule0_closed()
    with pytest.raises(AssertionError, match="flux leak"):
        PushforwardLedger(100, 10, 50, 39, 39, 0, 0, 0).assert_rule0_closed()


def _audit_transitive_ast_hygiene(
    model: object,
    mod: object,
    *,
    exempt_funcs: set[str] | None = None,
) -> list[str]:
    """Scan transitive closure of same-module classes/functions reachable from model."""
    import textwrap

    exempt = exempt_funcs or set()
    forbidden = {"sin", "cos", "tan", "exp", "cmath", "fft", "rfft", "ifft", "complex"}
    hits: list[str] = []
    seen: set[int] = set()
    todo: list[object] = [
        cls for cls in type(model).__mro__ if getattr(cls, "__module__", "") == mod.__name__
    ]
    while todo:
        obj = todo.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        target = getattr(obj, "py_func", obj)
        name = getattr(target, "__name__", str(obj))
        if name in exempt:
            continue
        src = textwrap.dedent(inspect.getsource(target))
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                if node.id in forbidden:
                    hits.append(f"{name}: Name({node.id})")
                attr = getattr(mod, node.id, None)
                if (
                    attr is not None
                    and node.id not in exempt
                    and getattr(attr, "__module__", "") == mod.__name__
                    and (callable(attr) or hasattr(attr, "py_func"))
                ):
                    todo.append(attr)
            elif isinstance(node, ast.Attribute) and node.attr in forbidden:
                hits.append(f"{name}: Attr({node.attr})")
            elif isinstance(node, ast.Constant) and isinstance(node.value, complex):
                hits.append(f"{name}: ComplexConst({node.value!r})")
    return hits


def test_strict_zero_wave_models_ast_hygiene() -> None:
    strict_models = [m for m in build_tournament_models() if m.category == "strict_zero_wave"]
    assert len(strict_models) == 8
    exempt = {"fibonacci_sunflower_disc"}  # 2D disc placement geometry only
    for model in strict_models:
        hits = _audit_transitive_ast_hygiene(model, hm, exempt_funcs=exempt)
        assert not hits, f"{model.name} failed transitive AST audit: {hits}"
        if hasattr(model, "_rotor_tables"):
            rp, rq = model._rotor_tables()
            assert not np.any(rp) and not np.any(rq)
            assert getattr(model, "mode_id", -1) in (0, 1)
    # Positive test: the AST audit MUST catch CBRRotorModel's clock-hand table!
    rotor_hits = _audit_transitive_ast_hygiene(CBRRotorModel(), hm, exempt_funcs=exempt)
    assert rotor_hits, "Transitive AST audit failed to catch CBRRotorModel clock-hand table!"


def test_m3_exact_zero_dark_count_uses_garwood_no_nan() -> None:
    _, _, mask_both, geom = default_stage0_geometry()
    n = geom.n_bins
    c_l = np.full(n, 10, dtype=np.int64)
    c_r = np.full(n, 10, dtype=np.int64)
    c_b = np.full(n, 40, dtype=np.int64)
    # Zero out the pre-registered dark window around +-10.
    dark = (np.abs(np.abs(geom.bin_centers) - 10.0) <= 2.5)
    c_b[dark] = 0
    m3 = compute_m3_fixed_windows(c_b, c_l, c_r, geom, mask_both)
    assert m3["r_dark"] == 0.0
    assert np.isfinite(m3["sigma_dark"]) and m3["sigma_dark"] > 0.0
    assert np.isfinite(m3["sigma_v_fixed"]) and m3["v_fixed"] == pytest.approx(1.0)


def test_menger_sierpinski_27bin_exact_counts_and_symmetry() -> None:
    toy = menger_sierpinski_27bin_toy()
    c_l, c_r = toy["c_left"], toy["c_right"]
    c_3a, c_3b = toy["c_both_3a"], toy["c_both_3b"]
    assert int(np.sum(c_l)) == 81
    assert int(np.sum(c_r)) == 81
    assert int(np.sum(c_3a)) == 162
    assert int(np.sum(c_3b)) == 162
    assert np.array_equal(c_l, c_r[::-1])
    assert np.array_equal(c_3a, c_3a[::-1])
    assert np.array_equal(c_3b, c_3b[::-1])
    assert c_3a[13] == 0  # Variant 3a evacuates center bin 13 (1 mod 3)
    assert c_3b[13] == 24  # Variant 3b central block peaks at 6x single-slit bin 13


def test_all_9_models_conserve_rule0_exact_area() -> None:
    mask_l, mask_r, mask_both, geom = default_stage0_geometry()
    for m in build_tournament_models():
        rl = m.route_batch(mask_l, geom, 500, 1)
        rr = m.route_batch(mask_r, geom, 500, 2)
        rb = m.route_batch(mask_both, geom, 1000, 3)
        validate_batch_result(rl, geom)
        validate_batch_result(rr, geom)
        validate_batch_result(rb, geom)
        assert rb.ledger.n_detected == 1000
        assert rb.ledger.n_outside_screen == 0
        assert rb.ledger.n_detected / (0.5 * (rl.ledger.n_detected + rr.ledger.n_detected)) == 2.0


def test_stage0_catches_passive_memory_warmup_and_gap_decay() -> None:
    class _PassiveMemoryMock:
        name = "MockPassive"
        category = "mock"

        def reset_chamber(self, seed: int) -> None:
            _ = seed

        def route_batch(
            self, mask: MaskSpec, geom: GeometryParams, n_photons: int, seed: int, **_: object
        ) -> BatchResult:
            _ = mask, seed
            xs = np.zeros(n_photons, dtype=np.float64)
            cnts, _ = np.histogram(xs, bins=geom.bin_edges)
            return BatchResult(
                xs, np.arange(n_photons, dtype=np.int64), np.zeros(n_photons, dtype=np.int8),
                cnts.astype(np.int64), PushforwardLedger(n_photons, 0, 0, n_photons, n_photons, 0, 0),
            )

    res_mem = run_stage0_evaluation(_PassiveMemoryMock(), n_single=300, seed=5, b_null=40)
    assert res_mem["bit_match_frac"] == 1.0
    assert not res_mem["gates"]["0a_alternating"]

    class _WarmupOnlyMock:
        name = "MockWarmup"
        category = "mock"

        def __init__(self) -> None:
            self._inner = CBRRotorModel()

        def reset_chamber(self, seed: int) -> None:
            self._inner.reset_chamber(seed)

        def route_batch(
            self, mask: MaskSpec, geom: GeometryParams, n_photons: int, seed: int, **_: object
        ) -> BatchResult:
            if geom.fresh_chamber or geom.inter_photon_gap >= 10_000:
                return GaussianBellNullModel().route_batch(mask, geom, n_photons, seed)
            return self._inner.route_batch(mask, geom, n_photons, seed)

    res_w = run_stage0_evaluation(_WarmupOnlyMock(), n_single=400, seed=5, b_null=120)
    assert res_w["gates"]["0a_alternating"]
    assert not res_w["gates"]["0b_first25"]
    assert not res_w["gates"]["0c_low_flux"]


def test_tournament_core_physics_separation() -> None:
    s0_null = run_stage0_evaluation(GaussianBellNullModel(), n_single=800, seed=42, b_null=120)
    assert not s0_null["gates"]["0a_alternating"]
    assert s0_null["m1_both"]["v_mle"] < 0.08
    assert s0_null["gates"]["0e_rule0_ledger"]

    s0_mrg = run_stage0_evaluation(CBRMergeModel(), n_single=800, seed=42, b_null=120)
    assert not s0_mrg["gates"]["0a_alternating"]
    assert s0_mrg["gates"]["0e_rule0_ledger"]

    m2 = CBRMatch2Model()
    s0_m2 = run_stage0_evaluation(m2, n_single=1000, seed=42, b_null=120)
    k_m2 = run_killer_diagnostics(m2, seed=77)
    assert s0_m2["gates"]["0a_alternating"]
    assert s0_m2["gates"]["0b_first25"]
    assert s0_m2["gates"]["0c_low_flux"]
    assert s0_m2["gates"]["0e_rule0_ledger"]
    assert k_m2["k2_sorkin_3slit"]["zero_1_3_ratio"] > 0.50  # 3-slit zero fails loudly!
    assert k_m2["fresnel_u_waist"]["min_nf"] in (1.0, 2.0, 4.0)

    rot = CBRRotorModel()
    s0_rot = run_stage0_evaluation(rot, n_single=1000, seed=42, b_null=120)
    k_rot = run_killer_diagnostics(rot, seed=77)
    assert all(s0_rot["gates"].values())
    assert not s0_rot["m1_both"]["hit_bound"]
    assert k_rot["k1_unequal_slits"]["pass"]
    assert k_rot["k2_sorkin_3slit"]["pass"]
    assert k_rot["k3_youngs_hair"]["pass"]


def test_2d_pinhole_sunflower_matches_airy_vs_match2() -> None:
    rot = CBRRotorModel()
    m2 = CBRMatch2Model()
    coords, f_rot = rot.allowance_2d_pinhole(16.0, 1024.0, 200.0, 101, 1.0, n_points=800)
    _, f_m2 = m2.allowance_2d_pinhole(16.0, 1024.0, 200.0, 101, 1.0, n_points=800)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    u = np.hypot(xx, yy) / 64.0
    ring_m = (u >= 1.55) & (u <= 1.72)
    rot_ring = float(100.0 * np.mean(f_rot[ring_m]) / np.max(f_rot))
    m2_ring = float(100.0 * np.mean(f_m2[ring_m]) / np.max(f_m2))
    assert 1.3 <= rot_ring <= 2.2
    assert m2_ring > rot_ring + 0.8


def test_pillow_visuals_render_without_matplotlib(tmp_path: Path) -> None:
    assert "matplotlib" not in sys.modules
    rot = CBRRotorModel()
    m2 = CBRMatch2Model()
    ver = hm.PolytopeVernierFoldModel()
    ads = hm.AdSCFTRTWedgeFunnelModel()
    mrg = CBRMergeModel()
    data = {
        "summary_line": "Test summary line",
        "stage0_models": [
            run_stage0_evaluation(rot, n_single=300, seed=1, b_null=20),
            run_stage0_evaluation(m2, n_single=300, seed=1, b_null=20),
            run_stage0_evaluation(ver, n_single=300, seed=1, b_null=20),
            run_stage0_evaluation(ads, n_single=300, seed=1, b_null=20),
        ],
        "killers": {
            rot.name: run_killer_diagnostics(rot, seed=2),
            m2.name: run_killer_diagnostics(m2, seed=2),
            ver.name: run_killer_diagnostics(ver, seed=2),
            mrg.name: run_killer_diagnostics(mrg, seed=2),
        },
        "k4_pinhole_2d": {
            "u_grid": np.linspace(0.0, 3.0, 10).tolist(),
            "rotor": {"radial_profile_pct": [100, 30, 5, 0.1, 1.75, 0.1, 0.4, 0.1, 0.1, 0.0], "field_2d_preview": [[0, 1], [1, 2]], "r1_dark": 1.22, "first_ring_pct": 1.75, "azimuthal_cv_pct": 1.2},
            "match2": {"radial_profile_pct": [100, 60, 10, 0.3, 3.26, 0.2, 0.7, 0.2, 0.1, 0.0], "field_2d_preview": [[0, 1], [1, 2]], "r1_dark": 1.21, "first_ring_pct": 3.26, "dark_min_pct": 0.3},
            "merge": {"radial_profile_pct": [100, 15, 2, 1.6, 1.6, 1.6, 1.6, 1.6, 1.6, 1.6]},
        },
    }
    p_rules = tmp_path / "rules.png"
    p_3col = tmp_path / "3col.png"
    p_gif = tmp_path / "buildup.gif"
    p_kill = tmp_path / "killer.png"
    render_rules_and_geometry_png(p_rules, data)
    render_3col_comparison_png(p_3col, data)
    render_buildup_gif(p_gif, data)
    render_killer_tournament_png(p_kill, data)
    assert Image.open(p_rules).size == (1680, 960)
    assert Image.open(p_3col).size == (1800, 1260)
    assert Image.open(p_gif).size == (1440, 600)
    assert Image.open(p_kill).size == (1800, 1060)
    assert "matplotlib" not in sys.modules

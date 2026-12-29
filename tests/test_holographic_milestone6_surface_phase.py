"""Tests for Milestone 6: 2D-surface holographic phase prototypes & Guard Gates (0f, 0g, K3b)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from helix_percolation.holographic_models import CBRRotorModel
from helix_percolation.holographic_stage0 import (
    MaskSpec,
    SlitInterval,
    default_stage0_geometry,
    run_stage0_evaluation,
)
from helix_percolation.holographic_surface_phase_and_guards import (
    BACKEND_DEVELOP,
    BACKEND_FRESNEL,
    BACKEND_INTRINSIC,
    RoundSphereACR,
    SurfaceDevelopmentClockModel,
    evaluate_gate_0f_isometric_flex,
    evaluate_gate_0g_homothety,
    evaluate_k3b_wide_angle_and_isotropy,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_sdc_develop_bit_identical_to_cbr_rotor_and_rule0() -> None:
    """SDC-DEVELOP (g+K frame roll) equals CBR-ROTOR bit-for-bit across all 3 masks."""
    _, _, _, geom = default_stage0_geometry()
    rotor = CBRRotorModel()
    sdc = SurfaceDevelopmentClockModel(BACKEND_DEVELOP)
    for mode, slits in (
        ("left_only", (SlitInterval(-5.0, 2.5),)),
        ("right_only", (SlitInterval(5.0, 2.5),)),
        ("both", (SlitInterval(-5.0, 2.5), SlitInterval(5.0, 2.5))),
    ):
        ms = MaskSpec(mode, slits, 10.0, 2.5, 1.0)
        assert np.array_equal(sdc.allowance_1d(ms, geom), rotor.allowance_1d(ms, geom))

    rb = sdc.route_batch(MaskSpec("both", (SlitInterval(-5.0, 2.5), SlitInterval(5.0, 2.5)), 10.0, 2.5, 1.0), geom, 4000, 7)
    rb.ledger.assert_rule0_closed()
    assert rb.ledger.n_detected == 4000


def test_round_sphere_acr_chord_identity() -> None:
    """Archimedes cap-area sqrt(A/pi) recovers 3D sphere chords to < 1e-12 lambda."""
    sph = RoundSphereACR(100.0)
    ap = np.linspace(-6.0, 6.0, 25)
    sc = np.linspace(-90.0, 90.0, 61)
    assert np.max(np.abs(sph.ell_1d(ap, sc, "acr") - sph.ell_1d(ap, sc, "bulk"))) < 1e-12


def test_gate_0f_dented_sphere_and_spheroid() -> None:
    """Gate 0f catches intrinsic metric blindness on dented sphere and rigid spheroid."""
    g0f = evaluate_gate_0f_isometric_flex(n_photons=4000, seed=601)
    assert g0f["pass"] is True
    ds = g0f["dented_sphere"]
    assert ds["max_abs_dg_metric"] < 1e-12
    assert abs(ds["arc_len_diff"]) < 1e-6
    assert abs(ds["gauss_bonnet_total"] - 4.0 * math.pi) < 1e-12
    assert ds["chord_change_lambda"] < -30.0
    assert ds["tv_dented_vs_acr"] > 0.20
    assert ds["p_acr_given_dented"] < 0.01
    assert ds["n_routed_check"] == 4000

    sp = g0f["prolate_spheroid"]
    assert sp["archimedes_pole_err_lambda"] < -12.0
    assert sp["weyl_reembedding_max_err_lambda"] < 1e-6


def test_gate_0f_origami_hinges_twin_houses_and_intrinsic_failure() -> None:
    """Origami hinges & twin houses shift optics at fixed metric; intrinsic SDC fails Stage-0."""
    g0f = evaluate_gate_0f_isometric_flex(n_photons=4000, seed=601)
    cases = {c["label"]: c for c in g0f["origami_hinges"]["cases"]}
    assert cases["flat_sheet_0_0"]["n_fringes"] == 0
    assert cases["flat_sheet_0_0"]["max_over_mean"] < 1.01
    assert cases["sheared_60_120"]["tv_vs_true_box"] > 0.70

    tw = g0f["twin_house"]
    assert tw["n_edges"] == 21
    assert tw["max_edge_len_diff"] < 1e-12
    assert tw["roof_out_is_convex"] is True
    assert tw["roof_in_is_convex"] is False
    assert tw["tv_between_twins"] > 0.35

    s0_intr = run_stage0_evaluation(SurfaceDevelopmentClockModel(BACKEND_INTRINSIC), n_single=1000, b_null=120, seed=42)
    assert s0_intr["gates"]["0a_alternating"] is False


def test_gate_0g_homothety_rejects_gauss_bonnet_and_locked_lambda() -> None:
    """Scaling apparatus 2x at fixed lambda doubles k*chord while Gauss-Bonnet stays 1.00x."""
    g0g = evaluate_gate_0g_homothety()
    assert g0g["physical_clock_passes"] is True
    assert g0g["gauss_bonnet_fails_0g"] is True
    assert g0g["geometry_locked_lambda_fails_0g"] is True
    assert abs(g0g["phase_ratio_2x_vs_1x"] - 2.0) < 1e-12
    assert abs(g0g["gauss_bonnet_ratio_2x_vs_1x"] - 1.0) < 1e-12


def test_gate_k3b_wide_angle_separates_develop_from_fresnel_tiles() -> None:
    """Fresnel area tiles pass paraxial optics yet fail 72-deg wide angle where SDC-DEVELOP passes."""
    s0_fr = run_stage0_evaluation(SurfaceDevelopmentClockModel(BACKEND_FRESNEL), n_single=1000, b_null=120, seed=42)
    assert all(s0_fr["gates"].values())

    k3b = evaluate_k3b_wide_angle_and_isotropy(pinhole_grid_n=128, pinhole_n_tx=200_000, pinhole_n_points=600, seed=602)
    wa = k3b["wide_angle"]
    assert wa["models"]["SDC-DEVELOP (g+K)"]["pass"] is True
    assert wa["models"]["SDC-DEVELOP (g+K)"]["tv_vs_exact"] < 0.01
    assert wa["models"]["SDC-FRESNEL-TILES (area)"]["pass"] is False
    assert wa["models"]["SDC-FRESNEL-TILES (area)"]["tv_vs_exact"] > 0.35
    assert wa["ledger_develop_det"] == wa["ledger_develop_tx"] == 40_000
    assert wa["ledger_develop_rejected"] == 0
    assert abs(k3b["rs1_obliquity_60deg"]["rs1_2d_slit_intensity_ratio"] - 0.125) < 1e-12
    assert abs(k3b["rs1_obliquity_60deg"]["rs1_3d_pinhole_intensity_ratio"] - 0.0625) < 1e-12


def test_pinhole_graph_tile_anisotropy_and_crofton_scaling() -> None:
    """Taxi/Cheb tile balls distort Airy rings; Crofton Hamming distance scales linearly (exp ~ 1)."""
    k3b = evaluate_k3b_wide_angle_and_isotropy(pinhole_grid_n=128, pinhole_n_tx=200_000, pinhole_n_points=600, seed=602)
    iso = k3b["pinhole_isotropy"]
    assert iso["SDC-DEVELOP (g+K)"]["pass_isotropy"] is True
    assert iso["SDC-TAXI (L1 hops)"]["pass_isotropy"] is False
    assert iso["SDC-CHEB (Linf king)"]["pass_isotropy"] is False

    cr = k3b["crofton_hamming_check"]
    assert 0.995 <= cr["length_scaling_exponent"] <= 1.005
    assert cr["two_slit_tv_vs_exact"] < 0.01


def test_milestone6_artifacts_and_portable_doc_links() -> None:
    """Milestone 6 JSON, PNG/GIF figures exist and docs contain zero machine-specific paths."""
    data_path = REPO_ROOT / "data" / "holographic_milestone6_surface_phase.json"
    png_path = REPO_ROOT / "docs" / "images" / "holographic_m6_surface_phase_rules_and_geometry.png"
    gif_path = REPO_ROOT / "docs" / "images" / "holographic_m6_isometric_flex_anim.gif"
    assert data_path.exists()
    assert png_path.exists()
    assert gif_path.exists()
    payload = json.loads(data_path.read_text(encoding="utf-8"))
    assert payload["sdc_vs_cbr_rotor_max_allowance_diff"] == 0
    assert payload["gate_0f"]["pass"] is True

    doc_files = [REPO_ROOT / "README.md", *sorted((REPO_ROOT / "docs").glob("*.md"))]
    for p in doc_files:
        text = p.read_text(encoding="utf-8")
        for forbidden in ("/home/", "/var/home/", "file:///"):
            assert forbidden not in text, f"Absolute path {forbidden!r} found in {p.name}"

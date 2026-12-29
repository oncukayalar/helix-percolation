"""Tests for Milestone 4 Stages 1-3 optical scaling & 512x512 3D Airy benchmark."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from helix_percolation.holographic_optical_scaling import (
    _hamilton_quotas_fast_2d,
    run_stage1_young_scaling,
    run_stage2_singleslit_and_fresnel,
    run_stage3_3d_pinhole_airy,
)
from helix_percolation.holographic_scaling_viz import (
    render_scaling_rules_and_geometry_png,
    render_stage1_stage2_scaling_png,
    render_stage3_512_airy_png,
    render_stage3_airy_buildup_gif,
)


def test_hamilton_quotas_2d_exact_conservation_and_zero_mask() -> None:
    w = np.array([[0.0, 1.0, 3.0], [2.0, 0.0, 5.0]], dtype=np.float64)
    q = _hamilton_quotas_fast_2d(w, 100_003)
    assert int(np.sum(q)) == 100_003
    assert q[0, 0] == 0
    assert q[1, 1] == 0


def test_stage1_young_d_and_l_scaling_and_missing_order() -> None:
    s1 = run_stage1_young_scaling(n_single=4000, seed=101)
    rot_d = s1["d_sweep"]["CBR-ROTOR (Wave Ctrl)"]
    rot_l = s1["l_sweep"]["CBR-ROTOR (Wave Ctrl)"]
    assert -1.03 <= rot_d["slope"] <= -0.97 and rot_d["r2"] > 0.998
    assert 0.97 <= rot_l["slope"] <= 1.03 and rot_l["r2"] > 0.998
    mo = s1["missing_order_d_over_a_3"]
    assert mo["CBR-ROTOR (Wave Ctrl)"]["m3_ratio"] < 0.025
    assert mo["CBR-ROTOR (Wave Ctrl)"]["area_ratio"] == 2.0


def test_stage2_singleslit_sinc_and_two_way_fresnel_collapse() -> None:
    s2 = run_stage2_singleslit_and_fresnel(n_tx=30_000, seed=202)
    rot = s2["inv_a_sweep"]["CBR-ROTOR (Wave Ctrl)"]
    m2 = s2["inv_a_sweep"]["CBR-MATCH2"]
    ver = s2["inv_a_sweep"]["Polytope Vernier Fold"]
    assert -1.04 <= rot["slope"] <= -0.96 and rot["r2"] > 0.998
    p6_rot = [p for p in rot["per_a"] if abs(p["a"] - 6.0) < 1e-9][0]
    p6_m2 = [p for p in m2["per_a"] if abs(p["a"] - 6.0) < 1e-9][0]
    p6_ver = [p for p in ver["per_a"] if abs(p["a"] - 6.0) < 1e-9][0]
    assert 4.2 <= p6_rot["lobe1_pct"] <= 5.3
    assert 88.5 <= p6_rot["central_lobe_pct"] <= 92.5
    assert p6_m2["u05_flat_top_pct"] > 88.0 and p6_m2["lobe1_pct"] > 9.0
    assert p6_ver["lobe1_pct"] < 0.5

    fc = s2["fresnel_collapse"]
    assert fc["CBR-ROTOR"]["max_collapse_diff"] < 0.08
    assert fc["CBR-ROTOR"]["min_nf"] in (1.0, 1.9, 3.0)
    assert fc["high_nf_16"]["overshoot_ratio"] >= 1.25
    assert 0.18 <= fc["high_nf_16"]["edge_ratio_at_half_a"] <= 0.34


def test_stage3_3d_pinhole_airy_and_rotated_square_control() -> None:
    s3 = run_stage3_3d_pinhole_airy(grid_n=192, n_tx_photons=250_000, n_points=1400)
    rot = s3["showcase_512"]["rotor"]
    m2 = s3["showcase_512"]["match2"]
    assert rot["n_detected"] == 250_000 and rot["zero_bin_hits"] == 0
    assert 1.16 <= rot["r1_dark"] <= 1.26
    assert 1.50 <= rot["ring1_pct"] <= 2.15
    assert 85.0 <= rot["encircled_r1_pct"] <= 90.5
    assert rot["azimuthal_cv_pct"] < 5.0
    assert m2["ring1_pct"] > rot["ring1_pct"] + 0.8
    assert -1.05 <= s3["inv_d_sweep"]["slope_rotor"] <= -0.95
    iso = s3["isotropy_controls"]
    assert iso["match2_sunflower_aniso_pct"] < 5.0
    assert iso["square_0deg_card_over_diag"] > 3.0
    assert iso["square_45deg_card_over_diag"] < 0.35


def test_scaling_pillow_visuals_render_without_matplotlib(tmp_path: Path) -> None:
    assert "matplotlib" not in sys.modules
    s1 = run_stage1_young_scaling(n_single=800, seed=1)
    s2 = run_stage2_singleslit_and_fresnel(n_tx=4000, seed=2)
    s3 = run_stage3_3d_pinhole_airy(grid_n=128, n_tx_photons=20_000, n_points=600)
    res = {"stage1": s1, "stage2": s2, "stage3": s3}
    p_rules = tmp_path / "rules.png"
    p_s12 = tmp_path / "s12.png"
    p_s3 = tmp_path / "s3.png"
    p_gif = tmp_path / "airy.gif"
    render_scaling_rules_and_geometry_png(p_rules, res)
    render_stage1_stage2_scaling_png(p_s12, res)
    render_stage3_512_airy_png(p_s3, s3)
    render_stage3_airy_buildup_gif(p_gif, s3)
    assert Image.open(p_rules).size == (1680, 940)
    assert Image.open(p_s12).size == (1800, 1140)
    assert Image.open(p_s3).size == (1800, 1100)
    assert Image.open(p_gif).size == (1280, 580)
    assert "matplotlib" not in sys.modules


def test_stage1_log_log_fit_sanity() -> None:
    assert _check_close_slope([1.0, 2.0, 4.0], [10.0, 5.0, 2.5], -1.0)


def _check_close_slope(xs: list[float], ys: list[float], target: float) -> bool:
    from helix_percolation.holographic_optical_scaling import _log_log_fit

    slope, r2 = _log_log_fit(xs, ys)
    return slope == pytest.approx(target, abs=1e-9) and r2 == pytest.approx(1.0, abs=1e-9)

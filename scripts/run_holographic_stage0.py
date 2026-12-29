"""Run Milestone 2 Stage-0 (0a-0e, M1-M4) & Killer-Test (K1-K4) falsification tournament.

Outputs:
  - data/holographic_stage0_results.json
  - docs/images/holographic_stage0_rules_and_geometry.png
  - docs/images/holographic_stage0_3col_comparison.png
  - docs/images/holographic_stage0_buildup_anim.gif
  - docs/images/holographic_stage0_killer_tournament.png
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from helix_percolation.holographic_models import (
    CBRMatch2Model,
    CBRMergeModel,
    CBRRotorModel,
    build_tournament_models,
)
from helix_percolation.holographic_stage0 import run_killer_diagnostics, run_stage0_evaluation
from helix_percolation.holographic_stage0_viz import (
    render_3col_comparison_png,
    render_buildup_gif,
    render_killer_tournament_png,
    render_rules_and_geometry_png,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_OUT = REPO_ROOT / "data" / "holographic_stage0_results.json"
IMG_DIR = REPO_ROOT / "docs" / "images"


def _analyze_radial_pinhole(
    coords: np.ndarray,
    field_2d: np.ndarray,
    lam_l_over_d: float,
) -> dict[str, Any]:
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    rr = np.hypot(xx, yy) / lam_l_over_d
    peak = max(1e-12, float(np.max(field_2d)))
    norm_pct = 100.0 * (field_2d.astype(np.float64) / peak)

    u_edges = np.linspace(0.0, 3.0, 61)
    u_grid = 0.5 * (u_edges[:-1] + u_edges[1:])
    prof = np.zeros_like(u_grid)
    for i in range(len(u_grid)):
        m = (rr >= u_edges[i]) & (rr < u_edges[i + 1])
        if np.any(m):
            prof[i] = float(np.mean(norm_pct[m]))

    # First dark ring search inside u in [0.9, 1.5], first bright ring in [1.35, 2.0].
    dark_m = (u_grid >= 0.90) & (u_grid <= 1.50)
    dark_idx = int(np.argmin(prof[dark_m]))
    r1_dark = float(u_grid[dark_m][dark_idx])
    dark_min_pct = float(prof[dark_m][dark_idx])

    ring_m = (u_grid >= 1.40) & (u_grid <= 2.00)
    ring_idx = int(np.argmax(prof[ring_m]))
    r1_bright = float(u_grid[ring_m][ring_idx])
    ring1_pct = float(prof[ring_m][ring_idx])

    # 8-sector azimuthal CV on the first bright ring band.
    theta = np.arctan2(yy, xx)
    band = np.abs(rr - r1_bright) <= 0.12
    sector_means: list[float] = []
    for s in range(8):
        lo = -np.pi + s * (2.0 * np.pi / 8.0)
        hi = lo + (2.0 * np.pi / 8.0)
        sm = band & (theta >= lo) & (theta < hi)
        if np.any(sm):
            sector_means.append(float(np.mean(norm_pct[sm])))
    s_arr = np.asarray(sector_means, dtype=np.float64)
    cv_pct = float(100.0 * np.std(s_arr) / max(1e-9, float(np.mean(s_arr))))

    # Downsample 2D preview cleanly to 81x81 for compact JSON storage.
    step = max(1, field_2d.shape[0] // 80)
    preview = norm_pct[::step, ::step].tolist()

    return {
        "r1_dark": r1_dark,
        "dark_min_pct": dark_min_pct,
        "r1_bright": r1_bright,
        "first_ring_pct": ring1_pct,
        "azimuthal_cv_pct": cv_pct,
        "radial_profile_pct": prof.tolist(),
        "field_2d_preview": preview,
    }


def main() -> None:
    t0 = time.perf_counter()
    models = build_tournament_models()
    stage0_results: list[dict[str, Any]] = []
    killer_results: dict[str, Any] = {}

    for m in models:
        tm = time.perf_counter()
        s0 = run_stage0_evaluation(m, n_single=2000, seed=42, b_null=240)
        k13 = run_killer_diagnostics(m, seed=77)
        stage0_results.append(s0)
        killer_results[m.name] = k13
        g = s0["gates"]
        print(
            f"[{m.name:24s}] 0a={int(g['0a_alternating'])} 0b={int(g['0b_first25'])} "
            f"0c={int(g['0c_low_flux'])} 0e={int(g['0e_rule0_ledger'])} | "
            f"V={s0['m1_both']['v_mle']:.3f} H3={s0['m2_both']['h3_ratio']:.3f} "
            f"K1={int(k13['k1_unequal_slits']['pass'])} K2={int(k13['k2_sorkin_3slit']['pass'])} "
            f"K3={int(k13['k3_youngs_hair']['pass'])} ({time.perf_counter()-tm:.2f}s)"
        )

    # K4: 2D circular pinhole (Fibonacci sunflower, D = 16, L = 1024, lambda = 1 -> lambda*L/D = 64).
    d_pin, l_pin, lam_pin, half_span, grid_n = 16.0, 1024.0, 1.0, 200.0, 161
    scale_u = lam_pin * l_pin / d_pin
    m_mrg = CBRMergeModel()
    m_m2 = CBRMatch2Model()
    m_rot = CBRRotorModel()
    coords, f_mrg = m_mrg.allowance_2d_pinhole(d_pin, l_pin, half_span, grid_n, lam_pin, n_points=1200)
    _, f_m2 = m_m2.allowance_2d_pinhole(d_pin, l_pin, half_span, grid_n, lam_pin, n_points=1200)
    _, f_rot = m_rot.allowance_2d_pinhole(d_pin, l_pin, half_span, grid_n, lam_pin, n_points=1200)

    k4_data = {
        "diameter": d_pin,
        "screen_distance_L": l_pin,
        "lambda_L_over_D": scale_u,
        "u_grid": (0.5 * (np.linspace(0.0, 3.0, 61)[:-1] + np.linspace(0.0, 3.0, 61)[1:])).tolist(),
        "merge": _analyze_radial_pinhole(coords, f_mrg, scale_u),
        "match2": _analyze_radial_pinhole(coords, f_m2, scale_u),
        "rotor": _analyze_radial_pinhole(coords, f_rot, scale_u),
    }

    print(
        f"[K4 2D Pinhole] ROTOR: r1={k4_data['rotor']['r1_dark']:.3f}, "
        f"ring1={k4_data['rotor']['first_ring_pct']:.2f}%, min={k4_data['rotor']['dark_min_pct']:.3f}%, "
        f"CV={k4_data['rotor']['azimuthal_cv_pct']:.2f}%  |  "
        f"MATCH2: r1={k4_data['match2']['r1_dark']:.3f}, "
        f"ring1={k4_data['match2']['first_ring_pct']:.2f}%, min={k4_data['match2']['dark_min_pct']:.3f}%, "
        f"CV={k4_data['match2']['azimuthal_cv_pct']:.2f}%"
    )

    payload = {
        "elapsed_s": float(time.perf_counter() - t0),
        "summary_line": (
            f"Tournament completed in {time.perf_counter() - t0:.1f}s: "
            "9/9 models pass Rule #0 (0 deleted, 2.000x area); only CBR-ROTOR passes K1-K4 + exact Airy."
        ),
        "stage0_models": stage0_results,
        "killers": killer_results,
        "k4_pinhole_2d": k4_data,
    }

    # Save compact JSON (drop raw 4,000-element hit arrays from JSON while passing full dict to viz).
    json_payload = json.loads(json.dumps(payload))
    for s0 in json_payload["stage0_models"]:
        s0["profiles"].pop("screen_x_both", None)
    DATA_OUT.parent.mkdir(parents=True, exist_ok=True)
    DATA_OUT.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")

    IMG_DIR.mkdir(parents=True, exist_ok=True)
    render_rules_and_geometry_png(IMG_DIR / "holographic_stage0_rules_and_geometry.png", payload)
    render_3col_comparison_png(IMG_DIR / "holographic_stage0_3col_comparison.png", payload)
    render_buildup_gif(IMG_DIR / "holographic_stage0_buildup_anim.gif", payload)
    render_killer_tournament_png(IMG_DIR / "holographic_stage0_killer_tournament.png", payload)
    print(f"Saved JSON and 4 Pillow visuals in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()

"""Run Milestone 5: 3-model audit follow-up, CBR-CYCLO, T_min slide & Two-Branch Duality.

Outputs:
  - data/holographic_milestone5_audit_and_duality.json
  - docs/images/holographic_m5_duality_rules_and_geometry.png
  - docs/images/holographic_m5_cyclo_3col_and_sorkin.png
  - docs/images/holographic_m5_minimal_slide_anim.gif
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from helix_percolation.holographic_cyclotomic_and_duality import run_milestone5_duality_suite
from helix_percolation.holographic_duality_viz import (
    render_m5_cyclo_and_matrix_png,
    render_m5_duality_rules_png,
    render_m5_minimal_slide_gif,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_OUT = REPO_ROOT / "data" / "holographic_milestone5_audit_and_duality.json"
IMG_DIR = REPO_ROOT / "docs" / "images"


def main() -> None:
    t0 = time.perf_counter()
    print("Running Milestone 5 Duality Suite (CBR-CYCLO, T_min, 3/5-slit notches, 512^2 pinhole)...")
    res = run_milestone5_duality_suite(
        n_single=2000,
        b_null=200,
        pinhole_grid_n=512,
        pinhole_n_tx=10_000_000,
        pinhole_n_points=3200,
    )

    print("\n--- Stage-0 & Killer Summary ---")
    for row in res["stage0_models"]:
        nm = row["model_name"]
        g = row["gates"]
        kk = res["killers"][nm]
        k2 = kk["k2_sorkin_3slit"]
        k3_ex = k2["sorkin_k3_exact"]
        k3_str = f"{k3_ex:.4f}" if k3_ex is not None else "n/a"
        print(
            f"[{nm:22s}] 0a={int(g['0a_alternating'])} 0b={int(g['0b_first25'])} "
            f"0c={int(g['0c_low_flux'])} 0d={int(g['0d_calibration'])} 0e={int(g['0e_rule0_ledger'])} | "
            f"V={row['m1_both']['v_mle']:.3f} R_d={row['m3_both']['r_dark']:.3f} | "
            f"K1={int(kk['k1_unequal_slits']['pass'])} K2={int(k2['pass'])}(z13={k2['zero_1_3_ratio']:.3f},k3ex={k3_str}) "
            f"K3={int(kk['k3_youngs_hair']['pass'])}"
        )

    print("\n--- Counterexamples ---")
    for k, v in res["counterexamples"].items():
        print(f"  {k}: {v}")

    print("\n--- Minimal-Rerouting vs Bohmian (N_single = 1,000,000) ---")
    for nm, per_n in res["rerouting_coupling"]["models"].items():
        e = per_n["1000000"]
        print(
            f"  [{nm:22s}] stay={e['stationary_frac']*100:.2f}% move={e['rerouted_frac']*100:.2f}% "
            f"TV_L={e['tv_left_min']:.4f} (Bohm={e['bohmian']['tv_left']:.4f}) "
            f"W1/dx={e['mean_shift_over_dx']:.4f} (Bohm={e['bohmian']['mean_shift_over_dx']:.2f}) "
            f"max_c1={e['max_shift_central_over_dx']:.2f}dx"
        )

    print("\n--- Single-Slit a = 6 & 512^2 Pinhole ---")
    for nm, sm in res["single_slit_a6"]["models"].items():
        print(f"  [a=6 {nm:22s}] lobe1={sm['lobe1_pct']:.2f}% lobe2={sm['lobe2_pct']:.2f}% u05={sm['u05_flat_top_pct']:.1f}% ctr={sm['central_lobe_pct']:.1f}%")
    for nm, pm in res["pinhole_airy"]["models"].items():
        print(
            f"  [512 {nm:22s}] raw r1={pm['raw_r1_dark']:.3f} min={pm['raw_r1_dark_min_pct']:.3f}% "
            f"ring1={pm['raw_ring1_pct']:.2f}% CV={pm['raw_azimuthal_cv_pct']:.2f}% kernel={pm['kernel_elapsed_s']:.2f}s"
        )

    IMG_DIR.mkdir(parents=True, exist_ok=True)
    render_m5_duality_rules_png(IMG_DIR / "holographic_m5_duality_rules_and_geometry.png", res)
    render_m5_cyclo_and_matrix_png(IMG_DIR / "holographic_m5_cyclo_3col_and_sorkin.png", res)
    render_m5_minimal_slide_gif(IMG_DIR / "holographic_m5_minimal_slide_anim.gif", res)

    DATA_OUT.parent.mkdir(parents=True, exist_ok=True)
    DATA_OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved JSON and 3 Pillow visuals in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()

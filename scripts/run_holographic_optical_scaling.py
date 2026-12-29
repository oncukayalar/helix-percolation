"""Run Milestone 4 Stages 1-3 real-optics scaling & 512x512 3D Airy benchmark.

Outputs:
  - data/holographic_optical_scaling_results.json
  - docs/images/holographic_scaling_rules_and_geometry.png
  - docs/images/holographic_stage1_stage2_scaling.png
  - docs/images/holographic_stage3_512_airy_rings.png
  - docs/images/holographic_stage3_airy_buildup.gif
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from helix_percolation.holographic_optical_scaling import (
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

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_OUT = REPO_ROOT / "data" / "holographic_optical_scaling_results.json"
IMG_DIR = REPO_ROOT / "docs" / "images"


def main() -> None:
    t0 = time.perf_counter()
    print("Running Stage 1 (Young d-sweep, L-sweep, missing m=+-3)...")
    s1 = run_stage1_young_scaling(n_single=10_000, seed=101)
    for mname in s1["d_sweep"]:
        sd = s1["d_sweep"][mname]
        sl = s1["l_sweep"][mname]
        print(
            f"  [{mname:22s}] d-slope={sd['slope']:+.4f} (R2={sd['r2']:.5f}) | "
            f"L-slope={sl['slope']:+.4f} (R2={sl['r2']:.5f})"
        )
    print(
        f"  [Missing m=+-3 d/a=3] ROTOR={s1['missing_order_d_over_a_3']['CBR-ROTOR (Wave Ctrl)']['m3_ratio']*100:.2f}% "
        f"| MATCH2={s1['missing_order_d_over_a_3']['CBR-MATCH2']['m3_ratio']*100:.2f}%"
    )

    print("Running Stage 2 (single-slit 1/a sinc^2 & two-way Fresnel N_F collapse)...")
    s2 = run_stage2_singleslit_and_fresnel(n_tx=60_000, seed=202)
    for mname in s2["inv_a_sweep"]:
        ia = s2["inv_a_sweep"][mname]
        p6 = [p for p in ia["per_a"] if abs(p["a"] - 6.0) < 1e-9][0]
        print(
            f"  [{mname:22s}] 1/a slope={ia['slope']:+.4f} (R2={ia['r2']:.5f}) | "
            f"lobe1={p6['lobe1_pct']:.2f}% lobe2={p6['lobe2_pct']:.2f}% u=0.5={p6['u05_flat_top_pct']:.1f}% ctr={p6['central_lobe_pct']:.1f}%"
        )
    fc = s2["fresnel_collapse"]
    print(
        f"  [Fresnel N_F] ROTOR min@N_F={fc['CBR-ROTOR']['min_nf']:.1f}, collapse_diff={fc['CBR-ROTOR']['max_collapse_diff']:.4f}, "
        f"edge={fc['high_nf_16']['edge_ratio_at_half_a']:.3f}, overshoot={fc['high_nf_16']['overshoot_ratio']:.3f}x, "
        f"on-axis(N_F=3)={fc['high_nf_16']['on_axis_nf3_ratio']:.3f}x"
    )

    print("Running Stage 3 (512x512 3D circular pinhole, 10M photons, 1/D sweep, isotropy)...")
    s3 = run_stage3_3d_pinhole_airy(grid_n=512, n_tx_photons=10_000_000, n_points=3200)
    rot_s = s3["showcase_512"]["rotor"]
    m2_s = s3["showcase_512"]["match2"]
    print(
        f"  [512x512 Airy] ROTOR: r1={rot_s['r1_dark']:.3f}, r2/r1={rot_s['r2_over_r1']:.3f}, r3/r1={rot_s['r3_over_r1']:.3f}, "
        f"ring1={rot_s['ring1_pct']:.2f}%, ring2={rot_s['ring2_pct']:.2f}%, core={rot_s['encircled_r1_pct']:.2f}%, "
        f"CV32={rot_s['azimuthal_cv_pct']:.2f}% ({rot_s['field_elapsed_s']:.2f}s)"
    )
    print(
        f"  [512x512 Airy] MATCH2: r1={m2_s['r1_dark']:.3f}, min={m2_s['r1_dark_min_pct']:.2f}%, "
        f"ring1={m2_s['ring1_pct']:.2f}%, core={m2_s['encircled_r1_pct']:.2f}%, "
        f"CV32={m2_s['azimuthal_cv_pct']:.2f}% ({m2_s['field_elapsed_s']:.2f}s)"
    )
    inv_d = s3["inv_d_sweep"]
    iso = s3["isotropy_controls"]
    print(
        f"  [1/D sweep] ROTOR slope={inv_d['slope_rotor']:+.4f} (R2={inv_d['r2_rotor']:.5f}) | "
        f"Sun vs Lat MATCH2={iso['match2_sunflower_aniso_pct']:.1f}% vs {iso['match2_lattice_aniso_pct']:.1f}% | "
        f"Square 0deg={iso['square_0deg_card_over_diag']:.2f}x -> 45deg={iso['square_45deg_card_over_diag']:.2f}x"
    )

    results = {"stage1": s1, "stage2": s2, "stage3": s3}
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    render_scaling_rules_and_geometry_png(IMG_DIR / "holographic_scaling_rules_and_geometry.png", results)
    render_stage1_stage2_scaling_png(IMG_DIR / "holographic_stage1_stage2_scaling.png", results)
    render_stage3_512_airy_png(IMG_DIR / "holographic_stage3_512_airy_rings.png", s3)
    render_stage3_airy_buildup_gif(IMG_DIR / "holographic_stage3_airy_buildup.gif", s3)

    # Strip large raw 2D arrays before writing compact JSON.
    s3_json = {k: v for k, v in s3.items() if not k.startswith("_raw_")}
    payload = {"elapsed_s": float(time.perf_counter() - t0), "stage1": s1, "stage2": s2, "stage3": s3_json}
    DATA_OUT.parent.mkdir(parents=True, exist_ok=True)
    DATA_OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved JSON and 4 Pillow visuals in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()

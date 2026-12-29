"""Run Milestone 6: 2D-surface holographic phase prototypes & Guard Gates (0f, 0g, K3b).

Outputs:
  - data/holographic_milestone6_surface_phase.json
  - docs/images/holographic_m6_surface_phase_rules_and_geometry.png
  - docs/images/holographic_m6_isometric_flex_anim.gif
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from helix_percolation.holographic_surface_phase_and_guards import (
    run_milestone6_surface_phase_suite,
)
from helix_percolation.holographic_surface_phase_viz import (
    render_m6_isometric_flex_gif,
    render_m6_rules_and_geometry_png,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_OUT = REPO_ROOT / "data" / "holographic_milestone6_surface_phase.json"
IMG_DIR = REPO_ROOT / "docs" / "images"


def main() -> None:
    t0 = time.perf_counter()
    print("Running Milestone 6 2D-Surface Phase & Guard-Gate Suite (0f, 0g, K3b)...")
    res = run_milestone6_surface_phase_suite(
        n_single=2000,
        b_null=200,
        pinhole_grid_n=256,
        pinhole_n_tx=1_000_000,
        pinhole_n_points=1200,
    )

    print(f"SDC-DEVELOP vs CBR-ROTOR max allowance diff: {res['sdc_vs_cbr_rotor_max_allowance_diff']}")
    print("\n--- Stage-0 Summary ---")
    for row in res["stage0_models"]:
        nm = row["model_name"]
        g = row["gates"]
        print(
            f"[{nm:26s}] 0a={int(g['0a_alternating'])} 0b={int(g['0b_first25'])} "
            f"0c={int(g['0c_low_flux'])} 0d={int(g['0d_calibration'])} 0e={int(g['0e_rule0_ledger'])} | "
            f"V={row['m1_both']['v_mle']:.3f} R_d={row['m3_both']['r_dark']:.3f}"
        )

    ds = res["gate_0f"]["dented_sphere"]
    sp = res["gate_0f"]["prolate_spheroid"]
    th = res["gate_0f"]["twin_house"]
    print("\n--- Guard Gate 0f (Isometric Flex) ---")
    print(
        f"Dented sphere: dg={ds['max_abs_dg_metric']:.2e}, chord {ds['centre_chord_round']:.2f}->{ds['centre_chord_dented']:.2f} "
        f"({ds['chord_change_lambda']:.2f} lam), TV={ds['tv_dented_vs_acr']:.3f}, ~{ds['photons_for_5sigma']:.1f} hits for 5sig, "
        f"p_ACR={ds['p_acr_given_dented']:.4f}"
    )
    print(
        f"Spheroid 100:100:110: arch_err={sp['archimedes_pole_err_lambda']:.2f} lam, "
        f"weyl_err={sp['weyl_reembedding_max_err_lambda']:.2e} lam"
    )
    print(
        f"Twin house (21 identical edges, dl={th['max_edge_len_diff']:.2e}): "
        f"TV={th['tv_between_twins']:.3f}, convex=({th['roof_out_is_convex']}, {th['roof_in_is_convex']})"
    )

    g0g = res["gate_0g"]
    print("\n--- Guard Gate 0g (2x Homothety at fixed lambda) ---")
    print(
        f"phase_ratio={g0g['phase_ratio_2x_vs_1x']:.3f}, fringe_fixed={g0g['fringe_count_ratio_fixed_lam']:.3f}, "
        f"gauss_bonnet={g0g['gauss_bonnet_ratio_2x_vs_1x']:.3f}, lam_locked={g0g['fringe_count_ratio_lam_locked']:.3f}"
    )

    k3b = res["gate_k3b"]
    print("\n--- Gate K3b (Wide-Angle 0..72 deg, Isotropy & Crofton) ---")
    for nm, wm in k3b["wide_angle"]["models"].items():
        print(f"  Wide [{nm:26s}]: sin_err={wm['max_err_sin']:.4f} TV={wm['tv_vs_exact']:.4f} pass={wm['pass']}")
    for nm, im in k3b["pinhole_isotropy"].items():
        print(
            f"  Airy [{nm:26s}]: r1={im['r1_dark']:.3f} ring1={im['ring1_pct']:.2f}% "
            f"aniso={im['azimuthal_aniso_pct']:.2f}% pass={im['pass_isotropy']}"
        )
    cr = k3b["crofton_hamming_check"]
    print(
        f"  Crofton ({cr['n_directions']} dirs): rms_dl={cr['rms_path_diff_err_lambda']:.4f} lam, "
        f"TV={cr['two_slit_tv_vs_exact']:.4f}, exp={cr['length_scaling_exponent']:.4f}"
    )

    DATA_OUT.parent.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    DATA_OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")

    p_rules = IMG_DIR / "holographic_m6_surface_phase_rules_and_geometry.png"
    p_gif = IMG_DIR / "holographic_m6_isometric_flex_anim.gif"
    render_m6_rules_and_geometry_png(res, p_rules)
    render_m6_isometric_flex_gif(res, p_gif)

    print(f"\nSaved JSON -> {DATA_OUT}")
    print(f"Saved PNG  -> {p_rules}")
    print(f"Saved GIF  -> {p_gif}")
    print(f"Total elapsed: {time.perf_counter() - t0:.2f} s")


if __name__ == "__main__":
    main()

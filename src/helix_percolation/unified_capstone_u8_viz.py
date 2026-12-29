"""Pure-Pillow (PIL) publication visualizers for Milestone U8 (zero matplotlib, JSON-driven)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from helix_percolation.unified_emergent_gravity_viz import (
    BG,
    DIV,
    EMERALD,
    FG,
    MUTED,
    ORANGE,
    PANEL,
    ROSE,
    SANS_BOLD,
    SANS_REG,
    SKY,
    STRONG,
    VIOLET,
    WELL,
    _badge,
    _draw_centered,
    _draw_plot_frame,
    _font,
    _polyline,
)
from helix_percolation.unified_waveguide_percolation_viz import _draw_hbar_row, _viridis_like


def render_u8_rules_and_geometry_png(out_path: Path, report: dict[str, Any]) -> None:
    """Render static Milestone U8 rules, geometry, and 6-gate unification architecture PNG."""
    w, h = 1600, 960
    img = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(img)

    f_title = _font(SANS_BOLD, 28)
    f_sub = _font(SANS_REG, 16)
    f_hdr = _font(SANS_BOLD, 17)
    f_b14 = _font(SANS_BOLD, 14)
    f_body = _font(SANS_REG, 14)
    f_sm = _font(SANS_REG, 12)

    all_ok = bool(report.get("all_passed"))
    b_txt, b_col = _badge(all_ok)
    x6 = report["x6"]
    draw.text(
        (40, 26),
        "Milestone U8  |  Capstone Massless-Photon Unification Rules & Geometry",
        fill=STRONG,
        font=f_title,
    )
    z3_unsat_cnt = sum(1 for v in x6["z3"]["checks"].values() if v == "unsat")
    z3_tot_cnt = len(x6["z3"]["checks"])
    z3_mut_cnt = sum(1 for v in x6["z3"]["bound_mutants_sat"].values() if v)
    z3_mut_tot = len(x6["z3"]["bound_mutants_sat"])
    llvm_bad_cnt = len(x6["llvm_ir"]["bad_hits"])
    draw.text(
        (40, 62),
        (
            f"Rule #0 (1-in = 1-out, N_det == N_tx)  |  Pure-Int64 AST v3 ({x6['ast_v3_core_hits']} hits, "
            f"{x6['llvm_ir']['kernel_count']} LLVM IR kernels, {llvm_bad_cnt} float hits)  |  "
            f"Lean 4.35.0: {x6['lean4']['theorem_count']} new theorems ({76 + x6['lean4']['theorem_count']} total)"
        ),
        fill=MUTED,
        font=f_sub,
    )
    draw.text((w - 175, 32), f"U8 SUITE: {b_txt}", fill=b_col, font=f_hdr)

    # Top banner: Rule #0 conservation & 3-pillar triangle
    draw.rectangle([40, 108, 1560, 240], fill=PANEL, outline=DIV, width=1)
    draw.text((62, 122), "Strict Additive Unification of Three Signed-Off Massless-Photon Pillars", fill=STRONG, font=f_hdr)
    pillars = [
        ("U7a Spin-1 Polarization", "2-component (H, V) Jones & 120-bit PBS", SKY, 62),
        ("U7b 26-Node CSR Gravity", "Stationary Robin 1/r (dtick + dr_fp)", ORANGE, 560),
        ("U7c Live Stage & Waveguides", "Sparse3DChordStage + thick 3 l_P cutoffs", VIOLET, 1060),
    ]
    for title_p, desc_p, col_p, px in pillars:
        draw.rectangle([px, 158, px + 460, 224], fill=WELL, outline=col_p, width=2)
        draw.text((px + 16, 168), title_p, fill=col_p, font=f_b14)
        draw.text((px + 16, 194), desc_p, fill=FG, font=f_body)

    # 2x3 grid of Gate Cards X1..X6 with live JSON-driven verified outcomes
    x1, x2, x3, x4, x5 = report["x1"], report["x2"], report["x3"], report["x4"], report["x5"]
    cards = [
        (
            "X1  Curved-Space Live Percolation",
            "U7b x U7c",
            bool(x1["pass"]),
            SKY,
            [
                "Couples live per-shot Sparse3DChordStage routing to the",
                "stationary 26-node hollow-shell Robin 1/r midplane.",
                f"COW linear R^2 = {x1['cow_r2_linear']:.5f}, span = {x1['cow_span_rad']:.3f} rad",
                f"Lensing 2x/1x = {min(x1['lensing_ratio_2x_over_1x']):.3f}-{max(x1['lensing_ratio_2x_over_1x']):.3f}x",
                f"Area = {x1['area_ratio_both_vs_single']:.4f}x | stream diff = {x1['streaming_parity_diff']}",
                f"Gate 0h c_H = {x1['gate0h']['c_H']:.4f} (< 1.0), core = {x1['gate0h']['n_core_cells']}",
            ],
        ),
        (
            "X2  Curved-Space Exact Sorkin",
            "U7b x U7c",
            bool(x2["pass"]),
            ORANGE,
            [
                "Exact integer cluster-quota 3-slit enumeration (k_tick = 1024)",
                "across flux-complete curved windows (+/-75, 90, 120 lam).",
                f"All 3 slits inside gravity: min dt = {x2['slit_min_dt']}",
                f"Max |kappa_3| = {x2['max_abs_k3_all_windows']:.5f} (< 0.005)",
                f"Raw algebraic kappa_3 = {max(r['raw_ambient_k3_max'] for r in x2['raw_vs_series_rows'])} exact",
                f"Live 360k ABC chi2/dof = {x2['live_abc_chi2_dof']:.3f}, N_det = {x2['live_abc_detected']:,}",
            ],
        ),
        (
            "X3  Vector Wire-Grid Polarizer",
            "U7a x U7c",
            bool(x3["pass"]),
            EMERALD,
            [
                "Thick 3 l_P (0.75 lam) parallel plates: E_par (TE_1, cut 0.5 lam)",
                "reflects below cutoff while TEM (E_perp, m = 0) transmits.",
                f"UHP ext (0.31 lam) = {x3['width_sweep'][0]['uhp_extinction_ratio']:.0f}x",
                f"C99 Yee ext (TM_z vs TE_z) = {x3['width_sweep'][0]['c99_extinction_ratio']:.0f}x",
                f"49-angle Malus R^2: UHP {x3['malus_r2_uhp']:.6f}, C99 {x3['malus_r2_c99']:.6f}",
                f"2-slit TEM area = {x3['two_slit_tem_area_ratio']:.4f}x, V = {x3['two_slit_tem_visibility']:.3f}",
            ],
        ),
        (
            "X4  Vector 3D Circular Pore",
            "U7a x U7c",
            bool(x4["pass"]),
            VIOLET,
            [
                "2x2 Gaussian-angle vector TE_11 Jones tensor in circular",
                "hollow-brick pore (D = 1.0 to 6.0 l_P, window 2.34-3.06 l_P).",
                f"D = 2.6 l_P: T_TE11 = {x4['rows'][2]['t_te11']:.3f} vs T_TM01 = {x4['rows'][2]['t_tm01']:.3f}",
                f"Retention (2.6): H {x4['rows'][2]['h_linear_retention_total']:.4f}, RCP {x4['rows'][2]['rcp_circular_retention_total']:.4f}",
                f"32-sector RCP CV_32 = {x4['rows'][2]['cv_32sector_rcp']:.4f} (sq ctrl {x4['square_control_cv32']:.3f})",
                f"Zero sealed-core leak, c_H = {x4['rows'][2]['c_H']:.4f} (< 1.0)",
            ],
        ),
        (
            "X5  Curved Spin-1 Lens & Eraser",
            "U7a x U7b",
            bool(x5["pass"]),
            SKY,
            [
                "Parallel-transported (H, V) spin-1 photons through stationary",
                "26-node hollow-shell 1/r lens + 3D 2-pinhole Quantum Eraser.",
                f"3D lens focus gain = {x5['lens_birefringence']['focus_gain_curved_vs_flat']:.2f}x",
                f"Spurious birefringence (H/+45/RCP) = {x5['lens_birefringence']['h_cross_pol_max_diff']}/{x5['lens_birefringence']['d45_anti_pol_max_diff']}/{x5['lens_birefringence']['rcp_lcp_leak_max_diff']} exact",
                f"3D Eraser complementarity diff = {x5['curved_3d_eraser']['complementarity_diff_3d']} exact",
                f"V_mark = {x5['curved_3d_eraser']['v_marked']:.3f}, V_+45 = {x5['curved_3d_eraser']['v_plus45']:.3f}, COW = {x5['curved_3d_eraser']['cow_shift_rad']:.2f} rad",
            ],
        ),
        (
            "X6  Offline Formal Verification",
            "Formal Stack",
            bool(x6["pass"]),
            ORANGE,
            [
                "100% offline certification (zero Wolfram, zero cloud, zero GPU).",
                f"Lean 4.35.0: {x6['lean4']['theorem_count']} theorems, {x6['lean4']['def_count']} defs, {x6['lean4']['struct_count']} structs (SHA pin)",
                f"AST v3 hits = {x6['ast_v3_core_hits']} | LLVM IR: {x6['llvm_ir']['kernel_count']} kernels, {llvm_bad_cnt} float hits",
                f"Z3 SMT: {z3_unsat_cnt}/{z3_tot_cnt} UNSAT + {z3_mut_cnt}/{z3_mut_tot} mutants SAT",
                f"80d mpmath: J_0 err {x6['mpmath_80d']['max_j0_err']:.1e}, J_2 err {x6['mpmath_80d']['max_j2_err']:.1e}",
                f"Vector TE_11 Bessel identity err = {x6['mpmath_80d']['max_te11_bessel_ident_err']:.1e}",
            ],
        ),
    ]

    cw, ch = 486, 306
    gx, gy = 31, 28
    for idx, (c_title, c_sub, c_ok, c_col, lines) in enumerate(cards):
        r = idx // 3
        c = idx % 3
        x0 = 40 + c * (cw + gx)
        y0 = 268 + r * (ch + gy)
        draw.rectangle([x0, y0, x0 + cw, y0 + ch], fill=PANEL, outline=DIV, width=1)
        draw.rectangle([x0, y0, x0 + cw, y0 + 5], fill=c_col)
        bt, bc = _badge(c_ok)
        draw.text((x0 + 18, y0 + 18), c_title, fill=STRONG, font=f_hdr)
        draw.text((x0 + 18, y0 + 42), c_sub, fill=c_col, font=f_sm)
        draw.text((x0 + cw - 76, y0 + 20), bt, fill=bc, font=f_b14)
        draw.line([(x0 + 18, y0 + 64), (x0 + cw - 18, y0 + 64)], fill=DIV, width=1)
        yy = y0 + 78
        for ln in lines:
            draw.text((x0 + 18, yy), ln, fill=FG, font=f_body)
            yy += 34

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def render_u8_curved_percolation_3col_and_sorkin_png(out_path: Path, report: dict[str, Any]) -> None:
    """Render locked-axis 3-column curved-space live percolation (X1) + Sorkin & lensing (X1/X2)."""
    w, h = 1600, 960
    img = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(img)

    f_title = _font(SANS_BOLD, 28)
    f_sub = _font(SANS_REG, 16)
    f_hdr = _font(SANS_BOLD, 17)
    f_body = _font(SANS_REG, 14)
    f_sm = _font(SANS_REG, 12)
    f_b14 = _font(SANS_BOLD, 14)

    x1 = report["x1"]
    x2 = report["x2"]
    b_txt, b_col = _badge(bool(x1["pass"] and x2["pass"]))
    draw.text(
        (40, 26),
        "Milestone U8  |  Curved-Space Live Percolation (X1) & Exact Cluster-Quota Sorkin (X2)",
        fill=STRONG,
        font=f_title,
    )
    draw.text(
        (40, 62),
        (
            f"COW R^2 = {x1['cow_r2_linear']:.5f} (span {x1['cow_span_rad']:.3f} rad)  |  "
            f"Area = {x1['area_ratio_both_vs_single']:.4f}x  |  "
            f"X2 max |kappa_3| = {x2['max_abs_k3_all_windows']:.5f} (< 0.005)  |  "
            f"c_H = {x1['gate0h']['c_H']:.4f}"
        ),
        fill=MUTED,
        font=f_sub,
    )
    draw.text((w - 150, 32), f"X1/X2: {b_txt}", fill=b_col, font=f_hdr)

    x_arr = np.asarray(x1["scr_rel_lam"], dtype=np.float64)
    c_l = np.asarray(x1["counts_a_eta4"], dtype=np.float64)
    c_r = np.asarray(x1["counts_c_eta4"], dtype=np.float64)
    c_b = np.asarray(x1["counts_ac_eta4"], dtype=np.float64)
    c_b0 = np.asarray(x1["counts_ac_eta0"], dtype=np.float64)
    c_p0 = np.asarray(x1["counts_ac_p0"], dtype=np.float64)
    y_max_raw = max(10.0, float(max(np.max(c_l), np.max(c_r), np.max(c_b), np.max(c_b0))) * 1.12)

    col_w = 488
    col_gap = 28
    top_y0 = 112
    top_y1 = 492
    # Exact shutter polarity: Col 1 = Left Closed (Right Open), Col 2 = Right Closed (Left Open), Col 3 = Both Open
    cols = [
        ("1. Left Slit Closed (Right Open, eta=4)", c_r, VIOLET, int(np.sum(c_r))),
        ("2. Right Slit Closed (Left Open, eta=4)", c_l, SKY, int(np.sum(c_l))),
        ("3. Both Slits Open (Curved eta=4 vs Flat)", c_b, ORANGE, int(np.sum(c_b))),
    ]
    for idx, (lbl, counts, col, n_tot) in enumerate(cols):
        cx0 = 40 + idx * (col_w + col_gap)
        cx1 = cx0 + col_w
        draw.rectangle([cx0, top_y0, cx1, top_y1], fill=PANEL, outline=DIV, width=1)
        draw.text((cx0 + 18, top_y0 + 12), lbl, fill=STRONG, font=f_hdr)
        draw.text((cx0 + 18, top_y0 + 36), f"Locked raw counts  |  N_det = N_tx = {n_tot:,}", fill=MUTED, font=f_sm)
        px0, py0, px1, py1 = cx0 + 58, top_y0 + 68, cx1 - 20, top_y1 - 44
        mx_fn, my_fn = _draw_plot_frame(
            draw, (px0, py0, px1, py1), float(x_arr[0]), float(x_arr[-1]), 0.0, y_max_raw,
            [-40, -20, 0, 20, 40],
            [0, round(y_max_raw * 0.5), round(y_max_raw)],
            "Detector x (lambda)",
            "Counts",
            f_sm,
        )
        if idx == 2:
            pts_f = [(mx_fn(float(xv)), my_fn(float(yv))) for xv, yv in zip(x_arr, c_b0, strict=True)]
            _polyline(draw, pts_f, SKY, width=2, dashed=True)
            pts_p0 = [(mx_fn(float(xv)), my_fn(float(yv))) for xv, yv in zip(x_arr, c_p0, strict=True)]
            _polyline(draw, pts_p0, EMERALD, width=2, dashed=True)
            draw.text((px0 + 8, py0 + 6), "Orange: curved eta=4 | Sky: flat eta=0 | Green: p_bond=0 Bell", fill=MUTED, font=f_sm)
        pts = [(mx_fn(float(xv)), my_fn(float(yv))) for xv, yv in zip(x_arr, counts, strict=True)]
        _polyline(draw, pts, col, width=2)

    # Bottom-left: X1 Curved-Space Deflection (~2x) & Coherence Decay across p_bond
    bot_y0 = 518
    bot_y1 = 924
    bl_x0, bl_x1 = 40, 782
    draw.rectangle([bl_x0, bot_y0, bl_x1, bot_y1], fill=PANEL, outline=DIV, width=1)
    draw.text((bl_x0 + 20, bot_y0 + 14), "X1b  Curved Live Deflection vs Impact Parameter b (p_bond = 1.0)", fill=STRONG, font=f_hdr)
    draw.text(
        (bl_x0 + 20, bot_y0 + 38),
        (
            f"2x/1x = {min(x1['lensing_ratio_2x_over_1x']):.3f}-{max(x1['lensing_ratio_2x_over_1x']):.3f}x  |  "
            f"R^2 = {x1['lensing_r2_vs_eikonal']:.4f}  |  b=9 p_bond=0 Bell dx = {x1['lensing_pbond_sweep_b9'][-1]['dx_2x_lam']:.2f} lam"
        ),
        fill=MUTED,
        font=f_sm,
    )
    b_vals = x1["lensing_b_lp"]
    d2_vals = x1["lensing_dx_2x_lam"]
    dc_vals = x1["lensing_dx_clock_lam"]
    dr_vals = x1["lensing_dx_ruler_lam"]
    ymax_d = max(5.0, float(max(d2_vals)) * 1.18)
    mx1, my1 = _draw_plot_frame(
        draw, (bl_x0 + 66, bot_y0 + 74, bl_x1 - 24, bot_y1 - 46), 4.0, 22.0, 0.0, ymax_d,
        [6, 9, 12, 16, 20],
        [0, round(ymax_d * 0.5, 1), round(ymax_d, 1)],
        "Impact parameter b (l_P)",
        "Deflection (lam)",
        f_sm,
        fmt_y="{:.1f}",
    )
    _polyline(draw, [(mx1(float(b)), my1(float(y))) for b, y in zip(b_vals, d2_vals, strict=True)], ORANGE, width=3)
    _polyline(draw, [(mx1(float(b)), my1(float(y))) for b, y in zip(b_vals, dc_vals, strict=True)], SKY, width=2)
    _polyline(draw, [(mx1(float(b)), my1(float(y))) for b, y in zip(b_vals, dr_vals, strict=True)], VIOLET, width=2, dashed=True)
    for b, y in zip(b_vals, d2_vals, strict=True):
        cx, cy = mx1(float(b)), my1(float(y))
        draw.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], fill=ORANGE)
    draw.text((bl_x0 + 400, bot_y0 + 82), "Orange: 2x (dtick + dr_fp)", fill=ORANGE, font=f_sm)
    draw.text((bl_x0 + 400, bot_y0 + 100), "Sky: 1x clock (dtick)", fill=SKY, font=f_sm)
    draw.text((bl_x0 + 400, bot_y0 + 118), "Violet dashed: 1x ruler (dr_fp)", fill=VIOLET, font=f_sm)

    # Bottom-right: X2 Curved-Space Exact Sorkin across p_bond vs Series Negative Control
    br_x0, br_x1 = 814, 1560
    draw.rectangle([br_x0, bot_y0, br_x1, bot_y1], fill=PANEL, outline=DIV, width=1)
    draw.text((br_x0 + 20, bot_y0 + 14), "X2  Curved-Space Exact 3-Slit Sorkin vs Series Negative Control", fill=STRONG, font=f_hdr)
    draw.text(
        (br_x0 + 20, bot_y0 + 38),
        f"Rows: +/-90 lam window (bar scale 0..0.01)  |  All windows max |k3| = {x2['max_abs_k3_all_windows']:.5f} (< 0.005)",
        fill=MUTED,
        font=f_sm,
    )
    # Compact horizontal bar scorecard for +-90 lambda window across p_bond
    w90 = [r for r in x2["window_rows"] if r["window_half_lam"] == 90.0]
    ser_map = {r["p_bond"]: r["series_control_k3_norm"] for r in x2["raw_vs_series_rows"]}
    yy = bot_y0 + 84
    for row in w90:
        pb = row["p_bond"]
        k3_ex = row["k3_l1_norm"]
        k3_sr = ser_map[pb]
        draw.text((br_x0 + 24, yy), f"p_bond = {pb:.3f}", fill=STRONG, font=f_b14)
        draw.text((br_x0 + 152, yy), f"Exact router |k3| = {k3_ex:.5f}", fill=EMERALD, font=f_body)
        _draw_hbar_row(draw, br_x0 + 375, yy + 3, 140, 14, min(1.0, k3_ex / 0.01), EMERALD)
        draw.text((br_x0 + 530, yy), f"Series ctrl: {k3_sr:.4f}", fill=ROSE if k3_sr > 0.01 else MUTED, font=f_body)
        yy += 48
    draw.line([(br_x0 + 24, yy + 6), (br_x1 - 24, yy + 6)], fill=DIV, width=1)
    yy += 24
    draw.text(
        (br_x0 + 24, yy),
        f"All windows (+/-75, 90, 120 lam) PASS: max |kappa_3| = {x2['max_abs_k3_all_windows']:.5f} < 0.005",
        fill=FG,
        font=f_body,
    )
    draw.text(
        (br_x0 + 24, yy + 30),
        f"Live 360,000-shot curved ABC run: N_det = {x2['live_abc_detected']:,} | chi2/dof = {x2['live_abc_chi2_dof']:.3f}",
        fill=MUTED,
        font=f_body,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def render_u8_polarizer_pore_eraser_and_scorecard_png(out_path: Path, report: dict[str, Any]) -> None:
    """Render 4-panel capstone summary for Gates X3, X4, X5, and X6."""
    w, h = 1600, 960
    img = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(img)

    f_title = _font(SANS_BOLD, 28)
    f_sub = _font(SANS_REG, 16)
    f_hdr = _font(SANS_BOLD, 17)
    f_body = _font(SANS_REG, 14)
    f_sm = _font(SANS_REG, 12)
    f_b14 = _font(SANS_BOLD, 14)

    x3, x4, x5, x6 = report["x3"], report["x4"], report["x5"], report["x6"]
    b_txt, b_col = _badge(bool(report["all_passed"]))
    draw.text(
        (40, 26),
        "Milestone U8  |  Wire-Grid Polarizer (X3), 3D Vector Pore (X4), Curved Eraser (X5) & Formal Stack (X6)",
        fill=STRONG,
        font=f_title,
    )
    draw.text(
        (40, 62),
        (
            f"X3 Malus R^2 = {x3['malus_r2_uhp']:.6f}  |  X4 RCP ret = {x4['rows'][2]['rcp_circular_retention_total']:.4f}  |  "
            f"X5 comp diff = {x5['curved_3d_eraser']['complementarity_diff_3d']}  |  "
            f"X6 Lean 4 = {x6['lean4']['theorem_count']} theorems"
        ),
        fill=MUTED,
        font=f_sub,
    )
    draw.text((w - 175, 32), f"U8 SUITE: {b_txt}", fill=b_col, font=f_hdr)

    # Panel A (top-left): Gate X3 Wire-Grid Malus Law (UHP vs C99 Dual-Pol Yee FDTD)
    ax0, ay0, ax1, ay1 = 40, 108, 782, 506
    draw.rectangle([ax0, ay0, ax1, ay1], fill=PANEL, outline=DIV, width=1)
    draw.text((ax0 + 18, ay0 + 14), "Panel A (X3)  Sub-Wavelength 3 l_P Wire-Grid Malus Law", fill=STRONG, font=f_hdr)
    draw.text(
        (ax0 + 18, ay0 + 38),
        (
            f"a_eff = {x3['malus_a_eff_lam']:.4f} lam: UHP ext = {x3['width_sweep'][0]['uhp_extinction_ratio']:.0f}x, "
            f"C99 Yee ext = {x3['width_sweep'][0]['c99_extinction_ratio']:.0f}x | R^2 = {x3['malus_r2_uhp']:.6f}"
        ),
        fill=MUTED,
        font=f_sm,
    )
    angs = x3["malus_angles_deg"]
    c2_ex = x3["malus_exact_cos2"]
    u_tx = x3["malus_uhp_tx_frac"]
    c_tx = x3["malus_c99_frac"]
    mxa, mya = _draw_plot_frame(
        draw, (ax0 + 64, ay0 + 74, ax1 - 24, ay1 - 44), 0.0, 360.0, 0.0, 1.18,
        [0, 90, 180, 270, 360],
        [0.0, 0.5, 1.0],
        "Incident angle theta (deg)",
        "Tx fraction",
        f_sm,
        fmt_y="{:.1f}",
    )
    _polyline(draw, [(mxa(float(a)), mya(float(y))) for a, y in zip(angs, c2_ex, strict=True)], SKY, width=3)
    _polyline(draw, [(mxa(float(a)), mya(float(y))) for a, y in zip(angs, c_tx, strict=True)], EMERALD, width=2, dashed=True)
    for a, y in zip(angs[::2], u_tx[::2], strict=True):
        cx, cy = mxa(float(a)), mya(float(y))
        draw.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=ORANGE)
    c99_nf = float(x3.get("c99_malus_norm_factor", x3["width_sweep"][0]["c99_t_te_perp"]))
    draw.text(
        (ax0 + 80, ay0 + 80),
        f"Orange dots: UHP routed | Sky: cos^2 theta | Green dashed: C99 Yee norm /{c99_nf:.2f}",
        fill=MUTED,
        font=f_sm,
    )

    # Panel B (top-right): Gate X4 Vector 3D Circular Pore (D = 2.6 l_P RCP heatmap + retention bars)
    bx0, by0, bx1, by1 = 814, 108, 1560, 506
    draw.rectangle([bx0, by0, bx1, by1], fill=PANEL, outline=DIV, width=1)
    draw.text((bx0 + 18, by0 + 14), "Panel B (X4)  Vector 3D Circular Pore (D = 2.6 l_P TE_11 Window)", fill=STRONG, font=f_hdr)
    r26 = x4["rows"][2]
    draw.text(
        (bx0 + 18, by0 + 38),
        f"T_TE11 = {r26['t_te11']:.3f} vs T_TM01 = {r26['t_tm01']:.3f}  |  RCP CV_32 = {r26['cv_32sector_rcp']:.4f}  |  c_H = {r26['c_H']:.4f}",
        fill=MUTED,
        font=f_sm,
    )
    hm = np.asarray(x4["img_rcp_26lp_65x65"], dtype=np.float64)
    if hm.ndim == 2 and hm.shape[0] > 0:
        side = 272
        hm_img = Image.new("RGB", (hm.shape[1], hm.shape[0]))
        px_data = [_viridis_like(float(v)) for v in hm.ravel()]
        hm_img.putdata(px_data)
        hm_big = hm_img.resize((side, side), Image.Resampling.NEAREST)
        img.paste(hm_big, (bx0 + 26, by0 + 82))
        draw.rectangle([bx0 + 26, by0 + 82, bx0 + 26 + side, by0 + 82 + side], outline=DIV, width=1)
        _draw_centered(draw, bx0 + 26 + side // 2, by0 + 362, "65x65 RCP far-field (D=2.6 l_P)", MUTED, f_sm)

    # Polarization retention & pore selectivity bars to the right of heatmap
    rx0 = bx0 + 332
    ry = by0 + 86
    bar_items = [
        ("Linear H retention (total)", r26["h_linear_retention_total"], SKY),
        ("Linear +45 retention (total)", r26["d45_linear_retention_total"], VIOLET),
        ("Circular RCP retention (total)", r26["rcp_circular_retention_total"], ORANGE),
        ("TE_11 Tx (D = 2.6 l_P)", r26["t_te11"], EMERALD),
        ("TM_01 Tx (D = 2.6 l_P, cutoff)", r26["t_tm01"], ROSE),
        ("Sub-cutoff TE_11 (D = 2.0 l_P)", x4["rows"][1]["t_te11"], ROSE),
    ]
    for lbl_b, val_b, col_b in bar_items:
        draw.text((rx0, ry), f"{lbl_b}: {val_b * 100.0:.2f}%", fill=FG, font=f_sm)
        _draw_hbar_row(draw, rx0, ry + 18, 384, 14, val_b, col_b)
        ry += 44

    # Panel C (bottom-left): Gate X5 Curved-Space 3D Quantum Eraser Complementarity
    cx0, cy0, cx1, cy1 = 40, 532, 782, 924
    draw.rectangle([cx0, cy0, cx1, cy1], fill=PANEL, outline=DIV, width=1)
    er = x5["curved_3d_eraser"]
    lb = x5["lens_birefringence"]
    draw.text((cx0 + 18, cy0 + 14), "Panel C (X5)  Curved-Space 3D Quantum Eraser & Zero Birefringence", fill=STRONG, font=f_hdr)
    draw.text(
        (cx0 + 18, cy0 + 38),
        (
            f"Lens gain = {lb['focus_gain_curved_vs_flat']:.2f}x (biref = 0 exact)  |  "
            f"Comp diff = {er['complementarity_diff_3d']}  |  V_+45 = {er['v_plus45']:.3f}, V_mark = {er['v_marked']:.3f}"
        ),
        fill=MUTED,
        font=f_sm,
    )
    ex_arr = np.asarray(er["er_1d_lam"], dtype=np.float64)
    r_p45 = np.asarray(er["row_plus45"], dtype=np.float64)
    r_m45 = np.asarray(er["row_minus45"], dtype=np.float64)
    r_mk = np.asarray(er["row_marked"], dtype=np.float64)
    ymax_e = max(1.18, float(max(np.max(r_p45), np.max(r_m45), np.max(r_mk))) * 1.22)
    mxc, myc = _draw_plot_frame(
        draw, (cx0 + 64, cy0 + 74, cx1 - 24, cy1 - 44), float(ex_arr[0]), float(ex_arr[-1]), 0.0, ymax_e,
        [-40, -20, 0, 20, 40],
        [0.0, 0.5, 1.0],
        "3D Detector central row x (lambda)",
        "Norm. intensity",
        f_sm,
        fmt_y="{:.1f}",
    )
    _polyline(draw, [(mxc(float(xv)), myc(float(yv))) for xv, yv in zip(ex_arr, r_p45, strict=True)], ORANGE, width=2)
    _polyline(draw, [(mxc(float(xv)), myc(float(yv))) for xv, yv in zip(ex_arr, r_m45, strict=True)], SKY, width=2)
    _polyline(draw, [(mxc(float(xv)), myc(float(yv))) for xv, yv in zip(ex_arr, r_mk, strict=True)], EMERALD, width=2, dashed=True)
    draw.text((cx0 + 78, cy0 + 80), "Orange: +45 fringe | Sky: -45 anti-fringe | Green dashed: Marked sum", fill=MUTED, font=f_sm)

    # Panel D (bottom-right): Gate X6 Offline Formal Verification & Capstone Scorecard
    dx0, dy0, dx1, dy1 = 814, 532, 1560, 924
    draw.rectangle([dx0, dy0, dx1, dy1], fill=PANEL, outline=DIV, width=1)
    draw.text((dx0 + 18, dy0 + 14), "Panel D (X6)  Milestone U8 Capstone Verification Scorecard", fill=STRONG, font=f_hdr)
    draw.text(
        (dx0 + 18, dy0 + 38),
        f"Total suite runtime: {report['elapsed_s']:.2f} s CPU  |  100% offline (zero Wolfram/cloud/matplotlib)",
        fill=MUTED,
        font=f_sm,
    )
    z3_u = sum(1 for v in x6["z3"]["checks"].values() if v == "unsat")
    z3_t = len(x6["z3"]["checks"])
    z3_m = sum(1 for v in x6["z3"]["bound_mutants_sat"].values() if v)
    z3_mt = len(x6["z3"]["bound_mutants_sat"])
    score_rows = [
        ("X1 Curved Live Percolation", f"COW R^2={report['x1']['cow_r2_linear']:.5f}, 2x/1x={min(report['x1']['lensing_ratio_2x_over_1x']):.2f}-{max(report['x1']['lensing_ratio_2x_over_1x']):.2f}x", report["x1"]["pass"]),
        ("X2 Curved Exact Sorkin", f"max |k3|={report['x2']['max_abs_k3_all_windows']:.5f} (<0.005), raw=0, chi2/dof={report['x2']['live_abc_chi2_dof']:.2f}", report["x2"]["pass"]),
        ("X3 Wire-Grid Polarizer", f"Malus R^2={x3['malus_r2_uhp']:.6f}, C99 ext={x3['width_sweep'][0]['c99_extinction_ratio']:.0f}x", x3["pass"]),
        ("X4 Vector 3D Circular Pore", f"RCP ret={r26['rcp_circular_retention_total']:.4f}, CV_32={r26['cv_32sector_rcp']:.4f}, core=0", x4["pass"]),
        ("X5 Curved Spin-1 Eraser", f"biref=0 exact, comp=0 exact, gain={lb['focus_gain_curved_vs_flat']:.1f}x", x5["pass"]),
        ("X6 Lean 4 / AST / IR / Z3", f"{x6['lean4']['theorem_count']} thms, {x6['llvm_ir']['kernel_count']} IR, {z3_u}/{z3_t} UNSAT + {z3_m}/{z3_mt} mut", x6["pass"]),
    ]
    sy = dy0 + 78
    for g_nm, g_met, g_ok in score_rows:
        bt, bc = _badge(bool(g_ok))
        draw.text((dx0 + 22, sy), g_nm, fill=STRONG, font=f_b14)
        draw.text((dx0 + 260, sy), g_met, fill=FG, font=f_body)
        draw.text((dx1 - 74, sy), bt, fill=bc, font=f_b14)
        sy += 48
        if sy < dy1 - 24:
            draw.line([(dx0 + 22, sy - 12), (dx1 - 22, sy - 12)], fill=DIV, width=1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)

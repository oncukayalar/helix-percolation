"""Pure-Pillow (PIL) publication visualizers for Milestone U7c (zero matplotlib, JSON-driven)."""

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
    _dashed,
    _draw_centered,
    _draw_plot_frame,
    _font,
    _polyline,
)


def _draw_hbar_row(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    bar_w: int,
    bar_h: int,
    frac: float,
    color: tuple[int, int, int],
) -> None:
    clamped = max(0.0, min(1.0, frac))
    draw.rectangle([x0, y0, x0 + bar_w, y0 + bar_h], fill=WELL, outline=DIV, width=1)
    if clamped > 0.0:
        fw = max(2, int(round(clamped * bar_w)))
        draw.rectangle([x0, y0, x0 + fw, y0 + bar_h], fill=color)


def _viridis_like(val: float) -> tuple[int, int, int]:
    v = max(0.0, min(1.0, val))
    if v < 0.35:
        t = v / 0.35
        return (int(18 + 20 * t), int(24 + 58 * t), int(38 + 100 * t))
    if v < 0.72:
        t = (v - 0.35) / 0.37
        return (int(38 + 18 * t), int(82 + 107 * t), int(138 + 110 * t))
    t = (v - 0.72) / 0.28
    return (int(56 + 195 * t), int(189 - 43 * t), int(248 - 188 * t))


def render_u7c_percolation_3col_and_coherence_png(out_path: Path, report: dict[str, Any]) -> None:
    """Render locked-axis 3-column live shot plot + coherence sweep + Sorkin exact/control."""
    w, h = 1600, 960
    img = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(img)

    f_title = _font(SANS_BOLD, 28)
    f_sub = _font(SANS_REG, 16)
    f_hdr = _font(SANS_BOLD, 17)
    f_body = _font(SANS_REG, 14)
    f_sm = _font(SANS_REG, 12)
    f_b14 = _font(SANS_BOLD, 14)

    w1 = report["w1"]
    w2 = report["w2"]
    b_txt, b_col = _badge(bool(w1["pass"] and w2["pass"]))
    draw.text((40, 26), "Milestone U7c  |  Live Per-Shot Sparse3DChordStage Bond Percolation", fill=STRONG, font=f_title)
    s0_pass_cnt = sum(1 for v in w1["stage0_harness"]["gates"].values() if v)
    draw.text(
        (40, 62),
        (
            f"Stage fields: {w1['fields_output_changing']} output + {w1['fields_validator_enforced']} validated "
            f"({w1['fields_total']} total)  |  stream diff = {w1['streaming_parity_diff']}  |  "
            f"area = {w1['area_ratio_both_vs_single']:.4f}x  |  Stage-0: {s0_pass_cnt}/5"
        ),
        fill=MUTED,
        font=f_sub,
    )
    draw.text((w - 140, 32), f"W1/W2: {b_txt}", fill=b_col, font=f_hdr)

    x_arr = np.asarray(w1["x_scr_lam"], dtype=np.float64)
    c_l = np.asarray(w1["counts_left_p1"], dtype=np.float64)
    c_r = np.asarray(w1["counts_right_p1"], dtype=np.float64)
    c_b = np.asarray(w1["counts_both_p1"], dtype=np.float64)
    y_max_raw = max(10.0, float(max(np.max(c_l), np.max(c_r), np.max(c_b))) * 1.12)

    col_w = 488
    col_gap = 28
    top_y0 = 112
    top_y1 = 492
    cols = [
        ("1. Left Slit Closed (Right Open)", c_r, VIOLET, int(np.sum(c_r))),
        ("2. Right Slit Closed (Left Open)", c_l, SKY, int(np.sum(c_l))),
        ("3. Both Slits Open (p_bond = 1.00)", c_b, ORANGE, int(np.sum(c_b))),
    ]
    for idx, (lbl, counts, col, n_tot) in enumerate(cols):
        cx0 = 40 + idx * (col_w + col_gap)
        cx1 = cx0 + col_w
        draw.rectangle([cx0, top_y0, cx1, top_y1], fill=PANEL, outline=DIV, width=1)
        draw.text((cx0 + 18, top_y0 + 12), lbl, fill=STRONG, font=f_hdr)
        draw.text((cx0 + 18, top_y0 + 36), f"Raw counts  |  N_det = N_tx = {n_tot:,}", fill=MUTED, font=f_sm)
        px0, py0, px1, py1 = cx0 + 58, top_y0 + 68, cx1 - 20, top_y1 - 44
        mx_fn, my_fn = _draw_plot_frame(
            draw,
            (px0, py0, px1, py1),
            float(x_arr[0]),
            float(x_arr[-1]),
            0.0,
            y_max_raw,
            [-40.0, -20.0, 0.0, 20.0, 40.0],
            [0.0, round(0.5 * y_max_raw, -2), round(y_max_raw * 0.9, -2)],
            "screen position (lam)",
            "photons / bin",
            f_sm,
            fmt_x="{:.0f}",
            fmt_y="{:.0f}",
        )
        base_y = my_fn(0.0)
        for i in range(len(x_arr)):
            bx, by = mx_fn(float(x_arr[i])), my_fn(float(counts[i]))
            draw.line([(bx, base_y), (bx, by)], fill=col, width=3)
        pts = [(mx_fn(float(x_arr[i])), my_fn(float(counts[i]))) for i in range(len(x_arr))]
        _polyline(draw, pts, STRONG, width=1)
        if idx == 2:
            sum_lr = c_l + c_r
            pts_sum = [(mx_fn(float(x_arr[i])), my_fn(float(sum_lr[i]))) for i in range(len(x_arr))]
            _polyline(draw, pts_sum, EMERALD, width=2, dashed=True)
            draw.text((px0 + 8, py0 + 6), "Dashed green: L + R additive null", fill=EMERALD, font=f_sm)

    bl_box = (40, 524, 920, 924)
    draw.rectangle(bl_box, fill=PANEL, outline=DIV, width=1)
    sweep = w1["sweep"]
    n_shots_pt = int(sweep[0]["n_tx"])
    draw.text(
        (60, 538),
        f"Live Bond Coherence & Keep-and-Slide TV_L Sweep ({n_shots_pt:,} shots/point)",
        fill=STRONG,
        font=f_hdr,
    )
    draw.text(
        (60, 562),
        (
            f"R^2(all) = {w1['r2_coherence_vs_theory']:.4f}  |  "
            f"R^2(int,ratio) = {w1['r2_coherence_interior']:.4f}  |  "
            f"TV_L(p=1.0) = {sweep[0]['tv_live_left']:.4f} (exact {w1['tv_exact_stage']:.4f})"
        ),
        fill=MUTED,
        font=f_sm,
    )
    x_pos = np.arange(len(sweep), dtype=np.float64)
    mx_bl, my_bl = _draw_plot_frame(
        draw,
        (104, 608, 892, 868),
        -0.3,
        float(len(sweep) - 0.7),
        0.0,
        1.08,
        [],
        [0.0, 0.25, 0.5, 0.75, 1.0],
        "ambient bond openness p_bond",
        "V_norm / gamma / TV_L",
        f_sm,
        fmt_x="{:.0f}",
        fmt_y="{:.2f}",
    )
    for i in range(len(sweep)):
        px = mx_bl(float(i))
        draw.line([(px, 608), (px, 868)], fill=DIV, width=1)
        _draw_centered(draw, px, 873, f"p={sweep[i]['p_bond']:.4g}", MUTED, f_sm)
    g_pts = [(mx_bl(float(x_pos[i])), my_bl(float(sweep[i]["gamma_theory"]))) for i in range(len(sweep))]
    v_ceil = max(1e-9, float(sweep[0]["visibility"]))
    v_pts = [(mx_bl(float(x_pos[i])), my_bl(max(0.0, float(sweep[i]["visibility"]) / v_ceil))) for i in range(len(sweep))]
    t_pts = [(mx_bl(float(x_pos[i])), my_bl(float(sweep[i]["tv_live_left"]))) for i in range(len(sweep))]
    bohm_ref = float(w1.get("bohmian_midline_tv_ref", 0.5644))
    _dashed(draw, (mx_bl(-0.25), my_bl(w1["tv_exact_stage"])), (mx_bl(len(sweep) - 0.75), my_bl(w1["tv_exact_stage"])), ORANGE, width=1)
    _dashed(draw, (mx_bl(-0.25), my_bl(bohm_ref)), (mx_bl(len(sweep) - 0.75), my_bl(bohm_ref)), ROSE, width=1)
    _polyline(draw, g_pts, EMERALD, width=2, dashed=True)
    _polyline(draw, v_pts, SKY, width=3)
    _polyline(draw, t_pts, ORANGE, width=3)
    for i in range(len(sweep)):
        vx, vy = v_pts[i]
        tx, ty = t_pts[i]
        draw.ellipse([vx - 5, vy - 5, vx + 5, vy + 5], fill=SKY, outline=STRONG)
        draw.ellipse([tx - 5, ty - 5, tx + 5, ty + 5], fill=ORANGE, outline=STRONG)
        lbl = f"TV={sweep[i]['tv_live_left']:.3f}"
        if 0.0 <= (ty - vy) <= 32.0:
            x_off = -48 if i == len(sweep) - 1 else -26
            draw.text((tx + x_off, min(ty, vy) - 24), lbl, fill=ORANGE, font=f_sm)
        else:
            draw.text((tx - 24, ty - 22), lbl, fill=ORANGE, font=f_sm)
    draw.text((612, 616), "Sky: V_norm", fill=SKY, font=f_sm)
    draw.text((712, 616), "Green: gamma(p)", fill=EMERALD, font=f_sm)
    draw.text((612, 634), f"Orange: live TV_L (exact {w1['tv_exact_stage']:.3f})", fill=ORANGE, font=f_sm)
    draw.text((612, 652), f"Rose dashed: Bohmian {bohm_ref:.3f}", fill=ROSE, font=f_sm)

    # Bottom-right: Gate W2 exact live-router Sorkin + live 0h summary.
    br_box = (948, 524, 1560, 924)
    draw.rectangle(br_box, fill=PANEL, outline=DIV, width=1)
    draw.text((968, 538), f"W2: Exact Router Sorkin (k_tick={w2['k_tick_exact']}) & Live 0h", fill=STRONG, font=f_hdr)
    raw_rows = w2["raw_by_p_bond"]
    y_row = 582
    draw.text((968, y_row), "p_bond", fill=MUTED, font=f_sm)
    draw.text((1036, y_row), "Exact |k3|", fill=MUTED, font=f_sm)
    draw.text((1128, y_row), "Series ctrl", fill=MUTED, font=f_sm)
    draw.text((1228, y_row), "Series ctrl |k3| (0..0.5)", fill=MUTED, font=f_sm)
    y_row += 22
    draw.line([(968, y_row), (1540, y_row)], fill=DIV, width=1)
    for r in raw_rows:
        y_row += 10
        draw.text((968, y_row), f"{r['p_bond']:.3f}", fill=FG, font=f_body)
        ek = float(r["exact_router_k3_abs_rel"])
        draw.text((1034, y_row), f"{ek:.4f}", fill=EMERALD if ek < 0.005 else ROSE, font=f_b14)
        sr = float(r["series_control_k3_rel"])
        draw.text((1128, y_row), f"{sr:.4f}", fill=ROSE if sr > 0.05 else MUTED, font=f_b14)
        _draw_hbar_row(draw, 1228, y_row + 3, 302, 13, min(1.0, sr / 0.5), ROSE if sr > 0.05 else MUTED)
        y_row += 26

    y_row += 14
    draw.line([(968, y_row), (1540, y_row)], fill=DIV, width=1)
    y_row += 12
    ws = w2["window_sweep_p1"]
    wc_wide = float(w2.get("max_k3_flux_complete_ge_75lam", ws["pm_60lam"]))
    draw.text(
        (968, y_row),
        f"Window p=1 (k=2048): +-60->{ws['pm_60lam']:.4f}  |  >=75 max={wc_wide:.4f}  |  chi2/dof={w2['live_abc_chi2_per_dof_p0985']:.2f}",
        fill=FG,
        font=f_sm,
    )
    y_row += 22
    max_id = max(int(r["raw_identity_k3_max"]) for r in raw_rows)
    draw.text(
        (968, y_row),
        f"Algebraic identity max={max_id}  |  Dense 0h ctrl rejected: {'ALL' if w1['dense_control_rejected_all_L'] else 'MISS'}",
        fill=MUTED,
        font=f_sm,
    )
    y_row += 34
    draw.text((968, y_row), "Live 0h Streaming Sparse3DChordStage Audit", fill=STRONG, font=f_b14)
    y_row += 22
    for sr in w1["sparsity_0h"]:
        ok_s, col_s = _badge(bool(sr["pass"]))
        draw.text(
            (968, y_row),
            f"L={sr['box_L']:3d}  cells={sr['n_cells']:6d}  c_H={sr['c_H']:.4f}  "
            f"core={sr['n_core_cells']}  peak={sr['py_peak_bytes'] / 1024.0:.1f} KiB",
            fill=FG,
            font=f_sm,
        )
        draw.text((1492, y_row), ok_s, fill=col_s, font=f_sm)
        y_row += 21

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")


def render_u7c_waveguide_cutoff_and_scorecard_png(out_path: Path, report: dict[str, Any]) -> None:
    """Render unclamped thick 3 l_P cutoff, far-field vs C99, 3D pore window, and W1-W6 scorecard."""
    w, h = 1600, 960
    img = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(img)

    f_title = _font(SANS_BOLD, 28)
    f_sub = _font(SANS_REG, 16)
    f_hdr = _font(SANS_BOLD, 17)
    f_body = _font(SANS_REG, 14)
    f_sm = _font(SANS_REG, 12)
    f_b14 = _font(SANS_BOLD, 14)

    w1 = report["w1"]
    w2 = report["w2"]
    w3 = report["w3"]
    w4 = report["w4"]
    w5 = report["w5"]
    w6 = report["w6"]
    b_txt, b_col = _badge(bool(report["all_passed"]))
    draw.text((40, 26), "Milestone U7c  |  Thick 3 l_P Waveguide Cutoff, 3D Pores & Formal Scorecard", fill=STRONG, font=f_title)
    wall_lam = float(w3["wall_thick_lp"]) * 0.25
    draw.text(
        (40, 62),
        (
            f"C99 2D TM_z Yee FDTD ({wall_lam:.2f} lam wall, unclamped)  |  "
            f"RMSE = {w3['rmse_vs_c99_unclamped']:.4f}  |  "
            f"Lean 4 = {w6['lean4']['theorem_count']} thm / {w6['lean4']['def_count']} def  |  "
            f"AST v3 = {w6['ast_v3_core_hits']}"
        ),
        fill=MUTED,
        font=f_sub,
    )
    draw.text((w - 165, 32), f"ALL U7c: {b_txt}", fill=b_col, font=f_hdr)

    tl = (40, 110, 786, 514)
    draw.rectangle(tl, fill=PANEL, outline=DIV, width=1)
    draw.text((60, 124), f"W3: Thick {w3['wall_thick_lp']} l_P Slit Cutoff T(a_eff / lambda)", fill=STRONG, font=f_hdr)
    draw.text((60, 148), "Near-exit unclamped C99 (funneling >1.0) vs Parseval UHP integer modal", fill=MUTED, font=f_sm)
    cut_rows = w3["cutoff_sweep"]
    xs = [float(r["a_eff_lam"]) for r in cut_rows]
    t_uhp = [float(r["t_uhp_modal"]) for r in cut_rows]
    t_c99 = [float(r["t_c99_raw"]) for r in cut_rows]
    mx_tl, my_tl = _draw_plot_frame(
        draw,
        (104, 192, 760, 464),
        0.2,
        2.15,
        0.0,
        1.18,
        [0.25, 0.5, 0.75, 1.0, 1.5, 2.0],
        [0.0, 0.25, 0.5, 0.75, 1.0],
        "effective slit width a_eff / lambda",
        "transmission T",
        f_sm,
        fmt_x="{:.2f}",
        fmt_y="{:.2f}",
    )
    _dashed(draw, (mx_tl(0.5), my_tl(0.0)), (mx_tl(0.5), my_tl(1.14)), ROSE, width=2)
    draw.text((mx_tl(0.22), my_tl(0.55)), "cutoff 0.50 lam", fill=ROSE, font=f_sm)
    pts_c99 = [(mx_tl(xs[i]), my_tl(t_c99[i])) for i in range(len(xs))]
    pts_uhp = [(mx_tl(xs[i]), my_tl(t_uhp[i])) for i in range(len(xs))]
    _polyline(draw, pts_c99, SKY, width=3, dashed=True)
    _polyline(draw, pts_uhp, ORANGE, width=3)
    for i in range(len(xs)):
        cx, cy = pts_c99[i]
        ux, uy = pts_uhp[i]
        draw.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=SKY, outline=STRONG)
        draw.ellipse([ux - 5, uy - 5, ux + 5, uy + 5], fill=ORANGE, outline=STRONG)
    draw.text((490, 200), "Orange: UHP Parseval modal", fill=ORANGE, font=f_sm)
    draw.text((490, 218), "Sky dashed: C99 Yee (raw)", fill=SKY, font=f_sm)

    tr = (814, 110, 1560, 514)
    draw.rectangle(tr, fill=PANEL, outline=DIV, width=1)
    ff = w3["farfield"]["double_0p75lam_d3p5"]
    draw.text((834, 124), f"W3: Thick {w3['wall_thick_lp']} l_P Double-Slit Far-Field vs C99 <S_x>", fill=STRONG, font=f_hdr)
    draw.text(
        (834, 148),
        (
            f"r(dbl)={ff['r_vs_c99_sx']:.4f}  |  "
            f"L1(1 lam)={w3['farfield']['single_1lam']['l1_err_uhp']:.3f} vs null {w3['farfield']['single_1lam']['l1_err_thin_null']:.3f}  |  "
            f"2x={w3['double_vs_single_area_ratio']:.4f}"
        ),
        fill=MUTED,
        font=f_sm,
    )
    yl = ff["y_lam"]
    c99_n = ff["c99_norm"]
    uhp_n = ff["uhp_norm"]
    mx_tr, my_tr = _draw_plot_frame(
        draw,
        (878, 192, 1534, 464),
        float(yl[0]),
        float(yl[-1]),
        0.0,
        1.10,
        [-8.0, -4.0, 0.0, 4.0, 8.0],
        [0.0, 0.5, 1.0],
        "detector position (lam)",
        "normalized flux",
        f_sm,
        fmt_x="{:.0f}",
        fmt_y="{:.1f}",
    )
    p_c = [(mx_tr(float(yl[i])), my_tr(float(c99_n[i]))) for i in range(len(yl))]
    p_u = [(mx_tr(float(yl[i])), my_tr(float(uhp_n[i]))) for i in range(len(yl))]
    _polyline(draw, p_c, SKY, width=3, dashed=True)
    _polyline(draw, p_u, ORANGE, width=2)
    draw.text((1300, 200), "Orange: UHP integer", fill=ORANGE, font=f_sm)
    draw.text((1300, 218), "Sky dashed: C99 <S_x>", fill=SKY, font=f_sm)

    bl = (40, 538, 860, 924)
    draw.rectangle(bl, fill=PANEL, outline=DIV, width=1)
    draw.text((60, 552), "W5: 3D Circular Pore Mode-Family Window (TE_11 vs TM_01)", fill=STRONG, font=f_hdr)
    draw.text(
        (60, 576),
        f"TE_11 cut={w5['te11_cut_lp']:.2f} l_P  |  TM_01 cut={w5['tm01_cut_lp']:.2f} l_P  |  1/D slope={w5['hwhm_loglog_slope']:.2f}",
        fill=MUTED,
        font=f_sm,
    )
    p_rows = w5["rows"]
    ds = [float(r["diam_lp"]) for r in p_rows]
    mx_pore, my_pore = _draw_plot_frame(
        draw,
        (104, 616, 575, 874),
        0.5,
        10.5,
        0.0,
        1.10,
        [1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0],
        [0.0, 0.25, 0.5, 0.75, 1.0],
        "pore diameter D (l_P)",
        "transmission T",
        f_sm,
        fmt_x="{:.0f}",
        fmt_y="{:.2f}",
    )
    _dashed(draw, (mx_pore(w5["te11_cut_lp"]), my_pore(0.0)), (mx_pore(w5["te11_cut_lp"]), my_pore(1.05)), SKY, width=1)
    _dashed(draw, (mx_pore(w5["tm01_cut_lp"]), my_pore(0.0)), (mx_pore(w5["tm01_cut_lp"]), my_pore(1.05)), VIOLET, width=1)
    te_pts = [(mx_pore(ds[i]), my_pore(float(p_rows[i]["t_te11"]))) for i in range(len(ds))]
    tm_pts = [(mx_pore(ds[i]), my_pore(float(p_rows[i]["t_tm01"]))) for i in range(len(ds))]
    _polyline(draw, te_pts, SKY, width=3)
    _polyline(draw, tm_pts, VIOLET, width=3, dashed=True)
    for i in range(len(ds)):
        ex, ey = te_pts[i]
        mx, my = tm_pts[i]
        draw.ellipse([ex - 4, ey - 4, ex + 4, ey + 4], fill=SKY, outline=STRONG)
        draw.ellipse([mx - 4, my - 4, mx + 4, my + 4], fill=VIOLET, outline=STRONG)
    # Place legend cleanly inside open lower-right area away from D=6/D=10 dots.
    draw.text((346, 818), "Sky solid: TE_11 proxy", fill=SKY, font=f_sm)
    draw.text((346, 838), "Violet dashed: TM_01", fill=VIOLET, font=f_sm)

    img_6 = np.asarray(w5["img_6lp_65x65"], dtype=np.float64)
    in_size = 220
    in_x0, in_y0 = 606, 636
    if img_6.shape == (65, 65):
        rgb = np.zeros((65, 65, 3), dtype=np.uint8)
        for iy in range(65):
            for ix in range(65):
                rgb[iy, ix] = _viridis_like(float(img_6[iy, ix]))
        hm = Image.fromarray(rgb, mode="RGB").resize((in_size, in_size), resample=Image.Resampling.NEAREST)
        img.paste(hm, (in_x0, in_y0))
    draw.rectangle([in_x0, in_y0, in_x0 + in_size, in_y0 + in_size], outline=DIV, width=1)
    by_d = {r["diam_lp"]: r for r in p_rows}
    _draw_centered(draw, in_x0 + 0.5 * in_size, in_y0 - 20, "D = 6 l_P  65x65 TE_11", STRONG, f_sm)
    _draw_centered(
        draw,
        in_x0 + 0.5 * in_size,
        in_y0 + in_size + 8,
        f"32-sec CV={by_d[6.0]['cv_32sector']:.4f}  |  occ={by_d[6.0]['n_occluded_chords']}",
        MUTED,
        f_sm,
    )

    br = (888, 538, 1560, 924)
    draw.rectangle(br, fill=PANEL, outline=DIV, width=1)
    draw.text((908, 552), "Milestone U7c Gate Scorecard (100% JSON-Driven)", fill=STRONG, font=f_hdr)
    max_raw_w2 = max(int(r["raw_identity_k3_max"]) for r in w2["raw_by_p_bond"])
    max_ek_w2 = max(float(r["exact_router_k3_abs_rel"]) for r in w2["raw_by_p_bond"])
    n_z3 = len(w6["z3"]["checks"])
    n_z3_ok = sum(1 for v in w6["z3"]["checks"].values() if v == "unsat")
    rows_sc = [
        ("W1", "Live Sparse3DChordStage Percolation", bool(w1["pass"]), f"TV={w1['sweep'][0]['tv_live_left']:.3f} diff={w1['streaming_parity_diff']}"),
        ("W2", "Exact Router 3-Slit Sorkin", bool(w2["pass"]), f"max|k3|={max_ek_w2:.4f} id={max_raw_w2}"),
        ("W3", f"Thick {w3['wall_thick_lp']} l_P Waveguide vs C99", bool(w3["pass"]), f"RMSE={w3['rmse_vs_c99_unclamped']:.3f} r={ff['r_vs_c99_sx']:.3f}"),
        ("W4", "BRICK_RIM Geo-Optics Vignetting", bool(w4["pass"]), f"thin={w4['thin_parity_max_diff']} leak={max(r['shadow_leak'] for r in w4['rows'])}"),
        ("W5", "3D Pore TE_11 / TM_01 Window", bool(w5["pass"]), f"2.6:{by_d[2.6]['t_te11']:.2f}/{by_d[2.6]['t_tm01']:.2f} CV32={by_d[6.0]['cv_32sector']:.3f}"),
        ("W6", "AST v3 + Lean 4 + Z3 + 80d mpmath", bool(w6["pass"]), f"L{w6['lean4']['theorem_count']} Z3 {n_z3_ok}/{n_z3}"),
    ]
    ys = 598
    draw.line([(908, ys), (1540, ys)], fill=DIV, width=1)
    for gid, label, ok, metric in rows_sc:
        ys += 10
        bt, bc = _badge(ok)
        draw.text((908, ys), gid, fill=SKY, font=f_b14)
        draw.text((946, ys), label, fill=FG, font=f_body)
        draw.text((1254, ys), metric, fill=MUTED, font=f_sm)
        draw.text((1492, ys), bt, fill=bc, font=f_b14)
        ys += 28
        draw.line([(908, ys), (1540, ys)], fill=DIV, width=1)

    ys += 16
    draw.text(
        (908, ys),
        f"Total suite runtime: {report['elapsed_s']:.2f} s  |  Offline 0-Wolfram / 0-np.fft / 0-.so retained",
        fill=MUTED,
        font=f_sm,
    )
    ys += 22
    draw.text(
        (908, ys),
        "W4 max lit (l_P): " + " -> ".join(f"{r['w_z_lp']}lP:{r['max_lit_lp']:.1f}" for r in w4["rows"]),
        fill=FG,
        font=f_sm,
    )
    ys += 22
    draw.text(
        (908, ys),
        f"W6 mpmath 80d err: TE11={w6['mpmath_80d']['te11_cut_err']:.1e}  exp={w6['mpmath_80d']['max_exp_neg_err']:.1e}  J0={w6['mpmath_80d']['max_j0_err']:.1e}",
        fill=MUTED,
        font=f_sm,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")

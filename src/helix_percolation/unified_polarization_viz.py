"""Pure-Pillow (PIL) publication visualizers for Milestone U7a (zero matplotlib, fully JSON-driven)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SANS_BOLD = [
    "/usr/share/fonts/abattis-cantarell-fonts/Cantarell-Bold.otf",
    "/usr/share/fonts/google-droid-sans-fonts/DroidSans-Bold.ttf",
]
SANS_REG = [
    "/usr/share/fonts/abattis-cantarell-fonts/Cantarell-Regular.otf",
    "/usr/share/fonts/google-droid-sans-fonts/DroidSans.ttf",
]

BG = (30, 34, 39)
PANEL = (37, 42, 49)
WELL = (24, 28, 33)
DIV = (46, 52, 61)
FG = (220, 228, 240)
STRONG = (241, 245, 249)
MUTED = (184, 196, 214)
SKY = (56, 189, 248)
ORANGE = (251, 146, 60)
EMERALD = (52, 211, 153)
VIOLET = (167, 139, 250)
ROSE = (244, 63, 94)


def _font(paths: list[str], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in paths:
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def _badge(ok: bool) -> tuple[str, tuple[int, int, int]]:
    return ("PASS", EMERALD) if ok else ("FAIL", ROSE)


def _draw_centered(draw: ImageDraw.ImageDraw, cx: float, y: float, text: str, fill: tuple[int, int, int], font: Any) -> None:
    tw = draw.textlength(text, font=font)
    draw.text((cx - 0.5 * tw, y), text, fill=fill, font=font)


def _dashed(
    draw: ImageDraw.ImageDraw,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: tuple[int, int, int],
    width: int = 2,
    dash: int = 7,
    gap: int = 5,
) -> None:
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    dist = math.hypot(dx, dy)
    if dist < 1.0:
        return
    ux, uy = dx / dist, dy / dist
    s = 0.0
    while s < dist:
        e = min(dist, s + dash)
        draw.line([(p0[0] + ux * s, p0[1] + uy * s), (p0[0] + ux * e, p0[1] + uy * e)], fill=color, width=width)
        s += dash + gap


def _polyline(
    draw: ImageDraw.ImageDraw,
    pts: list[tuple[float, float]],
    color: tuple[int, int, int],
    width: int = 2,
    dashed: bool = False,
) -> None:
    for i in range(len(pts) - 1):
        if dashed:
            _dashed(draw, pts[i], pts[i + 1], color, width=width, dash=6, gap=4)
        else:
            draw.line([pts[i], pts[i + 1]], fill=color, width=width)


def render_u7a_eraser_3col_and_malus_png(out_path: Path, report: dict[str, Any]) -> None:
    """Render locked raw-count 3-column Quantum Eraser + Malus/QWP/3-Polarizer/Sorkin figure."""
    w, h = 1800, 1080
    img = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(img)
    ft = _font(SANS_BOLD, 28)
    fs = _font(SANS_REG, 16)
    fh = _font(SANS_BOLD, 18)
    fb = _font(SANS_REG, 14)
    fm = _font(SANS_REG, 13)

    p1 = report["p1"]
    p2 = report["p2"]
    p3 = report["p3"]

    draw.text((32, 18), "Milestone U7a — Spin-1 Quantum Eraser (Locked Raw Counts), Malus Law & Vector Sorkin k3 = 0", fill=STRONG, font=ft)
    draw.text(
        (32, 54),
        f"Rule #0 (1-in = 1-out, 0 deleted, 0 peak rescaling)  |  {p2['area_ratio_ww']:.3f}x equal-slit area  |  RS1 1D/3D  |  3D comp. diff = {p2['raw_comp_diff_3d_128x128']}  |  Raw vector k3 = {p3['raw_k3_total_max']}",
        fill=MUTED,
        font=fs,
    )

    x_arr = np.asarray(p2["x_ctrs"], dtype=np.float64)
    roi = np.abs(x_arr) <= 100.0
    xr = x_arr[roi]
    q_hh = np.asarray(p2["q_hh_plot"], dtype=np.float64)[roi]
    q_ww = np.asarray(p2["q_ww_plot"], dtype=np.float64)[roi]
    q_pl = np.asarray(p2["q_plus_plot"], dtype=np.float64)[roi]
    q_mn = np.asarray(p2["q_minus_plot"], dtype=np.float64)[roi]
    q_rc = np.asarray(p2["q_recomb_plot"], dtype=np.float64)[roi]

    y_max_raw = float(max(np.max(q_hh), np.max(q_ww), np.max(q_pl), np.max(q_mn), np.max(q_rc))) * 1.18
    y_step = 20 if y_max_raw <= 140 else 25
    y_top_tick = int(math.ceil(y_max_raw / y_step) * y_step)

    col_w = 562
    gap = 25
    y0_t, y1_t = 94, 540
    n_tot_p = p2["n_plot_total"]
    cols_spec = [
        (
            "1. Which-Way Marked (L = H, R = V)",
            f"N = {n_tot_p:,} ({p2['area_ratio_ww']:.3f}x) | V = {p2['v_whichway_hv']:.3f} | TV_KS = {p2['tv_ks_whichway_200k']:.5f}",
            [(q_ww, ORANGE, False, "H/V marked sum (0 cross term)")],
        ),
        (
            "2. PBS +45 deg & -45 deg Eraser Ports",
            f"N+ = {p2['n_plus_plot']:,}, N- = {p2['n_minus_plot']:,} | V+ = {p2['v_eraser_plus45']:.3f}, V- = {p2['v_eraser_minus45']:.3f}",
            [
                (q_pl, SKY, False, "+45 deg (bright center)"),
                (q_mn, VIOLET, False, "-45 deg (dark center)"),
            ],
        ),
        (
            "3. Recombined PBS vs Unmarked (H, H)",
            f"PBS sum raw diff = {p2['raw_comp_diff_1d']} | Unmarked V = {p2['v_unmarked_hh']:.3f}",
            [
                (q_hh, SKY, False, f"Unmarked (H, H) N = {n_tot_p:,}"),
                (q_rc, ORANGE, True, f"PBS +45 + -45 (N = {n_tot_p:,})"),
            ],
        ),
    ]

    for ci, (title, sub, series) in enumerate(cols_spec):
        bx0 = 32 + ci * (col_w + gap)
        bx1 = bx0 + col_w
        draw.rounded_rectangle([bx0, y0_t, bx1, y1_t], radius=10, fill=PANEL, outline=DIV, width=2)
        draw.text((bx0 + 18, y0_t + 12), title, fill=SKY, font=fh)
        draw.text((bx0 + 18, y0_t + 38), sub, fill=MUTED, font=fm)
        px0, py0, px1, py1 = bx0 + 54, y0_t + 76, bx1 - 18, y1_t - 50
        draw.rectangle([px0, py0, px1, py1], fill=WELL, outline=DIV, width=1)
        if ci == 0:
            draw.text((bx0 + 18, py0 - 19), "Photons", fill=MUTED, font=fm)
        for yt in range(0, y_top_tick + 1, y_step):
            yy = py1 - (yt / float(y_top_tick)) * (py1 - py0)
            draw.line([(px0, yy), (px1, yy)], fill=DIV, width=1)
            draw.text((px0 - 38, yy - 7), str(yt), fill=MUTED, font=fm)
        for xt in (-100, -50, 0, 50, 100):
            xx = px0 + ((xt + 100.0) / 200.0) * (px1 - px0)
            draw.line([(xx, py0), (xx, py1)], fill=DIV, width=1)
            _draw_centered(draw, xx, py1 + 7, str(xt), MUTED, fm)
        draw.text((px1 - 148, py1 + 26), "Screen x (lambda)", fill=MUTED, font=fm)
        for arr_s, col_s, is_d, _ in series:
            pts = [
                (px0 + ((float(xv) + 100.0) / 200.0) * (px1 - px0), py1 - (float(yv) / float(y_top_tick)) * (py1 - py0))
                for xv, yv in zip(xr, arr_s, strict=True)
            ]
            _polyline(draw, pts, col_s, width=2 if is_d else 3, dashed=is_d)
        ly = py0 + 8
        for _, col_s, is_d, lbl in series:
            if is_d:
                _dashed(draw, (px0 + 10, ly + 8), (px0 + 34, ly + 8), col_s, width=2, dash=5, gap=3)
            else:
                draw.line([(px0 + 10, ly + 8), (px0 + 34, ly + 8)], fill=col_s, width=3)
            draw.text((px0 + 42, ly), lbl, fill=FG, font=fm)
            ly += 19

    # Bottom-Left: Malus cos^2(theta) across 0..360 deg + 16-tick QWP + 32-tick HWP
    mx0, my0, mx1, my1 = 32, 566, 980, 1046
    draw.rounded_rectangle([mx0, my0, mx1, my1], radius=10, fill=PANEL, outline=DIV, width=2)
    draw.text((mx0 + 20, my0 + 14), f"A. {p1['n_angles']}-Angle Pythagorean Malus Law (R^2 = {p1['r2_malus']:.6f}) & Waveplates", fill=SKY, font=fh)
    draw.text(
        (mx0 + 20, my0 + 40),
        f"Exact rational diff = {p1['max_rational_diff']} | 16-tick QWP imb = {p1['qwp_max_raw_imbalance']} | 32-tick HWP +45 port = {p1['hwp_extinct_raw_plus']}",
        fill=MUTED,
        font=fm,
    )
    qx0, qy0, qx1, qy1 = mx0 + 62, my0 + 76, mx1 - 24, my1 - 56
    draw.rectangle([qx0, qy0, qx1, qy1], fill=WELL, outline=DIV, width=1)
    draw.text((mx0 + 18, qy0 - 19), "T(theta)", fill=MUTED, font=fm)
    y_lim_m = 1.28
    for yt in (0.0, 0.25, 0.5, 0.75, 1.0):
        yy = qy1 - (yt / y_lim_m) * (qy1 - qy0)
        draw.line([(qx0, yy), (qx1, yy)], fill=DIV, width=1)
        draw.text((qx0 - 42, yy - 7), f"{yt:.2f}", fill=MUTED, font=fm)
    for xt in (0, 45, 90, 135, 180, 225, 270, 315, 360):
        xx = qx0 + (xt / 360.0) * (qx1 - qx0)
        draw.line([(xx, qy0), (xx, qy1)], fill=DIV, width=1)
        _draw_centered(draw, xx, qy1 + 8, str(xt), MUTED, fm)
    draw.text((qx1 - 165, qy1 + 29), "Analyzer angle (deg)", fill=MUTED, font=fm)

    angs_c = np.linspace(0.0, 360.0, 361)
    pts_c = [(qx0 + (float(a) / 360.0) * (qx1 - qx0), qy1 - ((math.cos(math.radians(a)) ** 2) / y_lim_m) * (qy1 - qy0)) for a in angs_c]
    _polyline(draw, pts_c, ORANGE, width=2, dashed=True)
    pts_qwp = [
        (qx0 + (float(a) / 360.0) * (qx1 - qx0), qy1 - (float(f) / y_lim_m) * (qy1 - qy0))
        for a, f in zip(p1["angles_deg"], p1["qwp_plus_frac"], strict=True)
    ]
    _polyline(draw, pts_qwp, EMERALD, width=3)
    for a, f in zip(p1["angles_deg"], p1["routed_frac"], strict=True):
        xx = qx0 + (float(a) / 360.0) * (qx1 - qx0)
        yy = qy1 - (float(f) / y_lim_m) * (qy1 - qy0)
        draw.ellipse([xx - 5, yy - 5, xx + 5, yy + 5], fill=SKY, outline=STRONG, width=1)
    xh = qx0 + (45.0 / 360.0) * (qx1 - qx0)
    draw.rectangle([xh - 6, qy1 - 6, xh + 6, qy1 + 6], fill=ROSE, outline=STRONG, width=1)
    draw.text((qx0 + 16, qy0 + 10), f"Sky dots = PBS routed H ({p1['n_tx'] // 1000}k)  |  Orange dash = cos^2", fill=FG, font=fm)
    draw.text((qx0 + 16, qy0 + 28), "Green = 16-tick QWP (50:50)  |  Red square = 32-tick HWP (0)", fill=FG, font=fm)

    # Bottom-Right: Dynamic JSON-Driven 3-Polarizer & Vector 3-Slit Sorkin Ledger Table
    tx0, ty0, tx1, ty1 = 1006, 566, 1768, 1046
    draw.rounded_rectangle([tx0, ty0, tx1, ty1], radius=10, fill=PANEL, outline=DIV, width=2)
    draw.text((tx0 + 20, ty0 + 14), "B. 3-Polarizer Paradox & Vector 3-Slit Sorkin Ledger", fill=SKY, font=fh)
    draw.text((tx0 + 20, ty0 + 40), "All badges & counts computed live from Rule #0 array-bound ledgers", fill=MUTED, font=fm)
    yy = ty0 + 82
    draw.text((tx0 + 24, yy), "Check / Configuration", fill=MUTED, font=_font(SANS_BOLD, 14))
    draw.text((tx0 + 382, yy), "Measured Value", fill=MUTED, font=_font(SANS_BOLD, 14))
    draw.text((tx0 + 648, yy), "Status", fill=MUTED, font=_font(SANS_BOLD, 14))
    draw.line([(tx0 + 20, yy + 22), (tx1 - 20, yy + 22)], fill=DIV, width=1)
    yy += 36
    c_card = p1["cardinal_counts"]
    rows = [
        (f"H -> V crossed polarizers ({p1['n_tx'] // 1000}k)", f"{p1['three_pol_hv_detected']:,} det ({p1['n_tx'] - p1['three_pol_hv_detected']:,} blk)", p1["three_pol_hv_detected"] == 0),
        ("H -> +45 -> V chained Jones tensor", f"{p1['three_pol_hdv_detected']:,} det ({p1['three_pol_hdv_blocked_pol1'] // 1000}k+{p1['three_pol_hdv_blocked_pol2'] // 1000}k blk)", p1["three_pol_hdv_detected"] == p1["n_tx"] // 4 and p1["pol1_tensor_vs_fresh_diff"] == 0),
        ("PBS 0/90/180/270/360 cardinal", f"{c_card['0deg'] // 1000}k/{c_card['90deg']}/{c_card['180deg'] // 1000}k/{c_card['270deg']}/{c_card['360deg'] // 1000}k", p1["max_rational_diff"] == 0),
        (f"16-tick QWP split ({p1['n_angles']} angles)", f"max count imb = {p1['qwp_max_count_imbalance']}", p1["qwp_max_count_imbalance"] == 0),
        ("32-tick HWP on +45 -> -45 port", f"{p1['hwp_routed_minus']:,} / {p1['n_tx']:,}", p1["hwp_extinct_raw_plus"] == 0),
        ("1D/3D Eraser cross diff (H vs V)", f"{p2['raw_ww_cross_diff_1d']} / {p2['raw_ww_cross_diff_3d_128x128']} bit-exact", p2["raw_ww_cross_diff_1d"] == 0 and p2["raw_ww_cross_diff_3d_128x128"] == 0),
        ("Off-bin x=0 port -45 (1D / 3D)", f"{p2['center_exact_x0_minus_raw']} / {p2['center_3d_exact_x0_minus_raw']} (bins: {p2['center_pair_minus_counts'][0]}/{p2['center_pair_minus_counts'][1]})", p2["center_exact_x0_minus_raw"] == 0 and p2["center_3d_exact_x0_minus_raw"] == 0),
        ("3-Slit H / +45 / RCP raw k3 (tot)", f"{p3['raw_k3_total_max']} ({p3['digits_peak_abc']}-digit exact)", p3["raw_k3_total_max"] == 0),
        ("3-Slit raw k3 (3,2) & L1 flux norm", f"{p3['raw_k3_tilted_3_2_max']} (L1={p3['kappa3_total_flux_l1_norm']:.5f})", p3["raw_k3_tilted_3_2_max"] == 0 and p3["kappa3_total_flux_l1_norm"] < 0.005),
    ]
    for lbl, val, ok_r in rows:
        st_txt, st_col = _badge(bool(ok_r))
        draw.text((tx0 + 24, yy), lbl, fill=FG, font=fb)
        draw.text((tx0 + 382, yy), val, fill=STRONG, font=fb)
        draw.text((tx0 + 648, yy), st_txt, fill=st_col, font=_font(SANS_BOLD, 14))
        yy += 38

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def render_u7a_hom_and_bell_png(out_path: Path, report: dict[str, Any]) -> None:
    """Render 2x2 HOM Dip, Coupled Two-Arm Bell Architecture, CHSH Controls & Dynamic Scorecard."""
    w, h = 1800, 1040
    img = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(img)
    ft = _font(SANS_BOLD, 28)
    fs = _font(SANS_REG, 16)
    fh = _font(SANS_BOLD, 18)
    fb = _font(SANS_REG, 14)
    fm = _font(SANS_REG, 13)

    p1 = report["p1"]
    p2 = report["p2"]
    p3 = report["p3"]
    p4 = report["p4"]
    p5 = report["p5"]
    p6 = report["p6"]
    z3_ok_cnt = sum(1 for v in p6["z3"]["checks"].values() if v == "unsat")
    z3_tot_cnt = len(p6["z3"]["checks"])

    draw.text((32, 18), f"Milestone U7a — Two-Photon HOM Dip, Coupled Bell/CHSH ({p5['s_exact_num']}/{p5['s_exact_den']}) & Lean 4 / Z3 Verification", fill=STRONG, font=ft)
    draw.text(
        (32, 54),
        f"1 Pair In = 1 Pair Out (eta = {p5['eta_detection'] * 100:.1f}%, 0 deleted)  |  Coupled O(M_A+M_B) Gram diff = {p5['gram_vs_dense_4d_max_diff']}  |  {p6['lean4']['theorem_count']} Lean theorems, {z3_ok_cnt}/{z3_tot_cnt} Z3 UNSAT",
        fill=MUTED,
        font=fs,
    )

    # Panel A (Top Left): Broadband Chord-Delay HOM Dip & Polarization Sweep
    ax0, ay0, ax1, ay1 = 32, 96, 886, 540
    draw.rounded_rectangle([ax0, ay0, ax1, ay1], radius=10, fill=PANEL, outline=DIV, width=2)
    draw.text((ax0 + 20, ay0 + 14), f"A. Two-Photon HOM: Chord Delay & Pol. ({p4['n_pairs_per_point'] // 1000}k Pairs/Pt)", fill=SKY, font=fh)
    draw.text(
        (ax0 + 20, ay0 + 40),
        f"Boson(0) = {p4['pol_boson_0deg']:.4f} | Fermion LL/RR = {p4['fermion_identical_raw_ll']}/{p4['fermion_identical_raw_rr']} | Mismatch B = {p4['boson_mismatch_coinc']:.3f}",
        fill=MUTED,
        font=fm,
    )
    px0, py0, px1, py1 = ax0 + 58, ay0 + 78, ax0 + 432, ay1 - 54
    draw.rectangle([px0, py0, px1, py1], fill=WELL, outline=DIV, width=1)
    draw.text((ax0 + 12, py0 - 18), "P_coinc", fill=MUTED, font=fm)
    for yt in (0.0, 0.25, 0.5, 0.75, 1.0):
        yy = py1 - yt * (py1 - py0)
        draw.line([(px0, yy), (px1, yy)], fill=DIV, width=1)
        draw.text((px0 - 40, yy - 7), f"{yt:.2f}", fill=MUTED, font=fm)
    for dt in (-4, -2, 0, 2, 4):
        xx = px0 + ((dt + 4.0) / 8.0) * (px1 - px0)
        draw.line([(xx, py0), (xx, py1)], fill=DIV, width=1)
        _draw_centered(draw, xx, py1 + 8, str(dt), MUTED, fm)
    _draw_centered(draw, 0.5 * (px0 + px1), py1 + 28, "Chord path delay dz (lambda_0)", MUTED, fm)
    d_pts_b = [
        (px0 + ((float(d) + 4.0) / 8.0) * (px1 - px0), py1 - float(v) * (py1 - py0))
        for d, v in zip(p4["delays_lam0"], p4["delay_boson"], strict=True)
    ]
    d_pts_f = [
        (px0 + ((float(d) + 4.0) / 8.0) * (px1 - px0), py1 - float(v) * (py1 - py0))
        for d, v in zip(p4["delays_lam0"], p4["delay_fermion"], strict=True)
    ]
    _dashed(draw, (px0, py1 - 0.5 * (py1 - py0)), (px1, py1 - 0.5 * (py1 - py0)), MUTED, width=1, dash=5, gap=4)
    _polyline(draw, d_pts_f, ORANGE, width=3)
    _polyline(draw, d_pts_b, SKY, width=3)
    # Two short stacked top-left lines — completely clear of the rising Fermion peak at dz = 0.
    draw.text((px0 + 10, py0 + 8), "Orange = Fermion", fill=ORANGE, font=fm)
    draw.text((px0 + 10, py0 + 26), "Sky = Boson", fill=SKY, font=fm)

    # Right sub-plot: Polarization angle [0..90 deg]
    rx0, ry0, rx1, ry1 = ax0 + 464, ay0 + 78, ax1 - 24, ay1 - 54
    draw.rectangle([rx0, ry0, rx1, ry1], fill=WELL, outline=DIV, width=1)
    for yt in (0.0, 0.25, 0.5, 0.75, 1.0):
        yy = ry1 - yt * (ry1 - ry0)
        draw.line([(rx0, yy), (rx1, yy)], fill=DIV, width=1)
    for at in (0, 30, 60, 90):
        xx = rx0 + (at / 90.0) * (rx1 - rx0)
        draw.line([(xx, ry0), (xx, ry1)], fill=DIV, width=1)
        _draw_centered(draw, xx, ry1 + 8, str(at), MUTED, fm)
    _draw_centered(draw, 0.5 * (rx0 + rx1), ry1 + 28, "Pol. mismatch (deg)", MUTED, fm)
    p_pts_b = [
        (rx0 + (float(a) / 90.0) * (rx1 - rx0), ry1 - float(v) * (ry1 - ry0))
        for a, v in zip(p4["pol_angles_deg"], p4["pol_boson"], strict=True)
    ]
    p_pts_f = [
        (rx0 + (float(a) / 90.0) * (rx1 - rx0), ry1 - float(v) * (ry1 - ry0))
        for a, v in zip(p4["pol_angles_deg"], p4["pol_fermion"], strict=True)
    ]
    _dashed(draw, (rx0, ry1 - 0.5 * (ry1 - ry0)), (rx1, ry1 - 0.5 * (ry1 - ry0)), MUTED, width=1, dash=5, gap=4)
    _polyline(draw, p_pts_f, ORANGE, width=3)
    _polyline(draw, p_pts_b, SKY, width=3)
    for (xb, yb), (xf, yf) in zip(p_pts_b, p_pts_f, strict=True):
        draw.ellipse([xb - 4, yb - 4, xb + 4, yb + 4], fill=SKY, outline=STRONG, width=1)
        draw.ellipse([xf - 4, yf - 4, xf + 4, yf + 4], fill=ORANGE, outline=STRONG, width=1)
    draw.text((rx1 - 150, ry0 + 10), "Dash = Dist. (0.500)", fill=FG, font=fm)

    # Panel B (Top Right): Coupled O(M_A + M_B) Two-Arm Bell Architecture & Exact No-Signaling
    bx0, by0, bx1, by1 = 914, 96, 1768, 540
    draw.rounded_rectangle([bx0, by0, bx1, by1], radius=10, fill=PANEL, outline=DIV, width=2)
    draw.text((bx0 + 20, by0 + 14), "B. Coupled O(M_A + M_B) Gram Root & No-Signaling", fill=SKY, font=fh)
    draw.text(
        (bx0 + 20, by0 + 40),
        f"Arm basis = {p5['arm_state_bytes']:,} B vs 4D = {p5['dense_pair_bytes']:,} B ({p5['memory_reduction_x']:.1f}x) | 4D diff = {p5['gram_vs_dense_4d_max_diff']}",
        fill=MUTED,
        font=fm,
    )
    src_box = [bx0 + 318, by0 + 76, bx0 + 536, by0 + 140]
    a_box = [bx0 + 40, by0 + 168, bx0 + 300, by0 + 248]
    b_box = [bx0 + 554, by0 + 168, bx0 + 814, by0 + 248]
    draw.rounded_rectangle(src_box, radius=8, fill=WELL, outline=ORANGE, width=2)
    draw.text((src_box[0] + 18, src_box[1] + 12), "Entangled Root |Phi+>", fill=ORANGE, font=_font(SANS_BOLD, 14))
    draw.text((src_box[0] + 18, src_box[1] + 34), f"{p5['total_pairs']:,} conserved pairs", fill=FG, font=fm)

    draw.rounded_rectangle(a_box, radius=8, fill=WELL, outline=SKY, width=2)
    draw.text((a_box[0] + 16, a_box[1] + 12), f"Alice Arm ({p5['arm_a_bins']} bins, 160 lam)", fill=SKY, font=_font(SANS_BOLD, 14))
    draw.text((a_box[0] + 16, a_box[1] + 34), "a0 = (1,0), a1 = (1,1)", fill=FG, font=fm)
    draw.text((a_box[0] + 16, a_box[1] + 53), f"NS diff = {p5['alice_ns_diff']} (tilted ok={p5['tilted_ns_raw_exact_ok']})", fill=EMERALD if p5["tilted_ns_raw_exact_ok"] else ROSE, font=fm)

    draw.rounded_rectangle(b_box, radius=8, fill=WELL, outline=SKY, width=2)
    draw.text((b_box[0] + 16, b_box[1] + 12), f"Bob Arm ({p5['arm_b_bins']} bins, 220 lam)", fill=SKY, font=_font(SANS_BOLD, 14))
    draw.text((b_box[0] + 16, b_box[1] + 34), "b0 = (12,5), b1 = (12,-5)", fill=FG, font=fm)
    draw.text((b_box[0] + 16, b_box[1] + 53), f"NS diff = {p5['bob_ns_diff']} | spatial ok={p5['spatial_ns_ok']}", fill=EMERALD if p5["spatial_ns_ok"] else ROSE, font=fm)

    draw.line([(src_box[0], src_box[1] + 32), (a_box[2], a_box[1] + 18)], fill=ORANGE, width=3)
    draw.line([(src_box[2], src_box[1] + 32), (b_box[0], b_box[1] + 18)], fill=ORANGE, width=3)

    ly = by0 + 276
    draw.text((bx0 + 44, ly), "Setting Pair (a, b)", fill=MUTED, font=_font(SANS_BOLD, 14))
    draw.text((bx0 + 280, ly), "Exact Rational E", fill=MUTED, font=_font(SANS_BOLD, 14))
    draw.text((bx0 + 485, ly), f"Routed E ({p5['n_pairs_per_setting'] // 1000}k pairs)", fill=MUTED, font=_font(SANS_BOLD, 14))
    draw.text((bx0 + 700, ly), "eta", fill=MUTED, font=_font(SANS_BOLD, 14))
    draw.line([(bx0 + 40, ly + 22), (bx1 - 40, ly + 22)], fill=DIV, width=1)
    ly += 30
    labels_ab = ["(a0, b0)  [+]", "(a0, b1)  [+]", "(a1, b0)  [+]", "(a1, b1)  [-]"]
    for lbl, rnum, rval in zip(labels_ab, p5["exact_corrs_num_over_169"], p5["routed_corrs"], strict=True):
        draw.text((bx0 + 44, ly), lbl, fill=FG, font=fb)
        draw.text((bx0 + 280, ly), f"{rnum:+d} / {p5['s_exact_den']}", fill=STRONG, font=fb)
        draw.text((bx0 + 485, ly), f"{rval:+.5f}", fill=STRONG, font=fb)
        draw.text((bx0 + 700, ly), f"{p5['eta_detection'] * 100:.1f}%", fill=EMERALD, font=_font(SANS_BOLD, 14))
        ly += 31

    # Panel C (Bottom Left): CHSH Bell Violation vs Real Pearle LHV Post-Selection
    cx0, cy0, cx1, cy1 = 32, 566, 886, 1010
    draw.rounded_rectangle([cx0, cy0, cx1, cy1], radius=10, fill=PANEL, outline=DIV, width=2)
    draw.text((cx0 + 20, cy0 + 14), "C. Bell / CHSH Comparison & Pearle LHV Loophole Guard", fill=SKY, font=fh)
    draw.text(
        (cx0 + 20, cy0 + 40),
        f"Exact {p5['s_exact_num']}/{p5['s_exact_den']} = {p5['s_exact']:.5f} vs Tsirelson {p5['s_tsirelson']:.5f} | Pearle tau={p5['loophole_mock_tau']:.2f} (eta={p5['loophole_mock_eta']:.2f})",
        fill=MUTED,
        font=fm,
    )
    qx0, qy0, qx1, qy1 = cx0 + 225, cy0 + 80, cx1 - 36, cy1 - 62
    x_max_c = 4.15
    draw.rectangle([qx0, qy0, qx1, qy1], fill=WELL, outline=DIV, width=1)
    for xt, xlbl in ((0.0, "0"), (1.0, "1"), (1.41, "1.41"), (2.0, "2"), (2.8284, "2.83"), (4.0, "4")):
        xx = qx0 + (xt / x_max_c) * (qx1 - qx0)
        draw.line([(xx, qy0), (xx, qy1)], fill=DIV, width=1)
        _draw_centered(draw, xx, qy1 + 6, xlbl, MUTED, fm)
    xlhv = qx0 + (2.0 / x_max_c) * (qx1 - qx0)
    xts = qx0 + (p5["s_tsirelson"] / x_max_c) * (qx1 - qx0)
    _dashed(draw, (xlhv, qy0), (xlhv, qy1), ORANGE, width=2, dash=6, gap=4)
    _dashed(draw, (xts, qy0), (xts, qy1), EMERALD, width=2, dash=6, gap=4)
    _draw_centered(draw, xlhv, qy1 + 24, "LHV = 2.0", ORANGE, fm)
    _draw_centered(draw, xts, qy1 + 24, "2*sqrt(2)", EMERALD, fm)
    _draw_centered(draw, 0.5 * (qx0 + qx1), qy1 + 42, "CHSH |S|", MUTED, fm)

    bars = [
        (f"Joint |Phi+> (eta={p5['eta_detection']:.1f})", p5["s_routed"], SKY),
        ("Local LHV max (eta=1.0)", p5["s_local_lhv_max"], MUTED),
        ("Local Spinor (eta=1.0)", p5["s_local_spinor"], VIOLET),
        (f"Pearle LHV (eta={p5['loophole_mock_eta']:.2f} REJ)", p5["loophole_mock_s_post"], ROSE),
    ]
    by = qy0 + 22
    for lbl, val, col in bars:
        draw.text((cx0 + 22, by + 10), lbl, fill=FG, font=fb)
        bw = (float(val) / x_max_c) * (qx1 - qx0)
        draw.rounded_rectangle([qx0, by, qx0 + bw, by + 36], radius=4, fill=col)
        draw.text((qx0 + bw + 8, by + 9), f"{val:.4f}", fill=STRONG, font=_font(SANS_BOLD, 14))
        by += 70

    # Panel D (Bottom Right): Fully JSON-Driven Gate & Formal Proof Scorecard
    dx0, dy0, dx1, dy1 = 914, 566, 1768, 1010
    draw.rounded_rectangle([dx0, dy0, dx1, dy1], radius=10, fill=PANEL, outline=DIV, width=2)
    draw.text((dx0 + 20, dy0 + 14), "D. Milestone U7a Gate & Formal Proof Scorecard", fill=SKY, font=fh)
    draw.text(
        (dx0 + 20, dy0 + 40),
        f"Lean 4.35.0: {p6['lean4']['theorem_count']} thm, {p6['lean4']['axiom_count']} bad axioms ({p6['lean4']['elapsed_s']:.2f} s)  |  Wall: {report['elapsed_s']:.2f} s",
        fill=MUTED,
        font=fm,
    )
    yy = dy0 + 84
    draw.text((dx0 + 24, yy), "Gate", fill=MUTED, font=_font(SANS_BOLD, 14))
    draw.text((dx0 + 298, yy), "Key Measured Result", fill=MUTED, font=_font(SANS_BOLD, 14))
    draw.text((dx0 + 752, yy), "Status", fill=MUTED, font=_font(SANS_BOLD, 14))
    draw.line([(dx0 + 20, yy + 22), (dx1 - 20, yy + 22)], fill=DIV, width=1)
    yy += 34
    srows = [
        ("P1 Malus, QWP, HWP & 3-Pol", f"R^2={p1['r2_malus']:.6f}, QWP={p1['qwp_max_count_imbalance']}, 3p={p1['three_pol_hdv_detected']:,}", p1["pass"]),
        ("P2 RS1 1D & 3D Eraser", f"V+={p2['v_eraser_plus45']:.3f}, V-={p2['v_eraser_minus45']:.3f}, diff={p2['raw_comp_diff_1d']}/{p2['raw_comp_diff_3d_128x128']}", p2["pass"]),
        ("P3 Vector 3-Slit Sorkin", f"k3={p3['raw_k3_total_max']}/{p3['raw_k3_tilted_3_2_max']}, L1={p3['kappa3_total_flux_l1_norm']:.5f}", p3["pass"]),
        ("P4 Two-Photon HOM Dip", f"B(0)={p4['delay_0_boson']:.3f}, F(0)={p4['pol_fermion_0deg']:.3f}, LL={p4['fermion_identical_raw_ll']}", p4["pass"]),
        ("P5 Coupled Bell / CHSH", f"S={p5['s_routed']:.4f}, 4D={p5['gram_vs_dense_4d_max_diff']}, rej={p5['loophole_mock_caught']}", p5["pass"]),
        ("P6 Lean 4 + Z3 + 80d Ref", f"{p6['lean4']['theorem_count']} thm, {z3_ok_cnt}/{z3_tot_cnt} UNSAT, gap={p6['mpmath_80d']['tsirelson_gap_478_169']:.1e}", p6["pass"]),
        ("AST v2 Core Purity", f"hits={p6['ast_v2_core_hits']} in unified_spin1_core.py", p6["ast_v2_pass"]),
    ]
    for gate_lbl, meas, ok_r in srows:
        st_txt, st_col = _badge(bool(ok_r))
        draw.text((dx0 + 24, yy), gate_lbl, fill=FG, font=fb)
        draw.text((dx0 + 298, yy), meas, fill=STRONG, font=fb)
        draw.text((dx0 + 752, yy), st_txt, fill=st_col, font=_font(SANS_BOLD, 14))
        yy += 45

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)

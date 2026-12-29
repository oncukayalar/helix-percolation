"""Pure-Pillow (PIL) publication visualizers for Milestone U7b (zero matplotlib, JSON-driven)."""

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


def _draw_centered(
    draw: ImageDraw.ImageDraw,
    cx: float,
    y: float,
    text: str,
    fill: tuple[int, int, int],
    font: Any,
) -> None:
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


def _draw_plot_frame(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    x_ticks: list[float],
    y_ticks: list[float],
    x_label: str,
    y_label: str,
    font: Any,
    fmt_x: str = "{:.0f}",
    fmt_y: str = "{:.0f}",
) -> tuple[Any, Any]:
    x0, y0, x1, y1 = box
    draw.rectangle(box, fill=WELL, outline=DIV, width=1)

    def mx(xv: float) -> float:
        return x0 + (xv - x_min) / max(1e-18, x_max - x_min) * (x1 - x0)

    def my(yv: float) -> float:
        return y1 - (yv - y_min) / max(1e-18, y_max - y_min) * (y1 - y0)

    for yt in y_ticks:
        py = my(yt)
        draw.line([(x0, py), (x1, py)], fill=DIV, width=1)
        lab = fmt_y.format(yt)
        tw = draw.textlength(lab, font=font)
        draw.text((x0 - tw - 7, py - 7), lab, fill=MUTED, font=font)
    for xt in x_ticks:
        px = mx(xt)
        draw.line([(px, y0), (px, y1)], fill=DIV, width=1)
        _draw_centered(draw, px, y1 + 5, fmt_x.format(xt), MUTED, font)
    _draw_centered(draw, 0.5 * (x0 + x1), y1 + 22, x_label, MUTED, font)
    draw.text((x0, y0 - 19), y_label, fill=MUTED, font=font)
    return mx, my


def _heat_color(t: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    if t < 0.35:
        u = t / 0.35
        return (int(18 + 20 * u), int(24 + 80 * u), int(36 + 150 * u))
    if t < 0.72:
        u = (t - 0.35) / 0.37
        return (int(38 + 18 * u), int(104 + 85 * u), int(186 + 62 * u))
    u = (t - 0.72) / 0.28
    return (int(56 + 195 * u), int(189 - 43 * u), int(248 - 188 * u))


def render_u7b_cow_3col_and_activity_png(out_path: Path, report: dict[str, Any]) -> None:
    """Render locked raw-count 3-col COW double-slit + 1/r activity + phase + 3D focus/ring."""
    w, h = 1800, 1080
    img = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(img)
    ft = _font(SANS_BOLD, 28)
    fs = _font(SANS_REG, 15)
    fh = _font(SANS_BOLD, 17)
    fb = _font(SANS_REG, 14)
    fm = _font(SANS_REG, 12)

    g1 = report["g1"]
    g4 = report["g4"]
    g5 = report["g5"]
    u20 = g5["runs"]["unfilled_20pct"]
    d0 = g5["runs"]["dense_0pct"]
    slit_a, slit_c = g4["cow_slit_pair_lp"]
    etas = g4["etas"]
    eta_lo, eta_hi = int(min(etas)), int(max(etas))

    draw.text(
        (32, 18),
        "Milestone U7b — COW Double-Slit (Locked Raw Counts), Stationary CSR 1/r & 3D Focus/Ring",
        fill=STRONG,
        font=ft,
    )
    draw.text(
        (32, 54),
        (
            f"Rule #0 (1-in = 1-out, 0 deleted, 0 peak rescaling)  |  "
            f"Area {g4['area_ratio_both_vs_single']:.3f}x  |  "
            f"CSR vs Dense diff = {g1['csr_vs_dense_max_diff']}  |  "
            f"Curved 3-slit raw k3 = {g4['curved_3slit_raw_k3_max']}  |  "
            f"Focus {u20['focus_peak_over_open']:.1f}x / Ring1 {u20['ring1_peak_over_open']:.2f}x"
        ),
        fill=MUTED,
        font=fs,
    )

    # Top row: 3 locked raw-count COW columns
    x_arr = np.asarray(g4["scr_rel_lam"], dtype=np.float64)
    qa = np.asarray(g4["q_a_eta0"], dtype=np.float64)
    qb = np.asarray(g4["q_b_eta0"], dtype=np.float64)
    qab0 = np.asarray(g4["q_ab_eta0"], dtype=np.float64)
    qab4 = np.asarray(g4["q_ab_eta4"], dtype=np.float64)
    x_lo, x_hi = float(np.min(x_arr)), float(np.max(x_arr))
    x_ticks = [float(x) for x in np.linspace(x_lo, x_hi, 5)]
    y_max = float(max(np.max(qa), np.max(qb), np.max(qab0), np.max(qab4))) * 1.18
    y_step = max(10.0, math.ceil(y_max / 40.0) * 10.0)
    y_top = math.ceil(y_max / y_step) * y_step
    y_ticks = [y_step * k for k in range(int(y_top // y_step) + 1)]

    cols = [
        (f"1. Slit A Open (b = {slit_a:.0f} l_P)", f"Area = {int(np.sum(qa)):,} photons", qa, None, SKY),
        (f"2. Slit C Open (b = {slit_c:.0f} l_P)", f"Area = {int(np.sum(qb)):,} photons", qb, None, VIOLET),
        (
            f"3. Both Slits (eta = {eta_lo} vs eta = {eta_hi})",
            f"Area = {int(np.sum(qab0)):,} ({g4['area_ratio_both_vs_single']:.3f}x)",
            qab0,
            qab4,
            EMERALD,
        ),
    ]
    cw = 564
    gap = 22
    top_y = 92
    ch = 445
    for idx, (title, sub, curve1, curve2, col1) in enumerate(cols):
        px = 32 + idx * (cw + gap)
        draw.rectangle([px, top_y, px + cw, top_y + ch], fill=PANEL, outline=DIV, width=1)
        draw.text((px + 18, top_y + 12), title, fill=STRONG, font=fh)
        draw.text((px + 18, top_y + 36), sub, fill=MUTED, font=fb)
        pbox = (px + 54, top_y + 84, px + cw - 20, top_y + ch - 46)
        mx, my = _draw_plot_frame(
            draw, pbox, x_lo, x_hi, 0.0, y_top, x_ticks, y_ticks,
            "Screen offset x - x_mid (wavelengths)", "Photons / bin", fm,
        )
        pts1 = [(mx(float(xv)), my(float(yv))) for xv, yv in zip(x_arr, curve1, strict=True)]
        _polyline(draw, pts1, col1, width=3)
        if curve2 is not None:
            pts2 = [(mx(float(xv)), my(float(yv))) for xv, yv in zip(x_arr, curve2, strict=True)]
            _polyline(draw, pts2, ORANGE, width=3, dashed=True)
            draw.text(
                (pbox[0] + 10, pbox[1] + 8),
                f"Solid: flat (eta={eta_lo})   Dashed: gravity (eta={eta_hi})",
                fill=FG,
                font=fm,
            )
        else:
            draw.text((pbox[0] + 10, pbox[1] + 8), "Single-slit diffraction envelope", fill=FG, font=fm)

    # Bottom row: 3 panels
    by = 560
    bh = 486
    # Bottom-left: G1 Stationary Robin 1/r activity log-log
    b1 = (32, by, 32 + cw, by + bh)
    draw.rectangle(b1, fill=PANEL, outline=DIV, width=1)
    ok_g1, col_g1 = _badge(bool(g1["pass"]))
    draw.text((b1[0] + 18, b1[1] + 12), "Stationary Robin 1/r Activity (Sparse CSR)", fill=STRONG, font=fh)
    draw.text((b1[2] - 72, b1[1] + 13), ok_g1, fill=col_g1, font=fh)
    drift_pct = float(g1["t_stationarity"]["max_rel_drift_700_860"]) * 100.0
    draw.text(
        (b1[0] + 18, b1[1] + 36),
        f"Cone={g1['cone_leak_t18']}   Core={g1['core_leak']}   Shell={g1['shell_node_count']}   Drift(700->860)={drift_pct:.2f}%",
        fill=MUTED,
        font=fb,
    )
    pbox1 = (b1[0] + 62, b1[1] + 88, b1[2] - 24, b1[3] - 78)
    mx1, my1 = _draw_plot_frame(
        draw, pbox1, math.log10(2.8), math.log10(16.0), -0.85, 0.05,
        [math.log10(3.0), math.log10(6.0), math.log10(10.0), math.log10(15.0)],
        [-0.8, -0.6, -0.4, -0.2, 0.0],
        "log10 radius r (l_P)", "log10 A(r)/A(3)", fm, fmt_x="{:.2f}", fmt_y="{:.1f}",
    )
    ref_pts = [(mx1(math.log10(r)), my1(-math.log10(r / 3.0))) for r in range(3, 16)]
    _polyline(draw, ref_pts, MUTED, width=2, dashed=True)
    draw.text((pbox1[0] + 12, pbox1[3] - 24), "Dashed: exact 1/r (m = -1.00)", fill=MUTED, font=fm)
    pcols = [SKY, EMERALD, ORANGE]
    ly = b1[3] - 38
    for i, prof in enumerate(g1["profiles"]):
        pts = [
            (mx1(math.log10(float(r))), my1(math.log10(max(1e-6, float(v)))))
            for r, v in zip(prof["radii"], prof["activity_norm"], strict=True)
        ]
        _polyline(draw, pts, pcols[i], width=3)
        for pt in pts[::2]:
            draw.ellipse([pt[0] - 3, pt[1] - 3, pt[0] + 3, pt[1] + 3], fill=pcols[i])
        unfill = int(round((1.0 - prof["keep_prob"]) * 100))
        draw.text(
            (b1[0] + 18 + i * 180, ly),
            f"{unfill}% empty: m={prof['slope']:.3f}",
            fill=pcols[i],
            font=fm,
        )

    # Bottom-mid: G4 COW phase shift (dynamic 0.5-rad clean ticks!)
    b2 = (32 + cw + gap, by, 32 + 2 * cw + gap, by + bh)
    draw.rectangle(b2, fill=PANEL, outline=DIV, width=1)
    ok_g4, col_g4 = _badge(bool(g4["pass"]))
    draw.text((b2[0] + 18, b2[1] + 12), "COW Phase Shift & Curved 3-Slit Sorkin", fill=STRONG, font=fh)
    draw.text((b2[2] - 72, b2[1] + 13), ok_g4, fill=col_g4, font=fh)
    draw.text(
        (b2[0] + 18, b2[1] + 36),
        f"R2 = {g4['r2_cow_linear']:.5f}   Span = {g4['phase_span_rad']:.2f} rad   Min V = {g4['min_visibility']:.3f}",
        fill=MUTED,
        font=fb,
    )
    phis = g4["phases_rad"]
    p_lo = math.floor((min(0.0, min(phis)) - 0.15) * 2.0) / 2.0
    p_hi = math.ceil((max(0.0, max(phis)) + 0.15) * 2.0) / 2.0
    if p_hi - p_lo < 1.0:
        p_hi = p_lo + 1.0
    n_st = max(2, round((p_hi - p_lo) / 0.5))
    yt2 = [round(p_lo + 0.5 * k, 1) for k in range(n_st + 1)]
    pbox2 = (b2[0] + 62, b2[1] + 88, b2[2] - 24, b2[3] - 78)
    mx2, my2 = _draw_plot_frame(
        draw, pbox2, eta_lo - 0.2, eta_hi + 0.2, p_lo, p_hi,
        [float(e) for e in etas], yt2,
        "Gravity coupling multiplier eta", "Phase shift delta-phi (rad)", fm,
        fmt_x="{:.0f}", fmt_y="{:.1f}",
    )
    sl_c, ic_c = np.polyfit(np.asarray(etas, dtype=np.float64), np.asarray(phis, dtype=np.float64), 1)
    _polyline(
        draw,
        [(mx2(float(eta_lo)), my2(float(sl_c * eta_lo + ic_c))), (mx2(float(eta_hi)), my2(float(sl_c * eta_hi + ic_c)))],
        MUTED,
        width=2,
        dashed=True,
    )
    pts_c = [(mx2(float(e)), my2(float(p))) for e, p in zip(etas, phis, strict=True)]
    _polyline(draw, pts_c, SKY, width=3)
    for pt in pts_c:
        draw.ellipse([pt[0] - 5, pt[1] - 5, pt[0] + 5, pt[1] + 5], fill=ORANGE)
    draw.text(
        (b2[0] + 18, b2[3] - 38),
        f"Curved 3-slit (eta={eta_hi}): raw k3 = {g4['curved_3slit_raw_k3_max']}   ledger |k3| = {g4['curved_3slit_ledger_k3']:.5f}",
        fill=col_g4,
        font=fb,
    )

    # Bottom-right: G5 3D On-Axis Gravitational Focus & 1st Bessel Ring
    b3 = (32 + 2 * (cw + gap), by, 32 + 3 * cw + 2 * gap, by + bh)
    draw.rectangle(b3, fill=PANEL, outline=DIV, width=1)
    ok_g5, col_g5 = _badge(bool(g5["pass"]))
    draw.text((b3[0] + 18, b3[1] + 12), "3D Gravitational Focus & 1st Bessel Ring", fill=STRONG, font=fh)
    draw.text((b3[2] - 72, b3[1] + 13), ok_g5, fill=col_g5, font=fh)
    draw.text(
        (b3[0] + 18, b3[1] + 36),
        f"r1={u20['ring1_r_lp']:.0f} l_P ({u20['ring1_peak_over_open']:.2f}x)  CV20={u20['cv_8sector']:.3f}  CV0={d0['cv_8sector']:.3f}",
        fill=MUTED,
        font=fb,
    )
    rb = g5["r_bins_lp"]
    ro = g5["radial_open"]
    re20 = u20["radial_profile"]
    re0 = d0["radial_profile"]
    # Plot full focus curve up to rmax (focus peak cleanly visible).
    rmax = max(max(ro), max(re20), max(re0)) * 1.12
    yst = max(200.0, math.ceil(rmax / 800.0) * 200.0)
    yt3 = [yst * k for k in range(int(math.ceil(rmax / yst)) + 1)]
    pbox3 = (b3[0] + 62, b3[1] + 88, b3[2] - 208, b3[3] - 78)
    mx3, my3 = _draw_plot_frame(
        draw, pbox3, 0.0, 62.0, 0.0, yt3[-1], [0.0, 16.0, 32.0, 48.0, 62.0], yt3,
        "Radius r (l_P)", "Mean photons / px", fm,
    )
    _polyline(draw, [(mx3(float(r)), my3(float(v))) for r, v in zip(rb, ro, strict=True)], MUTED, width=2, dashed=True)
    _polyline(draw, [(mx3(float(r)), my3(float(v))) for r, v in zip(rb, re0, strict=True)], SKY, width=3)
    _polyline(draw, [(mx3(float(r)), my3(float(v))) for r, v in zip(rb, re20, strict=True)], ORANGE, width=3)
    # Mark interior Ring1 peak directly on the radial plot.
    if u20["ring1_is_interior_peak"]:
        rx_p = mx3(float(u20["ring1_r_lp"]))
        r_idx_p = rb.index(u20["ring1_r_lp"]) if u20["ring1_r_lp"] in rb else 0
        ry_p = my3(float(re20[r_idx_p]))
        draw.ellipse([rx_p - 4, ry_p - 4, rx_p + 4, ry_p + 4], fill=EMERALD)
    q_img = np.asarray(u20["img_65x65"], dtype=np.float64)
    q_norm = np.sqrt(np.clip(q_img / max(1.0, float(np.max(q_img))), 0.0, 1.0))
    ts = 168
    th_img = Image.new("RGB", (65, 65))
    pxs = th_img.load()
    for iy in range(65):
        for ix in range(65):
            pxs[ix, iy] = _heat_color(float(q_norm[iy, ix]))
    th_big = th_img.resize((ts, ts), Image.Resampling.NEAREST)
    tx0 = b3[2] - ts - 22
    ty0 = b3[1] + 106
    img.paste(th_big, (tx0, ty0))
    draw.rectangle([tx0 - 1, ty0 - 1, tx0 + ts, ty0 + ts], outline=DIV, width=1)
    _draw_centered(draw, tx0 + 0.5 * ts, ty0 + ts + 8, "20% unfilled (gr_mode=3, sqrt)", MUTED, fm)
    draw.text(
        (b3[0] + 18, b3[3] - 38),
        f"Dashed: flat   Blue: 0%   Orange: 20%   Focus={u20['focus_peak_over_open']:.1f}x",
        fill=FG,
        font=fm,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def render_u7b_lensing_and_shapiro_png(out_path: Path, report: dict[str, Any]) -> None:
    """Render 2x2 lensing, broadband HOM Shapiro, architecture/L-over-6, and G1-G6 scorecard."""
    w, h = 1800, 1080
    img = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(img)
    ft = _font(SANS_BOLD, 28)
    fs = _font(SANS_REG, 15)
    fh = _font(SANS_BOLD, 18)
    fb = _font(SANS_REG, 14)
    fm = _font(SANS_REG, 13)

    g1 = report["g1"]
    g2 = report["g2"]
    g3 = report["g3"]
    g4 = report["g4"]
    g5 = report["g5"]
    g6 = report["g6"]
    u20 = g5["runs"]["unfilled_20pct"]

    draw.text(
        (32, 18),
        "Milestone U7b — Emergent 2x Lensing, Broadband HOM Shapiro Delay & G1-G6 Scorecard",
        fill=STRONG,
        font=ft,
    )
    draw.text(
        (32, 54),
        (
            f"Zero prescribed 1/r, 1/b, or ln(b)  |  "
            f"2x/1x lensing mean = {float(np.mean(g2['ratio_2x_over_1x'])):.3f}x  |  "
            f"Shapiro 2x/1x = {float(np.mean(g3['ratio_2x_over_1x'])):.3f}x  |  "
            f"Lean 4 theorems = {g6['lean4']['theorem_count']}"
        ),
        fill=MUTED,
        font=fs,
    )

    pw = 856
    ph = 468
    gap = 24
    x_l = 32
    x_r = 32 + pw + gap
    y_t = 92
    y_b = y_t + ph + gap

    # Panel 1: G2 2x Deflection
    p1 = (x_l, y_t, x_l + pw, y_t + ph)
    draw.rectangle(p1, fill=PANEL, outline=DIV, width=1)
    ok2, col2 = _badge(bool(g2["pass"]))
    unfill_g2 = int(round(g2["unfilled_fraction"] * 100))
    draw.text((p1[0] + 20, p1[1] + 14), f"G2 · 2x Deflection ({unfill_g2}% Unfilled Stationary CSR)", fill=STRONG, font=fh)
    draw.text((p1[2] - 74, p1[1] + 14), ok2, fill=col2, font=fh)
    draw.text(
        (p1[0] + 20, p1[1] + 40),
        f"R2 vs eikonal = {g2['r2_vs_finite_eikonal']:.4f}   Clock vs Ruler = {g2['clock_ruler_rel_diff_max'] * 100:.2f}%   4-seed={g2['seed_ensemble_pass']}",
        fill=MUTED,
        font=fb,
    )
    bs2 = [float(b) for b in g2["b_lp"]]
    d_max2 = max(max(g2["dx_2x_lam"]), max(g2["dx_eikonal_fit_lam"])) * 1.18
    ys2 = max(0.5, math.ceil(d_max2 / 2.0) * 0.5)
    yt2 = [round(ys2 * k, 2) for k in range(int(math.ceil(d_max2 / ys2)) + 1)]
    b1 = (p1[0] + 68, p1[1] + 92, p1[2] - 28, p1[3] - 72)
    mx1, my1 = _draw_plot_frame(
        draw, b1, min(bs2) - 1.5, max(bs2) + 1.5, 0.0, yt2[-1], bs2, yt2,
        "Impact parameter b (l_P)", "Deflection toward core (wavelengths)", fm, fmt_y="{:.1f}",
    )
    _polyline(draw, [(mx1(b), my1(float(v))) for b, v in zip(bs2, g2["dx_eikonal_fit_lam"], strict=True)], MUTED, width=2, dashed=True)
    _polyline(draw, [(mx1(b), my1(float(v))) for b, v in zip(bs2, g2["dx_clock_lam"], strict=True)], SKY, width=3)
    _polyline(draw, [(mx1(b), my1(float(v))) for b, v in zip(bs2, g2["dx_ruler_lam"], strict=True)], EMERALD, width=3, dashed=True)
    pts_2x = [(mx1(b), my1(float(v))) for b, v in zip(bs2, g2["dx_2x_lam"], strict=True)]
    _polyline(draw, pts_2x, ORANGE, width=3)
    for pt in pts_2x:
        draw.ellipse([pt[0] - 4, pt[1] - 4, pt[0] + 4, pt[1] + 4], fill=ORANGE)
    draw.text((p1[0] + 22, p1[3] - 34), "Blue: 1x clock   Green dashed: 1x ruler   Orange: 2x tensor   Gray: eikonal fit", fill=FG, font=fm)

    # Panel 2: G3 Broadband HOM Shapiro Delay (all 4 modes!)
    p2 = (x_r, y_t, x_r + pw, y_t + ph)
    draw.rectangle(p2, fill=PANEL, outline=DIV, width=1)
    ok3, col3 = _badge(bool(g3["pass"]))
    kpairs = int(g3["n_pairs_per_point"]) // 1000
    draw.text((p2[0] + 20, p2[1] + 14), f"G3 · Broadband HOM Shapiro Delay ({kpairs}k pairs/pt)", fill=STRONG, font=fh)
    draw.text((p2[2] - 74, p2[1] + 14), ok3, fill=col3, font=fh)
    draw.text(
        (p2[0] + 20, p2[1] + 40),
        f"R2 vs arsinh = {g3['r2_vs_arsinh']:.5f}   Native clk vs rul = {g3['clock_ruler_rel_diff_max'] * 100:.2f}%   Clamped={g3['clamped_vertex_count']}",
        fill=MUTED,
        font=fb,
    )
    bs3 = [float(b) for b in g3["b_lp"]]
    dm3 = max(max(g3["dz_2x_lam0"]), max(g3["dz_arsinh_fit_lam0"])) * 1.22
    ys3 = max(0.25, math.ceil(dm3 / 1.0) * 0.25)
    yt3 = [round(ys3 * k, 2) for k in range(int(math.ceil(dm3 / ys3)) + 1)]
    b2 = (p2[0] + 68, p2[1] + 92, p2[2] - 28, p2[3] - 72)
    mx2, my2 = _draw_plot_frame(
        draw, b2, min(bs3) - 1.0, max(bs3) + 1.5, -0.05, yt3[-1], bs3, yt3,
        "Impact parameter b (l_P)", "HOM dip shift delta-z (lam0)", fm, fmt_y="{:.2f}",
    )
    _polyline(draw, [(mx2(b), my2(float(v))) for b, v in zip(bs3, g3["dz_arsinh_fit_lam0"], strict=True)], MUTED, width=2, dashed=True)
    _polyline(draw, [(mx2(b), my2(float(v))) for b, v in zip(bs3, g3["dz_flat_lam0"], strict=True)], VIOLET, width=2)
    _polyline(draw, [(mx2(b), my2(float(v))) for b, v in zip(bs3, g3["dz_clock_lam0"], strict=True)], SKY, width=3)
    _polyline(draw, [(mx2(b), my2(float(v))) for b, v in zip(bs3, g3["dz_1x_lam0"], strict=True)], EMERALD, width=3, dashed=True)
    pts_s2 = [(mx2(b), my2(float(v))) for b, v in zip(bs3, g3["dz_2x_lam0"], strict=True)]
    _polyline(draw, pts_s2, ORANGE, width=3)
    for pt in pts_s2:
        draw.ellipse([pt[0] - 4, pt[1] - 4, pt[0] + 4, pt[1] + 4], fill=ORANGE)
    draw.text((p2[0] + 22, p2[3] - 34), "Violet: flat   Blue: 1x clock   Green: 1x ruler   Orange: 2x   Gray: arsinh(Z/b)", fill=FG, font=fm)

    # Panel 3: Architecture Diagram & Full-Suite Holographic L/6 Sparsity Table
    p3 = (x_l, y_b, x_l + pw, y_b + ph)
    draw.rectangle(p3, fill=PANEL, outline=DIV, width=1)
    draw.text((p3[0] + 20, p3[1] + 14), "Sparse-CSR Robin Architecture & Full-Suite L/6 Audit", fill=STRONG, font=fh)
    unfills = "/".join(f"{int(round((1.0 - p['keep_prob']) * 100))}%" for p in g1["profiles"])
    boxes = [
        (p3[0] + 24, p3[1] + 58, 240, 108, f"1. {g1['shell_node_count']}-Node Hollow Shell", f"Core (0,0,0) absent from CSR\nRobin + 15/16 stationary walk\n{unfills} empty space"),
        (p3[0] + 306, p3[1] + 58, 240, 108, "2. 2D Keyed Integrator", "Zero 3D patch arrays\nz-col sum + [1,2,1] // 16\n-> scaled (dtick_q, dr_fp)"),
        (p3[0] + 588, p3[1] + 58, 244, 108, "3. 2-Hop Chord Optics", "Rule #0 closed ledgers\nRS1 + HELIX-256 phase\n1x clk | 1x rul | 2x tensor"),
    ]
    for bx, by0, bw0, bh0, t_b, body_b in boxes:
        draw.rectangle([bx, by0, bx + bw0, by0 + bh0], fill=WELL, outline=DIV, width=2)
        draw.text((bx + 12, by0 + 11), t_b, fill=SKY, font=fb)
        draw.text((bx + 12, by0 + 37), body_b, fill=FG, font=fm)
    for ax in (p3[0] + 264, p3[0] + 546):
        draw.line([(ax, p3[1] + 112), (ax + 40, p3[1] + 112)], fill=ORANGE, width=3)
        draw.polygon([(ax + 42, p3[1] + 112), (ax + 31, p3[1] + 105), (ax + 31, p3[1] + 119)], fill=ORANGE)

    ty = p3[1] + 188
    draw.text((p3[0] + 24, ty), "Holographic L/6 Occupancy Cap (Every G1-G5 Configuration, Zero 3D Patches)", fill=STRONG, font=fb)
    ty += 26
    headers = ["Config", "L (l_P)", "Active Cells", "Cap 6 L^2", "6 / L", "c_H"]
    col_x = [p3[0] + 24, p3[0] + 185, p3[0] + 275, p3[0] + 420, p3[0] + 565, p3[0] + 700]
    for cx, hd in zip(col_x, headers, strict=True):
        draw.text((cx, ty), hd, fill=MUTED, font=fm)
    ty += 22
    draw.line([(p3[0] + 24, ty), (p3[2] - 24, ty)], fill=DIV, width=1)
    for row in g1["sparsity_audit"]:
        ty += 8
        vals = [
            f"{row['config']}",
            f"{row['L_lp']}",
            f"{row['active_3d_cells']:,}",
            f"{row['cap_6L2']:,}",
            f"{row['bound_6_over_L']:.5f}",
            f"{row['c_H']:.4f}",
        ]
        for cx, v in zip(col_x, vals, strict=True):
            draw.text((cx, ty), v, fill=FG, font=fm)
        ty += 22
        draw.line([(p3[0] + 24, ty), (p3[2] - 24, ty)], fill=DIV, width=1)
    draw.text(
        (p3[0] + 24, p3[3] - 42),
        "Zero prescribed 1/r, 1/b, or ln(b)  |  Zero Wolfram/cloud  |  Pure Pillow rendering",
        fill=MUTED,
        font=fm,
    )

    # Panel 4: G1-G6 Gate Scorecard
    p4 = (x_r, y_b, x_r + pw, y_b + ph)
    draw.rectangle(p4, fill=PANEL, outline=DIV, width=1)
    ok_all, col_all = _badge(bool(report["all_passed"]))
    draw.text((p4[0] + 20, p4[1] + 14), "Milestone U7b Gate Scorecard (G1-G6)", fill=STRONG, font=fh)
    draw.text((p4[2] - 74, p4[1] + 14), ok_all, fill=col_all, font=fh)
    rows = [
        ("G1", "Stationary CSR 1/r & Parity", f"diff={g1['csr_vs_dense_max_diff']}, drift={g1['t_stationarity']['max_rel_drift_700_860']*100:.2f}%", bool(g1["pass"])),
        ("G2", "2x Lensing (4-seed)", f"mean={float(np.mean(g2['ratio_2x_over_1x'])):.3f}x, R2={g2['r2_vs_finite_eikonal']:.4f}", bool(g2["pass"])),
        ("G3", "Broadband HOM Shapiro", f"mean={float(np.mean(g3['ratio_2x_over_1x'])):.3f}x, R2={g3['r2_vs_arsinh']:.4f}", bool(g3["pass"])),
        ("G4", "COW Double-Slit & k3", f"span={g4['phase_span_rad']:.2f} rad, raw k3={g4['curved_3slit_raw_k3_max']}", bool(g4["pass"])),
        ("G5", "3D Focus & 1st Bessel Ring", f"r1={u20['ring1_r_lp']:.0f} ({u20['ring1_peak_over_open']:.2f}x), CV={u20['cv_8sector']:.3f}", bool(g5["pass"])),
        ("G6", "Lean 4 / Z3 / 80d / AST", f"{g6['lean4']['theorem_count']} thm, Z3={g6['z3']['pass']}, 80d={g6['mpmath_80d']['pass']}, AST={g6['ast_v3_core_hits']}", bool(g6["pass"])),
    ]
    ry = p4[1] + 68
    for gid, label, metric, ok_r in rows:
        btxt, bcol = _badge(ok_r)
        draw.rectangle([p4[0] + 20, ry, p4[2] - 20, ry + 52], fill=WELL, outline=DIV, width=1)
        draw.text((p4[0] + 36, ry + 16), gid, fill=STRONG, font=fh)
        draw.text((p4[0] + 86, ry + 17), label, fill=FG, font=fb)
        draw.text((p4[0] + 350, ry + 17), metric, fill=MUTED, font=fb)
        draw.text((p4[2] - 92, ry + 16), btxt, fill=bcol, font=fh)
        ry += 62

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)

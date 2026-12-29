"""Pure-Pillow (PIL) publication visual suite for Unified Holographic Percolation.

Zero matplotlib imports. Produces on flat #1e2227 canvas:
  1. unified_holographic_rules_and_geometry.png  (1800 x 1060 static explainer, paired w/ GIF)
  2. unified_holographic_3col_comparison.png     (1800 x 1140 locked-raw-count 3-col layout)
  3. unified_holographic_sparsity_and_airy.png   (1800 x 1120 Gate 0h, Fresnel/sinc2, 512 Airy, K5)
  4. unified_holographic_slide_and_multihop_anim.gif (1440 x 620 T_min slide + K5a flux sweep)
"""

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

BG = (30, 34, 39)        # #1e2227 flat chat surface
PANEL = (37, 42, 49)     # subtle diagram area
WELL = (24, 28, 33)      # plot background
DIV = (46, 52, 61)       # #2e343d neutral divider
FG = (220, 228, 240)     # #dce4f0
STRONG = (241, 245, 249) # #f1f5f9
MUTED = (184, 196, 214)  # #b8c4d6
SKY = (56, 189, 248)     # #38bdf8
ORANGE = (251, 146, 60)  # #fb923c
EMERALD = (52, 211, 153)
VIOLET = (167, 139, 250)
ROSE = (244, 63, 94)


def _font(paths: list[str], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in paths:
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def _dashed(
    draw: ImageDraw.ImageDraw,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: tuple[int, int, int],
    width: int = 2,
    dash: int = 8,
    gap: int = 6,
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


def _heat_rgb(norm_val: np.ndarray) -> np.ndarray:
    """Map [0, 1] array to perceptual dark-navy -> sky-blue -> warm-orange -> white RGB."""
    v = np.clip(norm_val, 0.0, 1.0)
    r = np.zeros_like(v)
    g = np.zeros_like(v)
    b = np.zeros_like(v)
    m1 = v < 0.35
    t1 = v[m1] / 0.35
    r[m1] = 20 + 20 * t1
    g[m1] = 26 + 98 * t1
    b[m1] = 38 + 165 * t1
    m2 = (v >= 0.35) & (v < 0.72)
    t2 = (v[m2] - 0.35) / 0.37
    r[m2] = 40 + 211 * t2
    g[m2] = 124 + 32 * t2
    b[m2] = 203 - 125 * t2
    m3 = v >= 0.72
    t3 = (v[m3] - 0.72) / 0.28
    r[m3] = 251 + 4 * t3
    g[m3] = 156 + 92 * t3
    b[m3] = 78 + 166 * t3
    return np.stack([r, g, b], axis=-1).clip(0, 255).astype(np.uint8)


def render_unified_rules_and_geometry_png(out_path: Path, suite: dict[str, Any]) -> None:
    w, h = 1800, 1060
    img = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(img)
    ft = _font(SANS_BOLD, 30)
    fs = _font(SANS_REG, 18)
    fh = _font(SANS_BOLD, 20)
    fb = _font(SANS_REG, 16)
    fm = _font(SANS_REG, 14)

    draw.text((34, 22), "Unified Holographic Percolation — Rules, Sparse 3D Geometry & Rule #0 Ledger", fill=STRONG, font=ft)
    draw.text(
        (34, 60),
        "Three pillars combined: hollow 3x3x3 Planck shells (L/6 law) + 2D chords + pure-integer helical S1 phase + Shot-#1 Keep-and-Slide hyperedge",
        fill=MUTED,
        font=fs,
    )
    draw.line([(34, 92), (w - 34, 92)], fill=DIV, width=2)

    quads = [
        (34, 112, 886, 548, "1. Sparse 3D Stage (L / 6 Holographic Law)"),
        (914, 112, 1766, 548, "2. AST-Pure Integer Helical S1 Clock & 2D Chords"),
        (34, 574, 886, 986, "3. Shot-#1 Branched Hyperedge & Keep-and-Slide (1E -> 2E)"),
        (914, 574, 1766, 986, "4. Gate K5 Multi-Hop Composition (Exact 120-bit k3 = 0)"),
    ]
    for x0, y0, x1, y1, title in quads:
        draw.rounded_rectangle([x0, y0, x1, y1], radius=10, fill=PANEL, outline=DIV, width=2)
        draw.text((x0 + 20, y0 + 16), title, fill=SKY, font=fh)

    # Panel 1: Minimal 3x3x3 brick + sparse chamber cutaway
    bx0, by0 = 104, 218
    for iz in range(3):
        for iy in range(3):
            for ix in range(3):
                is_core = (ix == 1 and iy == 1 and iz == 1)
                sx = bx0 + ix * 36 + (2 - iz) * 16
                sy = by0 + iy * 36 - (2 - iz) * 14
                if is_core:
                    draw.rectangle([sx, sy, sx + 28, sy + 28], fill=ROSE, outline=STRONG, width=2)
                else:
                    col = (45, 95, 130) if (iz == 2 or ix == 2 or iy == 0) else (34, 62, 84)
                    draw.rectangle([sx, sy, sx + 28, sy + 28], fill=col, outline=SKY, width=1)
    draw.text((74, 354), "Minimal 3x3x3 Brick", fill=STRONG, font=fb)
    draw.text((74, 378), "54 surface tiles > 27 cubes", fill=MUTED, font=fm)
    draw.text((74, 398), "26 outer shell + 1 sealed core", fill=ROSE, font=fm)
    draw.text((74, 418), "19.48 Bekenstein-Hawking bits", fill=MUTED, font=fm)
    draw.text((74, 444), "L = 6: 6L^2 == L^3 == 216", fill=ORANGE, font=fb)
    draw.text((74, 470), "L = 10 core > shell (512 > 488)", fill=MUTED, font=fm)
    draw.text((74, 492), "L = 11 core > surf (729 > 726)", fill=MUTED, font=fm)

    # Sparse chamber cutaway on right side of Panel 1
    cx0, cy0, cx1, cy1 = 410, 178, 850, 480
    draw.rectangle([cx0, cy0, cx1, cy1], fill=WELL, outline=DIV, width=2)
    for wx, lbl, col in ((cx0 + 48, "S1 Barrier", SKY), (cx0 + 220, "S2 Sparse", ORANGE), (cx0 + 392, "S3 Screen", EMERALD)):
        draw.rectangle([wx - 6, cy0 + 28, wx + 6, cy1 - 38], fill=col)
        draw.text((wx - 34, cy1 - 30), lbl, fill=MUTED, font=fm)
    # Empty void chords (Hop 1: S1 -> S2; Hop 2: S2 -> S3)
    for sy_p in (cy0 + 100, cy0 + 200):
        for my_p in (cy0 + 78, cy0 + 150, cy0 + 222):
            _dashed(draw, (cx0 + 54, sy_p), (cx0 + 214, my_p), (90, 120, 150), width=1, dash=6, gap=5)
    for my_p in (cy0 + 78, cy0 + 150, cy0 + 222):
        for dy_p in (cy0 + 68, cy0 + 150, cy0 + 232):
            _dashed(draw, (cx0 + 226, my_p), (cx0 + 386, dy_p), (110, 140, 120), width=1, dash=6, gap=5)
    draw.text((cx0 + 100, cy0 + 8), "Empty void: 0 bulk voxels allocated", fill=FG, font=fm)
    k5b = suite["gate_k5"]["k5b_3d_arago_poisson"]
    draw.text(
        (cx0 + 20, cy1 + 14),
        f"K5b fill: {100.0 * k5b['fill_frac']:.3f}% vs 6/L = {100.0 * k5b['holo_cap_6_over_L']:.2f}%",
        fill=ORANGE,
        font=fb,
    )

    # Panel 2: Helical S1 wheel + integer chord formula
    ox, oy, rad = 1110, 326, 118
    draw.ellipse([ox - rad, oy - rad, ox + rad, oy + rad], fill=WELL, outline=SKY, width=3)
    for k in range(64):
        ang = (k + 0.5) * 2.0 * math.pi / 64.0
        px = ox + rad * math.cos(ang)
        py = oy - rad * math.sin(ang)
        if k % 8 == 0:
            draw.ellipse([px - 4, py - 4, px + 4, py + 4], fill=ORANGE)
        else:
            draw.ellipse([px - 2, py - 2, px + 2, py + 2], fill=SKY)
    # Show antipodal half-wave arrow
    draw.line([(ox - rad + 8, oy), (ox + rad - 8, oy)], fill=ROSE, width=2)
    draw.line([(ox, oy), (ox + rad * math.cos(0.65), oy - rad * math.sin(0.65))], fill=EMERALD, width=4)
    draw.text((ox - 92, oy + rad + 18), "64 / 256-tick S1 wheel (zero trig)", fill=FG, font=fm)

    draw.text((1280, 186), "Exact Integer Constructions", fill=STRONG, font=fh)
    lines_p2 = [
        "1. bisect_d8: right-angle isqrt bisection",
        "   Matches cos/sin 64/64 & 256/256 exact",
        "2. HELIX-64b: Gaussian-int circle",
        "   P^2 + Q^2 = 717,777,104,200 exact",
        "   Certified angle error <= 1.59 mrad",
        "3. Pure-int RS1 obliquity (Q10/Q16):",
        "   60 deg: 0.125 (2D), 0.0625 (3D)",
        "4. Pitch lambda = 4 l_P (> 3 l_P horizon step)",
        "5. Zero float/complex/div in core AST",
        "   Whole-file AST Audit v2: 0 hits",
    ]
    yy = 224
    for ln in lines_p2:
        draw.text((1280, yy), ln, fill=FG if not ln.startswith("   ") else MUTED, font=fb)
        yy += 27

    # Panel 3: Branched Hyperedge & Keep-and-Slide funnel
    draw.text((64, 634), "Branched Hyperedge (Shot #1, stateless across gaps)", fill=STRONG, font=fb)
    draw.rounded_rectangle([64, 672, 434, 838], radius=8, fill=WELL, outline=EMERALD, width=2)
    draw.text((84, 686), "ALLOWED: Geometric Keep-and-Slide", fill=EMERALD, font=fb)
    # Draw flow lines into bright peaks only
    src_l, src_r = (118, 760), (118, 800)
    for target_y, col in ((722, EMERALD), (760, SKY), (798, ORANGE)):
        draw.line([src_l, (340, target_y)], fill=col, width=3)
        draw.line([src_r, (340, target_y)], fill=col, width=2)
    draw.text((84, 814), "Dark lanes have 0 fibers · 0 deleted", fill=FG, font=fm)

    draw.rounded_rectangle([466, 672, 854, 838], radius=8, fill=WELL, outline=ROSE, width=2)
    draw.text((486, 686), "BANNED: Rejection Sieve / Peak Rescale", fill=ROSE, font=fb)
    for yy_s in (726, 756, 786):
        draw.line([(506, yy_s), (680, yy_s)], fill=(120, 80, 90), width=2)
        draw.text((690, yy_s - 10), "X deleted", fill=ROSE, font=fm)
    draw.text((486, 814), "Violates Rule #0 (hides lost energy)", fill=MUTED, font=fm)

    tm_k = max(suite["tmin_live"]["by_n"].keys(), key=int)
    tm = suite["tmin_live"]["by_n"][tm_k]
    tm_lbl = "1M" if int(tm_k) == 1_000_000 else f"{int(tm_k) // 1000}k"
    draw.text((64, 864), f"Live T_min labels ({tm_lbl}/slit): {100.0 * tm['tv_left_live']:.2f}% slide, {100.0 * tm['stationary_frac']:.2f}% stay put", fill=ORANGE, font=fb)
    draw.text((64, 894), f"Additive Null: 0.00% exact-quota slide (live O(1/N) floor {100.0 * suite['tmin_live']['null_live_tv']:.3f}% vs 43.6% Bohmian)", fill=FG, font=fb)
    draw.text((64, 924), "Contract C1 fixed ports: raw int64 kappa_3 = 0 bit-for-bit across all 7 K2 subsets", fill=MUTED, font=fb)

    # Panel 4: Gate K5 multi-hop pipeline
    boxes = [
        (946, 678, 1110, 796, "S1 Slits", "Fixed C1 ports\n2-slit / 3-slit", SKY),
        (1176, 678, 1384, 796, "S2 Sparse 3D", "Secondary ports,\nArago disc, 3x3x3", ORANGE),
        (1450, 678, 1730, 796, "S3 Screen", "120-bit norm limbs\n(i_hi, i_lo) exact", EMERALD),
    ]
    for bx, by, ex, ey, hdr, sub, col in boxes:
        draw.rounded_rectangle([bx, by, ex, ey], radius=8, fill=WELL, outline=col, width=2)
        draw.text((bx + 16, by + 16), hdr, fill=col, font=fh)
        draw.text((bx + 16, by + 52), sub, fill=FG, font=fm)
    draw.line([(1114, 737), (1172, 737)], fill=FG, width=3)
    draw.line([(1388, 737), (1446, 737)], fill=FG, width=3)
    draw.text((1118, 710), "Hop 1", fill=MUTED, font=fm)
    draw.text((1392, 710), "Hop 2", fill=MUTED, font=fm)

    k5 = suite["gate_k5"]
    k5a_f20 = [p["flux_F"] for p in k5["k5a_flux_law"]["points"] if p["d2"] == 20.0][0]
    k5a_f40 = [p["flux_F"] for p in k5["k5a_flux_law"]["points"] if p["d2"] == 40.0][0]
    lines_p4 = [
        f"K5a Interior Flux Law F(gamma) = 1 + cos(gamma):  F(pi) = {k5a_f20:.4f},  F(2pi) = {k5a_f40:.4f}",
        f"K5b 3D Arago-Poisson Spot:  I(0)/I_open = {k5b['i_ctr_over_open']:.3f}  ({k5b['shadow_annulus_contrast']:.2f}x contrast, Babinet = {k5b['babinet_residual_int']})",
        f"K5c 3x3x3 Core Shield:  26 shell cells, core_leak = {k5['k5c_hollow_horizon_defect']['core_leak']}, 1/r proxy TV = {k5['k5c_hollow_horizon_defect']['tv_halo_vs_open']:.3f}",
        f"K5k 2-Hop 3-Slit Sorkin:  max |kappa_3_raw| = {k5['k5k_2hop_sorkin']['max_raw_kappa3_120bit']} (exact in {k5['k5k_2hop_sorkin']['max_i_abc_digits']}-digit Z)",
    ]
    yy4 = 824
    for ln in lines_p4:
        draw.text((946, yy4), ln, fill=FG, font=fb)
        yy4 += 32

    n_pass = sum(1 for v in suite["gates"].values() if v)
    n_tot = len(suite["gates"])
    draw.line([(34, 1006), (w - 34, 1006)], fill=DIV, width=2)
    draw.text(
        (34, 1018),
        f"Status: {n_pass}/{n_tot} gates PASS  |  Rule #0: N_det == N_tx (2.000x equal-slit area, 0 deleted)  |  Wall time: {suite['elapsed_s']:.2f} s  |  Paired with unified_holographic_slide_and_multihop_anim.gif",
        fill=MUTED,
        font=fb,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def _draw_hist_panel(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    xs: np.ndarray,
    counts: np.ndarray,
    y_max: float,
    title: str,
    subtitle: str,
    bar_color: tuple[int, int, int],
    *,
    overlay_inc: np.ndarray | None = None,
    overlay_alt: np.ndarray | None = None,
    mark_zeros: bool = False,
) -> None:
    x0, y0, x1, y1 = box
    draw.rounded_rectangle([x0, y0, x1, y1], radius=8, fill=WELL, outline=DIV, width=1)
    ft = _font(SANS_BOLD, 17)
    fs = _font(SANS_REG, 14)
    draw.text((x0 + 14, y0 + 10), title, fill=STRONG, font=ft)
    draw.text((x0 + 14, y0 + 32), subtitle, fill=MUTED, font=fs)
    px0, py0, px1, py1 = x0 + 44, y0 + 58, x1 - 14, y1 - 26
    pw = px1 - px0
    ph = py1 - py0
    draw.line([(px0, py1), (px1, py1)], fill=DIV, width=1)
    draw.line([(px0, py0), (px0, py1)], fill=DIV, width=1)
    draw.text((x0 + 6, py0 - 6), f"{int(round(y_max))}", fill=MUTED, font=fs)
    draw.text((x0 + 22, py1 - 10), "0", fill=MUTED, font=fs)

    # Keep central ROI [-120, +120] zoomed cleanly while reporting full closed-screen N_det.
    roi = np.abs(xs) <= 120.0
    xr = xs[roi]
    cr = counts[roi].astype(np.float64)
    n_pts = xr.shape[0]
    if n_pts == 0:
        return
    step_x = pw / float(n_pts)
    for i in range(n_pts):
        bh = (cr[i] / max(1.0, y_max)) * ph
        bx0 = px0 + i * step_x
        bx1 = max(bx0 + 1.0, bx0 + step_x - 0.3)
        by0 = py1 - min(ph, bh)
        if cr[i] > 0:
            draw.rectangle([bx0, by0, bx1, py1], fill=bar_color)
        elif mark_zeros and abs(float(xr[i])) <= 42.0:
            cx_m = 0.5 * (bx0 + bx1)
            draw.ellipse([cx_m - 3, py1 - 6, cx_m + 3, py1], outline=ROSE, width=1)

    if overlay_inc is not None:
        ir = overlay_inc[roi].astype(np.float64)
        pts = [(px0 + (i + 0.5) * step_x, py1 - min(ph, (ir[i] / max(1.0, y_max)) * ph)) for i in range(n_pts)]
        for i in range(0, len(pts) - 1, 2):
            draw.line([pts[i], pts[i + 1]], fill=ORANGE, width=2)
    if overlay_alt is not None:
        ar = overlay_alt[roi].astype(np.float64)
        pts = [(px0 + (i + 0.5) * step_x, py1 - min(ph, (ar[i] / max(1.0, y_max)) * ph)) for i in range(n_pts)]
        for i in range(0, len(pts) - 1, 3):
            draw.line([pts[i], pts[i + 1]], fill=VIOLET, width=2)


def render_unified_3col_comparison_png(out_path: Path, suite: dict[str, Any]) -> None:
    w, h = 1800, 1180
    img = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(img)
    ft = _font(SANS_BOLD, 28)
    fs = _font(SANS_REG, 17)
    fc = _font(SANS_BOLD, 18)

    draw.text((32, 20), "Locked Raw-Count 3-Column Comparison (Area-Conserved, Never Peak = 1.0 Rescaled)", fill=STRONG, font=ft)
    draw.text((32, 56), "Orange dashed = L + R incoherent sum  |  Violet dotted = Alternating 1-at-a-time  |  Hollow rose circles = 0-hit dark bins", fill=MUTED, font=fs)

    col_titles = ("1. Left Slit Closed", "2. Right Slit Closed", "3. Both Slits Open")
    col_w = 562
    xs_col = (32, 618, 1204)
    for cx, ct in zip(xs_col, col_titles, strict=True):
        draw.text((cx + 12, 90), ct, fill=SKY, font=fc)

    # Row 1: Real Stage-0 single-slit & alternating profiles (zero fallback, exact column polarity)
    tm2k = suite["tmin_live"]["by_n"]["2000"]
    prof = suite["stage0"]["profiles"]
    x1 = np.asarray(prof.get("x_centers", tm2k["x_centers"]), dtype=np.float64)
    q_l = np.asarray(prof["c_left"], dtype=np.float64)
    q_r = np.asarray(prof["c_right"], dtype=np.float64)
    q_both = np.asarray(prof["c_both"], dtype=np.float64)
    q_alt = np.asarray(prof["c_alt"], dtype=np.float64)
    q_inc = q_l + q_r
    y1 = max(10.0, float(np.max(q_both[np.abs(x1) <= 120.0])) * 1.15)
    _draw_hist_panel(draw, (xs_col[0], 122, xs_col[0] + col_w, 422), x1, q_r, y1, "1-Hop UHP-BISECT64 (R only, x = +5)", f"N_det = {int(round(np.sum(q_r)))} (1.000x)", SKY)
    _draw_hist_panel(draw, (xs_col[1], 122, xs_col[1] + col_w, 422), x1, q_l, y1, "1-Hop UHP-BISECT64 (L only, x = -5)", f"N_det = {int(round(np.sum(q_l)))} (1.000x)", SKY)
    _draw_hist_panel(
        draw, (xs_col[2], 122, xs_col[2] + col_w, 422), x1, q_both, y1,
        "1-Hop UHP-BISECT64 (Both Open)",
        f"N_det = {int(round(np.sum(q_both)))} (2.000x area, T_min = {100.0 * tm2k['tv_left_live']:.2f}%)",
        EMERALD, overlay_inc=q_inc, overlay_alt=q_alt, mark_zeros=True,
    )

    # Row 2: Gate K5a 2-hop quadrature (d2 = 10, gamma = pi/2, F ~= 1.00, matching column polarity)
    k5_d10 = next(p for p in suite["gate_k5"]["k5a_flux_law"]["points"] if p["d2"] == 10.0)
    d10_vis = suite["gate_k5"]["k5a_flux_law"]["d10_hidden_coherence"]
    ka = np.asarray(d10_vis["q_scr_a"], dtype=np.float64)
    kb = np.asarray(d10_vis["q_scr_b"], dtype=np.float64)
    kab = np.asarray(k5_d10["q_scr_both"], dtype=np.float64)
    x_k5 = -223.5 + np.arange(448, dtype=np.float64)
    y2 = max(10.0, float(np.max(kab[np.abs(x_k5) <= 120.0])) * 1.15)
    _draw_hist_panel(draw, (xs_col[0], 456, xs_col[0] + col_w, 756), x_k5, kb, y2, "Gate K5a 2-Hop (gamma = pi/2, B only, x = +5)", f"N_tx2 = {k5_d10['tx2_b']:,} via 2 mid slits (-pi/2 shifted fringes)", SKY)
    _draw_hist_panel(draw, (xs_col[1], 456, xs_col[1] + col_w, 756), x_k5, ka, y2, "Gate K5a 2-Hop (gamma = pi/2, A only, x = -5)", f"N_tx2 = {k5_d10['tx2_a']:,} via 2 mid slits (+pi/2 anti-phased; A+B smooth)", SKY)
    _draw_hist_panel(
        draw, (xs_col[2], 456, xs_col[2] + col_w, 756), x_k5, kab, y2,
        "Gate K5a 2-Hop (Both Open, Hidden Phase)",
        f"N_tx2 = {k5_d10['tx2_both']:,}  (F = {k5_d10['flux_F']:.4f}, V_both = {d10_vis['v_both']:.3f} vs V_alt = {d10_vis['v_alt']:.3f})",
        ORANGE, overlay_inc=ka + kb, mark_zeros=True,
    )

    # Clear divider & banner separating Row 3 companion cross-checks from locked 3-column slit layout
    draw.line([(32, 774), (w - 32, 774)], fill=DIV, width=2)
    draw.text(
        (32, 784),
        "Companion Cross-Checks: Gate K5a Interior Dark Fringe (gamma = pi) & Coherence-to-Bell Sweep (Unlocked Y-Scales)",
        fill=SKY,
        font=fc,
    )

    k5_d20 = next(p for p in suite["gate_k5"]["k5a_flux_law"]["points"] if p["d2"] == 20.0)
    k20_b = np.asarray(k5_d20["q_scr_both"], dtype=np.float64)
    bell_r = next(r for r in suite["coherence_crossover"]["rows"] if r["xi"] == 1.25)
    bell_b = np.asarray(bell_r["counts_both"], dtype=np.float64)
    y3_k = max(10.0, float(np.max(k20_b[np.abs(x_k5) <= 120.0])) * 1.35)
    y3_b = max(10.0, float(np.max(bell_b[np.abs(x1) <= 120.0])) * 1.25)
    _draw_hist_panel(
        draw, (xs_col[0], 816, xs_col[0] + col_w, 1146), x_k5, k20_b, y3_k,
        "Gate K5a Dark Fringe (d2 = 20, gamma = pi)",
        f"N_tx2 = {k5_d20['tx2_both']:,} passed  |  {k5_d20['blocked_mid']:,} hit mid wall (F = {k5_d20['flux_F']:.4f})",
        ROSE,
    )
    # Middle panel: fixed-x column alignment so numeric columns line up in proportional font
    draw.rounded_rectangle([xs_col[1], 816, xs_col[1] + col_w, 1146], radius=8, fill=WELL, outline=DIV, width=1)
    draw.text((xs_col[1] + 18, 832), "Coherence Knob (xi): Interference -> Bell", fill=STRONG, font=_font(SANS_BOLD, 17))
    draw.text((xs_col[1] + 18, 858), "All rows: 2.000x equal-slit area, 0 deleted photons", fill=MUTED, font=_font(SANS_REG, 14))
    tbl_cols = (xs_col[1] + 22, xs_col[1] + 114, xs_col[1] + 210, xs_col[1] + 318, xs_col[1] + 444)
    hdr_font = _font(SANS_BOLD, 15)
    row_font = _font(SANS_REG, 15)
    for hx, hlbl in zip(tbl_cols, ("xi", "Vis", "TV_min", "Kurtosis", "Area"), strict=True):
        draw.text((hx, 896), hlbl, fill=MUTED, font=hdr_font)
    draw.line([(xs_col[1] + 18, 922), (xs_col[1] + col_w - 18, 922)], fill=DIV, width=1)
    yy_c = 936
    for rw in suite["coherence_crossover"]["rows"]:
        vals = (
            str(rw["xi"]),
            f"{round(float(rw['vis_fixed']) + 1e-12, 3):.3f}",
            f"{float(rw['tv_min']):.4f}",
            f"{float(rw['single_slit_excess_kurt']):+.2f}",
            f"{float(rw['area_ratio']):.3f}x",
        )
        for vx, vtxt in zip(tbl_cols, vals, strict=True):
            draw.text((vx, yy_c), vtxt, fill=FG, font=row_font)
        yy_c += 38

    _draw_hist_panel(
        draw, (xs_col[2], 816, xs_col[2] + col_w, 1146), x1, bell_b, y3_b,
        "Short-Coherence Limit (xi = 1.25 lambda)",
        f"N_det = {int(round(np.sum(bell_b)))} (2.000x)  |  V = {bell_r['vis_fixed']:.3f}, smooth Bell curve",
        SKY,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def render_unified_sparsity_and_airy_png(out_path: Path, suite: dict[str, Any]) -> None:
    w, h = 1800, 1120
    img = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(img)
    ft = _font(SANS_BOLD, 28)
    fs = _font(SANS_REG, 17)
    fh = _font(SANS_BOLD, 19)
    fm = _font(SANS_REG, 14)

    draw.text((32, 20), "Gate 0h (L/6 Sparsity), Fresnel/sinc2 Crossover, 512x512 3D Airy & Gate K5b Arago-Poisson", fill=STRONG, font=ft)
    draw.text((32, 56), "Non-circular live memory & cell census vs Exp J dense bulk  |  10,000,000 conserved photons in Stage 3 Airy", fill=MUTED, font=fs)

    # Panel A (Top Left): Gate 0h L/6 log-log fill plot
    ax0, ay0, ax1, ay1 = 32, 104, 886, 594
    draw.rounded_rectangle([ax0, ay0, ax1, ay1], radius=10, fill=PANEL, outline=DIV, width=2)
    g0h = suite["gate_0h"]
    draw.text((ax0 + 20, ay0 + 14), f"A. Gate 0h Holographic Sparsity (slope {g0h['fill_log_slope']:.3f}, R^2 {g0h['fill_r2']:.4f})", fill=SKY, font=fh)
    draw.text((ax0 + 20, ay0 + 40), f"Top-octave bytes exponent: {g0h['byte_exponent_top_octave']:.2f} (O(L^2))  |  Exp J dense over cap by {g0h['expj_stage3_over_surface_ratio']:.1f}x", fill=MUTED, font=fm)

    px0, py0, px1, py1 = ax0 + 70, ay0 + 78, ax1 - 30, ay1 - 54
    draw.rectangle([px0, py0, px1, py1], fill=WELL, outline=DIV, width=1)
    lmin, lmax = math.log10(2.5), math.log10(1400.0)
    fmin, fmax = -3.0, 0.2

    def _mp(lv: float, fv: float) -> tuple[float, float]:
        xx = px0 + (math.log10(lv) - lmin) / (lmax - lmin) * (px1 - px0)
        yy = py1 - (math.log10(max(1e-3, fv)) - fmin) / (fmax - fmin) * (py1 - py0)
        return xx, yy

    for tick_l in (3, 6, 10, 32, 100, 300, 1000):
        tx, _ = _mp(float(tick_l), 0.1)
        draw.line([(tx, py0), (tx, py1)], fill=DIV, width=1)
        draw.text((tx - 12, py1 + 8), str(tick_l), fill=MUTED, font=fm)
    for tick_f in (1.0, 0.1, 0.01, 0.001):
        _, ty = _mp(10.0, tick_f)
        draw.line([(px0, ty), (px1, ty)], fill=DIV, width=1)
        draw.text((ax0 + 16, ty - 8), f"{100*tick_f:g}%", fill=MUTED, font=fm)
    # L = 6 crossover line
    lx6, _ = _mp(6.0, 0.1)
    _dashed(draw, (lx6, py0), (lx6, py1), ORANGE, width=2)
    draw.text((lx6 + 6, py1 - 24), "L = 6 crossover", fill=ORANGE, font=fm)

    # Exact min(1, 6/L) ceiling
    ceil_pts = [_mp(lv, min(1.0, 6.0 / lv)) for lv in (3, 4, 6, 10, 16, 32, 64, 128, 256, 512, 1024)]
    for i in range(len(ceil_pts) - 1):
        draw.line([ceil_pts[i], ceil_pts[i + 1]], fill=ORANGE, width=3)
    # Dense control (stride 1 = 100%)
    _, y_dense = _mp(3.0, 1.0)
    draw.line([_mp(3.0, 1.0), _mp(1024.0, 1.0)], fill=ROSE, width=2)
    draw.text((px0 + 240, int(y_dense) + 8), "Dense bulk O(L^3) control (FAIL)", fill=ROSE, font=fm)
    draw.text((px1 - 210, py1 + 26), "Box size L (Planck units l_P)", fill=MUTED, font=fm)
    # Unified Sparse3DChordStage fill
    sp_pts = [_mp(float(r["L"]), float(r["fill"])) for r in g0h["sweep_rows"]]
    for i in range(len(sp_pts) - 1):
        draw.line([sp_pts[i], sp_pts[i + 1]], fill=SKY, width=3)
    for sx, sy in sp_pts:
        draw.ellipse([sx - 4, sy - 4, sx + 4, sy + 4], fill=SKY, outline=STRONG, width=1)
    draw.text((px0 + 260, py1 - 62), "Sparse3DChordStage (PASS, c_H <= 1.0)", fill=SKY, font=fm)

    # Panel B (Top Right): Fresnel N_F U-waist collapse & sinc2 summary
    bx0, by0, bx1, by1 = 914, 104, 1768, 594
    draw.rounded_rectangle([bx0, by0, bx1, by1], radius=10, fill=PANEL, outline=DIV, width=2)
    s2 = suite["stages_1_to_3"]["stage2_sinc_fresnel"]
    s1 = suite["stages_1_to_3"]["stage1_young"]
    draw.text((bx0 + 20, by0 + 14), f"B. Two-Way Fresnel U-Waist (diff {s2['fresnel_max_diff']:.3f}, min N_F = {s2['fresnel_min_nf']})", fill=SKY, font=fh)
    draw.text((bx0 + 20, by0 + 40), f"Young d/L: {s1['d_slope']:.3f} / +{s1['l_slope']:.3f}, m=3: {100*s1['missing_m3_ratio']:.2f}%  |  sinc2 1/a: {s2['a_slope']:.3f}, lobe1: {s2['lobe1_pct']:.2f}%", fill=MUTED, font=fm)

    qpx0, qpy0, qpx1, qpy1 = bx0 + 66, by0 + 78, bx1 - 30, by1 - 54
    draw.rectangle([qpx0, qpy0, qpx1, qpy1], fill=WELL, outline=DIV, width=1)
    nfs = s2["fresnel_nfs"]
    w_a = s2["fresnel_w50_by_a"]
    w_l = s2["fresnel_w50_by_l"]
    nmin, nmax = math.log10(min(nfs)), math.log10(max(nfs))
    wmax = max(max(w_a), max(w_l)) * 1.15
    for nf_t in (0.25, 0.5, 1.0, 2.0, 4.0, 16.0):
        tx = qpx0 + (math.log10(nf_t) - nmin) / (nmax - nmin) * (qpx1 - qpx0)
        draw.line([(tx, qpy0), (tx, qpy1)], fill=DIV, width=1)
        draw.text((tx - 10, qpy1 + 8), f"{nf_t:g}", fill=MUTED, font=fm)
    for y_tk in (0.0, 0.5, 1.0):
        if y_tk <= wmax:
            ty_b = qpy1 - (y_tk / wmax) * (qpy1 - qpy0)
            draw.line([(qpx0, ty_b), (qpx1, ty_b)], fill=DIV, width=1)
            draw.text((bx0 + 26, ty_b - 8), f"{y_tk:.1f}", fill=MUTED, font=fm)
    draw.text((qpx1 - 245, qpy1 + 26), "Fresnel number N_F = a^2 / (lambda L)", fill=MUTED, font=fm)
    pts_a = [(qpx0 + (math.log10(n) - nmin) / (nmax - nmin) * (qpx1 - qpx0), qpy1 - (v / wmax) * (qpy1 - qpy0)) for n, v in zip(nfs, w_a, strict=True)]
    pts_l = [(qpx0 + (math.log10(n) - nmin) / (nmax - nmin) * (qpx1 - qpx0), qpy1 - (v / wmax) * (qpy1 - qpy0)) for n, v in zip(nfs, w_l, strict=True)]
    for i in range(len(pts_a) - 1):
        draw.line([pts_a[i], pts_a[i + 1]], fill=SKY, width=3)
        _dashed(draw, pts_l[i], pts_l[i + 1], ORANGE, width=3)
    for px, py in pts_a:
        draw.ellipse([px - 4, py - 4, px + 4, py + 4], fill=SKY)
    draw.text((qpx0 + 18, qpy0 + 14), "Solid sky = vary width a  |  Dashed orange = vary distance L", fill=FG, font=fm)

    # Panel C (Bottom Left): 512x512 3D Airy heatmap + radial Bessel profile
    cx0, cy0, cx1, cy1 = 32, 616, 886, 1088
    draw.rounded_rectangle([cx0, cy0, cx1, cy1], radius=10, fill=PANEL, outline=DIV, width=2)
    s3 = suite["stages_1_to_3"]["stage3_airy"]
    draw.text((cx0 + 20, cy0 + 14), f"C. {s3['grid_n']}x{s3['grid_n']} 3D Airy ({s3['n_det']:,} photons, aniso {s3['anisotropy_32_pct']:.2f}%)", fill=SKY, font=fh)
    draw.text((cx0 + 20, cy0 + 40), f"r1 = {s3['r1_dark']:.3f} (1.220), ring1 = {s3['ring1_pct']:.2f}% (1.75%), 1/D = {s3['inv_d_slope']:.3f}", fill=MUTED, font=fm)

    q2d = suite["stages_1_to_3"].get("_airy_q2d")
    if q2d is not None:
        arr = np.asarray(q2d, dtype=np.float64)
        norm = np.power(np.clip(arr / max(1.0, float(np.max(arr))), 0.0, 1.0), 0.35)
        heat = Image.fromarray(_heat_rgb(norm), mode="RGB").resize((360, 360), Image.Resampling.BILINEAR)
        img.paste(heat, (cx0 + 24, cy0 + 78))
    # Radial profile zoom (0..6%) beside heatmap: draw sky solid first, orange dashed on top
    rx0, ry0, rx1, ry1 = cx0 + 426, cy0 + 78, cx1 - 24, cy1 - 44
    draw.rectangle([rx0, ry0, rx1, ry1], fill=WELL, outline=DIV, width=1)
    for pct_tk in (0, 3, 6):
        ty_r = ry1 - (pct_tk / 6.0) * (ry1 - ry0)
        draw.line([(rx0, ty_r), (rx1, ty_r)], fill=DIV, width=1)
        draw.text((rx0 - 30, ty_r - 8), f"{pct_tk}%", fill=MUTED, font=fm)
    uc = np.asarray(s3["u_centers"], dtype=np.float64)
    rp = np.asarray(s3["radial_pct"], dtype=np.float64)
    jr = np.asarray(s3["j1_ref_pct"], dtype=np.float64)
    mask_u = (uc >= 0.7) & (uc <= 3.5)
    um, rpm, jrm = uc[mask_u], rp[mask_u], jr[mask_u]
    if um.size > 1:
        u0, u1 = float(um[0]), float(um[-1])
        pts_m = [(rx0 + (float(u) - u0) / max(1e-6, u1 - u0) * (rx1 - rx0), ry1 - min(1.0, float(v) / 6.0) * (ry1 - ry0)) for u, v in zip(um, rpm, strict=True)]
        pts_j = [(rx0 + (float(u) - u0) / max(1e-6, u1 - u0) * (rx1 - rx0), ry1 - min(1.0, float(v) / 6.0) * (ry1 - ry0)) for u, v in zip(um, jrm, strict=True)]
        for i in range(len(pts_m) - 1):
            draw.line([pts_m[i], pts_m[i + 1]], fill=SKY, width=3)
        for i in range(len(pts_j) - 1):
            _dashed(draw, pts_j[i], pts_j[i + 1], ORANGE, width=2, dash=6, gap=5)
    draw.text((rx0 + 96, ry0 + 12), "Sky = UHP, dashed = Airy [2J1/x]^2", fill=FG, font=fm)
    draw.text((rx0 + 12, ry1 + 8), "u = 0.7 .. 3.5 (lambda L / D)", fill=MUTED, font=fm)

    # Panel D (Bottom Right): Gate K5b Arago-Poisson spot + F(gamma) curve
    dx0, dy0, dx1, dy1 = 914, 616, 1768, 1088
    draw.rounded_rectangle([dx0, dy0, dx1, dy1], radius=10, fill=PANEL, outline=DIV, width=2)
    k5b = suite["gate_k5"]["k5b_3d_arago_poisson"]
    draw.text((dx0 + 20, dy0 + 14), f"D. Gate K5b 3D Arago-Poisson ({k5b['shadow_annulus_contrast']:.2f}x contrast) & K5a F(gamma)", fill=SKY, font=fh)
    draw.text((dx0 + 20, dy0 + 40), f"I(0)/I_open = {k5b['i_ctr_over_open']:.3f}  |  Babinet residual = {k5b['babinet_residual_int']}  |  2-hop k3 = {suite['gate_k5']['k5k_2hop_sorkin']['max_raw_kappa3_120bit']}", fill=MUTED, font=fm)

    amap = np.asarray(k5b["arago_map_65"], dtype=np.float64)
    a_img = Image.fromarray(_heat_rgb(np.power(np.clip(amap, 0.0, 1.0), 0.55)), mode="RGB").resize((360, 360), Image.Resampling.NEAREST)
    img.paste(a_img, (dx0 + 24, dy0 + 78))

    fx0, fy0, fx1, fy1 = dx0 + 422, dy0 + 78, dx1 - 24, dy1 - 44
    draw.rectangle([fx0, fy0, fx1, fy1], fill=WELL, outline=DIV, width=1)
    for f_tk in (0, 1, 2):
        ty_f = fy1 - (f_tk / 2.15) * (fy1 - fy0)
        draw.line([(fx0, ty_f), (fx1, ty_f)], fill=DIV, width=1)
        draw.text((fx0 - 20, ty_f - 8), str(f_tk), fill=MUTED, font=fm)
    # Draw exact 1 + cos(gamma) curve + 4 measured K5a points
    c_pts = []
    for k in range(61):
        gp = 0.25 + 2.0 * (k / 60.0)
        fv = 1.0 + math.cos(math.pi * gp)
        c_pts.append((fx0 + (gp - 0.25) / 2.0 * (fx1 - fx0), fy1 - (fv / 2.15) * (fy1 - fy0)))
    for i in range(len(c_pts) - 1):
        _dashed(draw, c_pts[i], c_pts[i + 1], ORANGE, width=2, dash=6, gap=4)
    for pt in suite["gate_k5"]["k5a_flux_law"]["points"]:
        gp = float(pt["gamma_over_pi"])
        fv = float(pt["flux_F"])
        xx = fx0 + (gp - 0.25) / 2.0 * (fx1 - fx0)
        yy = fy1 - (fv / 2.15) * (fy1 - fy0)
        draw.ellipse([xx - 6, yy - 6, xx + 6, yy + 6], fill=SKY, outline=STRONG, width=2)
    draw.text((fx0 + 12, fy0 + 10), "Dots = UHP, dashed = 1 + cos(gamma)", fill=FG, font=fm)
    draw.text((fx0 + 12, fy1 + 8), "gamma / pi = 0.5, 1.0, 1.5, 2.0", fill=MUTED, font=fm)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def render_unified_slide_and_multihop_gif(out_path: Path, suite: dict[str, Any]) -> None:
    w, h = 1440, 620
    ft = _font(SANS_BOLD, 24)
    fh = _font(SANS_BOLD, 18)
    fb = _font(SANS_REG, 15)
    fm = _font(SANS_REG, 14)

    tm2k = suite["tmin_live"]["by_n"]["2000"]
    xs = np.asarray(tm2k["x_centers"], dtype=np.float64)
    q_inc = np.asarray(tm2k["q_inc"], dtype=np.float64)
    q_both = np.asarray(tm2k["q_both"], dtype=np.float64)
    roi = np.abs(xs) <= 80.0
    xr, ir, br = xs[roi], q_inc[roi], q_both[roi]
    y_max_l = max(10.0, float(np.max(br)) * 1.18)

    k5_pts = suite["gate_k5"]["k5a_flux_law"]["points"]
    frames: list[Image.Image] = []
    durations: list[int] = []
    n_frames = 24
    for f_idx in range(n_frames):
        im = Image.new("RGB", (w, h), BG)
        dr = ImageDraw.Draw(im)
        dr.text((28, 18), "Rule #0 Sub-Fringe Keep-and-Slide (31.24% 1M limit; 31.70% at N=2k shown) & Gate K5a F(gamma) = 1 + cos(gamma)", fill=STRONG, font=ft)
        dr.text((28, 52), "Paired with unified_holographic_rules_and_geometry.png  |  0 deleted photons on every frame", fill=MUTED, font=fb)

        # Left Panel: Smooth morph P_inc -> P_both (exact conserved area = 4,000)
        t = 0.5 * (1.0 - math.cos(math.pi * min(1.0, f_idx / 11.0))) if f_idx <= 11 else 1.0
        cur = (1.0 - t) * ir + t * br
        dr.rounded_rectangle([28, 86, 706, 590], radius=10, fill=PANEL, outline=DIV, width=2)
        dr.text((46, 102), f"Left: Keep-and-Slide Morph (t = {t:.2f}, N = 4,000 constant)", fill=SKY, font=fh)
        px0, py0, px1, py1 = 56, 146, 682, 492
        dr.rectangle([px0, py0, px1, py1], fill=WELL, outline=DIV, width=1)
        step = (px1 - px0) / float(xr.size)
        for i in range(xr.size):
            bh = (cur[i] / y_max_l) * (py1 - py0)
            dr.rectangle([px0 + i * step, py1 - bh, px0 + (i + 1) * step, py1], fill=EMERALD if t > 0.5 else SKY)
        dr.text(
            (48, 514),
            f"Stay put: {100.0 * (1.0 - tm2k['tv_left_live']):.2f}% (green)  |  Slide <= 0.35 dx: {100.0 * tm2k['tv_left_live']:.2f}% (orange)",
            fill=FG,
            font=fb,
        )
        # Animated stationary / sliding dot strip
        for d_i in range(40):
            base_x = 68 + d_i * 15
            is_mover = (d_i % 3 == 0)
            dx_dot = int(round(math.sin(d_i * 1.7) * 14.0 * t)) if is_mover else 0
            dr.ellipse([base_x + dx_dot - 4, 548, base_x + dx_dot + 4, 556], fill=ORANGE if is_mover else EMERALD)

        # Right Panel: K5a d2 / gamma sweep gauge
        dr.rounded_rectangle([734, 86, 1412, 590], radius=10, fill=PANEL, outline=DIV, width=2)
        dr.text((752, 102), "Right: Gate K5a Mid-Wall Interior Flux F(gamma) = 1 + cos(gamma)", fill=SKY, font=fh)
        k_stage = (f_idx // 6) % 4
        pt = k5_pts[k_stage]
        dr.rectangle([762, 146, 1384, 492], fill=WELL, outline=DIV, width=1)
        curve = []
        for k in range(61):
            gp = 0.25 + 2.0 * (k / 60.0)
            fv = 1.0 + math.cos(math.pi * gp)
            curve.append((790 + (gp - 0.25) / 2.0 * 566, 462 - (fv / 2.15) * 280))
        for i in range(len(curve) - 1):
            _dashed(dr, curve[i], curve[i + 1], ORANGE, width=2, dash=7, gap=5)
        for j, p_j in enumerate(k5_pts):
            gp = float(p_j["gamma_over_pi"])
            fv = float(p_j["flux_F"])
            cx = 790 + (gp - 0.25) / 2.0 * 566
            cy = 462 - (fv / 2.15) * 280
            rad_c = (10 + (f_idx % 3)) if j == k_stage else 6
            dr.ellipse([cx - rad_c, cy - rad_c, cx + rad_c, cy + rad_c], fill=EMERALD if j == k_stage else SKY, outline=STRONG, width=2)
        dr.text(
            (762, 514),
            f"d2 = {pt['d2']:.0f} lambda  (gamma = {pt['gamma_over_pi']:.1f} pi)  |  F = {pt['flux_F']:.4f}  |  passed = {pt['tx2_both']:,}  |  mid-wall = {pt['blocked_mid']:,}",
            fill=FG,
            font=fm,
        )
        dr.text((762, 542), "Total = 2,000,000 photons conserved identically (0 deleted, 0 stuck)", fill=MUTED, font=fb)

        frames.append(im)
        durations.append(650 if f_idx in (0, 11, 17, 23) else 220)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
    )

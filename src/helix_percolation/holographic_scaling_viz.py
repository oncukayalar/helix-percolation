"""Pure-Pillow (PIL) visual suite for Milestone 4 Stages 1-3 optical scaling & 512x512 Airy.

Zero matplotlib imports. Produces:
  1. holographic_scaling_rules_and_geometry.png (1680 x 940 static companion schematic)
  2. holographic_stage1_stage2_scaling.png      (1800 x 1140 Young d/L, m=+-3, 1/a, U-waist)
  3. holographic_stage3_512_airy_rings.png      (1800 x 1100 512x512 Airy + rotated square)
  4. holographic_stage3_airy_buildup.gif        (1280 x 580  N=50 -> 1,000,000 photons GIF)
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from helix_percolation.holographic_models import _golden_stride_coprime

SANS_BOLD = [
    "/usr/share/fonts/abattis-cantarell-fonts/Cantarell-Bold.otf",
    "/usr/share/fonts/google-droid-sans-fonts/DroidSans-Bold.ttf",
]
SANS_REG = [
    "/usr/share/fonts/abattis-cantarell-fonts/Cantarell-Regular.otf",
    "/usr/share/fonts/google-droid-sans-fonts/DroidSans.ttf",
]
MONO_REG = [
    "/usr/share/fonts/fira-code/FiraCode-Medium.ttf",
    "/usr/share/fonts/adwaita-mono-fonts/AdwaitaMono-Regular.ttf",
]

BG = (11, 16, 28)
CARD = (18, 25, 42)
CARD_DARK = (13, 19, 32)
GRID = (38, 49, 72)
FG = (232, 238, 248)
MUTED = (148, 163, 184)
CYAN = (56, 189, 248)
ORANGE = (251, 146, 60)
EMERALD = (52, 211, 153)
VIOLET = (167, 139, 250)
AMBER = (245, 189, 65)
ROSE = (244, 63, 94)


def _load_font(paths: list[str], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in paths:
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def _dashed_line(
    draw: ImageDraw.ImageDraw,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: tuple[int, int, int],
    width: int = 2,
    dash: int = 8,
    gap: int = 6,
) -> None:
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    dist = math.hypot(dx, dy)
    if dist < 1e-6:
        return
    ux, uy = dx / dist, dy / dist
    pos = 0.0
    while pos < dist:
        end = min(dist, pos + dash)
        draw.line([(p0[0] + ux * pos, p0[1] + uy * pos), (p0[0] + ux * end, p0[1] + uy * end)], fill=color, width=width)
        pos += dash + gap


def _polyline(
    draw: ImageDraw.ImageDraw,
    xs: np.ndarray,
    ys: np.ndarray,
    x_map: tuple[float, float, float, float],
    y_map: tuple[float, float, float, float],
    color: tuple[int, int, int],
    width: int = 2,
) -> None:
    x0, x1, px0, px1 = x_map
    y0, y1, py0, py1 = y_map
    pts: list[tuple[float, float]] = []
    for xv, yv in zip(xs, ys, strict=True):
        if x0 <= xv <= x1:
            px = px0 + (xv - x0) / max(1e-12, x1 - x0) * (px1 - px0)
            py = py1 - max(0.0, min(1.0, (yv - y0) / max(1e-12, y1 - y0))) * (py1 - py0)
            pts.append((px, py))
    if len(pts) >= 2:
        draw.line(pts, fill=color, width=width)


def _bars(
    draw: ImageDraw.ImageDraw,
    xs: np.ndarray,
    ys: np.ndarray,
    x_map: tuple[float, float, float, float],
    y_map: tuple[float, float, float, float],
    color: tuple[int, int, int],
) -> None:
    x0, x1, px0, px1 = x_map
    y0, y1, py0, py1 = y_map
    sel = (xs >= x0) & (xs <= x1)
    xs_s = xs[sel]
    ys_s = ys[sel]
    if len(xs_s) == 0:
        return
    bw = max(1.0, (px1 - px0) / max(1, len(xs_s)) * 0.90)
    for xv, yv in zip(xs_s, ys_s, strict=True):
        if yv <= 0:
            continue
        px = px0 + (xv - x0) / max(1e-12, x1 - x0) * (px1 - px0)
        py = py1 - min(1.0, max(0.0, (yv - y0) / max(1e-12, y1 - y0))) * (py1 - py0)
        draw.rectangle([px - 0.5 * bw, py, px + 0.5 * bw, py1], fill=color)


def _inferno_rgb(arr: np.ndarray, gamma: float = 0.34, vmax: float | None = None) -> Image.Image:
    mx = float(np.max(arr)) if vmax is None else vmax
    mx = max(1e-12, mx)
    norm = np.power(np.clip(arr.astype(np.float64) / mx, 0.0, 1.0), gamma)
    rgb = np.zeros((arr.shape[0], arr.shape[1], 3), dtype=np.uint8)
    rgb[..., 0] = np.clip(norm * 278.0, 0, 255).astype(np.uint8)
    rgb[..., 1] = np.clip(np.power(norm, 1.38) * 238.0, 0, 255).astype(np.uint8)
    rgb[..., 2] = np.clip(np.power(norm, 2.15) * 255.0 + 36.0 * np.sin(np.pi * norm), 0, 255).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def render_scaling_rules_and_geometry_png(out_path: Path, results: dict[str, Any]) -> None:
    """Static companion diagram explaining 3D pinhole -> 2D Fibonacci boundary -> Airy rings."""
    w, h = 1680, 940
    img = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(img)
    f_title = _load_font(SANS_BOLD, 28)
    f_sub = _load_font(SANS_REG, 15)
    f_h = _load_font(SANS_BOLD, 18)
    f_body = _load_font(SANS_REG, 14)
    f_mono = _load_font(MONO_REG, 12)

    draw.text((34, 22), "Rules & Geometry: 3D Circular Pinhole via 2D Holographic Boundary (0 Bulk Cells)", fill=FG, font=f_title)
    draw.text(
        (34, 60),
        "Companion static diagram for the 512x512 Airy buildup GIF  |  Exact int64 Euclidean chords + Fibonacci sunflower sampling  |  Rule #0: 10M in = 10M out",
        fill=MUTED,
        font=f_sub,
    )

    # Left panel: Fibonacci sunflower vs grid disc
    draw.rounded_rectangle([30, 102, 820, 560], radius=14, fill=CARD, outline=GRID, width=2)
    draw.text((54, 120), "1. Why Fibonacci Sunflower Sampling Eliminates Grid Pinning", fill=CYAN, font=f_h)
    draw.rounded_rectangle([54, 162, 420, 530], radius=10, fill=CARD_DARK, outline=EMERALD, width=2)
    draw.text((74, 176), "Fibonacci Sunflower Disc", fill=EMERALD, font=f_h)
    cx1, cy1, rad = 237, 336, 118
    draw.ellipse([cx1 - rad, cy1 - rad, cx1 + rad, cy1 + rad], outline=EMERALD, width=2)
    phi_g = math.pi * (3.0 - math.sqrt(5.0))
    for k in range(220):
        rk = rad * math.sqrt((k + 0.5) / 220.0)
        th = (k + 0.5) * phi_g
        px = cx1 + rk * math.cos(th)
        py = cy1 + rk * math.sin(th)
        draw.ellipse([px - 2.3, py - 2.3, px + 2.3, py + 2.3], fill=EMERALD)
    iso = results["stage3"]["isotropy_controls"]
    draw.text((74, 474), f"MATCH2 aniso: {iso['match2_sunflower_aniso_pct']:.1f}%", fill=EMERALD, font=f_mono)
    draw.text((74, 496), f"ROTOR aniso:  {iso['rotor_sunflower_aniso_pct']:.2f}%", fill=CYAN, font=f_mono)

    draw.rounded_rectangle([438, 162, 796, 530], radius=10, fill=CARD_DARK, outline=ROSE, width=2)
    draw.text((458, 176), "Cartesian Grid Disc (Staircase)", fill=ROSE, font=f_h)
    cx2, cy2 = 617, 336
    draw.ellipse([cx2 - rad, cy2 - rad, cx2 + rad, cy2 + rad], outline=ROSE, width=2)
    for gx in range(-7, 8):
        for gy in range(-7, 8):
            rx, ry = gx * 16.5, gy * 16.5
            if rx * rx + ry * ry <= rad * rad:
                draw.rectangle([cx2 + rx - 2.5, cy2 + ry - 2.5, cx2 + rx + 2.5, cy2 + ry + 2.5], fill=ORANGE)
    draw.text((458, 474), f"MATCH2 aniso: {iso['match2_lattice_aniso_pct']:.1f}%", fill=ROSE, font=f_mono)
    draw.text((458, 496), f"ROTOR aniso:  {iso['rotor_lattice_aniso_pct']:.2f}%", fill=MUTED, font=f_mono)

    # Right panel: 3D bulk-free chord projection
    draw.rounded_rectangle([850, 102, 1650, 560], radius=14, fill=CARD, outline=GRID, width=2)
    draw.text((874, 120), "2. Zero-Bulk-Grid 3D Pinhole -> 2D Screen Projection", fill=CYAN, font=f_h)
    draw.rounded_rectangle([874, 162, 1626, 530], radius=10, fill=CARD_DARK, outline=GRID, width=1)
    # Barrier oval
    bx, sx = 1040, 1465
    draw.rectangle([bx - 10, 198, bx + 10, 272], fill=(71, 85, 105))
    draw.rectangle([bx - 10, 416, bx + 10, 490], fill=(71, 85, 105))
    draw.ellipse([bx - 18, 272, bx + 18, 416], fill=(18, 36, 48), outline=CYAN, width=3)
    draw.text((bx - 52, 498), "2D Aperture (D=32)", fill=CYAN, font=f_mono)
    draw.text((1175, 186), "NO 3D bulk cells stored!", fill=EMERALD, font=f_h)
    draw.text((1160, 212), "Only exact int64 chord lengths", fill=MUTED, font=f_body)
    draw.text((1182, 234), "r = isqrt(dx^2 + dy^2 + L^2)", fill=MUTED, font=f_mono)
    # Screen rings side-view
    draw.line([(sx, 200), (sx, 488)], fill=EMERALD, width=4)
    draw.text((sx - 56, 498), "512x512 Screen (L=8192)", fill=EMERALD, font=f_mono)
    ap_ys = [290, 316, 344, 372, 398]
    for ay in ap_ys:
        draw.ellipse([bx - 4, ay - 4, bx + 4, ay + 4], fill=ORANGE)
        draw.line([(bx + 4, ay), (sx - 2, 344)], fill=(52, 211, 153), width=2)
        draw.line([(bx + 4, ay), (sx - 2, 268)], fill=(120, 62, 76), width=1)
        draw.line([(bx + 4, ay), (sx - 2, 420)], fill=(120, 62, 76), width=1)
    draw.ellipse([sx - 6, 338, sx + 6, 350], fill=EMERALD)
    draw.ellipse([sx - 5, 263, sx + 5, 273], outline=ROSE, fill=CARD_DARK, width=2)
    draw.ellipse([sx - 5, 415, sx + 5, 425], outline=ROSE, fill=CARD_DARK, width=2)
    draw.text((sx + 16, 336), "Airy core (83.8%)", fill=EMERALD, font=f_mono)
    draw.text((sx + 16, 260), "Dark ring r1=1.22", fill=ROSE, font=f_mono)
    draw.text((sx + 16, 412), "Dark ring r1=1.22", fill=ROSE, font=f_mono)

    # Bottom roadmap strip: All 4 optical targets
    draw.rounded_rectangle([30, 586, 1650, 912], radius=14, fill=CARD, outline=GRID, width=2)
    draw.text((54, 606), "3. Stages 1-3 Real-Optics Scaling Scorecard (1-in = 1-out, Zero PDE, 0 Deleted Photons)", fill=AMBER, font=f_h)
    s1 = results["stage1"]
    s2 = results["stage2"]
    s3 = results["stage3"]["showcase_512"]["rotor"]
    s3m = results["stage3"]["showcase_512"]["match2"]
    cards = [
        ("Stage 1: Young d & L", CYAN, f"d-slope: {s1['d_sweep']['CBR-ROTOR (Wave Ctrl)']['slope']:.3f} (-1.00)", f"L-slope: {s1['l_sweep']['CBR-ROTOR (Wave Ctrl)']['slope']:+.3f} (+1.00)", f"m=+-3: {s1['missing_order_d_over_a_3']['CBR-ROTOR (Wave Ctrl)']['m3_ratio']*100:.2f}% (<2%)"),
        ("Stage 2A: Single-Slit 1/a", EMERALD, f"slope: {s2['inv_a_sweep']['CBR-ROTOR (Wave Ctrl)']['slope']:.3f} (-1.00)", f"lobe1: {s2['inv_a_sweep']['CBR-ROTOR (Wave Ctrl)']['per_a'][3]['lobe1_pct']:.2f}% (4.72%)", f"u=0.5: {s2['inv_a_sweep']['CBR-ROTOR (Wave Ctrl)']['per_a'][3]['u05_flat_top_pct']:.1f}% vs M2 ~100%"),
        ("Stage 2B: Fresnel N_F", AMBER, f"min @ N_F={s2['fresnel_collapse']['CBR-ROTOR']['min_nf']:.1f} (1.9)", f"collapse diff: {s2['fresnel_collapse']['CBR-ROTOR']['max_collapse_diff']:.3f}", f"overshoot: {s2['fresnel_collapse']['high_nf_16']['overshoot_ratio']:.2f}x (1.37x)"),
        ("Stage 3: 512x512 Airy", VIOLET, f"r1={s3['r1_dark']:.3f} (1.220)", f"ring1: {s3['ring1_pct']:.2f}% vs M2 {s3m['ring1_pct']:.2f}%", f"core={s3['encircled_r1_pct']:.1f}%  CV={s3['azimuthal_cv_pct']:.2f}%"),
    ]
    for ci, (ctitle, col, l1, l2, l3) in enumerate(cards):
        cx = 54 + ci * 396
        draw.rounded_rectangle([cx, 650, cx + 374, 868], radius=10, fill=CARD_DARK, outline=col, width=2)
        draw.text((cx + 16, 668), ctitle, fill=col, font=f_h)
        draw.text((cx + 16, 718), l1, fill=FG, font=f_mono)
        draw.text((cx + 16, 756), l2, fill=FG, font=f_mono)
        draw.text((cx + 16, 794), l3, fill=MUTED, font=f_mono)
    draw.text((54, 882), "CBR-ROTOR = Category-(ii) 2D real clock-hand (det(Psi, J*Psi), zero PDE). All 3D runs route exact 10,000,000 integer quotas with 0 hits in zero bins.", fill=MUTED, font=f_mono)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def render_stage1_stage2_scaling_png(out_path: Path, results: dict[str, Any]) -> None:
    """4-panel figure: Stage 1 d/L scaling & missing m=+-3 + Stage 2 1/a sinc^2 & Fresnel U-waist."""
    w, h = 1800, 1140
    img = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(img)
    f_title = _load_font(SANS_BOLD, 28)
    f_sub = _load_font(SANS_REG, 15)
    f_h = _load_font(SANS_BOLD, 17)
    f_mono = _load_font(MONO_REG, 11)

    draw.text((34, 20), "Stages 1-2 Real-Optics Scaling: Young d/L, Missing m=+-3, Single-Slit sinc^2 & Fresnel U-Waist", fill=FG, font=f_title)
    draw.text(
        (34, 58),
        "Non-circular raw-x fringe measurement  |  Rule #0 conserved raw counts (0 deleted, 2.000x double-slit area)  |  Green=ROTOR (Cat ii)  Amber=MATCH2  Cyan=Vernier",
        fill=MUTED,
        font=f_sub,
    )

    panels = [
        (30, 98, 885, 594, "1A. Young Fringe Period Delta_x vs. d and L (Log-Log, Non-Circular FFT)"),
        (915, 98, 1770, 594, "1B. Missing Order m = +-3 at d/a = 3 (Locked 3-Column Raw Counts)"),
        (30, 620, 885, 1112, "2A. Single-Slit 1/a & Side Lobes (Zoomed 0..15%: 4.72% vs 11.1% vs 0%)"),
        (915, 620, 1770, 1112, "2B. Two-Way Fresnel N_F Universal Collapse & High-N_F Edge Ripple"),
    ]
    for px0, py0, px1, py1, title in panels:
        draw.rounded_rectangle([px0, py0, px1, py1], radius=12, fill=CARD, outline=GRID, width=2)
        draw.text((px0 + 18, py0 + 14), title, fill=CYAN, font=f_h)

    s1 = results["stage1"]
    s2 = results["stage2"]

    # Panel 1A: side-by-side d-sweep and L-sweep log-log
    for sub_i, (key, x_key, lbl, x_ticks) in enumerate(
        (
            ("d_sweep", "d_vals", "log10(d)  -> slope = -1.00", (6.0, 10.7, 18.5, 24.0)),
            ("l_sweep", "l_vals", "log10(L)  -> slope = +1.00", (150.0, 220.0, 320.0, 600.0)),
        )
    ):
        px0 = 64 + sub_i * 410
        px1 = px0 + 382
        py0, py1 = 152, 526
        draw.rectangle([px0, py0, px1, py1], fill=CARD_DARK, outline=GRID, width=1)
        rot_e = s1[key]["CBR-ROTOR (Wave Ctrl)"]
        m2_e = s1[key]["CBR-MATCH2"]
        ver_e = s1[key]["Polytope Vernier Fold"]
        lx = np.log10(np.asarray(rot_e[x_key], dtype=np.float64))
        ly_exp = np.log10(np.asarray(rot_e["dx_expected"], dtype=np.float64))
        x_lo, x_hi = float(np.min(lx)) - 0.05, float(np.max(lx)) + 0.05
        y_lo, y_hi = float(np.min(ly_exp)) - 0.12, float(np.max(ly_exp)) + 0.12
        _polyline(draw, lx, ly_exp, (x_lo, x_hi, px0 + 28, px1 - 16), (y_lo, y_hi, py0 + 20, py1 - 24), MUTED, width=1)
        for entry, col in ((ver_e, CYAN), (m2_e, AMBER), (rot_e, EMERALD)):
            ly = np.log10(np.maximum(1e-3, np.asarray(entry["dx_measured"], dtype=np.float64)))
            for xv, yv in zip(lx, ly, strict=True):
                dpx = px0 + 28 + (xv - x_lo) / (x_hi - x_lo) * (px1 - px0 - 44)
                dpy = py1 - 24 - (yv - y_lo) / (y_hi - y_lo) * (py1 - py0 - 44)
                draw.ellipse([dpx - 4, dpy - 4, dpx + 4, dpy + 4], fill=col)
            _polyline(draw, lx, ly, (x_lo, x_hi, px0 + 28, px1 - 16), (y_lo, y_hi, py0 + 20, py1 - 24), col, width=2)
        for tv in x_ticks:
            tx = px0 + 28 + (math.log10(tv) - x_lo) / (x_hi - x_lo) * (px1 - px0 - 44)
            draw.text((tx - 10, py1 - 18), f"{tv:g}", fill=MUTED, font=f_mono)
        draw.text((px0 + 10, py0 + 6), lbl, fill=FG, font=f_mono)
        draw.text(
            (px0 + 10, 540),
            f"ROTOR={rot_e['slope']:+.3f} (R2={rot_e['r2']:.4f})",
            fill=EMERALD,
            font=f_mono,
        )
        draw.text((px0 + 10, 558), f"MATCH2={m2_e['slope']:+.3f}  Vernier={ver_e['slope']:+.3f}", fill=MUTED, font=f_mono)

    # Panel 1B: 3-column locked raw counts for d/a = 3 missing order m = +-3
    mo = s1["missing_order_d_over_a_3"]
    xs_mo = np.asarray(mo["bin_centers"], dtype=np.float64)
    c_l = np.asarray(mo["CBR-ROTOR (Wave Ctrl)"]["c_left"], dtype=np.float64)
    c_r = np.asarray(mo["CBR-ROTOR (Wave Ctrl)"]["c_right"], dtype=np.float64)
    c_b = np.asarray(mo["CBR-ROTOR (Wave Ctrl)"]["c_both"], dtype=np.float64)
    inc = c_l + c_r
    y_max_mo = float(max(np.max(c_b), 10.0)) * 1.15
    for ci, (ctitle, arr, col) in enumerate(
        (
            ("1. Left Closed (10k)", c_r, CYAN),
            ("2. Right Closed (10k)", c_l, ORANGE),
            ("3. Both Open (20k, 2.000x)", c_b, EMERALD),
        )
    ):
        cx0 = 938 + ci * 274
        cx1 = cx0 + 260
        cy0, cy1 = 152, 526
        draw.rectangle([cx0, cy0, cx1, cy1], fill=CARD_DARK, outline=GRID, width=1)
        draw.text((cx0 + 8, cy0 + 8), ctitle, fill=FG, font=f_mono)
        px0, px1, py0, py1 = cx0 + 10, cx1 - 10, cy0 + 30, cy1 - 24
        for mx in (-150.0, 150.0):
            sx = px0 + (mx + 250.0) / 500.0 * (px1 - px0)
            _dashed_line(draw, (sx, py0), (sx, py1), ROSE, width=1, dash=4, gap=4)
        _bars(draw, xs_mo, arr, (-250.0, 250.0, px0, px1), (0.0, y_max_mo, py0, py1), col)
        if ci == 2:
            _polyline(draw, xs_mo, inc, (-250.0, 250.0, px0, px1), (0.0, y_max_mo, py0, py1), MUTED, width=1)
        draw.text((cx0 + 10, py1 + 5), "-250       0      +250", fill=MUTED, font=f_mono)
    draw.text(
        (940, 540),
        f"ROTOR m=+-3 ratio: {mo['CBR-ROTOR (Wave Ctrl)']['m3_ratio']*100:.2f}% (target <2%)  |  MATCH2 m=+-3: {mo['CBR-MATCH2']['m3_ratio']*100:.2f}%",
        fill=FG,
        font=f_mono,
    )
    draw.text((940, 558), f"Locked Y max = {int(round(y_max_mo))} counts/bin across all 3 columns  |  Area ratio = {mo['CBR-ROTOR (Wave Ctrl)']['area_ratio']:.3f}x", fill=MUTED, font=f_mono)

    # Panel 2A: single-slit side lobes (0..15% zoomed) + 1/a inset
    prof = s2["sinc_profiles_a6"]
    xn = np.asarray(prof["x_norm"], dtype=np.float64)
    px0, px1, py0, py1 = 64, 598, 676, 1054
    draw.rectangle([px0, py0, px1, py1], fill=CARD_DARK, outline=GRID, width=1)
    for zx in (1.0, 2.0, 3.0):
        sx = px0 + zx / 3.2 * (px1 - px0)
        _dashed_line(draw, (sx, py0), (sx, py1), CYAN, width=1, dash=4, gap=4)
    # Reference 4.72% line
    y472 = py1 - (4.72 / 15.0) * (py1 - py0)
    _dashed_line(draw, (px0, y472), (px1, y472), MUTED, width=1, dash=5, gap=5)
    draw.text((px0 + 8, y472 - 14), "4.72% sinc^2", fill=MUTED, font=f_mono)
    _polyline(draw, xn, np.asarray(prof["Polytope Vernier Fold"]), (0.0, 3.2, px0, px1), (0.0, 15.0, py0, py1), CYAN, width=2)
    _polyline(draw, xn, np.asarray(prof["CBR-MATCH2"]), (0.0, 3.2, px0, px1), (0.0, 15.0, py0, py1), AMBER, width=2)
    _polyline(draw, xn, np.asarray(prof["CBR-ROTOR (Wave Ctrl)"]), (0.0, 3.2, px0, px1), (0.0, 15.0, py0, py1), EMERALD, width=3)
    for uv in (0.0, 1.0, 1.43, 2.0, 3.0):
        tx = px0 + uv / 3.2 * (px1 - px0)
        draw.text((tx - 10, py1 + 6), f"{uv:g}", fill=MUTED, font=f_mono)
    # Inset: 1/a slope table
    ix0, ix1, iy0, iy1 = 618, 862, 676, 1054
    draw.rectangle([ix0, iy0, ix1, iy1], fill=CARD_DARK, outline=GRID, width=1)
    draw.text((ix0 + 12, iy0 + 12), "1/a First-Zero Slope", fill=CYAN, font=f_h)
    ia = s2["inv_a_sweep"]
    for ri, (mname, col) in enumerate((("CBR-ROTOR (Wave Ctrl)", EMERALD), ("CBR-MATCH2", AMBER), ("Polytope Vernier Fold", CYAN))):
        ent = ia[mname]
        p6 = [p for p in ent["per_a"] if abs(p["a"] - 6.0) < 1e-9][0]
        yy = iy0 + 52 + ri * 104
        draw.text((ix0 + 12, yy), mname.replace(" (Wave Ctrl)", ""), fill=col, font=f_mono)
        draw.text((ix0 + 12, yy + 20), f"slope={ent['slope']:.3f} R2={ent['r2']:.4f}", fill=FG, font=f_mono)
        draw.text((ix0 + 12, yy + 40), f"lobe1={p6['lobe1_pct']:.2f}%  lobe2={p6['lobe2_pct']:.2f}%", fill=MUTED, font=f_mono)
        draw.text((ix0 + 12, yy + 60), f"u=0.5={p6['u05_flat_top_pct']:.1f}%  ctr={p6['central_lobe_pct']:.1f}%", fill=MUTED, font=f_mono)
    draw.text((64, 1080), "a = 6.0 (x1 = 100.0): ROTOR hits 4.72% & 90.3% central lobe; MATCH2 flat-tops (100%) & doubles side lobe (~11%).", fill=FG, font=f_mono)

    # Panel 2B: Two-way Fresnel N_F collapse + high-N_F edge ripple inset
    fc = s2["fresnel_collapse"]
    nf_log = np.log10(np.asarray(fc["nf_vals"], dtype=np.float64))
    px0, px1, py0, py1 = 948, 1408, 676, 1054
    draw.rectangle([px0, py0, px1, py1], fill=CARD_DARK, outline=GRID, width=1)
    y_max_f = 4.6
    for key, col in (("CBR-MERGE", ROSE), ("CBR-MATCH2", AMBER), ("CBR-ROTOR", EMERALD)):
        wa = np.asarray(fc[key]["w50_vary_a_norm"], dtype=np.float64)
        wl = np.asarray(fc[key]["w50_vary_l_norm"], dtype=np.float64)
        _polyline(draw, nf_log, wa, (-1.4, 1.3, px0 + 28, px1 - 14), (0.0, y_max_f, py0 + 20, py1 - 24), col, width=2)
        for xv, yv in zip(nf_log, wl, strict=True):
            dpx = px0 + 28 + (xv + 1.4) / 2.7 * (px1 - px0 - 42)
            dpy = py1 - 24 - min(1.0, yv / y_max_f) * (py1 - py0 - 44)
            draw.ellipse([dpx - 4, dpy - 4, dpx + 4, dpy + 4], outline=col, fill=CARD_DARK, width=2)
    draw.text((px0 + 10, py0 + 6), "W50 / sqrt(lam*L): line=vary a, dots=vary L", fill=MUTED, font=f_mono)
    draw.text((px0 + 10, py1 - 18), "log10(N_F): -1.3 (Fraunhofer) -> +1.2 (Fresnel)", fill=MUTED, font=f_mono)

    # High-N_F = 16 edge ripple inset
    hn = fc["high_nf_16"]
    ix0, ix1, iy0, iy1 = 1428, 1748, 676, 1054
    draw.rectangle([ix0, iy0, ix1, iy1], fill=CARD_DARK, outline=GRID, width=1)
    draw.text((ix0 + 10, iy0 + 8), "ROTOR N_F = 16 Edge Ripple", fill=EMERALD, font=f_mono)
    xa = np.asarray(hn["x_over_a"], dtype=np.float64)
    ia_o = np.asarray(hn["i_over_open"], dtype=np.float64)
    for ex in (-0.5, 0.5):
        sx = ix0 + 16 + (ex + 1.0) / 2.0 * (ix1 - ix0 - 32)
        _dashed_line(draw, (sx, iy0 + 30), (sx, iy1 - 28), ROSE, width=1, dash=4, gap=4)
    _polyline(draw, xa, ia_o, (-1.0, 1.0, ix0 + 16, ix1 - 16), (0.0, 1.65, iy0 + 30, iy1 - 28), EMERALD, width=2)
    draw.text((ix0 + 12, iy1 - 22), f"edge={hn['edge_ratio_at_half_a']:.2f} peak={hn['overshoot_ratio']:.2f}x", fill=FG, font=f_mono)

    draw.text(
        (948, 1080),
        f"ROTOR collapse diff={fc['CBR-ROTOR']['max_collapse_diff']:.3f}  min @ N_F={fc['CBR-ROTOR']['min_nf']:.1f}  on-axis(N_F=3)={hn['on_axis_nf3_ratio']:.2f}x",
        fill=FG,
        font=f_mono,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def render_stage3_512_airy_png(out_path: Path, stage3: dict[str, Any]) -> None:
    """512x512 3D circular-pinhole Airy gallery + rotated-square control + radial Bessel fit."""
    w, h = 1800, 1100
    img = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(img)
    f_title = _load_font(SANS_BOLD, 28)
    f_sub = _load_font(SANS_REG, 15)
    f_h = _load_font(SANS_BOLD, 17)
    f_mono = _load_font(MONO_REG, 12)

    sh = stage3["showcase_512"]
    rot_s = sh["rotor"]
    m2_s = sh["match2"]
    iso = stage3["isotropy_controls"]
    inv_d = stage3["inv_d_sweep"]

    draw.text((34, 20), f"Stage 3: 512x512 3D Circular-Pinhole Airy Rings ({sh['n_tx_photons']:,} Conserved Photons, 0 Deleted)", fill=FG, font=f_title)
    draw.text(
        (34, 58),
        f"D = {sh['diameter']:.0f}, L = {sh['screen_distance_L']:.0f}, N_a = {sh['n_aperture_points']:,} Fibonacci sunflower  |  lam*L/D = {sh['lambda_L_over_D']:.0f}  |  Zero 3D bulk grid",
        fill=MUTED,
        font=f_sub,
    )

    # Top row: 4 heatmap tiles (ROTOR 512, MATCH2 512, Square 0 deg, Square 45 deg)
    tiles = [
        (30, stage3["_raw_quotas"]["rotor"], f"1. CBR-ROTOR (512x512, {sh['n_tx_photons']//1_000_000}M Hits)", EMERALD, f"r1={rot_s['r1_dark']:.3f}  ring1={rot_s['ring1_pct']:.2f}%  CV={rot_s['azimuthal_cv_pct']:.2f}%"),
        (468, stage3["_raw_quotas"]["match2"], f"2. CBR-MATCH2 (512x512, {sh['n_tx_photons']//1_000_000}M Hits)", AMBER, f"r1={m2_s['r1_dark']:.3f}  ring1={m2_s['ring1_pct']:.2f}%  min={m2_s['r1_dark_min_pct']:.2f}%"),
        (906, stage3["_raw_sq0"], "3. Square Pinhole (0 deg)", CYAN, f"card/diag = {iso['square_0deg_card_over_diag']:.2f}x (cross on axes)"),
        (1344, stage3["_raw_sq45"], "4. Square Pinhole (45 deg)", VIOLET, f"card/diag = {iso['square_45deg_card_over_diag']:.2f}x (cross rotates!)"),
    ]
    for tx, arr_2d, ttitle, col, foot in tiles:
        draw.rounded_rectangle([tx, 98, tx + 422, 578], radius=12, fill=CARD, outline=col, width=2)
        draw.text((tx + 14, 110), ttitle, fill=col, font=f_h)
        tile = _inferno_rgb(arr_2d, gamma=0.30).resize((392, 392), Image.Resampling.BILINEAR)
        img.paste(tile, (tx + 15, 142))
        draw.rectangle([tx + 15, 142, tx + 407, 534], outline=GRID, width=1)
        draw.text((tx + 16, 546), foot, fill=FG, font=f_mono)

    # Bottom-left: Radial profile vs exact Bessel Airy (zoomed 0..6%)
    draw.rounded_rectangle([30, 604, 1180, 1072], radius=12, fill=CARD, outline=GRID, width=2)
    draw.text((52, 620), "Radial Profile vs. Exact Bessel Airy [2 J1(pi*u)/(pi*u)]^2  (Zoomed 0..6% of Peak)", fill=CYAN, font=f_h)
    px0, px1, py0, py1 = 80, 1152, 660, 1018
    draw.rectangle([px0, py0, px1, py1], fill=CARD_DARK, outline=GRID, width=1)
    u_g = np.asarray(rot_s["u_grid"], dtype=np.float64)
    p_airy = np.asarray(sh["exact_airy_pct"], dtype=np.float64)
    p_rot = np.asarray(rot_s["radial_profile_pct"], dtype=np.float64)
    p_m2 = np.asarray(m2_s["radial_profile_pct"], dtype=np.float64)
    p_mrg = np.asarray(sh["merge"]["radial_profile_pct"], dtype=np.float64)
    for rx in (1.2197, 2.2331, 3.2383):
        sx = px0 + rx / 3.5 * (px1 - px0)
        _dashed_line(draw, (sx, py0), (sx, py1), CYAN, width=1, dash=4, gap=4)
    _polyline(draw, u_g, p_mrg, (0.0, 3.5, px0, px1), (0.0, 6.0, py0, py1), ROSE, width=2)
    _polyline(draw, u_g, p_m2, (0.0, 3.5, px0, px1), (0.0, 6.0, py0, py1), AMBER, width=2)
    _polyline(draw, u_g, p_airy, (0.0, 3.5, px0, px1), (0.0, 6.0, py0, py1), FG, width=2)
    _polyline(draw, u_g, p_rot, (0.0, 3.5, px0, px1), (0.0, 6.0, py0, py1), EMERALD, width=3)
    draw.text((px0 + 360, py0 + 12), "Green = ROTOR   White = Exact Bessel   Amber = MATCH2   Red = MERGE", fill=FG, font=f_mono)
    for uv in (0.0, 0.5, 1.0, 1.22, 1.64, 2.23, 2.68, 3.24):
        tx = px0 + uv / 3.5 * (px1 - px0)
        draw.text((tx - 12, py1 + 6), f"{uv:.2f}", fill=MUTED, font=f_mono)
    draw.text((54, 1044), f"ROTOR zeros: r1={rot_s['r1_dark']:.3f}, r2/r1={rot_s['r2_over_r1']:.3f} (1.831), r3/r1={rot_s['r3_over_r1']:.3f} (2.655)  |  ring2={rot_s['ring2_pct']:.2f}% (0.42%)", fill=FG, font=f_mono)

    # Bottom-right: 1/D sweep + Encircled Energy + Rule #0 ledger
    draw.rounded_rectangle([1208, 604, 1770, 1072], radius=12, fill=CARD, outline=GRID, width=2)
    draw.text((1230, 620), "1/D Scaling & Rule #0 Ledger", fill=AMBER, font=f_h)
    lx0, lx1, ly0, ly1 = 1244, 1742, 660, 888
    draw.rectangle([lx0, ly0, lx1, ly1], fill=CARD_DARK, outline=GRID, width=1)
    ld = np.log10(np.asarray(inv_d["d_vals"], dtype=np.float64))
    lr_r = np.log10(np.asarray(inv_d["r1_phys_rotor"], dtype=np.float64))
    lr_m = np.log10(np.asarray(inv_d["r1_phys_match2"], dtype=np.float64))
    x_lo, x_hi = float(np.min(ld)) - 0.05, float(np.max(ld)) + 0.05
    y_lo, y_hi = float(np.min(lr_r)) - 0.08, float(np.max(lr_r)) + 0.08
    _polyline(draw, ld, lr_m, (x_lo, x_hi, lx0 + 28, lx1 - 16), (y_lo, y_hi, ly0 + 20, ly1 - 24), AMBER, width=2)
    _polyline(draw, ld, lr_r, (x_lo, x_hi, lx0 + 28, lx1 - 16), (y_lo, y_hi, ly0 + 20, ly1 - 24), EMERALD, width=3)
    for xv, yv in zip(ld, lr_r, strict=True):
        dpx = lx0 + 28 + (xv - x_lo) / (x_hi - x_lo) * (lx1 - lx0 - 44)
        dpy = ly1 - 24 - (yv - y_lo) / (y_hi - y_lo) * (ly1 - ly0 - 44)
        draw.ellipse([dpx - 5, dpy - 5, dpx + 5, dpy + 5], fill=EMERALD)
    draw.text((lx0 + 12, ly0 + 8), f"D = 16, 28, 48  ->  slope = {inv_d['slope_rotor']:.3f} (R2={inv_d['r2_rotor']:.5f})", fill=FG, font=f_mono)
    draw.text((lx0 + 12, ly1 - 18), "log10(D) vs log10(R1_dark)  [target -1.000]", fill=MUTED, font=f_mono)

    lines = [
        f"ROTOR N_tx = {rot_s['n_tx']:,}  |  N_det = {rot_s['n_detected']:,}  |  0-bin hits = {rot_s['zero_bin_hits']}",
        f"Core (<=r1, u<=3.5):    ROTOR {rot_s['encircled_r1_pct']:.2f}%  (Airy frame: {rot_s['expected_in_frame_r1_pct']:.1f}%)",
        f"Core encircled (<=r1):  MATCH2 {m2_s['encircled_r1_pct']:.2f}%  (ring1: {m2_s['ring1_pct']:.2f}%)",
        f"32-sector CV (ring1):   ROTOR {rot_s['azimuthal_cv_pct']:.2f}%  |  MATCH2 {m2_s['azimuthal_cv_pct']:.2f}%",
        f"Sunflower vs Lattice:   MATCH2 {iso['match2_sunflower_aniso_pct']:.1f}% vs {iso['match2_lattice_aniso_pct']:.1f}%",
        f"Field runtime (512^2):  ROTOR {rot_s['field_elapsed_s']:.2f}s  |  MATCH2 {m2_s['field_elapsed_s']:.2f}s",
    ]
    for li, ln in enumerate(lines):
        draw.text((1234, 906 + li * 25), ln, fill=EMERALD if li in (0, 1) else FG, font=f_mono)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def render_stage3_airy_buildup_gif(out_path: Path, stage3: dict[str, Any]) -> None:
    """Shot-by-shot 512x512 2D pinhole photon build-up GIF (N = 100 -> 10,000,000)."""
    w, h = 1280, 580
    f_title = _load_font(SANS_BOLD, 24)
    f_sub = _load_font(SANS_REG, 14)
    f_h = _load_font(SANS_BOLD, 16)
    f_mono = _load_font(MONO_REG, 12)

    q_rot = stage3["_raw_quotas"]["rotor"].ravel()
    q_m2 = stage3["_raw_quotas"]["match2"].ravel()
    side = stage3["_raw_quotas"]["rotor"].shape[0]
    n_tot = int(np.sum(q_rot))

    # Deterministic golden-stride sample stream for progressive rendering.
    stride = _golden_stride_coprime(n_tot)
    counts_seq = [100, 500, 2000, 6000, 15_000, 40_000, 100_000, 250_000, 500_000, 1_000_000, n_tot]
    if n_tot < 1_000_000:
        counts_seq = [c for c in counts_seq if c < n_tot] + [n_tot]
    cum_rot = np.cumsum(q_rot)
    cum_m2 = np.cumsum(q_m2)

    frames: list[Image.Image] = []
    for n_now in counts_seq:
        if n_now == n_tot:
            acc_rot = q_rot.reshape((side, side))
            acc_m2 = q_m2.reshape((side, side))
        else:
            shots = (np.arange(n_now, dtype=np.int64) * stride) % n_tot
            idx_r = np.searchsorted(cum_rot, shots, side="right")
            idx_m = np.searchsorted(cum_m2, shots, side="right")
            acc_rot = np.bincount(idx_r, minlength=side * side).reshape((side, side))
            acc_m2 = np.bincount(idx_m, minlength=side * side).reshape((side, side))

        img = Image.new("RGB", (w, h), BG)
        draw = ImageDraw.Draw(img)
        draw.text((28, 18), f"512x512 3D Pinhole Build-Up: N = {n_now:,} / {n_tot:,} Conserved Photons (0 Deleted)", fill=FG, font=f_title)
        draw.text((28, 52), "Paired with holographic_scaling_rules_and_geometry.png  |  Fibonacci sunflower 2D boundary  |  0 hits in dark zeros", fill=MUTED, font=f_sub)

        rot_s = stage3["showcase_512"]["rotor"]
        m2_s = stage3["showcase_512"]["match2"]
        for px, title, mat, col in (
            (
                28,
                f"CBR-ROTOR  (Airy {rot_s['ring1_pct']:.2f}% ring, {rot_s['r1_dark_min_pct']:.3f}% min)",
                acc_rot,
                EMERALD,
            ),
            (
                660,
                f"CBR-MATCH2  ({m2_s['ring1_pct']:.2f}% ring, {m2_s['r1_dark_min_pct']:.2f}% filled min)",
                acc_m2,
                AMBER,
            ),
        ):
            draw.rounded_rectangle([px, 88, px + 592, 554], radius=12, fill=CARD, outline=col, width=2)
            draw.text((px + 18, 102), title, fill=col, font=f_h)
            tile = _inferno_rgb(mat, gamma=0.30).resize((410, 410), Image.Resampling.BILINEAR)
            img.paste(tile, (px + 91, 132))
            draw.rectangle([px + 91, 132, px + 501, 542], outline=GRID, width=1)
            draw.text((px + 18, 530), f"N_det = {int(np.sum(mat)):,}", fill=MUTED, font=f_mono)
        frames.append(img)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=[600 if n in (100, n_tot) else 260 for n in counts_seq],
        loop=0,
    )

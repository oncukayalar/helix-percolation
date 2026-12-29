"""Pure-Pillow (PIL) visual suite for the Holographic Geometry Stage-0 tournament.

Zero matplotlib imports. Produces:
  1. holographic_stage0_rules_and_geometry.png  (1680 x 960 static plain-English diagram)
  2. holographic_stage0_3col_comparison.png     (1800 x 1260 locked-raw-count 3-column layout)
  3. holographic_stage0_buildup_anim.gif        (1440 x 600 N = 1 -> 25 -> 4000 build-up GIF)
  4. holographic_stage0_killer_tournament.png   (1800 x 1060 K1-K4 + Fresnel U-waist panel)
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
        draw.line(
            [(p0[0] + ux * pos, p0[1] + uy * pos), (p0[0] + ux * end, p0[1] + uy * end)],
            fill=color,
            width=width,
        )
        pos += dash + gap


def _draw_polyline(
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


def _draw_bars(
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
    bar_w = max(1.0, (px1 - px0) / max(1, len(xs_s)) * 0.88)
    for xv, yv in zip(xs_s, ys_s, strict=True):
        if yv <= 0:
            continue
        px = px0 + (xv - x0) / max(1e-12, x1 - x0) * (px1 - px0)
        py = py1 - min(1.0, max(0.0, (yv - y0) / max(1e-12, y1 - y0))) * (py1 - py0)
        draw.rectangle([px - 0.5 * bar_w, py, px + 0.5 * bar_w, py1], fill=color)


def _draw_pill(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    fg_c: tuple[int, int, int],
    bg_c: tuple[int, int, int],
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> int:
    bb = draw.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    pad_x, pad_y = 10, 4
    draw.rounded_rectangle([x, y, x + tw + 2 * pad_x, y + th + 2 * pad_y], radius=10, fill=bg_c, outline=fg_c, width=1)
    draw.text((x + pad_x, y + pad_y - 1), text, fill=fg_c, font=font)
    return x + tw + 2 * pad_x + 8


def render_rules_and_geometry_png(out_path: Path, tournament_data: dict[str, Any]) -> None:
    """Static plain-English diagram explaining Rule #0 funnels, fiber routing & the Trilemma."""
    w, h = 1680, 960
    img = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(img)

    f_title = _load_font(SANS_BOLD, 28)
    f_sub = _load_font(SANS_REG, 15)
    f_h = _load_font(SANS_BOLD, 18)
    f_body = _load_font(SANS_REG, 14)
    f_mono = _load_font(MONO_REG, 12)
    f_badge = _load_font(SANS_BOLD, 12)

    draw.text((34, 22), "Rules & Geometry: Holographic 2D-Boundary Funnel (Rule #0: 1-in = 1-out, Zero Bulk Grid)", fill=FG, font=f_title)
    draw.text(
        (34, 60),
        "Static companion diagram for the Stage-0 animation & 3-column plots  |  Photons only (m = 0)  |  0 deleted, 0 rejected, 0 peak=1 masking",
        fill=MUTED,
        font=f_sub,
    )

    # Left card: Rule #0 Funnel vs Banned Sieve
    draw.rounded_rectangle([30, 102, 810, 560], radius=14, fill=CARD, outline=GRID, width=2)
    draw.text((54, 120), "1. Geometric Funnel (ALLOWED) vs. Sieve / Deletion (BANNED)", fill=CYAN, font=f_h)

    # Top sub-box: Allowed Funnel
    draw.rounded_rectangle([54, 162, 786, 336], radius=10, fill=CARD_DARK, outline=EMERALD, width=2)
    _draw_pill(draw, 72, 174, "RULE #0: 100% CONSERVED FUNNEL", EMERALD, (16, 46, 36), f_badge)
    draw.text((335, 178), "Dark bins have ZERO incoming fibers (not deleted hits!)", fill=FG, font=f_body)
    # Draw slit fibers funneling into bright peaks, avoiding dark bands
    sx, ex = 110, 680
    for i, fy in enumerate(np.linspace(214, 314, 9)):
        # Route every fiber into one of 3 bright bands: 222, 264, 306
        target_y = [220, 226, 260, 264, 264, 268, 264, 302, 308][i]
        draw.ellipse([sx - 4, fy - 4, sx + 4, fy + 4], fill=ORANGE)
        draw.line([(sx, fy), (390, fy), (ex, target_y)], fill=EMERALD, width=2)
        draw.ellipse([ex - 4, target_y - 4, ex + 4, target_y + 4], fill=EMERALD)
    for dy_dark in (243, 285):
        draw.rectangle([ex - 12, dy_dark - 10, ex + 12, dy_dark + 10], fill=(42, 18, 26), outline=ROSE, width=1)
        draw.text((ex + 22, dy_dark - 8), "0 fibers", fill=ROSE, font=f_mono)
    draw.text((78, 316), "9 in (slits)  ->  9 routed  ->  9 detected (2x area, 4x peaks)", fill=EMERALD, font=f_mono)

    # Bottom sub-box: Banned Sieve
    draw.rounded_rectangle([54, 358, 786, 536], radius=10, fill=CARD_DARK, outline=ROSE, width=2)
    _draw_pill(draw, 72, 370, "BANNED: REJECTION SAMPLING / ABSORPTION", ROSE, (52, 18, 28), f_badge)
    draw.text((385, 374), "Deleting dark hits fakes zeroes and breaks Rule #0", fill=FG, font=f_body)
    for i, fy in enumerate(np.linspace(410, 500, 7)):
        draw.ellipse([sx - 4, fy - 4, sx + 4, fy + 4], fill=ORANGE)
        if i in (2, 4):
            draw.line([(sx, fy), (540, fy)], fill=ROSE, width=2)
            draw.line([(532, fy - 8), (548, fy + 8)], fill=ROSE, width=3)
            draw.line([(532, fy + 8), (548, fy - 8)], fill=ROSE, width=3)
            draw.text((560, fy - 7), "DROPPED (ILLEGAL)", fill=ROSE, font=f_mono)
        else:
            draw.line([(sx, fy), (ex, fy)], fill=MUTED, width=2)
    draw.text((78, 510), "7 in -> 2 destroyed -> 5 detected (NEVER fake losses with peak=1.0!)", fill=ROSE, font=f_mono)

    # Right card: 1-Slit vs 2-Slit Chord-Branchial Boundary Encoding
    draw.rounded_rectangle([840, 102, 1650, 560], radius=14, fill=CARD, outline=GRID, width=2)
    draw.text((864, 120), "2. Zero-Bulk-Grid 2D Boundary Encoding (Shot #1 Switch)", fill=CYAN, font=f_h)

    # 1 slit diagram
    draw.rounded_rectangle([864, 162, 1626, 336], radius=10, fill=CARD_DARK, outline=GRID, width=1)
    draw.text((882, 174), "A. 1 Slit Open  (Left only)  |  No cross-chords -> smooth 1-slit envelope", fill=ORANGE, font=f_body)
    wall_x, scr_x = 1040, 1490
    draw.rectangle([wall_x - 6, 204, wall_x + 6, 240], fill=(71, 85, 105))
    draw.rectangle([wall_x - 6, 266, wall_x + 6, 326], fill=(71, 85, 105))
    draw.line([(scr_x, 204), (scr_x, 326)], fill=CYAN, width=3)
    for ay in (246, 253, 260):
        draw.ellipse([wall_x - 4, ay - 4, wall_x + 4, ay + 4], fill=ORANGE)
        for ty in (220, 246, 264, 282, 306):
            draw.line([(wall_x + 4, ay), (scr_x - 2, ty)], fill=(120, 82, 48), width=1)
    draw.text((1504, 245), "Area = 1.000x", fill=ORANGE, font=f_mono)
    draw.text((1504, 267), "h_X has L only", fill=MUTED, font=f_mono)

    # 2 slits diagram
    draw.rounded_rectangle([864, 358, 1626, 536], radius=10, fill=CARD_DARK, outline=GRID, width=1)
    draw.text((882, 370), "B. Both Slits Open  (Shot #1)  |  L + R chords meet inside h_X[c] -> >= 31.8% rerouted!", fill=EMERALD, font=f_body)
    draw.rectangle([wall_x - 6, 400, wall_x + 6, 422], fill=(71, 85, 105))
    draw.rectangle([wall_x - 6, 444, wall_x + 6, 478], fill=(71, 85, 105))
    draw.rectangle([wall_x - 6, 500, wall_x + 6, 526], fill=(71, 85, 105))
    draw.line([(scr_x, 400), (scr_x, 526)], fill=EMERALD, width=3)
    for ay in (428, 438):
        draw.ellipse([wall_x - 4, ay - 4, wall_x + 4, ay + 4], fill=ORANGE)
        draw.line([(wall_x + 4, ay), (scr_x - 2, 461)], fill=ORANGE, width=2)
        draw.line([(wall_x + 4, ay), (scr_x - 2, 434)], fill=ROSE, width=1)
    for ay in (484, 494):
        draw.ellipse([wall_x - 4, ay - 4, wall_x + 4, ay + 4], fill=CYAN)
        draw.line([(wall_x + 4, ay), (scr_x - 2, 461)], fill=CYAN, width=2)
        draw.line([(wall_x + 4, ay), (scr_x - 2, 488)], fill=ROSE, width=1)
    draw.ellipse([scr_x - 5, 456, scr_x + 5, 466], fill=EMERALD)
    draw.text((1504, 453), "4x bright peak", fill=EMERALD, font=f_mono)
    draw.ellipse([scr_x - 4, 430, scr_x + 4, 438], outline=ROSE, fill=CARD_DARK, width=2)
    draw.ellipse([scr_x - 4, 484, scr_x + 4, 492], outline=ROSE, fill=CARD_DARK, width=2)
    draw.text((1504, 426), "0 fibers (dark)", fill=ROSE, font=f_mono)
    draw.text((1504, 480), "Area = 2.000x", fill=EMERALD, font=f_mono)
    draw.text((882, 514), "Zero 3D bulk cells stored (< 10 MB vs ~34 GB bulk grid). Alternation keeps A only -> L + R sum.", fill=MUTED, font=f_mono)

    # Bottom banner: 3 Kernels side by side (The Zero-Wave Trilemma)
    draw.rounded_rectangle([30, 586, 1650, 944], radius=14, fill=CARD, outline=GRID, width=2)
    draw.text((54, 606), "3. Why Only a 2D Clock Hand Passes Every Optical Law (Stage-0 Tournament Map)", fill=AMBER, font=f_h)

    k_m2 = tournament_data["killers"]["CBR-MATCH2"]
    k4_m2 = tournament_data["k4_pinhole_2d"]["match2"]
    k2_pct = k_m2["k2_sorkin_3slit"]["zero_1_3_ratio"] * 100.0
    r1_pct = k4_m2["first_ring_pct"]
    cols = [
        (
            54,
            "Pure Positive / Funnel Geometry",
            ROSE,
            "MERGE, Sierpinski 3a, AdS RT, XOR 2A, Vernier",
            [
                "Weights only ADD (never subtract).",
                "Rule #0 forces cross-term integral = 0,",
                "so a positive kernel hits a floor (1/N_T)",
                "or makes flat boxcars / triangle waves.",
                "Result: passes 2.000x, FAILS real optics.",
            ],
            "Zero-Wave: CLEAN",
        ),
        (
            596,
            "Antipodal Branch Matching (MATCH2)",
            AMBER,
            "U^2 = (sum |h_c - h_{c+H}|)^2  (exact int64)",
            [
                "Pairs ticks c <-> c + N_T/2 (half-period).",
                "Exact 2-slit zeros, 1/a, Fresnel U-waist",
                "(min near N_F ~ 2), and u^-2 / u^-3 tails!",
                f"BUT: 3-slit zero = {k2_pct:.1f}% BRIGHT, slit flat",
                f"top, and disc 1st ring {r1_pct:.2f}% (not 1.75%).",
            ],
            "Zero-Wave: BORDERLINE",
        ),
        (
            1138,
            "2D Clock-Hand Chords (CBR-ROTOR)",
            EMERALD,
            "|sum h_c * (P_c, Q_c)|^2 = det(Psi, J*Psi)",
            [
                "Each chord carries a 2D arrow turning",
                "once per wavelength (angle = 2*pi*r/lam).",
                "Zero PDE, zero complex floats, zero bulk",
                "grid, exact Rule #0 conservation!",
                "Passes K1 flip, K2 k3=0, K3 hair, K4 Airy.",
            ],
            "Category (ii): Wave Encoding",
        ),
    ]
    for cx, title, col, subtitle, lines, tag in cols:
        draw.rounded_rectangle([cx, 646, cx + 488, 906], radius=10, fill=CARD_DARK, outline=col, width=2)
        draw.text((cx + 18, 662), title, fill=col, font=f_h)
        draw.text((cx + 18, 688), subtitle, fill=MUTED, font=f_mono)
        for li, line in enumerate(lines):
            draw.text((cx + 18, 722 + li * 25), line, fill=FG, font=f_body)
        _draw_pill(draw, cx + 18, 862, tag, col, (22, 30, 46), f_badge)

    # Summary strip from live tournament results
    s_info = tournament_data.get("summary_line", "All 9 tournament models conserve Rule #0 (1-in = 1-out, 0 deleted, 2.000x area).")
    draw.text((54, 916), s_info, fill=MUTED, font=f_mono)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def render_3col_comparison_png(out_path: Path, tournament_data: dict[str, Any]) -> None:
    """3-column area-conserved slit comparison (LOCKED raw-count y-axis across all 3 columns)."""
    w, h = 1800, 1260
    img = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(img)

    f_title = _load_font(SANS_BOLD, 28)
    f_sub = _load_font(SANS_REG, 15)
    f_row = _load_font(SANS_BOLD, 17)
    f_h = _load_font(SANS_BOLD, 14)
    f_mono = _load_font(MONO_REG, 11)
    f_badge = _load_font(SANS_BOLD, 11)

    draw.text((34, 20), "Stage-0 3-Column Slit Layout — Locked Raw-Count Y-Axis (Rule #0 Area Conserved)", fill=FG, font=f_title)
    draw.text(
        (34, 58),
        "Col 1: Left Slit Closed (2,000)  |  Col 2: Right Slit Closed (2,000)  |  Col 3: Both Slits Open (4,000 = 2.000x area, 4x peaks, dashed = L+R, dotted = Alternating)",
        fill=MUTED,
        font=f_sub,
    )

    by_name = {m["model_name"]: m for m in tournament_data["stage0_models"]}
    rows = [
        ("CBR-ROTOR (Wave Ctrl)", "Row 1 — 2D Real Clock-Hand Control (Category ii: exact Huygens-Fresnel, zero PDE)", EMERALD),
        ("CBR-MATCH2", "Row 2 — Antipodal Branch Matching U^2 (strict non-linear half-period zone rule)", AMBER),
        ("Polytope Vernier Fold", "Row 3 — Cube-Diagonal Radon Shadow + Fringe Cell Fold (zero trig, triangle fringes)", CYAN),
        ("AdS/CFT RT Funnel", "Row 4 — Crofton Geodesics + Connected RT Dome 2:1 Funnel (1 dark pair, zero lambda)", VIOLET),
    ]

    x_min_plot, x_max_plot = -105.0, 105.0
    col_x0 = [30, 620, 1210]
    col_w = 560
    row_y0 = [98, 386, 674, 962]
    row_h = 270

    for ri, (mname, row_title, col_both) in enumerate(rows):
        entry = by_name[mname]
        y0 = row_y0[ri]
        xs = np.asarray(entry["profiles"]["bin_centers"], dtype=np.float64)
        c_l = np.asarray(entry["profiles"]["c_left"], dtype=np.float64)
        c_r = np.asarray(entry["profiles"]["c_right"], dtype=np.float64)
        c_b = np.asarray(entry["profiles"]["c_both"], dtype=np.float64)
        c_a = np.asarray(entry["profiles"]["c_alt"], dtype=np.float64)
        inc = c_l + c_r

        # LOCKED raw-count Y max across all 3 columns!
        y_max = float(max(np.max(c_b), np.max(c_l), np.max(c_r), 10.0)) * 1.16

        draw.text((34, y0 + 2), row_title, fill=col_both, font=f_row)
        gates = entry["gates"]
        m1 = entry["m1_both"]
        m2 = entry["m2_both"]
        m4 = entry["m4_ledger"]
        px = 1110
        for gk, glbl in (("0a_alternating", "0a"), ("0b_first25", "0b"), ("0c_low_flux", "0c"), ("0e_rule0_ledger", "0e")):
            ok = gates[gk]
            px = _draw_pill(draw, px, y0, f"{glbl} {'PASS' if ok else 'FAIL'}", EMERALD if ok else ROSE, (18, 34, 30) if ok else (44, 18, 26), f_badge)
        draw.text(
            (1420, y0 + 5),
            f"V={m1['v_mle']:.2f}  H3={m2['h3_ratio']:.2f}  Area={m4['area_ratio_both_vs_single']:.3f}x  rej={m4['n_rejected_total']}",
            fill=MUTED,
            font=f_mono,
        )

        specs = [
            ("1. Left Slit Closed  (Right only, 1.000x)", c_r, CYAN),
            ("2. Right Slit Closed  (Left only, 1.000x)", c_l, ORANGE),
            ("3. Both Slits Open  (2.000x area)", c_b, col_both),
        ]
        for ci, (ctitle, arr, c_col) in enumerate(specs):
            cx0 = col_x0[ci]
            cy0 = y0 + 28
            cy1 = y0 + row_h - 4
            draw.rounded_rectangle([cx0, cy0, cx0 + col_w, cy1], radius=10, fill=CARD, outline=GRID, width=1)
            draw.text((cx0 + 14, cy0 + 8), ctitle, fill=FG, font=f_h)
            raw_sum = int(np.sum(arr))
            draw.text((cx0 + col_w - 145, cy0 + 9), f"N_det = {raw_sum:,}", fill=MUTED, font=f_mono)

            px0, px1 = cx0 + 46, cx0 + col_w - 16
            py0, py1 = cy0 + 34, cy1 - 24
            draw.rectangle([px0, py0, px1, py1], fill=CARD_DARK, outline=GRID, width=1)

            # Shade pre-registered M3 windows (center, dark +-10, bright1 +-20)
            for wx_lo, wx_hi, shade in (
                (-2.5, 2.5, (20, 42, 34)),
                (-12.5, -7.5, (44, 22, 30)),
                (7.5, 12.5, (44, 22, 30)),
                (-22.5, -17.5, (20, 42, 34)),
                (17.5, 22.5, (20, 42, 34)),
            ):
                sx0 = px0 + (wx_lo - x_min_plot) / (x_max_plot - x_min_plot) * (px1 - px0)
                sx1 = px0 + (wx_hi - x_min_plot) / (x_max_plot - x_min_plot) * (px1 - px0)
                draw.rectangle([sx0, py0 + 1, sx1, py1 - 1], fill=shade)

            # Axis ticks
            for xv in (-100, -50, 0, 50, 100):
                tx = px0 + (xv - x_min_plot) / (x_max_plot - x_min_plot) * (px1 - px0)
                draw.line([(tx, py1), (tx, py1 + 4)], fill=MUTED, width=1)
                draw.text((tx - 12, py1 + 6), f"{xv}", fill=MUTED, font=f_mono)
            draw.text((cx0 + 8, py0 - 2), f"{int(round(y_max))}", fill=MUTED, font=f_mono)
            draw.text((cx0 + 28, py1 - 10), "0", fill=MUTED, font=f_mono)

            _draw_bars(draw, xs, arr, (x_min_plot, x_max_plot, px0, px1), (0.0, y_max, py0, py1), c_col)
            if ci == 2:
                _draw_polyline(draw, xs, inc, (x_min_plot, x_max_plot, px0, px1), (0.0, y_max, py0, py1), (148, 163, 184), width=1)
                # Dotted alternating overlay at every 3rd bin for visual clarity
                for k in range(0, len(xs), 2):
                    if x_min_plot <= xs[k] <= x_max_plot:
                        dpx = px0 + (xs[k] - x_min_plot) / (x_max_plot - x_min_plot) * (px1 - px0)
                        dpy = py1 - min(1.0, c_a[k] / y_max) * (py1 - py0)
                        draw.ellipse([dpx - 1.5, dpy - 1.5, dpx + 1.5, dpy + 1.5], fill=VIOLET)
                # Mark zero-count dark bins near +-10 with hollow red circles
                for zx in (-10.0, 10.0):
                    zi = int(np.argmin(np.abs(xs - zx)))
                    if arr[zi] == 0:
                        zpx = px0 + (xs[zi] - x_min_plot) / (x_max_plot - x_min_plot) * (px1 - px0)
                        draw.ellipse([zpx - 5, py1 - 5, zpx + 5, py1 + 5], outline=ROSE, fill=CARD_DARK, width=2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def render_buildup_gif(out_path: Path, tournament_data: dict[str, Any]) -> None:
    """Cumulative photon build-up GIF (N = 1 -> 25 [0b] -> 4,000) for MATCH2 vs ROTOR."""
    w, h = 1440, 600
    f_title = _load_font(SANS_BOLD, 24)
    f_sub = _load_font(SANS_REG, 14)
    f_h = _load_font(SANS_BOLD, 16)
    f_mono = _load_font(MONO_REG, 12)

    by_name = {m["model_name"]: m for m in tournament_data["stage0_models"]}
    rotor = by_name["CBR-ROTOR (Wave Ctrl)"]
    match2 = by_name["CBR-MATCH2"]
    xs_rot = np.asarray(rotor["profiles"]["screen_x_both"], dtype=np.float64)
    xs_m2 = np.asarray(match2["profiles"]["screen_x_both"], dtype=np.float64)
    bin_edges = np.linspace(-224.0, 224.0, 449)
    bin_c = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    full_rot, _ = np.histogram(xs_rot, bins=bin_edges)
    full_m2, _ = np.histogram(xs_m2, bins=bin_edges)
    y_max_rot = float(max(np.max(full_rot), 10)) * 1.15
    y_max_m2 = float(max(np.max(full_m2), 10)) * 1.15

    frame_counts = [1, 3, 5, 10, 25, 50, 100, 200, 400, 800, 1200, 1600, 2000, 2800, 3400, len(xs_rot)]
    frames: list[Image.Image] = []
    x0_p, x1_p = -90.0, 90.0

    for n_now in frame_counts:
        img = Image.new("RGB", (w, h), BG)
        draw = ImageDraw.Draw(img)
        tag = "  <-- GATE 0b (FIRST 25 FRESH PHOTONS!)" if n_now == 25 else ""
        draw.text((30, 18), f"Shot-by-Shot Build-Up (N = {n_now:,} / {len(xs_rot):,} Photons, 0 Deleted){tag}", fill=AMBER if n_now == 25 else FG, font=f_title)
        draw.text((30, 52), "Paired with holographic_stage0_rules_and_geometry.png  |  Area-conserved raw counts on fixed full-run Y-axis", fill=MUTED, font=f_sub)

        for panel_x, title, hits, y_max, col in (
            (30, "CBR-MATCH2  (Antipodal U^2, Strict Borderline)", xs_m2[:n_now], y_max_m2, AMBER),
            (735, "CBR-ROTOR  (2D Real Clock-Hand, Wave Control)", xs_rot[:n_now], y_max_rot, EMERALD),
        ):
            draw.rounded_rectangle([panel_x, 90, panel_x + 675, 566], radius=12, fill=CARD, outline=GRID, width=2)
            draw.text((panel_x + 18, 106), title, fill=col, font=f_h)
            cnt, _ = np.histogram(hits, bins=bin_edges)
            scale_y = max(8.0, float(np.max(cnt)) * 1.25) if n_now < 400 else y_max
            draw.text((panel_x + 18, 130), f"N_tx = {n_now:,}  |  N_det = {int(np.sum(cnt)):,}  |  y_max = {int(round(scale_y))}", fill=MUTED, font=f_mono)
            px0, px1, py0, py1 = panel_x + 48, panel_x + 652, 162, 524
            draw.rectangle([px0, py0, px1, py1], fill=CARD_DARK, outline=GRID, width=1)
            for zx in (-30, -10, 10, 30):
                zpx = px0 + (zx - x0_p) / (x1_p - x0_p) * (px1 - px0)
                _dashed_line(draw, (zpx, py0), (zpx, py1), (60, 28, 38), width=1, dash=4, gap=4)
            _draw_bars(draw, bin_c, cnt.astype(np.float64), (x0_p, x1_p, px0, px1), (0.0, scale_y, py0, py1), col)
            for xv in (-80, -40, 0, 40, 80):
                tx = px0 + (xv - x0_p) / (x1_p - x0_p) * (px1 - px0)
                draw.text((tx - 10, py1 + 8), f"{xv}", fill=MUTED, font=f_mono)
        frames.append(img)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=[650 if n in (1, 25, len(xs_rot)) else 280 for n in frame_counts],
        loop=0,
    )


def render_killer_tournament_png(out_path: Path, tournament_data: dict[str, Any]) -> None:
    """4-panel visual of K1 (flip), K2 (3-slit Sorkin), K3 (Young's hair + Fresnel U-waist), K4 (2D Airy)."""
    w, h = 1800, 1060
    img = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(img)

    f_title = _load_font(SANS_BOLD, 28)
    f_sub = _load_font(SANS_REG, 15)
    f_h = _load_font(SANS_BOLD, 17)
    f_mono = _load_font(MONO_REG, 11)
    f_small = _load_font(SANS_REG, 12)

    draw.text((34, 20), "Killer Diagnostics (K1-K4): Why Toys Fail Real Light & Why CBR-ROTOR Matches It", fill=FG, font=f_title)
    draw.text(
        (34, 58),
        "K1: Unequal-slit fringe flip (V_ctr=0.90)  |  K2: 3-slit Sorkin & zero test  |  K3: Young's hair bright line in shadow + U-waist  |  K4: 2D circular-pinhole Airy",
        fill=MUTED,
        font=f_sub,
    )

    k_all = tournament_data["killers"]
    k_rot = k_all["CBR-ROTOR (Wave Ctrl)"]
    k_m2 = k_all["CBR-MATCH2"]
    k_ver = k_all["Polytope Vernier Fold"]
    k4 = tournament_data["k4_pinhole_2d"]

    panels = [
        (30, 98, 885, 558, "K1. Unequal Slits (a_L = 2*a_R): Fringe Sign Flip Past x = +-40"),
        (915, 98, 1770, 558, f"K2. 3-Slit Grating: MATCH2 Stays {k_m2['k2_sorkin_3slit']['zero_1_3_ratio']*100:.1f}% BRIGHT at 1/3, 2/3 Zeros!"),
        (30, 584, 885, 1034, "K3. Young's Hair (Opaque Strip Shadow) + Fresnel U-Waist (Inset)"),
        (915, 584, 1770, 1034, f"K4. 2D Circular Pinhole (Sunflower): Airy 1.75% vs MATCH2 {k4['match2']['first_ring_pct']:.2f}%"),
    ]
    for px0, py0, px1, py1, title in panels:
        draw.rounded_rectangle([px0, py0, px1, py1], radius=12, fill=CARD, outline=GRID, width=2)
        draw.text((px0 + 18, py0 + 14), title, fill=CYAN, font=f_h)

    # Panel K1
    px0, px1, py0, py1 = 80, 862, 152, 502
    draw.rectangle([px0, py0, px1, py1], fill=CARD_DARK, outline=GRID, width=1)
    xs = np.asarray(k_rot["k1_unequal_slits"]["x_centers"], dtype=np.float64)
    yr = np.asarray(k_rot["k1_unequal_slits"]["c_both"], dtype=np.float64)
    ym = np.asarray(k_m2["k1_unequal_slits"]["c_both"], dtype=np.float64)
    ymax_k1 = float(max(np.max(yr), np.max(ym), 10.0)) * 1.12
    for fx in (-40.0, 40.0):
        sx = px0 + (fx + 95.0) / 190.0 * (px1 - px0)
        _dashed_line(draw, (sx, py0), (sx, py1), ROSE, width=1, dash=5, gap=5)
    _draw_polyline(draw, xs, ym, (-95.0, 95.0, px0, px1), (0.0, ymax_k1, py0, py1), AMBER, width=2)
    _draw_polyline(draw, xs, yr, (-95.0, 95.0, px0, px1), (0.0, ymax_k1, py0, py1), EMERALD, width=2)
    for xv in (-80, -40, 0, 40, 80):
        tx = px0 + (xv + 95.0) / 190.0 * (px1 - px0)
        draw.text((tx - 10, py1 + 6), f"{xv}", fill=MUTED, font=f_mono)
    draw.text(
        (80, 526),
        f"ROTOR: V_ctr={k_rot['k1_unequal_slits']['v_center']:.2f}  C_in={k_rot['k1_unequal_slits']['c_inner']:+.2f} -> C_out={k_rot['k1_unequal_slits']['c_outer']:+.2f} (FLIP!)   |   MATCH2: C_out={k_m2['k1_unequal_slits']['c_outer']:+.2f}",
        fill=FG,
        font=f_mono,
    )

    # Panel K2
    px0, px1, py0, py1 = 965, 1747, 152, 502
    draw.rectangle([px0, py0, px1, py1], fill=CARD_DARK, outline=GRID, width=1)
    xs2 = np.asarray(k_rot["k2_sorkin_3slit"]["x_centers"], dtype=np.float64)
    y2r = np.asarray(k_rot["k2_sorkin_3slit"]["c_abc"], dtype=np.float64)
    y2m = np.asarray(k_m2["k2_sorkin_3slit"]["c_abc"], dtype=np.float64)
    y2v = np.asarray(k_ver["k2_sorkin_3slit"]["c_abc"], dtype=np.float64)
    ymax_k2 = float(max(np.max(y2r), np.max(y2m), np.max(y2v), 10.0)) * 1.12
    for zx in (-13.33, -6.67, 6.67, 13.33):
        sx = px0 + (zx + 50.0) / 100.0 * (px1 - px0)
        _dashed_line(draw, (sx, py0), (sx, py1), ROSE, width=1, dash=4, gap=4)
    _draw_polyline(draw, xs2, y2v, (-50.0, 50.0, px0, px1), (0.0, ymax_k2, py0, py1), CYAN, width=2)
    _draw_polyline(draw, xs2, y2m, (-50.0, 50.0, px0, px1), (0.0, ymax_k2, py0, py1), AMBER, width=2)
    _draw_polyline(draw, xs2, y2r, (-50.0, 50.0, px0, px1), (0.0, ymax_k2, py0, py1), EMERALD, width=3)
    for xv in (-40, -20, 0, 20, 40):
        tx = px0 + (xv + 50.0) / 100.0 * (px1 - px0)
        draw.text((tx - 10, py1 + 6), f"{xv}", fill=MUTED, font=f_mono)
    draw.text(
        (965, 526),
        f"ROTOR: zero@1/3={k_rot['k2_sorkin_3slit']['zero_1_3_ratio']:.3f}, k3={k_rot['k2_sorkin_3slit']['sorkin_k3_norm']:.3f}  |  MATCH2: zero@1/3={k_m2['k2_sorkin_3slit']['zero_1_3_ratio']:.2f} (BRIGHT!), k3={k_m2['k2_sorkin_3slit']['sorkin_k3_norm']:.2f}",
        fill=FG,
        font=f_mono,
    )

    # Panel K3: Young's hair + Fresnel U-waist inset
    px0, px1, py0, py1 = 80, 565, 640, 976
    draw.rectangle([px0, py0, px1, py1], fill=CARD_DARK, outline=GRID, width=1)
    sh_c = k_rot["k3_youngs_hair"]["shadow_center"]
    sh_w = k_rot["k3_youngs_hair"]["shadow_width"]
    sx_lo = px0 + (sh_c - 0.5 * sh_w + 100.0) / 200.0 * (px1 - px0)
    sx_hi = px0 + (sh_c + 0.5 * sh_w + 100.0) / 200.0 * (px1 - px0)
    draw.rectangle([sx_lo, py0 + 1, sx_hi, py1 - 1], fill=(42, 20, 30))
    xs3 = np.asarray(k_rot["k3_youngs_hair"]["x_centers"], dtype=np.float64)
    y3r = np.asarray(k_rot["k3_youngs_hair"]["c_both"], dtype=np.float64)
    y3m = np.asarray(k_m2["k3_youngs_hair"]["c_both"], dtype=np.float64)
    ymax_k3 = float(max(np.max(y3r), np.max(y3m), 10.0)) * 1.15
    _draw_polyline(draw, xs3, y3m, (-100.0, 100.0, px0, px1), (0.0, ymax_k3, py0, py1), AMBER, width=2)
    _draw_polyline(draw, xs3, y3r, (-100.0, 100.0, px0, px1), (0.0, ymax_k3, py0, py1), EMERALD, width=2)
    draw.text((sx_lo + 2, py0 + 6), "Shadow", fill=ROSE, font=f_mono)
    for xv in (-80, -40, 0, 40, 80):
        tx = px0 + (xv + 100.0) / 200.0 * (px1 - px0)
        draw.text((tx - 10, py1 + 6), f"{xv}", fill=MUTED, font=f_mono)
    draw.text(
        (80, 1000),
        f"Hair shadow hits: ROTOR={k_rot['k3_youngs_hair']['shadow_hit_frac']*100:.2f}% (C={k_rot['k3_youngs_hair']['c_shadow']:+.2f})  |  MATCH2={k_m2['k3_youngs_hair']['shadow_hit_frac']*100:.2f}%",
        fill=FG,
        font=f_mono,
    )

    # Inset: Fresnel U-waist W50 vs log2(N_F)
    ix0, ix1, iy0, iy1 = 590, 862, 640, 976
    draw.rectangle([ix0, iy0, ix1, iy1], fill=CARD_DARK, outline=GRID, width=1)
    draw.text((ix0 + 10, iy0 + 8), "Fresnel U-Waist W50(N_F)", fill=AMBER, font=f_small)
    nf_r = np.log10(np.asarray(k_rot["fresnel_u_waist"]["n_f"], dtype=np.float64))
    w_rot = np.asarray(k_rot["fresnel_u_waist"]["w50"], dtype=np.float64)
    w_m2 = np.asarray(k_m2["fresnel_u_waist"]["w50"], dtype=np.float64)
    w_mrg = np.asarray(k_all["CBR-MERGE"]["fresnel_u_waist"]["w50"], dtype=np.float64)
    wm = float(max(np.max(w_rot), np.max(w_m2), np.max(w_mrg), 20.0)) * 1.12
    _draw_polyline(draw, nf_r, w_mrg, (-1.5, 1.3, ix0 + 22, ix1 - 12), (0.0, wm, iy0 + 34, iy1 - 28), ROSE, width=2)
    _draw_polyline(draw, nf_r, w_m2, (-1.5, 1.3, ix0 + 22, ix1 - 12), (0.0, wm, iy0 + 34, iy1 - 28), AMBER, width=2)
    _draw_polyline(draw, nf_r, w_rot, (-1.5, 1.3, ix0 + 22, ix1 - 12), (0.0, wm, iy0 + 34, iy1 - 28), EMERALD, width=2)
    draw.text((ix0 + 12, iy1 - 22), "log10(N_F): -1.4 -> +1.2", fill=MUTED, font=f_mono)
    draw.text((ix0 + 12, iy0 + 28), "ROTOR & MATCH2 min @ N_F~2", fill=EMERALD, font=f_mono)
    draw.text((ix0 + 12, iy0 + 44), "MERGE flat (fail T1 floor)", fill=ROSE, font=f_mono)

    # Panel K4: Radial Airy profile + 2D screen heatmaps
    px0, px1, py0, py1 = 965, 1480, 640, 976
    draw.rectangle([px0, py0, px1, py1], fill=CARD_DARK, outline=GRID, width=1)
    u_r = np.asarray(k4["u_grid"], dtype=np.float64)
    p_rot = np.asarray(k4["rotor"]["radial_profile_pct"], dtype=np.float64)
    p_m2 = np.asarray(k4["match2"]["radial_profile_pct"], dtype=np.float64)
    p_mrg = np.asarray(k4["merge"]["radial_profile_pct"], dtype=np.float64)
    for rx in (1.2197, 2.2331):
        sx = px0 + rx / 3.0 * (px1 - px0)
        _dashed_line(draw, (sx, py0), (sx, py1), CYAN, width=1, dash=4, gap=4)
    # Zoom y to [0, 8%] so Airy rings (1.75% vs 3.26%) are crystal clear!
    _draw_polyline(draw, u_r, p_mrg, (0.0, 3.0, px0, px1), (0.0, 8.0, py0, py1), ROSE, width=2)
    _draw_polyline(draw, u_r, p_m2, (0.0, 3.0, px0, px1), (0.0, 8.0, py0, py1), AMBER, width=2)
    _draw_polyline(draw, u_r, p_rot, (0.0, 3.0, px0, px1), (0.0, 8.0, py0, py1), EMERALD, width=3)
    draw.text((px0 + 185, py0 + 10), "Y zoomed 0..8% of peak (rings clear)", fill=MUTED, font=f_mono)
    for uv in (0.0, 0.5, 1.0, 1.22, 1.64, 2.23, 2.68):
        tx = px0 + uv / 3.0 * (px1 - px0)
        draw.text((tx - 12, py1 + 6), f"{uv:.2f}", fill=MUTED, font=f_mono)

    # 2D pinhole inset images (top: ROTOR, bottom: MATCH2) using log-stretch inferno-like palette
    def _paste_2d(field_2d: list[list[float]], dst_x: int, dst_y: int, label: str, col_lbl: tuple[int, int, int]) -> None:
        arr = np.asarray(field_2d, dtype=np.float64)
        mx = max(1e-12, float(np.max(arr)))
        norm = np.power(np.clip(arr / mx, 0.0, 1.0), 0.35)
        rgb = np.zeros((arr.shape[0], arr.shape[1], 3), dtype=np.uint8)
        rgb[..., 0] = np.clip(norm * 255.0 * 1.15, 0, 255).astype(np.uint8)
        rgb[..., 1] = np.clip(np.power(norm, 1.35) * 235.0, 0, 255).astype(np.uint8)
        rgb[..., 2] = np.clip(np.power(norm, 2.2) * 255.0 + 28.0 * norm, 0, 255).astype(np.uint8)
        tile = Image.fromarray(rgb, mode="RGB").resize((156, 156), Image.Resampling.NEAREST)
        draw.rectangle([dst_x - 2, dst_y - 2, dst_x + 158, dst_y + 158], outline=col_lbl, width=2)
        img.paste(tile, (dst_x, dst_y))
        draw.text((dst_x + 166, dst_y + 10), label, fill=col_lbl, font=f_small)

    _paste_2d(k4["rotor"]["field_2d_preview"], 1502, 640, "ROTOR\n1st ring\n" + f"{k4['rotor']['first_ring_pct']:.2f}%", EMERALD)
    _paste_2d(k4["match2"]["field_2d_preview"], 1502, 818, "MATCH2\n1st ring\n" + f"{k4['match2']['first_ring_pct']:.2f}%", AMBER)
    draw.text(
        (965, 1000),
        f"Airy target: r1=1.22, ring1=1.75% | ROTOR: {k4['rotor']['r1_dark']:.2f}, {k4['rotor']['first_ring_pct']:.2f}%, CV={k4['rotor']['azimuthal_cv_pct']:.1f}% | MATCH2: {k4['match2']['first_ring_pct']:.2f}%, min={k4['match2']['dark_min_pct']:.2f}%",
        fill=FG,
        font=f_mono,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)

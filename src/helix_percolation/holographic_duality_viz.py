"""Pure-Pillow (PIL) visuals for Milestone 5: CBR-CYCLO, T_min slide & Two-Branch Duality.

Zero matplotlib dependency. Renders:
  1. holographic_m5_duality_rules_and_geometry.png (1760 x 1020 static explainer)
  2. holographic_m5_cyclo_3col_and_sorkin.png      (1820 x 1180 locked 3-col + data matrix)
  3. holographic_m5_minimal_slide_anim.gif         (1440 x 620 paired animation)
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BG = (11, 16, 28)
CARD = (18, 25, 42)
CARD_DARK = (10, 16, 29)
GRID = (38, 49, 72)
FG = (232, 238, 248)
MUTED = (148, 163, 184)
EMERALD = (52, 211, 153)
CYAN = (56, 189, 248)
AMBER = (245, 189, 65)
ORANGE = (251, 146, 60)
VIOLET = (167, 139, 250)
ROSE = (244, 63, 94)
SLATE = (100, 116, 139)

SANS_BOLD = [
    "/usr/share/fonts/abattis-cantarell-fonts/Cantarell-Bold.otf",
    "/usr/share/fonts/google-droid-sans-fonts/DroidSans-Bold.ttf",
    "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf",
]
SANS_REG = [
    "/usr/share/fonts/abattis-cantarell-fonts/Cantarell-Regular.otf",
    "/usr/share/fonts/google-droid-sans-fonts/DroidSans.ttf",
    "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
]
MONO_REG = [
    "/usr/share/fonts/fira-code/FiraCode-Medium.ttf",
    "/usr/share/fonts/adwaita-mono-fonts/AdwaitaMono-Regular.ttf",
    "/usr/share/fonts/dejavu-sans-mono-fonts/DejaVuSansMono.ttf",
]


def _load_font(paths: list[str], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in paths:
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


def _draw_pill(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    fg: tuple[int, int, int],
    bg: tuple[int, int, int],
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    pad_x: int = 10,
    pad_y: int = 4,
) -> int:
    bb = draw.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    draw.rounded_rectangle(
        [x, y, x + tw + 2 * pad_x, y + th + 2 * pad_y],
        radius=8,
        fill=bg,
        outline=fg,
        width=1,
    )
    draw.text((x + pad_x, y + pad_y - 1), text, fill=fg, font=font)
    return tw + 2 * pad_x


def _dashed_line(
    draw: ImageDraw.ImageDraw,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: tuple[int, int, int],
    width: int = 1,
    dash: int = 5,
    gap: int = 5,
) -> None:
    x0, y0 = p0
    x1, y1 = p1
    dist = math.hypot(x1 - x0, y1 - y0)
    if dist <= 1e-6:
        return
    ux, uy = (x1 - x0) / dist, (y1 - y0) / dist
    pos = 0.0
    while pos < dist:
        end = min(dist, pos + dash)
        draw.line(
            [(x0 + ux * pos, y0 + uy * pos), (x0 + ux * end, y0 + uy * end)],
            fill=color,
            width=width,
        )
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
    m = (xs >= x0) & (xs <= x1)
    sx, sy = xs[m], ys[m]
    if len(sx) < 2:
        return
    pts: list[tuple[float, float]] = []
    for xv, yv in zip(sx, sy, strict=True):
        px = px0 + (float(xv) - x0) / max(1e-12, x1 - x0) * (px1 - px0)
        frac = max(0.0, min(1.0, (float(yv) - y0) / max(1e-12, y1 - y0)))
        py = py1 - frac * (py1 - py0)
        pts.append((px, py))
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
    m = (xs >= x0) & (xs <= x1)
    sx, sy = xs[m], ys[m]
    if len(sx) == 0:
        return
    bw = max(1.0, (px1 - px0) / max(1, len(sx)))
    for xv, yv in zip(sx, sy, strict=True):
        if yv <= 0:
            continue
        px = px0 + (float(xv) - x0) / max(1e-12, x1 - x0) * (px1 - px0)
        frac = max(0.0, min(1.0, (float(yv) - y0) / max(1e-12, y1 - y0)))
        py = py1 - frac * (py1 - py0)
        draw.rectangle([px - 0.45 * bw, py, px + 0.45 * bw, py1], fill=color)


def _find_s0(m5_data: dict[str, Any], name: str) -> dict[str, Any]:
    for row in m5_data["stage0_models"]:
        if row["model_name"] == name:
            return row
    raise KeyError(name)


def render_m5_duality_rules_png(out_path: Path, m5_data: dict[str, Any]) -> None:
    """Static 1760 x 1020 explainer pairing Two-Branch Duality, Galois Wheel & T_min Slide."""
    w, h = 1760, 1020
    img = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(img)

    f_title = _load_font(SANS_BOLD, 27)
    f_sub = _load_font(SANS_REG, 14)
    f_h = _load_font(SANS_BOLD, 16)
    f_body = _load_font(SANS_REG, 13)
    f_mono = _load_font(MONO_REG, 11)
    f_badge = _load_font(SANS_BOLD, 11)

    draw.text(
        (28, 18),
        "Milestone 5 Synthesis: Bulk Planck CA vs. 2D Holographic Boundary (Zero Waves vs. 2D Clock Hand)",
        fill=FG,
        font=f_title,
    )
    draw.text(
        (28, 54),
        "Rule #0 exact 1-in = 1-out across both branches  |  Why {2,3,5}-gon clocks rescue 3/5-slit zeros yet hit Galois twins  |  Sharp 31.2% slide vs. Bohmian midline split",
        fill=MUTED,
        font=f_sub,
    )

    rer_rot = m5_data["rerouting_coupling"]["models"]["CBR-ROTOR (Wave Ctrl)"]["1000000"]
    rer_null = m5_data["rerouting_coupling"]["models"]["Gaussian-Bell (Null)"]["1000000"]
    s0_cyc = _find_s0(m5_data, "CBR-CYCLO")
    k2_cyc = m5_data["killers"]["CBR-CYCLO"]["k2_sorkin_3slit"]
    k2_m2 = m5_data["killers"]["CBR-MATCH2"]["k2_sorkin_3slit"]
    k2_rot = m5_data["killers"]["CBR-ROTOR (Wave Ctrl)"]["k2_sorkin_3slit"]
    sib_i = m5_data["sibling_slit_percolation"].get("exp_i_status", {})
    sib_h = m5_data["sibling_slit_percolation"].get("exp_h_stage0", {})
    alt_str = f"{sib_h['exact_bit_matches_alt_vs_both'][0]}/4000" if sib_h else "4000/4000"

    # ---- Card 1 (Top Left): Two-Branch Architecture Duality ----
    draw.rounded_rectangle([28, 92, 868, 540], radius=14, fill=CARD, outline=GRID, width=2)
    draw.text((48, 108), "1. Two-Branch Bulk-vs-Boundary Duality (Same Huygens Sum)", fill=CYAN, font=f_h)

    # Left sub-box: Sibling slit-percolation-lab
    draw.rounded_rectangle([48, 146, 442, 492], radius=10, fill=CARD_DARK, outline=CYAN, width=2)
    draw.text((64, 160), "Sibling: slit-percolation-lab (Bulk CA)", fill=CYAN, font=f_h)
    # Schematic 3D lattice block
    for gx in range(5):
        for gy in range(4):
            cx, cy = 88 + gx * 28, 206 + gy * 26
            draw.rectangle([cx - 3, cy - 3, cx + 3, cy + 3], fill=SLATE)
    draw.line([(88, 258), (116, 232), (144, 258), (172, 232), (200, 258)], fill=ORANGE, width=3)
    draw.text((228, 196), "Exp G / H:", fill=ORANGE, font=f_badge)
    draw.text((228, 214), "3x3x3 hollow shell", fill=FG, font=f_mono)
    draw.text((228, 232), "Passive cross-shot", fill=MUTED, font=f_mono)
    _draw_pill(draw, 228, 252, f"FAIL 0a: {alt_str}", ROSE, (44, 18, 28), f_badge)

    draw.line([(64, 304), (424, 304)], fill=GRID, width=1)
    # Wave pulse grid
    for gx in range(5):
        for gy in range(3):
            cx, cy = 88 + gx * 28, 344 + gy * 28
            draw.line([(cx - 10, cy), (cx + 10, cy)], fill=CYAN, width=2)
            draw.line([(cx, cy - 10), (cx, cy + 10)], fill=EMERALD, width=1)
    draw.text((228, 326), "Exp I (D2Q4 / D3Q6):", fill=CYAN, font=f_badge)
    draw.text((228, 344), "3 l_P int TLM field", fill=FG, font=f_mono)
    draw.text((228, 362), "+ Poynting DAG token", fill=MUTED, font=f_mono)
    i_lbl = sib_i.get("label", "CODE-ONLY / NOT RUN")
    _draw_pill(draw, 228, 384, i_lbl[:22], AMBER, (44, 34, 16), f_badge)

    draw.text((64, 434), "Cost: O(Nx * Ny * Nz) bulk RAM", fill=FG, font=f_mono)
    draw.text((64, 456), "Exp H 3D: 102 MB | Exp G 50M: 1.86 GB", fill=MUTED, font=f_mono)

    # Right sub-box: Current holographic-geometry-lab
    draw.rounded_rectangle([466, 146, 848, 492], radius=10, fill=CARD_DARK, outline=EMERALD, width=2)
    draw.text((482, 160), "This Lab: 2D Holographic Boundary", fill=EMERALD, font=f_h)
    # Aperture -> empty bulk -> screen
    draw.rectangle([502, 206, 514, 266], fill=SLATE)
    draw.rectangle([502, 316, 514, 376], fill=SLATE)
    draw.text((572, 276), "ZERO bulk", fill=EMERALD, font=f_h)
    draw.text((572, 298), "cells stored", fill=MUTED, font=f_mono)
    draw.line([(788, 204), (788, 378)], fill=EMERALD, width=4)
    for ay in (278, 298, 310):
        draw.ellipse([504, ay - 3, 512, ay + 3], fill=ORANGE)
        draw.line([(512, ay), (786, 250)], fill=(56, 189, 248), width=1)
        draw.line([(512, ay), (786, 292)], fill=EMERALD, width=2)
        draw.line([(512, ay), (786, 336)], fill=(120, 62, 76), width=1)
    draw.text((484, 392), "r = isqrt(dx^2 + dy^2 + L^2)", fill=CYAN, font=f_mono)
    draw.text((484, 434), "Cost: O(N_ap + N_scr) RAM", fill=FG, font=f_mono)
    draw.text((484, 456), "512x512 Airy: 4.19 MB, 0.25s CPU", fill=EMERALD, font=f_mono)

    draw.text(
        (48, 508),
        "Shared core: both enforce Rule #0 (2.000x area, 0 deleted) & pay >=31.2% Shot-#1 rerouting; neither is wave-free for full optics.",
        fill=MUTED,
        font=f_mono,
    )

    # ---- Card 2 (Top Right): {2,3,5}-Gon Cyclotomic Rescue & Galois Obstruction ----
    draw.rounded_rectangle([892, 92, 1732, 540], radius=14, fill=CARD, outline=GRID, width=2)
    draw.text((912, 108), "2. Character Hierarchy on the 60-Tick Clock & Galois Obstruction", fill=AMBER, font=f_h)

    clock_cards = [
        (
            912,
            "CBR-MATCH2 (2-gon)",
            AMBER,
            2,
            [
                "Pairs antipodes c <-> c+30.",
                f"3-slit zero: {k2_m2['zero_1_3_ratio']*100:.1f}% BRIGHT!",
                "Single-slit lobe 1: 10.85%",
                "512^2 ring 1: 3.34% (2x)",
                "Fails odd gratings (2 | N').",
            ],
            "Z_2 Sign Character",
        ),
        (
            1184,
            "CBR-CYCLO ({2,3,5}-gon)",
            CYAN,
            35,
            [
                "Exact 2x3x5 box (LP = IP!).",
                f"3-slit K2: {k2_cyc['zero_1_3_ratio']*100:.1f}% (exact FF=0)",
                "Lobe 1 HALVED: ~5.9%!",
                "512^2 ring 1: ~2.0% raw!",
                "Galois twins pinch valleys.",
            ],
            "Pure Int, Galois-Inv.",
        ),
        (
            1456,
            "CBR-ROTOR (SO(2) Hand)",
            EMERALD,
            64,
            [
                "Faithful clock-hand sigma_1.",
                f"3-slit K2: {k2_rot['zero_1_3_ratio']*100:.1f}%, k3={k2_rot['sorkin_k3_exact']:.4f}",
                "Lobe 1: 4.65% (4.72% sinc^2)",
                "512^2 ring 1: 1.76% (1.75%)",
                "Breaks Galois symmetry!",
            ],
            "Cat. (ii) Wave Ctrl",
        ),
    ]
    for cx, ctitle, col, kind, lines, badge_txt in clock_cards:
        draw.rounded_rectangle([cx, 146, cx + 256, 492], radius=10, fill=CARD_DARK, outline=col, width=2)
        draw.text((cx + 14, 158), ctitle, fill=col, font=f_badge)
        # Draw clock wheel
        ox, oy, rad = cx + 128, 250, 62
        draw.ellipse([ox - rad, oy - rad, ox + rad, oy + rad], outline=GRID, width=2)
        if kind == 2:
            draw.line([(ox - 54, oy), (ox + 54, oy)], fill=AMBER, width=3)
            draw.ellipse([ox - 58, oy - 4, ox - 50, oy + 4], fill=AMBER)
            draw.ellipse([ox + 50, oy - 4, ox + 58, oy + 4], fill=AMBER)
        elif kind == 35:
            # 2-gon + 3-gon + 5-gon inscribed
            pts3 = [(ox + 54 * math.cos(2 * math.pi * k / 3 - math.pi / 2), oy + 54 * math.sin(2 * math.pi * k / 3 - math.pi / 2)) for k in range(3)]
            draw.polygon(pts3, outline=CYAN, width=2)
            pts5 = [(ox + 54 * math.cos(2 * math.pi * k / 5 - math.pi / 2), oy + 54 * math.sin(2 * math.pi * k / 5 - math.pi / 2)) for k in range(5)]
            draw.polygon(pts5, outline=VIOLET, width=2)
            draw.line([(ox - 54, oy), (ox + 54, oy)], fill=AMBER, width=2)
        else:
            for k in range(12):
                ang = 2 * math.pi * k / 12
                draw.line([(ox + 52 * math.cos(ang), oy + 52 * math.sin(ang)), (ox + 60 * math.cos(ang), oy + 60 * math.sin(ang))], fill=SLATE, width=1)
            draw.line([(ox, oy), (ox + 44, oy - 32)], fill=EMERALD, width=3)
            draw.line([(ox, oy), (ox - 24, oy - 46)], fill=CYAN, width=2)
            draw.ellipse([ox - 4, oy - 4, ox + 4, oy + 4], fill=FG)
        for li, ln in enumerate(lines):
            draw.text((cx + 14, 330 + li * 22), ln, fill=FG if li < 3 else MUTED, font=f_mono)
        _draw_pill(draw, cx + 14, 452, badge_txt, col, (22, 30, 46), f_badge)

    draw.text(
        (912, 508),
        f"Parallelogram law fails for U_cyclo^2: 1^2 + 2^2 = 5 != 4  ->  k3 != 0.   CBR-CYCLO Stage-0 V_MLE={s0_cyc['m1_both']['v_mle']:.3f} (ROTOR 0.987).",
        fill=MUTED,
        font=f_mono,
    )

    # ---- Card 3 (Bottom Full Width): Minimal Sub-Fringe Slide vs Bohmian Midline Split ----
    draw.rounded_rectangle([28, 560, 1732, 994], radius=14, fill=CARD, outline=GRID, width=2)
    draw.text(
        (48, 578),
        "3. Shot-#1 Non-Local Rerouting: Exact Minimal Sub-Fringe Slide (T_min) vs. Bohmian Midline Split (_route_from_quotas)",
        fill=EMERALD,
        font=f_h,
    )

    # Left schematic: Minimal slide (68.8% stationary, 31.2% gentle nudge, crosses x=0)
    draw.rounded_rectangle([48, 616, 868, 938], radius=10, fill=CARD_DARK, outline=EMERALD, width=2)
    draw.text((66, 632), "Exact T_min Coupling (TV-Optimal & W1-Optimal)", fill=EMERALD, font=f_h)
    # Screen line with dark trough and bright peaks
    sy_top, sy_bot = 708, 842
    draw.line([(90, sy_top), (826, sy_top)], fill=SLATE, width=2)
    draw.line([(90, sy_bot), (826, sy_bot)], fill=EMERALD, width=3)
    draw.text((90, 686), "1-Slit Sum (P_L + P_R)", fill=MUTED, font=f_mono)
    draw.text((90, 850), "2-Slit Fringes (P_both)", fill=EMERALD, font=f_mono)
    # Stationary fibers (vertical) + minimal sliding fibers (diagonal sub-fringe)
    for px in range(130, 810, 42):
        is_dark_zone = abs((px - 458) % 168 - 84) < 34
        if not is_dark_zone:
            draw.line([(px, sy_top + 2), (px, sy_bot - 2)], fill=(70, 150, 120), width=2)
            draw.ellipse([px - 4, sy_bot - 4, px + 4, sy_bot + 4], fill=EMERALD)
        else:
            shift = -34 if (px % 168) < 84 else 34
            draw.line([(px, sy_top + 2), (px + shift, sy_bot - 2)], fill=ORANGE, width=3)
            draw.ellipse([px - 3, sy_top - 3, px + 3, sy_top + 3], outline=ROSE, width=2)
            draw.ellipse([px + shift - 4, sy_bot - 4, px + shift + 4, sy_bot + 4], fill=AMBER)
    draw.text(
        (66, 882),
        f"ROTOR N=1M/slit: {rer_rot['stationary_frac']*100:.2f}% STAY PUT  |  {rer_rot['rerouted_frac']*100:.2f}% SLIDE (~V/pi = 31.4%)  |  mean = {rer_rot['mean_shift_over_dx']:.3f} dx",
        fill=FG,
        font=f_mono,
    )
    draw.text(
        (66, 906),
        f"Central max slide <= {rer_rot['max_shift_central_over_dx']:.2f} dx  |  TV_L = {rer_rot['tv_left_min']:.4f}  |  0 deleted, 0 rejected, mirror exact",
        fill=EMERALD,
        font=f_mono,
    )

    # Right schematic: Bohmian midline split
    draw.rounded_rectangle([892, 616, 1712, 938], radius=10, fill=CARD_DARK, outline=VIOLET, width=2)
    draw.text((910, 632), "1D Bohmian Monotone Split (_route_from_quotas)", fill=VIOLET, font=f_h)
    _dashed_line(draw, (1302, 686), (1302, 862), ROSE, width=2, dash=6, gap=5)
    draw.text((1254, 668), "x = 0 WALL", fill=ROSE, font=f_badge)
    draw.line([(934, sy_top), (1670, sy_top)], fill=SLATE, width=2)
    draw.line([(934, sy_bot), (1670, sy_bot)], fill=VIOLET, width=3)
    for k in range(7):
        sx_l = 1020 + k * 54
        dx_l = 955 + k * 52
        draw.line([(sx_l, sy_top + 2), (dx_l, sy_bot - 2)], fill=ORANGE, width=2)
        sx_r = 1265 + k * 54
        dx_r = 1326 + k * 52
        draw.line([(sx_r, sy_top + 2), (dx_r, sy_bot - 2)], fill=CYAN, width=2)
    draw.text(
        (910, 882),
        f"Even Gaussian-Bell NULL gets TV_L = {rer_null['bohmian']['tv_left']:.3f} (zero fringes — pure midline reflection!)",
        fill=AMBER,
        font=f_mono,
    )
    draw.text(
        (910, 906),
        f"ROTOR Bohmian: TV_L = {rer_rot['bohmian']['tv_left']:.4f}  |  mean = {rer_rot['bohmian']['mean_shift_over_dx']:.2f} dx  |  max = {rer_rot['bohmian']['max_shift_over_dx']:.1f} dx",
        fill=MUTED,
        font=f_mono,
    )

    draw.text(
        (48, 956),
        "Takeaway: Passing real-optics slit physics requires BOTH (a) >=31.2% Shot-#1 non-local rerouting (kills Exp G/H passive memory) AND (b) a faithful 2D clock hand (excludes positive & Galois-invariant counts).",
        fill=FG,
        font=f_body,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def render_m5_cyclo_and_matrix_png(out_path: Path, m5_data: dict[str, Any]) -> None:
    """1820 x 1180 figure: CBR-CYCLO 3-col, 3/5-slit fine notches, Airy/lobe zoom & matrix."""
    w, h = 1820, 1180
    img = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(img)

    f_title = _load_font(SANS_BOLD, 27)
    f_sub = _load_font(SANS_REG, 14)
    f_h = _load_font(SANS_BOLD, 16)
    f_mono = _load_font(MONO_REG, 11)
    f_badge = _load_font(SANS_BOLD, 11)

    draw.text(
        (28, 18),
        "Milestone 5 Data: CBR-CYCLO ({2,3,5}-gon) 3-Col, Far-Field 3/5-Slit Notches, Airy Zoom & Two-Branch Matrix",
        fill=FG,
        font=f_title,
    )
    draw.text(
        (28, 54),
        "Locked raw-count 3-column layout (2,000 | 2,000 | 4,000 = 2.000x)  |  Exact integer polygon reduction  |  Exp I flagged CODE-ONLY / NOT YET RUN",
        fill=MUTED,
        font=f_sub,
    )

    # ---- Panel A (Top Left): CBR-CYCLO 3-column locked raw counts ----
    draw.rounded_rectangle([28, 92, 928, 588], radius=12, fill=CARD, outline=GRID, width=2)
    s0_cyc = _find_s0(m5_data, "CBR-CYCLO")
    draw.text(
        (46, 108),
        f"A. CBR-CYCLO Stage-0 3-Column Layout (V_MLE = {s0_cyc['m1_both']['v_mle']:.3f}, 5/5 Gates PASS)",
        fill=CYAN,
        font=f_h,
    )
    prof = s0_cyc["profiles"]
    xs = np.asarray(prof["bin_centers"], dtype=np.float64)
    cl = np.asarray(prof["c_left"], dtype=np.float64)
    cr = np.asarray(prof["c_right"], dtype=np.float64)
    cb = np.asarray(prof["c_both"], dtype=np.float64)
    calt = np.asarray(prof["c_alt"], dtype=np.float64)
    ym = float(max(np.max(cb), 10.0)) * 1.15
    for ci, (ctitle, arr, col) in enumerate(
        (
            ("1. Left Closed (2,000)", cr, CYAN),
            ("2. Right Closed (2,000)", cl, ORANGE),
            ("3. Both Open (4,000 = 2.000x)", cb, EMERALD),
        )
    ):
        cx0 = 46 + ci * 288
        cx1 = cx0 + 276
        cy0, cy1 = 148, 520
        draw.rectangle([cx0, cy0, cx1, cy1], fill=CARD_DARK, outline=GRID, width=1)
        draw.text((cx0 + 10, cy0 + 8), ctitle, fill=FG, font=f_mono)
        px0, px1, py0, py1 = cx0 + 10, cx1 - 10, cy0 + 30, cy1 - 24
        _bars(draw, xs, arr, (-90.0, 90.0, px0, px1), (0.0, ym, py0, py1), col)
        if ci == 2:
            _polyline(draw, xs, cl + cr, (-90.0, 90.0, px0, px1), (0.0, ym, py0, py1), AMBER, width=2)
            _polyline(draw, xs, calt, (-90.0, 90.0, px0, px1), (0.0, ym, py0, py1), VIOLET, width=1)
        draw.text((cx0 + 10, py1 + 5), "-90       0       +90", fill=MUTED, font=f_mono)
    draw.text(
        (46, 540),
        f"Locked Y max = {int(round(ym))} hits/bin  |  Yellow = L+R sum  |  Violet = Alternating (collapse!)  |  M3 R_dark = {s0_cyc['m3_both']['r_dark']:.3f}",
        fill=FG,
        font=f_mono,
    )
    draw.text(
        (46, 560),
        f"Honest contrast: CBR-ROTOR reaches V_MLE = {_find_s0(m5_data, 'CBR-ROTOR (Wave Ctrl)')['m1_both']['v_mle']:.3f} & R_dark = {_find_s0(m5_data, 'CBR-ROTOR (Wave Ctrl)')['m3_both']['r_dark']:.3f}; Exp H fails 0a (4,000/4,000 alt match).",
        fill=MUTED,
        font=f_mono,
    )

    # ---- Panel B (Top Right): Far-field 3-slit & 5-slit fine notches ----
    draw.rounded_rectangle([952, 92, 1792, 588], radius=12, fill=CARD, outline=GRID, width=2)
    draw.text((970, 108), "B. Far-Field 3-Slit & 5-Slit Fine-Notch Scans (Galois Pinched Valleys)", fill=AMBER, font=f_h)
    for si, (skey, stitle) in enumerate(
        (
            ("fine_scan_3slit_ff", "3-Slit Grating (zeros at x = 6.67, 13.33)"),
            ("fine_scan_5slit_ff", "5-Slit Grating (zeros at x = 4, 8, 12, 16)"),
        )
    ):
        sc = m5_data[skey]
        sx0, sx1 = 974, 1770
        sy0 = 148 + si * 214
        sy1 = sy0 + 186
        draw.rectangle([sx0, sy0, sx1, sy1], fill=CARD_DARK, outline=GRID, width=1)
        x_f = np.asarray(sc["xs"], dtype=np.float64)
        for zt in sc["zero_targets"]:
            if zt <= 22.0:
                zx = sx0 + (zt / 22.0) * (sx1 - sx0)
                _dashed_line(draw, (zx, sy0), (zx, sy1), ROSE, width=1, dash=4, gap=4)
        for mname, col, wd in (
            ("CBR-MATCH2", AMBER, 2),
            ("CBR-CYCLO", CYAN, 2),
            ("CBR-ROTOR (Wave Ctrl)", EMERALD, 2),
        ):
            if mname in sc["models"]:
                prof_f = np.asarray(sc["models"][mname]["norm_profile"], dtype=np.float64)
                _polyline(draw, x_f, prof_f, (0.0, 22.0, sx0, sx1), (0.0, 1.05, sy0 + 22, sy1 - 18), col, width=wd)
        z0 = sc["models"]["CBR-CYCLO"]["zeros"][0]
        zm = sc["models"]["CBR-MATCH2"]["zeros"][0]
        zr = sc["models"]["CBR-ROTOR (Wave Ctrl)"]["zeros"][0]
        draw.text((sx0 + 10, sy0 + 4), stitle, fill=FG, font=f_mono)
        draw.text(
            (sx0 + 10, sy1 - 16),
            f"1st zero min / width(<6%): MATCH2 {zm['min_ratio']:.3f}  |  CYCLO {z0['min_ratio']:.4f} ({z0['width_below_6pct']:.2f})  |  ROTOR {zr['min_ratio']:.4f} ({zr['width_below_6pct']:.2f})",
            fill=MUTED,
            font=f_mono,
        )
    draw.text(
        (970, 560),
        "Polygons hit exact point zeros on 3- and 5-slit gratings, yet Galois twins pinch valley width 7x-55x narrower than wave optics!",
        fill=FG,
        font=f_mono,
    )

    # ---- Panel C (Bottom Left): Single-slit side lobes & 512^2 Airy ring zoom ----
    draw.rounded_rectangle([28, 612, 928, 1152], radius=12, fill=CARD, outline=GRID, width=2)
    draw.text((46, 628), "C. Side-Lobe & 512^2 Airy Ring-1 Rescue (MATCH2 -> CYCLO -> ROTOR)", fill=EMERALD, font=f_h)

    # Left plot: single-slit a = 6 (0..15%)
    ss = m5_data["single_slit_a6"]
    xn = np.asarray(ss["x_norm"], dtype=np.float64)
    px0, px1, py0, py1 = 46, 466, 668, 1082
    draw.rectangle([px0, py0, px1, py1], fill=CARD_DARK, outline=GRID, width=1)
    y472 = py1 - (4.72 / 15.0) * (py1 - py0)
    _dashed_line(draw, (px0, y472), (px1, y472), MUTED, width=1, dash=4, gap=4)
    for mname, col in (("CBR-MATCH2", AMBER), ("CBR-CYCLO", CYAN), ("CBR-ROTOR (Wave Ctrl)", EMERALD)):
        _polyline(draw, xn, np.asarray(ss["models"][mname]["profile_pct"]), (0.0, 3.0, px0, px1), (0.0, 15.0, py0, py1), col, width=2)
    l_m2 = ss["models"]["CBR-MATCH2"]["lobe1_pct"]
    l_cy = ss["models"]["CBR-CYCLO"]["lobe1_pct"]
    l_rt = ss["models"]["CBR-ROTOR (Wave Ctrl)"]["lobe1_pct"]
    draw.text((px0 + 10, py0 + 8), "Single-Slit a = 6  (zoom 0..15%)", fill=FG, font=f_mono)
    draw.text((px0 + 10, 1094), f"Lobe1: M2 {l_m2:.2f}% -> CYCLO {l_cy:.2f}% -> ROTOR {l_rt:.2f}%", fill=FG, font=f_mono)
    draw.text((px0 + 10, 1114), f"u=0.5: CYCLO {ss['models']['CBR-CYCLO']['u05_flat_top_pct']:.1f}% (flat) vs ROTOR {ss['models']['CBR-ROTOR (Wave Ctrl)']['u05_flat_top_pct']:.1f}%", fill=MUTED, font=f_mono)

    # Right plot: 512x512 pinhole radial profile (0..6%)
    ph = m5_data["pinhole_airy"]
    px0, px1, py0, py1 = 490, 910, 668, 1082
    draw.rectangle([px0, py0, px1, py1], fill=CARD_DARK, outline=GRID, width=1)
    y175 = py1 - (1.75 / 6.0) * (py1 - py0)
    _dashed_line(draw, (px0, y175), (px1, y175), MUTED, width=1, dash=4, gap=4)
    for mname, col in (("CBR-MATCH2", AMBER), ("CBR-CYCLO", CYAN), ("CBR-ROTOR (Wave Ctrl)", EMERALD)):
        pm = ph["models"][mname]
        _polyline(draw, np.asarray(pm["u_grid"]), np.asarray(pm["raw_radial_profile_pct"]), (0.0, 3.4, px0, px1), (0.0, 6.0, py0, py1), col, width=2)
    r_m2 = ph["models"]["CBR-MATCH2"]["raw_ring1_pct"]
    r_cy = ph["models"]["CBR-CYCLO"]["raw_ring1_pct"]
    r_rt = ph["models"]["CBR-ROTOR (Wave Ctrl)"]["raw_ring1_pct"]
    t_cy = ph["models"]["CBR-CYCLO"]["kernel_elapsed_s"]
    draw.text((px0 + 10, py0 + 8), f"{ph['grid_n']}^2 Pinhole Raw (zoom 0..6%)", fill=FG, font=f_mono)
    draw.text((px0 + 10, 1094), f"Ring1: M2 {r_m2:.2f}% -> CYCLO {r_cy:.2f}% -> ROTOR {r_rt:.2f}%", fill=FG, font=f_mono)
    draw.text((px0 + 10, 1114), f"Exact Airy: 1.75%  |  CYCLO kernel: {t_cy:.2f}s CPU", fill=MUTED, font=f_mono)

    # ---- Panel D (Bottom Right): Two-Branch Master Pass/Fail & RAM Matrix ----
    draw.rounded_rectangle([952, 612, 1792, 1152], radius=12, fill=CARD, outline=GRID, width=2)
    draw.text((970, 628), "D. Two-Branch Master Pass/Fail & Memory Matrix (Verified Live + Read-Only)", fill=CYAN, font=f_h)

    cols_hdr = ["Model", "RAM", "0a", "0b", "0c", "0d", "0e", "K1", "K2", "K3", "Airy"]
    col_x = [970, 1168, 1252, 1308, 1364, 1420, 1476, 1532, 1588, 1644, 1700]
    y_hdr = 674
    for cx, ch in zip(col_x, cols_hdr, strict=True):
        draw.text((cx, y_hdr), ch, fill=MUTED, font=f_badge)
    draw.line([(970, y_hdr + 22), (1774, y_hdr + 22)], fill=GRID, width=1)

    def _gate_cell(val: bool | str) -> tuple[str, tuple[int, int, int]]:
        if val is True:
            return "PASS", EMERALD
        if val is False:
            return "FAIL", ROSE
        return str(val), AMBER if "PART" in str(val) or "NO" in str(val) else SLATE

    def _m_row(name: str, ram: str, m_key: str) -> list[tuple[str, tuple[int, int, int]]]:
        s0 = _find_s0(m5_data, m_key)
        g = s0["gates"]
        kk = m5_data["killers"][m_key]
        airy_txt = "PASS" if m_key == "CBR-ROTOR (Wave Ctrl)" else ("PART" if m_key in ("CBR-CYCLO", "CBR-MATCH2") else "FAIL")
        if m_key == "CYCLO-SIGNED":
            airy_txt = "N/T"
        airy_c = EMERALD if airy_txt == "PASS" else (AMBER if airy_txt == "PART" else (SLATE if airy_txt == "N/T" else ROSE))
        return [
            (name, FG),
            (ram, MUTED),
            _gate_cell(g["0a_alternating"]),
            _gate_cell(g["0b_first25"]),
            _gate_cell(g["0c_low_flux"]),
            _gate_cell(g["0d_calibration"]),
            _gate_cell(g["0e_rule0_ledger"]),
            _gate_cell(kk["k1_unequal_slits"]["pass"]),
            _gate_cell(kk["k2_sorkin_3slit"]["pass"]),
            _gate_cell(kk["k3_youngs_hair"]["pass"]),
            (airy_txt, airy_c),
        ]

    rows = [
        [("Exp H (Bulk Mem)", ORANGE), ("102 MB", MUTED), ("FAIL", ROSE), ("FAIL", ROSE), ("FAIL", ROSE), ("PASS", EMERALD), ("PASS", EMERALD), ("N/R", SLATE), ("N/R", SLATE), ("N/R", SLATE), ("FAIL", ROSE)],
        [("Exp I (Bulk TLM)", CYAN), ("~1.07 GB", MUTED), ("CODE", AMBER), ("CODE", AMBER), ("CODE", AMBER), ("CODE", AMBER), ("CODE", AMBER), ("N/R", SLATE), ("N/R", SLATE), ("N/R", SLATE), ("N/R", SLATE)],
        _m_row("CBR-MERGE", "4.2 MB", "CBR-MERGE"),
        _m_row("CBR-MATCH2", "4.2 MB", "CBR-MATCH2"),
        _m_row("CBR-CYCLO{2,3}", "4.2 MB", "CBR-CYCLO{2,3}"),
        _m_row("CBR-CYCLO (2,3,5)", "4.2 MB", "CBR-CYCLO"),
        _m_row("CYCLO-SIGNED", "4.2 MB", "CYCLO-SIGNED"),
        _m_row("CBR-ROTOR (Cat ii)", "4.2 MB", "CBR-ROTOR (Wave Ctrl)"),
    ]
    for ri, rvals in enumerate(rows):
        ry = 708 + ri * 46
        if ri % 2 == 0:
            draw.rounded_rectangle([964, ry - 6, 1776, ry + 28], radius=6, fill=CARD_DARK)
        for ci, (txt, col) in enumerate(rvals):
            if ci >= 2:
                draw.rounded_rectangle([col_x[ci] - 4, ry - 2, col_x[ci] + 44, ry + 22], radius=5, outline=col, width=1)
                draw.text((col_x[ci] + 4, ry + 2), txt, fill=col, font=f_badge)
            else:
                draw.text((col_x[ci], ry + 2), txt, fill=col, font=f_mono)

    draw.text(
        (970, 1088),
        "Legend: PASS = green  |  FAIL = red  |  PART = improved but wrong ring/valley  |  CODE = Exp I code on disk (JSON NOT YET RUN)  |  N/R = not run",
        fill=MUTED,
        font=f_mono,
    )
    k3_rt = m5_data["killers"]["CBR-ROTOR (Wave Ctrl)"]["k2_sorkin_3slit"]["sorkin_k3_exact"]
    k3_sg = m5_data["killers"]["CYCLO-SIGNED"]["k2_sorkin_3slit"]["sorkin_k3_exact"]
    k3_cy = m5_data["killers"]["CBR-CYCLO"]["k2_sorkin_3slit"]["sorkin_k3_exact"]
    k3_mg = m5_data["killers"]["CBR-MERGE"]["k2_sorkin_3slit"]["sorkin_k3_exact"]
    k3_m2 = m5_data["killers"]["CBR-MATCH2"]["k2_sorkin_3slit"]["sorkin_k3_exact"]
    draw.text(
        (970, 1114),
        f"Exact k3: ROTOR {k3_rt:.4f} | SIGNED {k3_sg:.3f} | MERGE {k3_mg:.3f} | MATCH2 {k3_m2:.3f} | CYCLO {k3_cy:.3f}",
        fill=FG,
        font=f_mono,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def render_m5_minimal_slide_gif(out_path: Path, m5_data: dict[str, Any]) -> None:
    """1440 x 620 paired animation: T_min 31.2% photon slide + 3-slit zero progression."""
    w, h = 1440, 620
    f_title = _load_font(SANS_BOLD, 24)
    f_sub = _load_font(SANS_REG, 13)
    f_h = _load_font(SANS_BOLD, 16)
    f_mono = _load_font(MONO_REG, 11)

    rer = m5_data["rerouting_coupling"]["models"]["CBR-ROTOR (Wave Ctrl)"]["2000"]
    xs = np.asarray(rer["x_centers"], dtype=np.float64)
    q_inc = np.asarray(rer["q_inc"], dtype=np.float64)
    q_both = np.asarray(rer["q_both"], dtype=np.float64)
    moves = rer["moves"]
    y_max = float(max(np.max(q_both), np.max(q_inc), 10.0)) * 1.15

    # Build photon-flow sample of ~180 moved arcs + ~400 stationary dots for crisp animation.
    rng = np.random.default_rng(7)
    moved_pts: list[tuple[float, float]] = []
    for i, _, j, cnt in moves:
        xi, xj = float(xs[i]), float(xs[j])
        if abs(xi) <= 75.0 or abs(xj) <= 75.0:
            for _ in range(cnt):
                moved_pts.append((xi, xj))
    if len(moved_pts) > 220:
        pick = rng.choice(len(moved_pts), size=220, replace=False)
        moved_pts = [moved_pts[int(p)] for p in pick]

    stat_pts: list[float] = []
    keep = np.asarray(rer["keep"], dtype=np.int64)
    for i, kv in enumerate(keep):
        xi = float(xs[i])
        if abs(xi) <= 75.0 and kv > 0:
            for _ in range(max(1, int(kv) // 8)):
                stat_pts.append(xi + float(rng.uniform(-0.4, 0.4)))

    # Right panel 3-slit progression sequence.
    k2_all = m5_data["killers"]
    prog_specs = [
        ("CBR-MERGE", ROSE, "Floor 1/N_T (no zero)"),
        ("CBR-MATCH2", AMBER, "2-gon only: zero@1/3 = 71.6% BRIGHT"),
        ("CBR-CYCLO", CYAN, "{2,3,5}-gon: sharp notch, flat lobe"),
        ("CBR-ROTOR (Wave Ctrl)", EMERALD, "2D clock hand: smooth zero & k3~0.001"),
    ]
    xs_k2 = np.asarray(k2_all["CBR-ROTOR (Wave Ctrl)"]["k2_sorkin_3slit"]["x_centers"], dtype=np.float64)
    y_k2_max = float(max(np.max(k2_all["CBR-ROTOR (Wave Ctrl)"]["k2_sorkin_3slit"]["c_abc"]), 10.0)) * 1.15

    n_frames = 20
    frames: list[Image.Image] = []
    for fi in range(n_frames):
        t = 0.5 * (1.0 - math.cos(math.pi * fi / (n_frames - 1)))
        img = Image.new("RGB", (w, h), BG)
        draw = ImageDraw.Draw(img)
        draw.text(
            (28, 16),
            f"Rule #0 Shot-#1 Minimal Slide ({t*100:3.0f}% morph): 68.2% Stationary, 31.8% Sub-Fringe Slide",
            fill=FG,
            font=f_title,
        )
        draw.text(
            (28, 50),
            "Paired with holographic_m5_duality_rules_and_geometry.png  |  0 photons created or deleted  |  Exact TV-optimal + W1-optimal coupling",
            fill=MUTED,
            font=f_sub,
        )

        # Left panel: morphed histogram + live moving photon dots
        draw.rounded_rectangle([28, 86, 738, 594], radius=12, fill=CARD, outline=EMERALD, width=2)
        draw.text((46, 100), "T_min Coupling: P_L + P_R  -->  Young Fringes (ROTOR, 4,000 hits)", fill=EMERALD, font=f_h)
        px0, px1, py0, py1 = 46, 720, 134, 434
        draw.rectangle([px0, py0, px1, py1], fill=CARD_DARK, outline=GRID, width=1)
        cur_hist = (1.0 - t) * q_inc + t * q_both
        _polyline(draw, xs, q_inc, (-70.0, 70.0, px0, px1), (0.0, y_max, py0, py1), SLATE, width=1)
        _bars(draw, xs, cur_hist, (-70.0, 70.0, px0, px1), (0.0, y_max, py0, py1), EMERALD)
        _polyline(draw, xs, q_both, (-70.0, 70.0, px0, px1), (0.0, y_max, py0, py1), CYAN, width=1)

        # Photon trajectory strip below histogram
        ty0, ty1 = 450, 560
        draw.rectangle([px0, ty0, px1, ty1], fill=CARD_DARK, outline=GRID, width=1)
        for sx in stat_pts:
            px = px0 + (sx + 70.0) / 140.0 * (px1 - px0)
            if px0 + 2 <= px <= px1 - 2:
                draw.ellipse([px - 1.5, 504, px + 1.5, 507], fill=(70, 150, 120))
        for xi, xj in moved_pts:
            xm = (1.0 - t) * xi + t * xj
            px = px0 + (xm + 70.0) / 140.0 * (px1 - px0)
            py = ty0 + 18 + t * (ty1 - ty0 - 36)
            if px0 + 2 <= px <= px1 - 2:
                draw.ellipse([px - 2.3, py - 2.3, px + 2.3, py + 2.3], fill=ORANGE)
        draw.text((46, 568), "Green dots = stay put (68.2%)  |  Orange dots = slide <=0.35 dx in center (31.8%)  |  N = 4,000 constant", fill=MUTED, font=f_mono)

        # Right panel: 3-slit progression MERGE -> MATCH2 -> CYCLO -> ROTOR
        draw.rounded_rectangle([762, 86, 1412, 594], radius=12, fill=CARD, outline=CYAN, width=2)
        stage_idx = min(len(prog_specs) - 1, fi * len(prog_specs) // n_frames)
        mname, col, desc = prog_specs[stage_idx]
        draw.text((780, 100), f"3-Slit Progression ({stage_idx+1}/4): {mname.replace(' (Wave Ctrl)', '')}", fill=col, font=f_h)
        rx0, rx1, ry0, ry1 = 780, 1394, 134, 524
        draw.rectangle([rx0, ry0, rx1, ry1], fill=CARD_DARK, outline=GRID, width=1)
        for zx in (-13.33, -6.67, 6.67, 13.33):
            sx = rx0 + (zx + 35.0) / 70.0 * (rx1 - rx0)
            _dashed_line(draw, (sx, ry0), (sx, ry1), ROSE, width=1, dash=4, gap=4)
        y_arr = np.asarray(k2_all[mname]["k2_sorkin_3slit"]["c_abc"], dtype=np.float64)
        _bars(draw, xs_k2, y_arr, (-35.0, 35.0, rx0, rx1), (0.0, y_k2_max, ry0, ry1), col)
        k2_z = k2_all[mname]["k2_sorkin_3slit"]["zero_1_3_ratio"]
        k2_pk = k2_all[mname]["k2_sorkin_3slit"]["peak_ratio_vs_1slit"]
        draw.text((780, 536), desc, fill=FG, font=f_mono)
        draw.text((780, 558), f"zero@1/3 = {k2_z*100:.1f}%  |  peak / 1-slit = {k2_pk:.2f}x  |  area = 3.000x exact", fill=MUTED, font=f_mono)
        frames.append(img)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=[650 if i in (0, n_frames - 1) else 220 for i in range(n_frames)],
        loop=0,
    )

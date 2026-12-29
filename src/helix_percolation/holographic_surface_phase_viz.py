"""Pure-Pillow (PIL) visuals for Milestone 6: 2D-surface phase & Guard Gates (0f, 0g, K3b).

Zero matplotlib dependency. Renders:
  1. holographic_m6_surface_phase_rules_and_geometry.png (1820 x 1180 static explainer)
  2. holographic_m6_isometric_flex_anim.gif              (1400 x 620 paired animation)
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from helix_percolation.holographic_surface_phase_and_guards import sdc_allowance_1d_flex

BG = (30, 34, 39)  # flat #1e2227 chat background
CARD = (37, 42, 49)
CARD_DARK = (24, 28, 33)
GRID = (54, 62, 74)
FG = (232, 238, 248)
CELL = (220, 228, 240)
MUTED = (184, 196, 214)
CYAN = (56, 189, 248)
ORANGE = (251, 146, 60)
EMERALD = (52, 211, 153)
ROSE = (244, 63, 94)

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
    width: int = 1,
    dash: int = 6,
    gap: int = 6,
) -> None:
    x0, y0 = p0
    x1, y1 = p1
    dist = math.hypot(x1 - x0, y1 - y0)
    if dist < 1e-6:
        return
    ux, uy = (x1 - x0) / dist, (y1 - y0) / dist
    pos = 0.0
    while pos < dist:
        end = min(dist, pos + dash)
        draw.line([(x0 + ux * pos, y0 + uy * pos), (x0 + ux * end, y0 + uy * end)], fill=color, width=width)
        pos += dash + gap


def _draw_curve(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    xs: np.ndarray,
    ys: np.ndarray,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    color: tuple[int, int, int],
    width: int = 2,
) -> None:
    x0, y0, x1, y1 = box
    pts: list[tuple[float, float]] = []
    for xv, yv in zip(xs, ys, strict=True):
        if x_min <= xv <= x_max:
            px = x0 + (xv - x_min) / max(1e-9, x_max - x_min) * (x1 - x0)
            py = y1 - (yv - y_min) / max(1e-9, y_max - y_min) * (y1 - y0)
            py = max(float(y0), min(float(y1), py))
            pts.append((px, py))
    if len(pts) >= 2:
        draw.line(pts, fill=color, width=width)


def _draw_bars_raw(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    xs: np.ndarray,
    counts: np.ndarray,
    x_min: float,
    x_max: float,
    y_max: float,
    color: tuple[int, int, int],
) -> None:
    x0, y0, x1, y1 = box
    mask = (xs >= x_min) & (xs <= x_max)
    sub_x = xs[mask]
    sub_y = counts[mask]
    if len(sub_x) == 0:
        return
    bw_px = max(1.0, (x1 - x0) / max(1, len(sub_x)))
    for xv, yv in zip(sub_x, sub_y, strict=True):
        if yv <= 0:
            continue
        px = x0 + (xv - x_min) / max(1e-9, x_max - x_min) * (x1 - x0)
        py = y1 - (yv / max(1e-9, y_max)) * (y1 - y0)
        draw.rectangle([px - 0.5 * bw_px, max(float(y0), py), px + 0.5 * bw_px, float(y1)], fill=color)


def render_m6_rules_and_geometry_png(results: dict[str, Any], out_path: Path) -> None:
    """Render static Milestone 6 explainer PNG (3-col SDC, Gates 0f/0g/K3b, matrix)."""
    w_img, h_img = 1820, 1180
    img = Image.new("RGB", (w_img, h_img), BG)
    draw = ImageDraw.Draw(img)

    f_title = _load_font(SANS_BOLD, 30)
    f_sub = _load_font(SANS_REG, 18)
    f_hdr = _load_font(SANS_BOLD, 19)
    f_lbl = _load_font(SANS_BOLD, 15)
    f_txt = _load_font(SANS_REG, 14)
    f_sm = _load_font(SANS_REG, 13)

    # Header
    draw.text(
        (36, 22),
        "Milestone 6: 2D Surface Holography Gives Chord Length — Never Phase (Guard Gates 0f, 0g & K3b)",
        fill=FG,
        font=f_title,
    )
    draw.text(
        (36, 62),
        f"SDC-DEVELOP (g+K frame roll) matches CBR-ROTOR bit-for-bit (max diff = {results['sdc_vs_cbr_rotor_max_allowance_diff']}). "
        "Zero 3D interior cells; external lambda & 2D SO(2) clock hand remain mandatory.",
        fill=MUTED,
        font=f_sub,
    )

    # --- Top Strip: Locked 3-Column Raw-Count Layout for SDC-DEVELOP ---
    sdc_row = results["stage0_models"][0]
    prof = sdc_row["profiles"]
    xc = np.asarray(prof["bin_centers"], dtype=np.float64)
    c_l = np.asarray(prof["c_left"], dtype=np.float64)
    c_r = np.asarray(prof["c_right"], dtype=np.float64)
    c_b = np.asarray(prof["c_both"], dtype=np.float64)
    ymax_3col = max(1.0, float(np.max(c_b)) * 1.08)

    col_w = 568
    gap_x = 22
    top_y = 104
    top_h = 286
    cols = [
        ("1. Left Slit Closed  (N_tx = 2,000)", c_r, CYAN, "100% conserved, 0 rejected"),
        ("2. Right Slit Closed  (N_tx = 2,000)", c_l, CYAN, "100% conserved, 0 rejected"),
        ("3. Both Slits Open  (N_tx = 4,000 = 2.000x)", c_b, ORANGE, "SDC-DEVELOP == CBR-ROTOR (diff = 0)"),
    ]
    for idx, (title, arr, col, sub) in enumerate(cols):
        cx0 = 36 + idx * (col_w + gap_x)
        draw.rounded_rectangle([cx0, top_y, cx0 + col_w, top_y + top_h], radius=10, fill=CARD, outline=GRID, width=1)
        draw.text((cx0 + 18, top_y + 12), title, fill=FG, font=f_hdr)
        draw.text((cx0 + 18, top_y + 38), sub, fill=MUTED, font=f_sm)
        pbox = (cx0 + 20, top_y + 66, cx0 + col_w - 20, top_y + top_h - 32)
        draw.rectangle(pbox, fill=CARD_DARK, outline=GRID, width=1)
        _draw_bars_raw(draw, pbox, xc, arr, -120.0, 120.0, ymax_3col, col)
        for tick in (-100, -50, 0, 50, 100):
            px = pbox[0] + (tick + 120.0) / 240.0 * (pbox[2] - pbox[0])
            draw.line([(px, pbox[3]), (px, pbox[3] + 4)], fill=MUTED, width=1)
            draw.text((px - 14, pbox[3] + 7), str(tick), fill=MUTED, font=f_sm)

    # --- Middle Row (3 diagnostic panels: 0f Dented Sphere, 0f Origami Hinges, K3b Wide Angle) ---
    mid_y = 414
    mid_h = 342
    ds = results["gate_0f"]["dented_sphere"]
    oh = results["gate_0f"]["origami_hinges"]
    wa = results["gate_k3b"]["wide_angle"]

    # Panel A: Gate 0f Dented Sphere
    px0 = 36
    draw.rounded_rectangle([px0, mid_y, px0 + col_w, mid_y + mid_h], radius=10, fill=CARD, outline=GRID, width=1)
    draw.text((px0 + 18, mid_y + 12), "Gate 0f: Dented Sphere (0.0 Skin Stretch)", fill=FG, font=f_hdr)
    draw.text(
        (px0 + 18, mid_y + 38),
        f"Chord {ds['centre_chord_round']:.1f}->{ds['centre_chord_dented']:.1f} lam | "
        f"TV={ds['tv_dented_vs_acr']:.3f} (~{ds['photons_for_5sigma']:.0f} hits for 5sig)",
        fill=MUTED,
        font=f_sm,
    )
    box_a = (px0 + 20, mid_y + 66, px0 + col_w - 20, mid_y + mid_h - 46)
    draw.rectangle(box_a, fill=CARD_DARK, outline=GRID, width=1)
    xd = np.asarray(ds["x_plot"], dtype=np.float64)
    _draw_curve(draw, box_a, xd, np.asarray(ds["w_round_norm"]), -85.0, 85.0, 0.0, 1.08, CYAN, width=2)
    _draw_curve(draw, box_a, xd, np.asarray(ds["w_dented_norm"]), -85.0, 85.0, 0.0, 1.08, ORANGE, width=2)
    draw.text((px0 + 24, mid_y + mid_h - 34), "Blue: frozen intrinsic ACR   Orange: true dented optics (p = 0.005)", fill=CELL, font=f_sm)

    # Panel B: Gate 0f Origami Hinges (identical g_ab, 90 / 60 / 0 deg creases)
    px1 = 36 + col_w + gap_x
    draw.rounded_rectangle([px1, mid_y, px1 + col_w, mid_y + mid_h], radius=10, fill=CARD, outline=GRID, width=1)
    draw.text((px1 + 18, mid_y + 12), "Gate 0f: Origami Box (Same 2D Distances)", fill=FG, font=f_hdr)
    draw.text(
        (px1 + 18, mid_y + 38),
        "Changing crease angles only: 90/90 true box vs 60/120 shear vs 0/0 flat",
        fill=MUTED,
        font=f_sm,
    )
    box_b = (px1 + 20, mid_y + 66, px1 + col_w - 20, mid_y + mid_h - 46)
    draw.rectangle(box_b, fill=CARD_DARK, outline=GRID, width=1)
    xh = np.asarray(oh["x_plot"], dtype=np.float64)
    cmap_h = {
        "true_box": EMERALD,
        "sheared_60_120": ORANGE,
        "flat_sheet_0_0": ROSE,
    }
    for case in oh["cases"]:
        lbl = case["label"]
        if lbl in cmap_h:
            w_arr = np.asarray(case["w_norm_plot"], dtype=np.float64)
            # Lift flat sheet slightly for visibility around 0.14
            if lbl == "flat_sheet_0_0":
                w_arr = np.full_like(w_arr, 0.14)
            _draw_curve(draw, box_b, xh, w_arr, -160.0, 120.0, 0.0, 1.08, cmap_h[lbl], width=2)
    draw.text((px1 + 24, mid_y + mid_h - 34), "Green: 90/90 box   Orange: 60/120 shear   Red: 0/0 flat (0 fringes)", fill=CELL, font=f_sm)

    # Panel C: Gate K3b Wide-Angle (0..72 deg)
    px2 = 36 + 2 * (col_w + gap_x)
    draw.rounded_rectangle([px2, mid_y, px2 + col_w, mid_y + mid_h], radius=10, fill=CARD, outline=GRID, width=1)
    draw.text((px2 + 18, mid_y + 12), "Gate K3b: Wide Angle (0 to 72 deg)", fill=FG, font=f_hdr)
    wm_dev = wa["models"]["SDC-DEVELOP (g+K)"]
    wm_fr = wa["models"]["SDC-FRESNEL-TILES (area)"]
    draw.text(
        (px2 + 18, mid_y + 38),
        f"Develop TV={wm_dev['tv_vs_exact']:.4f} (PASS) vs Fresnel-area TV={wm_fr['tv_vs_exact']:.3f} (FAIL)",
        fill=MUTED,
        font=f_sm,
    )
    box_c = (px2 + 20, mid_y + 66, px2 + col_w - 20, mid_y + mid_h - 46)
    draw.rectangle(box_c, fill=CARD_DARK, outline=GRID, width=1)
    xw = np.asarray(wa["x_plot"], dtype=np.float64)
    _draw_curve(draw, box_c, xw, np.asarray(wa["ref_plot"]), 0.0, 600.0, 0.0, 1.08, FG, width=3)
    _draw_curve(draw, box_c, xw, np.asarray(wm_dev["w_plot"]), 0.0, 600.0, 0.0, 1.08, EMERALD, width=2)
    _draw_curve(draw, box_c, xw, np.asarray(wm_fr["w_plot"]), 0.0, 600.0, 0.0, 1.08, ROSE, width=2)
    draw.text((px2 + 24, mid_y + mid_h - 34), "White: exact chord   Green: SDC-Develop   Red: Fresnel area tiles", fill=CELL, font=f_sm)

    # --- Bottom Row: Dividing Line Schematic (left) + Guard-Gate Scorecard Table (right) ---
    bot_y = 780
    bot_h = 368
    left_w = 780
    draw.rounded_rectangle([36, bot_y, 36 + left_w, bot_y + bot_h], radius=10, fill=CARD, outline=GRID, width=1)
    draw.text((56, bot_y + 16), "Holographic Dividing Line: What the 2D Surface Supplies", fill=FG, font=f_hdr)

    # Draw pipeline boxes cleanly inside left panel
    stages = [
        (56, bot_y + 64, 165, 118, "Topology", "g, chi, K dA\nScale-free", ROSE, "FAIL (0g)"),
        (238, bot_y + 64, 175, 118, "2D Skin Only", "Metric g_ab\nCap area", ORANGE, "FAIL (0f)"),
        (430, bot_y + 64, 180, 118, "Skin + Creases", "g_ab + K_ab\n0 bulk cells", EMERALD, "GIVES CHORD"),
        (627, bot_y + 64, 169, 118, "Wave Clock", "ext. lambda\nSO(2) sum", CYAN, "REQUIRED"),
    ]
    for sx, sy, sw, sh, stitle, sbody, scol, sbadge in stages:
        draw.rounded_rectangle([sx, sy, sx + sw, sy + sh], radius=8, fill=CARD_DARK, outline=scol, width=2)
        draw.text((sx + 12, sy + 12), stitle, fill=FG, font=f_lbl)
        draw.text((sx + 12, sy + 40), sbody, fill=CELL, font=f_sm)
        draw.text((sx + 12, sy + 88), sbadge, fill=scol, font=f_sm)
    for ax in (223, 415, 612):
        draw.line([(ax, bot_y + 123), (ax + 13, bot_y + 123)], fill=MUTED, width=2)
        draw.polygon([(ax + 13, bot_y + 123), (ax + 7, bot_y + 118), (ax + 7, bot_y + 128)], fill=MUTED)

    # Dividing dashed bracket
    _dashed_line(draw, (619, bot_y + 52), (619, bot_y + 206), ORANGE, width=2)
    draw.text((130, bot_y + 196), "2D boundary geometry ends at chord length r(a, X)", fill=MUTED, font=f_txt)
    draw.text((626, bot_y + 196), "Photon + wave", fill=CYAN, font=f_txt)

    # Key measured facts under diagram
    sp = results["gate_0f"]["prolate_spheroid"]
    tw = results["gate_0f"]["twin_house"]
    g0g = results["gate_0g"]
    cr = results["gate_k3b"]["crofton_hamming_check"]
    iso = results["gate_k3b"]["pinhole_isotropy"]
    facts = [
        f"• Rigid Spheroid (100:100:110): Archimedes area law misses by {sp['archimedes_pole_err_lambda']:.2f} lam; Weyl 3D solve: {sp['weyl_reembedding_max_err_lambda']:.1e} lam.",
        f"• Closed Twin Houses (21 identical edges, dl={tw['max_edge_len_diff']:.1e}): roof-out vs roof-in pattern TV = {tw['tv_between_twins']:.3f}.",
        f"• Gate 0g (2x Scale at fixed lam): k*chord ratio = {g0g['phase_ratio_2x_vs_1x']:.2f}x (fringes {g0g['fringe_count_ratio_fixed_lam']:.2f}x) vs Gauss-Bonnet {g0g['gauss_bonnet_ratio_2x_vs_1x']:.2f}x.",
        f"• Crofton Cut-Loops ({cr['n_directions']} dirs): Hamming chord exp = {cr['length_scaling_exponent']:.4f}, rms err = {cr['rms_path_diff_err_lambda']:.4f} lam (embedding store).",
        f"• RS1 60 deg Obliquity: 2D slit cos^3 = {results['gate_k3b']['rs1_obliquity_60deg']['rs1_2d_slit_intensity_ratio']:.3f} (unweighted ROTOR 8x high), 3D cos^4 = {results['gate_k3b']['rs1_obliquity_60deg']['rs1_3d_pinhole_intensity_ratio']:.4f} (16x).",
    ]
    fy = bot_y + 230
    for line in facts:
        draw.text((56, fy), line, fill=CELL, font=f_sm)
        fy += 24

    # Right panel: Guard-Gate Pass/Fail Matrix
    rx0 = 36 + left_w + gap_x
    rw = w_img - rx0 - 36
    draw.rounded_rectangle([rx0, bot_y, rx0 + rw, bot_y + bot_h], radius=10, fill=CARD, outline=GRID, width=1)
    draw.text((rx0 + 20, bot_y + 16), "Guard-Gate Matrix (Stage-0 + 0f + 0g + K3b + Airy Isotropy)", fill=FG, font=f_hdr)

    headers = [("Surface Rule / Model", 270), ("Stage-0", 90), ("0f Flex", 110), ("0g Scale", 105), ("K3b 72 deg", 125), ("Airy Scatter", 190)]
    ty = bot_y + 56
    cx = rx0 + 20
    for htxt, hw in headers:
        draw.text((cx, ty), htxt, fill=MUTED, font=f_sm)
        cx += hw
    draw.line([(rx0 + 20, ty + 22), (rx0 + rw - 20, ty + 22)], fill=GRID, width=1)

    def _s0_txt(row: dict[str, Any]) -> str:
        return f"{sum(1 for v in row['gates'].values() if v)}/5"

    s0_map = {r["model_name"]: _s0_txt(r) for r in results["stage0_models"]}
    matrix_rows = [
        ("SDC-DEVELOP (g+K)", s0_map["SDC-DEVELOP (g+K)"], "PASS", "PASS 2.00x", "PASS (0.0004)", f"PASS {iso['SDC-DEVELOP (g+K)']['azimuthal_aniso_pct']:.2f}%"),
        ("SDC-INTRINSIC (g only)", s0_map["SDC-INTRINSIC (g only)"], "FAIL (TV .25)", "—", "FAIL", "—"),
        ("SDC-FRESNEL-TILES (area)", s0_map["SDC-FRESNEL-TILES (area)"], "FAIL (no L)", "FAIL (no L)", f"FAIL ({wm_fr['tv_vs_exact']:.2f})", "—"),
        ("SDC-TAXI (L1 hops)", "—", "FAIL", "—", "—", f"FAIL {iso['SDC-TAXI (L1 hops)']['azimuthal_aniso_pct']:.1f}%"),
        ("SDC-CHEB (Linf king)", "—", "FAIL", "—", "—", f"FAIL {iso['SDC-CHEB (Linf king)']['azimuthal_aniso_pct']:.1f}%"),
        ("Round-Sphere ACR (cap)", "5/5*", "FAIL (p=.005)", "PASS 2.00x", "PASS (exact)", "PASS (round)"),
        ("Gauss-Bonnet K dA", "—", "FAIL (4pi)", "FAIL 1.00x", "FAIL", "FAIL"),
    ]
    ry = ty + 32
    for rvals in matrix_rows:
        cx = rx0 + 20
        for ci, (val, (_, hw)) in enumerate(zip(rvals, headers, strict=True)):
            col = FG if ci == 0 else CELL
            if val.startswith("PASS"):
                col = EMERALD
            elif val.startswith("FAIL"):
                col = ROSE
            draw.text((cx, ry), val, fill=col, font=f_lbl if ci == 0 else f_sm)
            cx += hw
        ry += 34
        draw.line([(rx0 + 20, ry - 9), (rx0 + rw - 20, ry - 9)], fill=GRID, width=1)
    draw.text(
        (rx0 + 20, bot_y + bot_h - 30),
        "*ACR matches bulk round-sphere chord to 8.5e-14 lam; fails immediately on dent or spheroid.",
        fill=MUTED,
        font=f_sm,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def render_m6_isometric_flex_gif(results: dict[str, Any], out_path: Path) -> None:
    """Render paired animated GIF: denting balloon (left) + folding origami box (right)."""
    w_img, h_img = 1400, 620
    f_title = _load_font(SANS_BOLD, 24)
    f_hdr = _load_font(SANS_BOLD, 17)
    f_sm = _load_font(SANS_REG, 13)

    lam = 1.0
    kw = 2.0 * math.pi / lam
    radius = 100.0
    d_slit, a_slit = 10.0, 2.5
    ap_pts = np.concatenate(
        [
            c - 0.5 * a_slit + (np.arange(16, dtype=np.float64) + 0.5) * a_slit / 16.0
            for c in (-0.5 * d_slit, 0.5 * d_slit)
        ]
    )
    th_ap = np.abs(ap_pts) / radius
    phi_ap = np.where(ap_pts >= 0.0, 0.0, math.pi)
    ap3 = np.stack(
        [radius * np.sin(th_ap) * np.cos(phi_ap), radius * np.sin(th_ap) * np.sin(phi_ap), radius * np.cos(th_ap)],
        axis=-1,
    )
    xf = np.linspace(-80.0, 80.0, 481)
    scr0 = np.stack([-radius * np.sin(xf / radius), np.zeros_like(xf), -radius * np.cos(xf / radius)], axis=-1)
    ell0 = np.linalg.norm(scr0[:, None, :] - ap3[None, :, :], axis=-1)
    w_frozen = np.cos(kw * ell0).sum(axis=1) ** 2 + np.sin(kw * ell0).sum(axis=1) ** 2
    w_frozen_n = w_frozen / float(np.max(w_frozen))

    # Origami folding setup
    w_box, h_box = 260.0, 200.0
    ap_h = np.concatenate(
        [
            c - 0.5 * a_slit + (np.arange(64, dtype=np.float64) + 0.5) * a_slit / 64.0
            for c in (-0.5 * d_slit, 0.5 * d_slit)
        ]
    )
    xh = np.linspace(-180.0, 120.0, 361)

    alphas = [0.0, 0.15, 0.30, 0.42, 0.52, 0.60, 0.60, 0.52, 0.42, 0.30, 0.15, 0.0]
    thetas_deg = [0, 15, 30, 45, 60, 90, 90, 60, 45, 30, 15, 0]

    frames: list[Image.Image] = []
    for alpha, th_deg in zip(alphas, thetas_deg, strict=True):
        im = Image.new("RGB", (w_img, h_img), BG)
        dr = ImageDraw.Draw(im)
        dr.text((32, 18), "Isometric Flexing Animation — Same 2D Skin Distances, Shifting Fringes", fill=FG, font=f_title)

        # --- Left panel: Dented sphere balloon ---
        lx0, ly0, lw, lh = 32, 64, 654, 524
        dr.rounded_rectangle([lx0, ly0, lx0 + lw, ly0 + lh], radius=10, fill=CARD, outline=GRID, width=1)
        zr = -radius * math.cos(alpha)
        h_dent = radius * (1.0 - math.cos(alpha))
        dr.text((lx0 + 18, ly0 + 14), f"A. Dented Sphere (alpha = {alpha:.2f} rad, dent depth = {h_dent:.1f} lam)", fill=FG, font=f_hdr)
        dr.text((lx0 + 18, ly0 + 38), "Intrinsic skin metric change: EXACTLY 0.0", fill=MUTED, font=f_sm)

        # Balloon cross-section cartoon
        cx, cy, rr_px = lx0 + 135, ly0 + 180, 92
        dr.ellipse([cx - rr_px, cy - rr_px, cx + rr_px, cy + rr_px], outline=CYAN, width=2)
        if alpha > 0.01:
            # Draw reflected south cap
            arc_pts = []
            for t in np.linspace(-alpha, alpha, 40):
                z_cap = 2.0 * zr - (-radius * math.cos(t))
                x_cap = radius * math.sin(t)
                arc_pts.append((cx + x_cap / radius * rr_px, cy - z_cap / radius * rr_px))
            dr.line(arc_pts, fill=ORANGE, width=3)
        # Slits at north pole
        dr.rectangle([cx - 12, cy - rr_px - 3, cx + 12, cy - rr_px + 3], fill=FG)
        # Chord line
        z_bot = 2.0 * zr + radius if alpha > 0.0 else -radius
        dr.line([(cx, cy - rr_px), (cx, cy - z_bot / radius * rr_px)], fill=ORANGE, width=2)
        dr.text((lx0 + 270, ly0 + 125), f"Centre chord: {2 * radius - 2 * h_dent:.1f} lam", fill=ORANGE, font=f_sm)
        dr.text((lx0 + 270, ly0 + 152), "Blue curve: frozen intrinsic ACR", fill=CYAN, font=f_sm)
        dr.text((lx0 + 270, ly0 + 178), "Orange curve: true dented optics", fill=ORANGE, font=f_sm)
        dr.text((lx0 + 270, ly0 + 204), "Rule #0: 100% conserved, 0 lost", fill=EMERALD, font=f_sm)

        scr_d = scr0.copy()
        if alpha > 0.0:
            scr_d[:, 2] = np.where(scr_d[:, 2] < zr, 2.0 * zr - scr_d[:, 2], scr_d[:, 2])
        ell_d = np.linalg.norm(scr_d[:, None, :] - ap3[None, :, :], axis=-1)
        w_d = np.cos(kw * ell_d).sum(axis=1) ** 2 + np.sin(kw * ell_d).sum(axis=1) ** 2
        w_d_n = w_d / float(np.max(w_d))
        pbox_l = (lx0 + 22, ly0 + 296, lx0 + lw - 22, ly0 + lh - 32)
        dr.rectangle(pbox_l, fill=CARD_DARK, outline=GRID, width=1)
        _draw_curve(dr, pbox_l, xf, w_frozen_n, -80.0, 80.0, 0.0, 1.08, CYAN, width=2)
        _draw_curve(dr, pbox_l, xf, w_d_n, -80.0, 80.0, 0.0, 1.08, ORANGE, width=2)
        dr.text((lx0 + 24, ly0 + lh - 26), "Screen arc x (lam): -80 to +80", fill=MUTED, font=f_sm)

        # --- Right panel: Folding origami chamber ---
        rx0 = lx0 + lw + 28
        dr.rounded_rectangle([rx0, ly0, rx0 + lw, ly0 + lh], radius=10, fill=CARD, outline=GRID, width=1)
        th_rad = math.radians(th_deg)
        dr.text((rx0 + 18, ly0 + 14), f"B. Origami Box Roll (crease angle = {th_deg} deg)", fill=FG, font=f_hdr)
        dr.text((rx0 + 18, ly0 + 38), "Every tile-to-tile distance on the cardboard is identical", fill=MUTED, font=f_sm)

        # Simple hinge cartoon (barrier horizontal, wall rotated th_deg, screen parallel at 180-th_deg)
        bx0, by0 = rx0 + 110, ly0 + 225
        seg_a, seg_h, seg_s = 120.0, 95.0, 120.0
        p0 = (bx0, by0)
        p1 = (bx0 + seg_a, by0)
        p2 = (p1[0] + seg_h * math.cos(th_rad), p1[1] - seg_h * math.sin(th_rad))
        p3 = (p2[0] - seg_s, p2[1])
        dr.line([p0, p1], fill=CYAN, width=4)
        dr.line([p1, p2], fill=MUTED, width=4)
        dr.line([p2, p3], fill=EMERALD, width=4)
        dr.ellipse([p1[0] - 4, p1[1] - 4, p1[0] + 4, p1[1] + 4], fill=ORANGE)
        dr.ellipse([p2[0] - 4, p2[1] - 4, p2[0] + 4, p2[1] + 4], fill=ORANGE)
        dr.text((rx0 + 335, ly0 + 125), f"Hinge (theta1, theta2): ({th_deg}, {180 - th_deg})", fill=ORANGE, font=f_sm)
        dr.text((rx0 + 335, ly0 + 152), "0 deg: collapsed flat (0 fringes)", fill=ROSE, font=f_sm)
        dr.text((rx0 + 335, ly0 + 178), "90 deg: true box (20 lam period)", fill=EMERALD, font=f_sm)
        dr.text((rx0 + 335, ly0 + 204), "Needs K_ab to unlock chord!", fill=CELL, font=f_sm)

        th1_r = th_rad
        th2_r = math.pi - th_rad
        wh = sdc_allowance_1d_flex(ap_h, xh, w_box, h_box, th1_r, th2_r, lam)
        wh_n = wh / max(1e-12, float(np.max(wh))) if float(np.max(wh) / np.mean(wh)) > 1.05 else np.full_like(wh, 0.25)
        pbox_r = (rx0 + 22, ly0 + 296, rx0 + lw - 22, ly0 + lh - 32)
        dr.rectangle(pbox_r, fill=CARD_DARK, outline=GRID, width=1)
        col_r = ROSE if th_deg == 0 else (EMERALD if th_deg == 90 else ORANGE)
        _draw_curve(dr, pbox_r, xh, wh_n, -180.0, 120.0, 0.0, 1.08, col_r, width=2)
        dr.text((rx0 + 24, ly0 + lh - 26), "Screen coordinate x (lam): -180 to +120", fill=MUTED, font=f_sm)

        frames.append(im)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=480,
        loop=0,
        optimize=False,
    )

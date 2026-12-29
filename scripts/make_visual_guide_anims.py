#!/usr/bin/env python3
"""Generate 6 pure-Pillow animated GIFs for docs/visual_paper_guide.md and README.md.

Reads verified JSON results from data/ and writes 6 animations into docs/images/:
  1. anim_3col_slit_paths.gif
  2. anim_64tick_clock.gif
  3. anim_spin1_hom_eraser.gif
  4. anim_emergent_gravity_relaxation.gif (porous 3D graph percolation around holes)
  5. anim_aperture_bond_percolation.gif (aperture-shell bond cluster growth & chords)
  6. anim_percolation_and_waveguide.gif

Uses pure Pillow (PIL) + NumPy (zero matplotlib, zero cloud calls).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
OUT_DIR = REPO_ROOT / "docs" / "images"

W, H = 1280, 540

# Shared dark-slate palette matching existing docs/images/ GIFs.
BG = (30, 34, 39)         # #1e2227
PANEL = (38, 43, 51)
WELL = (23, 27, 32)
DIV = (58, 66, 78)
GRID = (45, 52, 63)

SKY = (56, 189, 248)      # #38bdf8
ORANGE = (251, 146, 60)   # #fb923c
EMERALD = (52, 211, 153)  # #34d399
ROSE = (251, 113, 133)    # #fb7185
AMBER = (250, 204, 21)    # #facc15
FG = (220, 228, 240)
STRONG = (241, 245, 249)
MUTED = (156, 168, 186)

BOLD_FONT_CANDIDATES = (
    "/usr/share/fonts/liberation-sans-fonts/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/TTF/LiberationSans-Bold.ttf",
)
REG_FONT_CANDIDATES = (
    "/usr/share/fonts/liberation-sans-fonts/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/TTF/LiberationSans-Regular.ttf",
)


def _load_font(
    candidates: tuple[str, ...],
    size: int,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


FT_TITLE = _load_font(BOLD_FONT_CANDIDATES, 21)
FT_PANEL = _load_font(BOLD_FONT_CANDIDATES, 18)
FT_BODY = _load_font(REG_FONT_CANDIDATES, 15)
FT_BODY_B = _load_font(BOLD_FONT_CANDIDATES, 15)
FT_SMALL = _load_font(REG_FONT_CANDIDATES, 14)
FT_TINY = _load_font(REG_FONT_CANDIDATES, 12)


def draw_dashed_line(
    dr: ImageDraw.ImageDraw,
    pts: list[tuple[float, float]],
    color: tuple[int, int, int],
    width: int = 2,
    dash: float = 8.0,
    gap: float = 6.0,
) -> None:
    period = dash + gap
    phase = 0.0
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        dx, dy = x1 - x0, y1 - y0
        seg = math.hypot(dx, dy)
        if seg < 1e-6:
            continue
        pos = 0.0
        while pos < seg:
            step = min(seg - pos, period - phase)
            if phase < dash:
                dl = min(step, dash - phase)
                t0, t1 = pos / seg, (pos + dl) / seg
                dr.line(
                    [(x0 + dx * t0, y0 + dy * t0), (x0 + dx * t1, y0 + dy * t1)],
                    fill=color,
                    width=width,
                )
            pos += step
            phase = (phase + step) % period


def draw_arrow(
    dr: ImageDraw.ImageDraw,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: tuple[int, int, int],
    width: int = 4,
    head_len: float = 13.0,
    head_w: float = 7.0,
) -> None:
    x0, y0 = p0
    x1, y1 = p1
    dx, dy = x1 - x0, y1 - y0
    length = math.hypot(dx, dy)
    if length < 3.0:
        return
    ux, uy = dx / length, dy / length
    hl = min(head_len, length * 0.45)
    bx, by = x1 - ux * hl, y1 - uy * hl
    dr.line([(x0, y0), (bx, by)], fill=color, width=width)
    px, py = -uy * head_w, ux * head_w
    dr.polygon([(x1, y1), (bx + px, by + py), (bx - px, by - py)], fill=color)


def new_frame(title: str, subtitle: str) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    im = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(im)
    dr.text((24, 14), title, fill=STRONG, font=FT_TITLE)
    dr.text((24, 42), subtitle, fill=MUTED, font=FT_BODY)
    return im, dr


def panel_box(
    dr: ImageDraw.ImageDraw,
    rect: tuple[int, int, int, int],
    heading: str,
    accent: tuple[int, int, int] = SKY,
) -> None:
    x0, y0, x1, y1 = rect
    dr.rounded_rectangle([x0, y0, x1, y1], radius=10, fill=PANEL, outline=DIV, width=2)
    dr.text((x0 + 18, y0 + 12), heading, fill=accent, font=FT_PANEL)


# ---------------------------------------------------------------------------
# Animation 1: 64-Tick Exact Gaussian-Integer Clock & Head-to-Tail Slit Sum
# ---------------------------------------------------------------------------
def build_helix64() -> list[tuple[int, int]]:
    gens = [(29, 12), (5, 1), (61, 6), (61, 3)]
    ticks: list[tuple[int, int]] = []
    for q in range(4):
        for b in range(16):
            p, qq = 1, 1
            bits = [(b >> 3) & 1, (b >> 2) & 1, (b >> 1) & 1, b & 1]
            for bit, (gx, gy) in zip(bits, gens, strict=True):
                hy = gy if bit == 1 else -gy
                p, qq = p * gx - qq * hy, p * hy + qq * gx
            for _ in range(q):
                p, qq = -qq, p
            assert p * p + qq * qq == 717_777_104_200
            ticks.append((p, qq))
    return ticks


def make_anim_64tick_clock() -> None:
    ticks = build_helix64()
    r_exact = math.sqrt(717_777_104_200)
    frames: list[Image.Image] = []
    durations: list[int] = []
    n_frames = 32

    for f_idx in range(n_frames):
        c = (f_idx * 2) % 64
        dc = c
        p_c, q_c = ticks[c]
        p_0, q_0 = ticks[0]

        im, dr = new_frame(
            "64-Tick Whole-Number Phase Clock — Zero Sines, Cosines, or Decimals",
            "Every tick (P, Q) sits on the exact circle P² + Q² = 717,777,104,200 (within 0.09° of uniform spacing)",
        )

        # Left Panel: 64-tick circle
        panel_box(dr, (24, 72, 628, 518), "64-Tick Whole-Number Circle (Zero Sines or Floats)", SKY)
        cx, cy, rad = 326, 286, 148
        dr.ellipse([cx - rad - 16, cy - rad - 16, cx + rad + 16, cy + rad + 16], fill=WELL, outline=DIV, width=1)
        dr.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], outline=DIV, width=2)
        dr.line([(cx - rad - 10, cy), (cx + rad + 10, cy)], fill=GRID, width=1)
        dr.line([(cx, cy - rad - 10), (cx, cy + rad + 10)], fill=GRID, width=1)
        dr.text((cx + rad + 22, cy - 8), "+P", fill=MUTED, font=FT_SMALL)
        dr.text((cx - 8, cy - rad - 34), "+Q", fill=MUTED, font=FT_SMALL)

        for i, (pi, qi) in enumerate(ticks):
            px = cx + (pi / r_exact) * rad
            py = cy - (qi / r_exact) * rad
            col = ORANGE if i == c else (SKY if i % 16 == 0 else (76, 90, 110))
            rr = 5 if i == c else (4 if i % 16 == 0 else 3)
            dr.ellipse([px - rr, py - rr, px + rr, py + rr], fill=col)

        hx = cx + (p_c / r_exact) * rad
        hy = cy - (q_c / r_exact) * rad
        draw_arrow(dr, (cx, cy), (hx, hy), ORANGE, width=4)
        dr.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], fill=STRONG)

        dr.text((44, 460), f"Tick c = {c:2d} / 64   |   (P, Q) = ({p_c:+,d}, {q_c:+,d})", fill=STRONG, font=FT_BODY_B)
        dr.text((44, 486), "P² + Q² = 717,777,104,200 exact  (quarter-turn = exact swap + sign flip)", fill=EMERALD, font=FT_SMALL)

        # Right Panel: Head-to-tail sum of Slit L (tick 0) + Slit R (tick dc)
        panel_box(dr, (652, 72, 1256, 518), "Two Slit Hands Adding Head-to-Tail (4× Peak vs 0× Dark)", ORANGE)
        ax, ay, arad = 864, 286, 74
        dr.rounded_rectangle([674, 118, 1054, 446], radius=8, fill=WELL, outline=DIV, width=1)
        dr.line([(684, ay), (1044, ay)], fill=GRID, width=1)
        dr.line([(ax, 128), (ax, 436)], fill=GRID, width=1)
        draw_dashed_line(
            dr,
            [(ax + math.cos(a) * 2 * arad, ay + math.sin(a) * 2 * arad) for a in np.linspace(0, 2 * math.pi, 73)],
            (62, 72, 86),
            width=1,
            dash=5,
            gap=5,
        )

        vx0 = (p_0 / r_exact) * arad
        vy0 = -(q_0 / r_exact) * arad
        vx1 = (p_c / r_exact) * arad
        vy1 = -(q_c / r_exact) * arad
        draw_arrow(dr, (ax, ay), (ax + vx0, ay + vy0), SKY, width=4)
        draw_arrow(dr, (ax + vx0, ay + vy0), (ax + vx0 + vx1, ay + vy0 + vy1), ORANGE, width=4)
        ratio = ((p_0 + p_c) ** 2 + (q_0 + q_c) ** 2) / 717_777_104_200
        res_len = math.hypot(vx0 + vx1, vy0 + vy1)
        if res_len > 4.0:
            draw_arrow(dr, (ax, ay), (ax + vx0 + vx1, ay + vy0 + vy1), EMERALD, width=4)
        else:
            dr.ellipse([ax - 8, ay - 8, ax + 8, ay + 8], outline=ROSE, width=3)

        dr.text((688, 126), "Blue: Slit L (tick 0)", fill=SKY, font=FT_SMALL)
        dr.text((688, 146), f"Orange: Slit R (tick {dc:2d})", fill=ORANGE, font=FT_SMALL)
        dr.text((688, 166), "Green: Sum L + R", fill=EMERALD, font=FT_SMALL)

        # Vertical brightness bar (0x to 4x)
        bx0, bx1, by0, by1 = 1106, 1180, 148, 418
        dr.rectangle([bx0, by0, bx1, by1], fill=WELL, outline=DIV, width=2)
        for lvl in (0, 1, 2, 3, 4):
            ly = by1 - (lvl / 4.0) * (by1 - by0)
            dr.line([(bx0 - 6, ly), (bx0, ly)], fill=MUTED, width=1)
            dr.text((bx1 + 10, ly - 8), f"{lvl}×", fill=MUTED, font=FT_SMALL)
        bar_h = (ratio / 4.0) * (by1 - by0)
        bar_col = EMERALD if ratio > 3.0 else (ROSE if ratio < 0.25 else SKY)
        if bar_h >= 2:
            dr.rectangle([bx0 + 3, by1 - bar_h, bx1 - 3, by1 - 2], fill=bar_col)
        dr.text((bx0 - 12, 120), "Brightness", fill=STRONG, font=FT_SMALL)
        dr.text((bx0 + 8, by1 + 10), f"{ratio:.2f}×", fill=bar_col, font=FT_BODY_B)

        if dc == 0:
            status = "4.00× Bright Peak — both hands point the same way!"
            st_col = EMERALD
        elif dc == 32:
            status = "0.00× Dark Valley — hands cancel (photons redirected, 0 deleted!)"
            st_col = ROSE
        else:
            status = f"Phase gap Δc = {dc:2d} ticks  |  Brightness = {ratio:.2f}× single-slit level"
            st_col = FG
        dr.text((674, 466), status, fill=st_col, font=FT_BODY_B)
        dr.text((674, 490), "0× spots simply send photons to 4× spots — total stays 2.000×", fill=MUTED, font=FT_SMALL)

        frames.append(im)
        durations.append(750 if dc in (0, 32) else 170)

    out_gif = OUT_DIR / "anim_64tick_clock.gif"
    frames[0].save(out_gif, save_all=True, append_images=frames[1:], duration=durations, loop=0)
    print(f"Saved {out_gif.name} ({len(frames)} frames, {out_gif.stat().st_size // 1024} KB)")


# ---------------------------------------------------------------------------
# Animation 2: Two-Photon HOM Coalescence & Quantum Eraser Complementarity
# ---------------------------------------------------------------------------
def make_anim_spin1_hom_eraser() -> None:
    u7a = json.loads((DATA_DIR / "unified_u7a_polarization_bell_results.json").read_text())
    u8 = json.loads((DATA_DIR / "unified_u8_capstone_results.json").read_text())
    p4 = u7a["p4"]
    er = u8["x5"]["curved_3d_eraser"]

    delays = [float(v) for v in p4["delays_lam0"]]
    boson = [float(v) for v in p4["delay_boson"]]
    fermion = [float(v) for v in p4["delay_fermion"]]

    ex = [float(v) for v in er["er_1d_lam"]]
    r_mark = [float(v) for v in er["row_marked"]]
    r_p45 = [float(v) for v in er["row_plus45"]]
    r_m45 = [float(v) for v in er["row_minus45"]]

    delay_seq = [0, 2, 4, 5, 6, 7, 8, 8, 8, 9, 10, 11, 12, 14, 16, 14, 12, 10, 9, 8, 8, 8, 7, 6, 4, 2]
    frames: list[Image.Image] = []
    durations: list[int] = []

    px0, py0, px1, py1 = 96, 188, 594, 444
    qx0, qy0, qx1, qy1 = 720, 188, 1226, 444

    def mx_d(val: float) -> float:
        return px0 + (val + 4.25) / 8.5 * (px1 - px0)

    def my_p(val: float) -> float:
        return py1 - (val + 0.04) / 1.12 * (py1 - py0)

    def mx_e(val: float) -> float:
        return qx0 + (val + 42.0) / 84.0 * (qx1 - qx0)

    def my_e(val: float) -> float:
        return qy1 - val / 0.66 * (qy1 - qy0)

    for f_idx in range(26):
        d_i = delay_seq[f_idx]
        dz = delays[d_i]
        pb = boson[d_i]
        pf = fermion[d_i]

        im, dr = new_frame(
            "Spin-1 Two-Handed Photons — Coalescence (HOM) & Quantum Eraser",
            "Two whole-number clock hands (H, V) reproduce two-photon bunching and complementary ±45° erasure",
        )

        # Left Panel: HOM dip
        panel_box(dr, (24, 72, 628, 518), "Two-Photon Hong–Ou–Mandel Coalescence", SKY)
        dr.rectangle([px0, py0, px1, py1], fill=WELL, outline=DIV, width=1)

        for yv in (0.0, 0.25, 0.5, 0.75, 1.0):
            yy = my_p(yv)
            dr.line([(px0, yy), (px1, yy)], fill=GRID, width=1)
            dr.text((px0 - 44, yy - 7), f"{yv:.2f}", fill=MUTED, font=FT_TINY)
        for xv in (-4, -2, 0, 2, 4):
            xx = mx_d(xv)
            dr.line([(xx, py0), (xx, py1)], fill=GRID, width=1)
            dr.text((xx - 8, py1 + 6), f"{xv:+d}" if xv != 0 else "0", fill=MUTED, font=FT_TINY)
        dr.text((280, py1 + 24), "Arrival delay Δz (λ₀)", fill=FG, font=FT_SMALL)
        dr.text((40, 290), "Coinc.", fill=FG, font=FT_SMALL)

        draw_dashed_line(dr, [(px0, my_p(0.5)), (px1, my_p(0.5))], MUTED, width=2, dash=7, gap=6)
        f_pts = [(mx_d(x), my_p(y)) for x, y in zip(delays, fermion, strict=True)]
        b_pts = [(mx_d(x), my_p(y)) for x, y in zip(delays, boson, strict=True)]
        draw_dashed_line(dr, f_pts, ORANGE, width=3, dash=9, gap=5)
        dr.line(b_pts, fill=SKY, width=3)

        ax = mx_d(dz)
        dr.line([(ax, py0), (ax, py1)], fill=(90, 105, 125), width=1)
        dr.ellipse([ax - 8, my_p(pb) - 8, ax + 8, my_p(pb) + 8], fill=SKY, outline=STRONG, width=2)
        dr.ellipse([ax - 7, my_p(pf) - 7, ax + 7, my_p(pf) + 7], fill=ORANGE, outline=STRONG, width=2)

        # Mini 50:50 beam-splitter cartoon above plot
        bsx, bsy = 160, 142
        dr.rounded_rectangle([46, 114, 344, 174], radius=7, fill=WELL, outline=DIV, width=1)
        dr.line([(bsx - 24, bsy + 18), (bsx + 24, bsy - 18)], fill=EMERALD, width=3)
        dr.ellipse([bsx - 62, bsy - 20, bsx - 52, bsy - 10], fill=SKY)
        dr.ellipse([bsx - 62, bsy + 10, bsx - 52, bsy + 20], fill=SKY)
        draw_arrow(dr, (bsx - 50, bsy - 15), (bsx - 6, bsy - 4), SKY, width=2, head_len=7, head_w=4)
        draw_arrow(dr, (bsx - 50, bsy + 15), (bsx - 6, bsy + 4), SKY, width=2, head_len=7, head_w=4)
        if abs(dz) < 0.05:
            draw_arrow(dr, (bsx + 6, bsy - 3), (bsx + 56, bsy - 17), EMERALD, width=2, head_len=7, head_w=4)
            dr.ellipse([bsx + 60, bsy - 23, bsx + 70, bsy - 13], fill=EMERALD)
            dr.ellipse([bsx + 73, bsy - 23, bsx + 83, bsy - 13], fill=EMERALD)
            dr.text((bsx + 90, bsy - 24), "Bunched!", fill=EMERALD, font=FT_TINY)
            dr.text((bsx + 58, bsy + 4), "(0 separate)", fill=MUTED, font=FT_TINY)
        else:
            draw_arrow(dr, (bsx + 6, bsy - 4), (bsx + 56, bsy - 17), SKY, width=2, head_len=7, head_w=4)
            draw_arrow(dr, (bsx + 6, bsy + 4), (bsx + 56, bsy + 17), SKY, width=2, head_len=7, head_w=4)
            dr.ellipse([bsx + 60, bsy - 22, bsx + 70, bsy - 12], fill=SKY)
            dr.ellipse([bsx + 60, bsy + 12, bsx + 70, bsy + 22], fill=SKY)
            dr.text((bsx + 78, bsy - 8), "Separate ports", fill=FG, font=FT_TINY)

        dr.line([(366, 127), (396, 127)], fill=SKY, width=3)
        dr.text((404, 119), "Identical bosons", fill=SKY, font=FT_SMALL)
        draw_dashed_line(dr, [(366, 147), (396, 147)], ORANGE, width=3, dash=7, gap=4)
        dr.text((404, 139), "Antisym. singlet", fill=ORANGE, font=FT_SMALL)
        draw_dashed_line(dr, [(366, 167), (396, 167)], MUTED, width=2, dash=5, gap=4)
        dr.text((404, 159), "Distinguishable (0.50)", fill=MUTED, font=FT_SMALL)

        dr.text((46, 488), f"Δz = {dz:+.1f} λ₀   |   Boson coinc. = {pb:.3f}   |   Singlet coinc. = {pf:.3f}", fill=STRONG, font=FT_BODY_B)

        # Right Panel: Quantum Eraser 3-phase cycle
        panel_box(dr, (652, 72, 1256, 518), "Quantum Eraser: H/V Tagging vs ±45° Erasure", ORANGE)
        dr.rectangle([qx0, qy0, qx1, qy1], fill=WELL, outline=DIV, width=1)

        for yv in (0.0, 0.2, 0.4, 0.6):
            yy = my_e(yv)
            dr.line([(qx0, yy), (qx1, yy)], fill=GRID, width=1)
            dr.text((qx0 - 40, yy - 7), f"{yv:.1f}", fill=MUTED, font=FT_TINY)
        for xv in (-40, -20, 0, 20, 40):
            xx = mx_e(xv)
            dr.line([(xx, qy0), (xx, qy1)], fill=GRID, width=1)
            dr.text((xx - 10, qy1 + 6), f"{xv:+d}" if xv != 0 else "0", fill=MUTED, font=FT_TINY)
        dr.text((905, qy1 + 24), "Detector position x (λ)", fill=FG, font=FT_SMALL)

        m_pts = [(mx_e(x), my_e(y)) for x, y in zip(ex, r_mark, strict=True)]
        p_pts = [(mx_e(x), my_e(y)) for x, y in zip(ex, r_p45, strict=True)]
        n_pts = [(mx_e(x), my_e(y)) for x, y in zip(ex, r_m45, strict=True)]

        if f_idx <= 7:
            phase_txt = "Phase 1/3 — H/V Which-Way Tagged: slit identity known → fringes vanish!"
            phase_col = EMERALD
            dr.line(m_pts, fill=EMERALD, width=4)
            badge = "Visibility V = 0.000 (no fringes)"
        elif f_idx <= 16:
            phase_txt = "Phase 2/3 — +45° Eraser Filter: slit tag erased → fringes return!"
            phase_col = ORANGE
            draw_dashed_line(dr, m_pts, EMERALD, width=2, dash=8, gap=6)
            dr.line(p_pts, fill=ORANGE, width=4)
            badge = "Visibility V = 0.998 (+45° fringes)"
        else:
            phase_txt = "Phase 3/3 — Both ±45° Curves: peaks + valleys = exact H/V sum!"
            phase_col = SKY
            draw_dashed_line(dr, m_pts, EMERALD, width=3, dash=9, gap=6)
            dr.line(p_pts, fill=ORANGE, width=3)
            dr.line(n_pts, fill=SKY, width=3)
            badge = "(+45°) + (−45°) = Marked Sum (0 deleted!)"

        dr.rounded_rectangle([674, 114, 1226, 174], radius=7, fill=WELL, outline=DIV, width=1)
        dr.text((690, 124), phase_txt, fill=phase_col, font=FT_SMALL)
        dr.text((690, 148), badge, fill=STRONG, font=FT_BODY_B)
        dr.text((674, 488), "Curved 3D 1/r stage (COW shift −2.39 rad)  |  1,000,000 photons conserved", fill=MUTED, font=FT_SMALL)

        frames.append(im)
        durations.append(550 if f_idx in (6, 7, 8, 19, 20, 21) else 260)

    out_gif = OUT_DIR / "anim_spin1_hom_eraser.gif"
    frames[0].save(out_gif, save_all=True, append_images=frames[1:], duration=durations, loop=0)
    print(f"Saved {out_gif.name} ({len(frames)} frames, {out_gif.stat().st_size // 1024} KB)")


# ---------------------------------------------------------------------------
# Animation 3: Porous 3D Gravity Graph Percolation & 2x Lensing
# ---------------------------------------------------------------------------
def _build_porous_gravity_slice() -> tuple[
    int,
    set[tuple[int, int]],
    set[tuple[int, int]],
    set[tuple[int, int]],
    set[tuple[int, int]],
    dict[tuple[int, int], int],
    dict[tuple[int, int], tuple[int, int] | None],
    dict[tuple[int, int], float],
    list[tuple[tuple[int, int], tuple[int, int]]],
]:
    """Build a 21x21 midplane slice around the hollow 3x3x3 brick with 25% holes."""
    half_g = 10
    r2_lim = 10.3 * 10.3
    in_ball: set[tuple[int, int]] = set()
    shell: set[tuple[int, int]] = set()
    core: set[tuple[int, int]] = {(0, 0)}

    for ix in range(-half_g, half_g + 1):
        for iy in range(-half_g, half_g + 1):
            if ix * ix + iy * iy <= r2_lim:
                pt = (ix, iy)
                if pt in core:
                    continue
                in_ball.add(pt)
                if abs(ix) <= 1 and abs(iy) <= 1:
                    shell.add(pt)

    def reachable_from_shell(alive_set: set[tuple[int, int]]) -> set[tuple[int, int]]:
        seen: set[tuple[int, int]] = set(shell)
        queue = sorted(shell)
        q_idx = 0
        while q_idx < len(queue):
            cx, cy = queue[q_idx]
            q_idx += 1
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nb_pt = (cx + dx, cy + dy)
                if nb_pt in alive_set and nb_pt not in seen:
                    seen.add(nb_pt)
                    queue.append(nb_pt)
        return seen

    # Delete ~25% of vacuum sites while preserving 2D slice percolation connectivity.
    vac_candidates = sorted(in_ball - shell)
    rng = np.random.default_rng(42)
    order = rng.permutation(len(vac_candidates))
    target_vac = int(round(0.25 * len(vac_candidates)))
    alive = set(in_ball)
    vacant: set[tuple[int, int]] = set()

    for idx in order:
        if len(vacant) >= target_vac:
            break
        cand = vac_candidates[int(idx)]
        alive.remove(cand)
        if len(reachable_from_shell(alive)) == len(alive):
            vacant.add(cand)
        else:
            alive.add(cand)

    # Exact BFS hop distance & percolation tree parents from the 8-node shell slice.
    dist_hop: dict[tuple[int, int], int] = {pt: 0 for pt in shell}
    parent: dict[tuple[int, int], tuple[int, int] | None] = {pt: None for pt in shell}
    queue = sorted(shell)
    q_idx = 0
    while q_idx < len(queue):
        cx, cy = queue[q_idx]
        q_idx += 1
        d0 = dist_hop[(cx, cy)]
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nb_pt = (cx + dx, cy + dy)
            if nb_pt in alive and nb_pt not in dist_hop:
                dist_hop[nb_pt] = d0 + 1
                parent[nb_pt] = (cx, cy)
                queue.append(nb_pt)

    # Surviving undirected lattice bonds.
    edges: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for x, y in sorted(alive):
        for dx, dy in ((1, 0), (0, 1)):
            nb_pt = (x + dx, y + dy)
            if nb_pt in alive:
                edges.append(((x, y), nb_pt))

    # Discrete Laplacian + outer-rim Robin drainage relaxation to steady 1/r potential.
    phi: dict[tuple[int, int], float] = {pt: (1.0 if pt in shell else 0.0) for pt in alive}
    for _ in range(600):
        nxt: dict[tuple[int, int], float] = {}
        for pt in alive:
            if pt in shell:
                nxt[pt] = 1.0
                continue
            x, y = pt
            r2 = float(x * x + y * y)
            s_nbr = 0.0
            deg = 0
            r_out = 0.0
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = x + dx, y + dy
                if (nx, ny) in alive:
                    s_nbr += phi[(nx, ny)]
                    deg += 1
                elif nx * nx + ny * ny > r2_lim:
                    dot = x * dx + y * dy
                    if dot > 0:
                        r_out += float(dot)
            drain = (r_out / r2) if (r_out > 0.0 and r2 >= 86.0) else 0.0
            nxt[pt] = s_nbr / (float(deg) + drain) if (deg > 0 or drain > 0.0) else 0.0
        phi = nxt

    return half_g, in_ball, shell, core, vacant, dist_hop, parent, phi, edges


def _phi_color(val: float) -> tuple[int, int, int]:
    v = max(0.0, min(1.0, val))
    if v < 0.35:
        u = v / 0.35
        return (int(34 + u * 20), int(58 + u * 86), int(84 + u * 116))
    if v < 0.72:
        u = (v - 0.35) / 0.37
        return (int(54 + u * 2), int(144 + u * 45), int(200 + u * 48))
    u = (v - 0.72) / 0.28
    return (int(56 + u * 195), int(189 - u * 43), int(248 - u * 188))


def make_anim_emergent_gravity() -> None:
    u7b = json.loads((DATA_DIR / "unified_u7b_emergent_gravity_results.json").read_text())
    g1, g2 = u7b["g1"], u7b["g2"]
    s0 = float(g1["profiles"][0]["slope"])
    s20 = float(g1["profiles"][1]["slope"])
    s30 = float(g1["profiles"][2]["slope"])
    bs = [float(v) for v in g2["b_lp"]]
    d_clk = [float(v) for v in g2["dx_clock_lam"]]
    d_rul = [float(v) for v in g2["dx_ruler_lam"]]
    d_2x = [float(v) for v in g2["dx_2x_lam"]]
    ratios = [float(v) for v in g2["ratio_2x_over_1x"]]

    half_g, in_ball, shell, core, vacant, dist_hop, parent, phi, edges = _build_porous_gravity_slice()
    alive = in_ball - vacant
    d_max = max(dist_hop.values())

    # Lattice well geometry inside Left Panel (outside frame loop to avoid B023).
    gx0, gy0, gx1, gy1 = 42, 114, 384, 456
    gcx, gcy, step_px = 213.0, 285.0, 15.5

    def gpos(pt: tuple[int, int]) -> tuple[float, float]:
        return gcx + pt[0] * step_px, gcy + pt[1] * step_px

    # Right Panel plot geometry.
    px0, py0, px1, py1 = 724, 122, 1226, 408

    def mx_b(val: float) -> float:
        return px0 + (val - 4.5) / 17.0 * (px1 - px0)

    def my_l(val: float) -> float:
        return py1 - val / 9.0 * (py1 - py0)

    # Precompute photon grazing curve above the hollow brick (iy = -4).
    ray_xs = np.linspace(-10.2, 10.2, 42)
    flat_y_coord = -4.2
    bent_pts: list[tuple[float, float]] = []
    flat_pts: list[tuple[float, float]] = []
    for rx in ray_xs:
        flat_pts.append((gcx + float(rx) * step_px, gcy + flat_y_coord * step_px))
        # Smooth weak-field deflection bending downward toward the brick after closest approach.
        bend_drop = 0.95 * (1.0 + math.tanh((float(rx) + 0.6) / 3.4))
        bent_pts.append((gcx + float(rx) * step_px, gcy + (flat_y_coord + bend_drop) * step_px))

    frames: list[Image.Image] = []
    durations: list[int] = []
    n_frames = 26
    b_seq = [4, 4, 4, 4, 3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]

    for f_idx in range(n_frames):
        im, dr = new_frame(
            "Porous 3D Gravity Graph — Percolation Wave Routing Around Holes",
            "Causal neighbor waves detour strictly along surviving lattice bonds around 25% missing sites to form 1/r gravity",
        )

        # Left Panel: Explicit bond-and-node percolation graph around hollow 3x3x3 brick
        panel_box(dr, (24, 72, 628, 518), "Porous 3D Gravity Graph: Percolation Around Holes", SKY)
        dr.rounded_rectangle([gx0, gy0, gx1, gy1], radius=8, fill=WELL, outline=DIV, width=2)
        dr.ellipse(
            [gcx - 10.45 * step_px, gcy - 10.45 * step_px, gcx + 10.45 * step_px, gcy + 10.45 * step_px],
            outline=(52, 62, 76),
            width=1,
        )

        is_wave = f_idx <= 15
        hop_front = 1.0 + (f_idx / 15.0) * (float(d_max) + 1.0) if is_wave else float(d_max) + 10.0

        # Layer 1: Surviving lattice bonds (dim if unreached, glowing by potential if reached).
        for u, v in edges:
            pu = gpos(u)
            pv = gpos(v)
            d_edge = max(dist_hop[u], dist_hop[v])
            if d_edge <= hop_front:
                p_avg = 0.5 * (phi[u] + phi[v])
                col_e = _phi_color(min(1.0, p_avg ** 0.70))
                w_e = 2 if (is_wave and abs(d_edge - hop_front) <= 1.6) else 1
                dr.line([pu, pv], fill=col_e, width=w_e)
            else:
                dr.line([pu, pv], fill=(42, 50, 62), width=1)

        # Layer 2: Active percolation front tree edges detouring around deleted nodes.
        if is_wave:
            for pt, par in parent.items():
                if par is None:
                    continue
                dp = dist_hop[pt]
                if abs(dp - hop_front) <= 1.25:
                    dr.line([gpos(par), gpos(pt)], fill=AMBER, width=3)

        # Layer 3: Deleted vacancy holes (clear dark voids with cross rim).
        for pt in vacant:
            vx, vy = gpos(pt)
            dr.ellipse([vx - 4.2, vy - 4.2, vx + 4.2, vy + 4.2], fill=(13, 16, 20), outline=(52, 60, 72), width=1)
            dr.line([(vx - 2.3, vy - 2.3), (vx + 2.3, vy + 2.3)], fill=(66, 74, 88), width=1)
            dr.line([(vx - 2.3, vy + 2.3), (vx + 2.3, vy - 2.3)], fill=(66, 74, 88), width=1)

        # Layer 4: Surviving lattice nodes.
        for pt in alive:
            nx, ny = gpos(pt)
            if pt in shell:
                dr.ellipse([nx - 4.8, ny - 4.8, nx + 4.8, ny + 4.8], fill=ORANGE, outline=STRONG, width=1)
            else:
                dp = dist_hop[pt]
                if dp <= hop_front:
                    if is_wave and abs(dp - hop_front) <= 1.25:
                        nc = AMBER
                        nr = 3.8
                    else:
                        nc = _phi_color(min(1.0, phi[pt] ** 0.70))
                        nr = 3.0
                else:
                    nc = (54, 64, 78)
                    nr = 2.4
                dr.ellipse([nx - nr, ny - nr, nx + nr, ny + nr], fill=nc)

        # Layer 5: Sealed hollow core at (0, 0) — zero edges, zero leakage.
        dr.rectangle([gcx - 6.0, gcy - 6.0, gcx + 6.0, gcy + 6.0], fill=(0, 0, 0), outline=ROSE, width=2)

        # Layer 6: Settled photon chord grazing the porous 1/r field (frames 16..25).
        if not is_wave:
            prog = min(1.0, (f_idx - 15) / 8.0)
            k_end = max(2, int(round(prog * len(bent_pts))))
            draw_dashed_line(dr, flat_pts, (148, 163, 184), width=2, dash=6, gap=5)
            dr.line(bent_pts[:k_end], fill=EMERALD, width=3)
            tip = bent_pts[k_end - 1]
            dr.ellipse([tip[0] - 5, tip[1] - 5, tip[0] + 5, tip[1] + 5], fill=STRONG, outline=EMERALD, width=2)

        # Legend inside Left Panel (x = 396..616, well clear of well gx1 = 384).
        if is_wave:
            st_lbl = "Detour wave stepping"
            st_col = AMBER
            sub_lbl = f"Hop front: {int(min(d_max, round(hop_front))):2d} / {d_max} steps"
        else:
            st_lbl = "Settled 1/r field"
            st_col = EMERALD
            sub_lbl = "Solid = bent, dashed = flat"
        dr.text((396, 122), st_lbl, fill=st_col, font=FT_BODY_B)
        dr.text((396, 150), sub_lbl, fill=FG, font=FT_SMALL)
        dr.text((396, 182), "Porous Slice (25% cut)", fill=STRONG, font=FT_TINY)

        leg_y = 208
        dr.ellipse([398, leg_y, 412, leg_y + 14], fill=ORANGE, outline=STRONG, width=1)
        dr.text((420, leg_y - 1), "26-node brick shell", fill=FG, font=FT_SMALL)

        leg_y += 28
        dr.rectangle([398, leg_y, 412, leg_y + 14], fill=(0, 0, 0), outline=ROSE, width=2)
        dr.text((420, leg_y - 1), "Empty core (0 leak)", fill=FG, font=FT_SMALL)

        leg_y += 28
        dr.ellipse([398, leg_y, 412, leg_y + 14], fill=(13, 16, 20), outline=(66, 74, 88), width=1)
        dr.line([(402, leg_y + 4), (408, leg_y + 10)], fill=(90, 100, 114), width=1)
        dr.line([(402, leg_y + 10), (408, leg_y + 4)], fill=(90, 100, 114), width=1)
        dr.text((420, leg_y - 1), "Deleted site hole", fill=FG, font=FT_SMALL)

        leg_y += 28
        dr.line([(396, leg_y + 7), (414, leg_y + 7)], fill=AMBER, width=3)
        dr.text((420, leg_y - 1), "Active detour bond", fill=FG, font=FT_SMALL)

        leg_y += 28
        dr.line([(396, leg_y + 7), (414, leg_y + 7)], fill=SKY, width=3)
        dr.text((420, leg_y - 1), "Settled 1/r link", fill=FG, font=FT_SMALL)

        leg_y += 28
        dr.line([(396, leg_y + 7), (414, leg_y + 7)], fill=EMERALD, width=3)
        dr.text((420, leg_y - 1), "2× bent light chord", fill=FG, font=FT_SMALL)

        dr.text((396, 392), "p_keep = 0.75 > p_c", fill=SKY, font=FT_SMALL)
        dr.text((396, 414), "(3D p_c ≈ 0.3116)", fill=MUTED, font=FT_TINY)
        dr.text((396, 434), "Zero bulk 1/r formula", fill=EMERALD, font=FT_TINY)

        dr.text(
            (42, 466),
            f"0% vacant = {s0:.3f}   |   20% = {s20:.3f}   |   30% = {s30:.3f}   (ideal = −1.000)".replace("-", "−"),
            fill=STRONG,
            font=FT_SMALL,
        )
        dr.text(
            (42, 490),
            "Activity steps strictly along surviving 6-neighbor bonds — zero jumps across holes",
            fill=MUTED,
            font=FT_SMALL,
        )

        # Right Panel: 1x clock + 1x space stretch = 2x deflection
        panel_box(dr, (652, 72, 1256, 518), "1× Space Stretch + 1× Clock Delay = 2× GR Bending", ORANGE)
        dr.rectangle([px0, py0, px1, py1], fill=WELL, outline=DIV, width=1)

        for yv in (0, 2, 4, 6, 8):
            yy = my_l(yv)
            dr.line([(px0, yy), (px1, yy)], fill=GRID, width=1)
            dr.text((px0 - 28, yy - 7), f"{yv}", fill=MUTED, font=FT_TINY)
        for xv in (5, 10, 15, 20):
            xx = mx_b(xv)
            dr.line([(xx, py0), (xx, py1)], fill=GRID, width=1)
            dr.text((xx - 8, py1 + 6), f"{xv}", fill=MUTED, font=FT_TINY)
        dr.text((890, py1 + 24), "Closest approach b (a₀)", fill=FG, font=FT_SMALL)
        dr.text((666, 260), "Bend", fill=FG, font=FT_SMALL)
        dr.text((666, 278), "(λ)", fill=FG, font=FT_SMALL)

        pts_2x = [(mx_b(x), my_l(y)) for x, y in zip(bs, d_2x, strict=True)]
        pts_c = [(mx_b(x), my_l(y)) for x, y in zip(bs, d_clk, strict=True)]
        pts_r = [(mx_b(x), my_l(y)) for x, y in zip(bs, d_rul, strict=True)]
        dr.line(pts_2x, fill=EMERALD, width=4)
        dr.line(pts_c, fill=SKY, width=3)
        draw_dashed_line(dr, pts_r, AMBER, width=3, dash=9, gap=6)

        for j in range(len(bs)):
            dr.ellipse([pts_2x[j][0] - 5, pts_2x[j][1] - 5, pts_2x[j][0] + 5, pts_2x[j][1] + 5], fill=EMERALD)
            dr.ellipse([pts_c[j][0] - 4, pts_c[j][1] - 4, pts_c[j][0] + 4, pts_c[j][1] + 4], fill=SKY)

        bi = b_seq[f_idx]
        bx = mx_b(bs[bi])
        dr.line([(bx, py0), (bx, py1)], fill=(95, 110, 130), width=1)
        dr.ellipse([bx - 9, pts_2x[bi][1] - 9, bx + 9, pts_2x[bi][1] + 9], fill=EMERALD, outline=STRONG, width=2)
        dr.ellipse([bx - 8, pts_c[bi][1] - 8, bx + 8, pts_c[bi][1] + 8], fill=SKY, outline=STRONG, width=2)

        dr.rounded_rectangle([944, 138, 1214, 224], radius=6, fill=PANEL, outline=DIV, width=1)
        dr.line([(956, 155), (986, 155)], fill=EMERALD, width=4)
        dr.text((994, 147), "Combined GR (2×)", fill=EMERALD, font=FT_SMALL)
        dr.line([(956, 180), (986, 180)], fill=SKY, width=3)
        dr.text((994, 172), "Clock delay (1×)", fill=SKY, font=FT_SMALL)
        draw_dashed_line(dr, [(956, 205), (986, 205)], AMBER, width=3, dash=7, gap=4)
        dr.text((994, 197), "Space stretch (1×)", fill=AMBER, font=FT_SMALL)

        dr.text(
            (674, 466),
            f"At b = {bs[bi]:.0f} a₀:  1× = {d_clk[bi]:.2f} λ  →  2× = {d_2x[bi]:.2f} λ  (ratio = {ratios[bi]:.3f}×)",
            fill=STRONG,
            font=FT_BODY_B,
        )
        dr.text((674, 490), "Mean across all b: 1.9971× (matches Einstein GR; Shapiro delay: 1.9975×)", fill=EMERALD, font=FT_SMALL)

        frames.append(im.convert("P", palette=Image.Palette.ADAPTIVE, colors=256))
        if f_idx in (0, 25):
            durations.append(750)
        elif f_idx == 15:
            durations.append(480)
        else:
            durations.append(220)

    out_gif = OUT_DIR / "anim_emergent_gravity_relaxation.gif"
    frames[0].save(
        out_gif,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    print(f"Saved {out_gif.name} ({len(frames)} frames, {out_gif.stat().st_size // 1024} KB)")


# ---------------------------------------------------------------------------
# Animation 3b: Aperture-Shell Bond Percolation (Cluster Growth + Void Chords)
# ---------------------------------------------------------------------------
def _connected_clusters(bond_open: list[bool]) -> list[int]:
    """Return cluster ID per site on a 1D chain of len(bond_open) + 1 boundary sites."""
    cids = [0]
    cur = 0
    for alive in bond_open:
        if not alive:
            cur += 1
        cids.append(cur)
    return cids


def _draw_broken_bond_x(
    dr: ImageDraw.ImageDraw,
    x_mid: float,
    y_mid: float,
) -> None:
    dr.line([(x_mid - 5, y_mid - 5), (x_mid + 5, y_mid + 5)], fill=ROSE, width=2)
    dr.line([(x_mid - 5, y_mid + 5), (x_mid + 5, y_mid - 5)], fill=ROSE, width=2)


def make_anim_aperture_bond_percolation() -> None:
    u8 = json.loads((DATA_DIR / "unified_u8_capstone_results.json").read_text())
    x1 = u8["x1"]
    xr = np.asarray(x1["scr_rel_lam"], dtype=np.float64)
    c_coh = np.asarray(x1["counts_ac_eta4"], dtype=np.float64)
    c_flat = np.asarray(x1["counts_ac_eta0"], dtype=np.float64)
    c_p0 = np.asarray(x1["counts_ac_p0"], dtype=np.float64)
    sweep_by_p = {round(float(r["p_bond"]), 3): r for r in x1["cow_pbond_sweep"]}

    v_hi = float(sweep_by_p[1.0]["visibility"])
    v_lo = float(sweep_by_p[0.0]["visibility"])

    # 16 ordered boundary sites: Slit A (0..4), Ambient Brick Bridge (5..10), Slit B (11..15).
    slit_a_idx = [0, 1, 2, 3, 4]
    slit_b_idx = [11, 12, 13, 14, 15]
    n_sites = 16
    n_bonds = n_sites - 1

    # Four authentic Milestone U8 X1 regimes showing progressive bond snapping.
    regimes = [
        (
            1.000,
            [True] * n_bonds,
            2,
            "One giant cluster links A & B (coherent interference)",
        ),
        (
            0.985,
            [i not in (6, 12) for i in range(n_bonds)],
            2,
            "Snapped wall bond isolates A from B (partial fringes)",
        ),
        (
            0.960,
            [i not in (2, 5, 8, 12, 13) for i in range(n_bonds)],
            3,
            "Multi-color islands emit independent chord fans",
        ),
        (
            0.000,
            [False] * n_bonds,
            2,
            "0/15 bonds alive — each λ/4 port stands alone",
        ),
    ]

    cluster_palette = [
        EMERALD,
        SKY,
        ORANGE,
        AMBER,
        (192, 132, 252),  # violet
        ROSE,
        (45, 212, 191),   # teal
        (163, 230, 53),   # lime
        (244, 114, 182),  # pink
        (96, 165, 250),   # cobalt
    ]

    ch_h = 560
    wx0, wy0, wx1, wy1 = 44, 112, 616, 456
    site_xs = [82.0 + i * 33.0 for i in range(n_sites)]
    y_emit = 140.0
    y_wall = 208.0
    y_lens = 336.0
    y_det = 426.0

    qx0, qy0, qx1, qy1 = 724, 190, 1228, 440

    def mx_x(val: float) -> float:
        return qx0 + (val + 40.0) / 80.0 * (qx1 - qx0)

    def my_c(val: float) -> float:
        return qy1 - val / 1850.0 * (qy1 - qy0)

    frames: list[Image.Image] = []
    durations: list[int] = []
    sub_per_regime = 7

    for pb, bond_open, entry_idx, reg_note in regimes:
        row = sweep_by_p[round(pb, 3)]
        vis = float(row["visibility"])
        tv = float(row["live_reroute_tv"])
        w_coh = max(0.0, min(1.0, (vis - v_lo) / (v_hi - v_lo)))
        cids = _connected_clusters(bond_open)
        n_intact = sum(1 for b in bond_open if b)
        n_clusters = len(set(cids))

        # True [u_L, u_R] percolation interval grown outward from entry_idx.
        u_l = entry_idx
        while u_l > 0 and bond_open[u_l - 1]:
            u_l -= 1
        u_r = entry_idx
        while u_r < n_sites - 1 and bond_open[u_r]:
            u_r += 1
        max_reach = max(entry_idx - u_l, u_r - entry_idx)

        # Assign distinct colors to each slit-bearing cluster (dim slate for isolated wall sites).
        unique_slit_cids = sorted({cids[i] for i in slit_a_idx + slit_b_idx})
        cid_color = {
            cid: cluster_palette[k % len(cluster_palette)]
            for k, cid in enumerate(unique_slit_cids)
        }

        cur_y = (1.0 - w_coh) * c_p0 + w_coh * c_coh
        cur_pts = [(mx_x(float(x)), my_c(float(y))) for x, y in zip(xr, cur_y, strict=True)]
        flat_pts = [(mx_x(float(x)), my_c(float(y))) for x, y in zip(xr, c_flat, strict=True)]
        p0_pts = [(mx_x(float(x)), my_c(float(y))) for x, y in zip(xr, c_p0, strict=True)]

        for sub_f in range(sub_per_regime):
            im = Image.new("RGB", (W, ch_h), BG)
            dr = ImageDraw.Draw(im)
            dr.text(
                (24, 14),
                "Aperture-Shell Bond Percolation — Boundary Cluster Growth & Void Chords",
                fill=STRONG,
                font=FT_TITLE,
            )
            dr.text(
                (24, 42),
                "Random-threshold bonds grow coherent clusters [u_L, u_R] along the slit shell before launching straight void chords",
                fill=MUTED,
                font=FT_BODY,
            )

            # Left Panel: Aperture-shell bond chain + cluster-colored void chords
            panel_box(dr, (24, 72, 636, 538), "Aperture-Shell Bond Chain → Cluster Void Chords", SKY)
            dr.rounded_rectangle([wx0, wy0, wx1, wy1], radius=8, fill=WELL, outline=DIV, width=2)

            # Incoming emitter bar at top
            dr.line([(site_xs[0] - 12, y_emit), (site_xs[-1] + 12, y_emit)], fill=(96, 122, 152), width=3)
            dr.text((wx0 + 14, y_emit - 20), "Incident beam hits entry port", fill=MUTED, font=FT_TINY)
            draw_arrow(
                dr,
                (site_xs[entry_idx], y_emit + 4),
                (site_xs[entry_idx], y_wall - 14),
                STRONG,
                width=2,
                head_len=8,
                head_w=4,
            )

            # Hollow 3x3x3 brick wall housing behind the central ambient bridge sites (5..10)
            br_x0 = site_xs[5] - 16
            br_x1 = site_xs[10] + 16
            dr.rounded_rectangle([br_x0, y_wall - 24, br_x1, y_wall + 24], radius=4, fill=(54, 65, 81), outline=(104, 118, 140), width=2)
            # Subtle hollow-brick inner cutouts for ambient sites
            for i in range(5, 11):
                dr.rectangle([site_xs[i] - 8, y_wall - 16, site_xs[i] + 8, y_wall - 7], fill=(22, 27, 34))
                dr.rectangle([site_xs[i] - 8, y_wall + 7, site_xs[i] + 8, y_wall + 16], fill=(22, 27, 34))
            dr.text((site_xs[0] + 24, y_wall - 38), "Slit A (5 ports)", fill=SKY, font=FT_TINY)
            dr.text((br_x0 + 18, y_wall - 40), "Ambient brick wall", fill=MUTED, font=FT_TINY)
            dr.text((site_xs[11] + 24, y_wall - 38), "Slit B (5 ports)", fill=ORANGE, font=FT_TINY)

            # Compute animated growth window around entry_idx for sub_f = 0, 1, 2.
            if sub_f == 0:
                reach = 0
            elif sub_f == 1:
                reach = max(1, (max_reach + 1) // 2)
            else:
                reach = max_reach
            vis_l = max(u_l, entry_idx - reach)
            vis_r = min(u_r, entry_idx + reach)

            # Highlight active grown cluster bracket [u_L, u_R] under the wall.
            if sub_f >= 1:
                b_col = cid_color[cids[entry_idx]]
                dr.rectangle(
                    [site_xs[vis_l] - 11, y_wall + 27, site_xs[vis_r] + 11, y_wall + 31],
                    fill=b_col,
                )
                n_grown = vis_r - vis_l + 1
                unit_lbl = "site" if n_grown == 1 else "sites"
                dr.text(
                    (284, y_emit - 22),
                    f"Grown cluster [u_L, u_R] = [{vis_l}, {vis_r}] ({n_grown} {unit_lbl})",
                    fill=b_col,
                    font=FT_TINY,
                )

            # Draw bonds along the 1D boundary chain.
            for b in range(n_bonds):
                x0_b, x1_b = site_xs[b], site_xs[b + 1]
                if bond_open[b]:
                    c_b = cid_color.get(cids[b], (110, 128, 150))
                    is_active_seg = b >= vis_l and b < vis_r
                    dr.line([(x0_b, y_wall), (x1_b, y_wall)], fill=c_b, width=5 if is_active_seg else 3)
                else:
                    draw_dashed_line(dr, [(x0_b + 6, y_wall), (x1_b - 6, y_wall)], (82, 54, 62), width=2, dash=4, gap=4)
                    _draw_broken_bond_x(dr, 0.5 * (x0_b + x1_b), y_wall)

            # Draw central 1/r hollow-brick gravity lens marker inside the empty chamber.
            dr.ellipse([330 - 34, y_lens - 22, 330 + 34, y_lens + 22], outline=(56, 122, 168), width=1)
            dr.rectangle([330 - 8, y_lens - 8, 330 + 8, y_lens + 8], fill=(12, 15, 20), outline=ORANGE, width=2)
            dr.rounded_rectangle([302, y_lens + 26, 358, y_lens + 43], radius=4, fill=WELL)
            dr.text((309, y_lens + 28), "1/r lens", fill=MUTED, font=FT_TINY)
            dr.text((wx0 + 18, y_det + 8), "Empty 3D void: straight chords only", fill=(104, 120, 142), font=FT_TINY)

            # Detector screen bar.
            dr.line([(wx0 + 18, y_det), (wx1 - 18, y_det)], fill=(130, 146, 170), width=3)
            dr.text((wx1 - 122, y_det + 8), "Detector screen", fill=MUTED, font=FT_TINY)

            # Draw cluster-colored straight void chords from slit ports (sub_f >= 2).
            if sub_f >= 2:
                ray_prog = 0.55 if sub_f == 2 else 1.0
                # Target spots spread slightly differently per cluster so coherent overlap vs disjoint fans read clearly.
                for s_i in slit_a_idx + slit_b_idx:
                    col_s = cid_color[cids[s_i]]
                    sx = site_xs[s_i]
                    if pb == 1.0:
                        targets_x = [266.0, 330.0, 394.0]
                    elif s_i in slit_a_idx:
                        targets_x = [sx + 80.0, 292.0 + (cids[s_i] % 3) * 26.0]
                    else:
                        targets_x = [sx - 80.0, 368.0 - (cids[s_i] % 3) * 26.0]
                    for tx in targets_x:
                        ex = sx + (tx - sx) * ray_prog
                        ey = (y_wall + 10) + (y_det - (y_wall + 10)) * ray_prog
                        dr.line([(sx, y_wall + 10), (ex, ey)], fill=col_s, width=2 if cids[s_i] == cids[entry_idx] else 1)
                        if ray_prog >= 0.99:
                            dr.ellipse([ex - 3, ey - 3, ex + 3, ey + 3], fill=col_s)

            # Draw boundary site nodes on top.
            for i in range(n_sites):
                is_slit = i in slit_a_idx or i in slit_b_idx
                sx = site_xs[i]
                if is_slit:
                    nc = cid_color[cids[i]]
                    rr = 8.0 if i == entry_idx else 6.5
                    dr.ellipse([sx - rr, y_wall - rr, sx + rr, y_wall + rr], fill=nc, outline=STRONG, width=2 if i == entry_idx else 1)
                else:
                    nc = cid_color.get(cids[i], (100, 116, 139))
                    dr.ellipse([sx - 4.5, y_wall - 4.5, sx + 4.5, y_wall + 4.5], fill=nc, outline=(220, 228, 240), width=1)

            dr.text(
                (44, 472),
                f"p_bond = {pb:.3f}  |  {n_intact}/{n_bonds} bonds open  |  {n_clusters} cluster(s)",
                fill=STRONG,
                font=FT_BODY_B,
            )
            dr.text((44, 498), reg_note, fill=cid_color[cids[entry_idx]] if pb > 0 else ROSE, font=FT_SMALL)
            dr.text((44, 518), "Percolation stays on the 2D boundary shell; empty 3D void carries straight chords", fill=MUTED, font=FT_TINY)

            # Right Panel: Live curved 1/r detector profile
            panel_box(dr, (656, 72, 1256, 538), "Curved 1/r Detector Screen (2.0000× Flux Locked)", ORANGE)
            dr.rounded_rectangle([676, 112, 1236, 174], radius=7, fill=WELL, outline=DIV, width=1)
            dr.text(
                (692, 122),
                f"p_bond = {pb:.3f}   |   Visibility V = {vis:.3f}   |   Rerouted = {tv * 100.0:.1f}%",
                fill=STRONG,
                font=FT_BODY_B,
            )
            dr.text(
                (692, 148),
                "Curved 3-slit Sorkin |κ₃| ≤ 0.00471 (< 0.005)   |   Raw algebraic κ₃ = 0",
                fill=EMERALD,
                font=FT_SMALL,
            )

            dr.rectangle([qx0, qy0, qx1, qy1], fill=WELL, outline=DIV, width=1)
            for yv in (0, 500, 1000, 1500):
                yy = my_c(yv)
                dr.line([(qx0, yy), (qx1, yy)], fill=GRID, width=1)
                dr.text((qx0 - 44, yy - 7), f"{yv:,}", fill=MUTED, font=FT_TINY)
            for xv in (-40, -20, 0, 20, 40):
                xx = mx_x(xv)
                dr.line([(xx, qy0), (xx, qy1)], fill=GRID, width=1)
                dr.text((xx - 10, qy1 + 6), f"{xv:+d}" if xv != 0 else "0", fill=MUTED, font=FT_TINY)
            dr.text((906, qy1 + 21), "Detector position x (λ)", fill=FG, font=FT_SMALL)
            dr.text((668, 204), "Hits", fill=FG, font=FT_TINY)

            draw_dashed_line(dr, flat_pts, (108, 122, 142), width=2, dash=7, gap=5)
            if pb > 0.0:
                draw_dashed_line(dr, p0_pts, (52, 120, 102), width=2, dash=3, gap=4)
            live_col = EMERALD if pb == 1.0 else (ORANGE if pb >= 0.98 else (AMBER if pb > 0.0 else ROSE))
            dr.line(cur_pts, fill=live_col, width=3)

            dr.rounded_rectangle([1018, 198, 1218, 268], radius=6, fill=PANEL, outline=DIV, width=1)
            dr.line([(1030, 214), (1058, 214)], fill=live_col, width=3)
            dr.text((1066, 206), "Live curved beam", fill=live_col, font=FT_TINY)
            draw_dashed_line(dr, [(1030, 234), (1058, 234)], (108, 122, 142), width=2, dash=5, gap=4)
            dr.text((1066, 226), "Flat reference", fill=MUTED, font=FT_TINY)
            draw_dashed_line(dr, [(1030, 254), (1058, 254)], (52, 120, 102), width=2, dash=3, gap=3)
            dr.text((1066, 246), "p = 0 envelope", fill=(110, 180, 156), font=FT_TINY)

            dr.text(
                (676, 484),
                "Total Detected = 100,000 photons (2.0000× single slit) — 0 deleted",
                fill=EMERALD,
                font=FT_BODY_B,
            )
            dr.text(
                (676, 510),
                "At p = 0, coherence shrinks to λ/4 ports so both fringes and bending vanish",
                fill=MUTED,
                font=FT_SMALL,
            )

            frames.append(im.convert("P", palette=Image.Palette.ADAPTIVE, colors=256))
            durations.append(720 if sub_f == sub_per_regime - 1 else (280 if sub_f in (0, 1) else 220))

    out_gif = OUT_DIR / "anim_aperture_bond_percolation.gif"
    frames[0].save(
        out_gif,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    print(f"Saved {out_gif.name} ({len(frames)} frames, {out_gif.stat().st_size // 1024} KB)")


# ---------------------------------------------------------------------------
# Animation 4: Curved-Space Bond Percolation & Thick-Slit Waveguide Cutoff
# ---------------------------------------------------------------------------
def make_anim_percolation_and_waveguide() -> None:
    u8 = json.loads((DATA_DIR / "unified_u8_capstone_results.json").read_text())
    x1, x3 = u8["x1"], u8["x3"]
    xr = np.asarray(x1["scr_rel_lam"], dtype=np.float64)
    c_coh = np.asarray(x1["counts_ac_eta4"], dtype=np.float64)
    c_flat = np.asarray(x1["counts_ac_eta0"], dtype=np.float64)
    c_p0 = np.asarray(x1["counts_ac_p0"], dtype=np.float64)

    ws = x3["width_sweep"]
    a_vals = [float(r["a_eff_lam"]) for r in ws]
    t_uhp = [float(r["uhp_t_par_te1"]) for r in ws]
    t_fdtd = [float(r["c99_t_tm_par"]) for r in ws]

    rng = np.random.default_rng(7)
    bond_thresholds = rng.random(13)

    p_seq = [1.0, 1.0, 0.92, 0.80, 0.65, 0.50, 0.35, 0.22, 0.12, 0.04, 0.0, 0.0, 0.0, 0.08, 0.20, 0.35, 0.52, 0.68, 0.82, 0.94, 1.0, 1.0, 1.0, 1.0]
    w_seq = [0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 6, 4, 2, 0, 0, 0, 0]

    frames: list[Image.Image] = []
    durations: list[int] = []

    px0, py0, px1, py1 = 88, 182, 598, 438
    qx0, qy0, qx1, qy1 = 720, 182, 1226, 438

    def mx_x(val: float) -> float:
        return px0 + (val + 40.0) / 80.0 * (px1 - px0)

    def my_c(val: float) -> float:
        return py1 - val / 1850.0 * (py1 - py0)

    def mx_a(val: float) -> float:
        return qx0 + (val - 0.24) / 1.34 * (qx1 - qx0)

    def my_t(val: float) -> float:
        return qy1 - (val + 0.05) / 1.28 * (qy1 - qy0)

    for f_idx in range(24):
        pb = p_seq[f_idx]
        wi = w_seq[f_idx]
        im, dr = new_frame(
            "Broken Phase Bonds & Thick-Slit Waveguide Cutoff (Zero Deleted Photons)",
            "Everything runs together: decoherence melts shifted fringes at constant 2.00×, narrow slits reflect blocked light",
        )

        # Left Panel: Curved bond-percolation decoherence
        panel_box(dr, (24, 72, 628, 518), "Breaking Phase Bonds on Curved 1/r Stage (2.00× Locked)", SKY)

        dr.rounded_rectangle([46, 114, 606, 166], radius=7, fill=WELL, outline=DIV, width=1)
        nx_nodes = [74 + i * 38 for i in range(14)]
        ny_node = 140
        n_intact = 0
        for i in range(13):
            alive = bond_thresholds[i] < pb
            if alive:
                n_intact += 1
                dr.line([(nx_nodes[i], ny_node), (nx_nodes[i + 1], ny_node)], fill=EMERALD, width=4)
            else:
                draw_dashed_line(dr, [(nx_nodes[i] + 5, ny_node), (nx_nodes[i + 1] - 5, ny_node)], (78, 56, 64), width=2, dash=4, gap=4)
        for nx in nx_nodes:
            dr.ellipse([nx - 6, ny_node - 6, nx + 6, ny_node + 6], fill=SKY, outline=STRONG, width=1)
        dr.text((54, 118), f"Phase-bond survival p = {pb:.2f}  ({n_intact}/13 links intact)", fill=STRONG, font=FT_TINY)

        dr.rectangle([px0, py0, px1, py1], fill=WELL, outline=DIV, width=1)

        for yv in (0, 500, 1000, 1500):
            yy = my_c(yv)
            dr.line([(px0, yy), (px1, yy)], fill=GRID, width=1)
            dr.text((px0 - 44, yy - 7), f"{yv:,}", fill=MUTED, font=FT_TINY)
        for xv in (-40, -20, 0, 20, 40):
            xx = mx_x(xv)
            dr.line([(xx, py0), (xx, py1)], fill=GRID, width=1)
            dr.text((xx - 10, py1 + 6), f"{xv:+d}" if xv != 0 else "0", fill=MUTED, font=FT_TINY)
        dr.text((275, py1 + 24), "Detector position x (λ)", fill=FG, font=FT_SMALL)

        flat_pts = [(mx_x(float(x)), my_c(float(y))) for x, y in zip(xr, c_flat, strict=True)]
        draw_dashed_line(dr, flat_pts, (100, 116, 139), width=2, dash=7, gap=5)

        cur_y = (1.0 - pb) * c_p0 + pb * c_coh
        cur_pts = [(mx_x(float(x)), my_c(float(y))) for x, y in zip(xr, cur_y, strict=True)]
        col_cur = ORANGE if pb > 0.35 else EMERALD
        dr.line(cur_pts, fill=col_cur, width=3)

        dr.rounded_rectangle([404, 192, 588, 246], radius=6, fill=PANEL, outline=DIV, width=1)
        dr.line([(416, 208), (444, 208)], fill=col_cur, width=3)
        dr.text((452, 200), "Curved live beam", fill=col_cur, font=FT_TINY)
        draw_dashed_line(dr, [(416, 230), (444, 230)], (100, 116, 139), width=2, dash=5, gap=4)
        dr.text((452, 222), "Flat reference", fill=MUTED, font=FT_TINY)

        dr.text((46, 488), "Total Detected = 100,000 photons (2.0000× single slit) on every frame!", fill=EMERALD, font=FT_BODY_B)

        # Right Panel: Thick slit waveguide cutoff (w_z = 0.75λ)
        panel_box(dr, (652, 72, 1256, 518), "Thick Slit Waveguide Cutoff (w = 0.75λ) & Polarizer", ORANGE)

        aw = a_vals[wi]
        tu = t_uhp[wi]
        tf = t_fdtd[wi]
        blocked = aw < 0.50

        dr.rounded_rectangle([674, 114, 1234, 166], radius=7, fill=WELL, outline=DIV, width=1)
        dr.rectangle([820, 118, 868, 130], fill=(100, 116, 139))
        dr.rectangle([820, 150, 868, 162], fill=(100, 116, 139))
        draw_arrow(dr, (728, 135), (918, 135), EMERALD, width=2, head_len=7, head_w=4)
        dr.text((682, 122), "E-perp", fill=EMERALD, font=FT_TINY)
        if blocked:
            draw_arrow(dr, (728, 147), (812, 147), ROSE, width=2, head_len=6, head_w=4)
            draw_arrow(dr, (812, 154), (748, 154), ROSE, width=2, head_len=6, head_w=4)
            dr.text((930, 122), f"a = {aw:.4f}λ < 0.50λ: E-par reflected!", fill=ROSE, font=FT_SMALL)
            dr.text((930, 142), "43,691× polarizer extinction at 0.3125λ", fill=AMBER, font=FT_TINY)
        else:
            draw_arrow(dr, (728, 147), (918, 147), SKY, width=2, head_len=7, head_w=4)
            dr.text((930, 122), f"a = {aw:.4f}λ ≥ 0.50λ: both pass!", fill=SKY, font=FT_SMALL)
            dr.text((930, 142), "Blocked photons go to N_refl (0 deleted)", fill=MUTED, font=FT_TINY)
        dr.text((682, 142), "E-par", fill=ROSE if blocked else SKY, font=FT_TINY)

        dr.rectangle([qx0, qy0, qx1, qy1], fill=WELL, outline=DIV, width=1)

        for yv in (0.0, 0.25, 0.5, 0.75, 1.0):
            yy = my_t(yv)
            dr.line([(qx0, yy), (qx1, yy)], fill=GRID, width=1)
            dr.text((qx0 - 40, yy - 7), f"{yv:.2f}", fill=MUTED, font=FT_TINY)
        for xv in (0.3, 0.5, 0.75, 1.0, 1.25, 1.5):
            xx = mx_a(xv)
            dr.line([(xx, qy0), (xx, qy1)], fill=GRID, width=1)
            dr.text((xx - 12, qy1 + 6), f"{xv:.2f}", fill=MUTED, font=FT_TINY)
        dr.text((898, qy1 + 24), "Slit width a / λ", fill=FG, font=FT_SMALL)

        draw_dashed_line(dr, [(mx_a(0.5), qy0), (mx_a(0.5), qy1)], ROSE, width=2, dash=6, gap=5)
        dr.text((mx_a(0.51), qy0 + 8), "Cutoff 0.50λ", fill=ROSE, font=FT_TINY)

        u_pts = [(mx_a(x), my_t(y)) for x, y in zip(a_vals, t_uhp, strict=True)]
        c_pts = [(mx_a(x), my_t(y)) for x, y in zip(a_vals, t_fdtd, strict=True)]
        draw_dashed_line(dr, c_pts, ORANGE, width=3, dash=9, gap=5)
        dr.line(u_pts, fill=SKY, width=3)
        for p in u_pts:
            dr.ellipse([p[0] - 4, p[1] - 4, p[0] + 4, p[1] + 4], fill=SKY)

        dr.ellipse([u_pts[wi][0] - 9, u_pts[wi][1] - 9, u_pts[wi][0] + 9, u_pts[wi][1] + 9], fill=SKY, outline=STRONG, width=2)
        dr.ellipse([c_pts[wi][0] - 8, c_pts[wi][1] - 8, c_pts[wi][0] + 8, c_pts[wi][1] + 8], fill=ORANGE, outline=STRONG, width=2)

        dr.rounded_rectangle([974, 366, 1214, 424], radius=6, fill=PANEL, outline=DIV, width=1)
        dr.line([(986, 383), (1016, 383)], fill=SKY, width=3)
        dr.text((1024, 375), "Integer odd-mode", fill=SKY, font=FT_TINY)
        draw_dashed_line(dr, [(986, 405), (1016, 405)], ORANGE, width=3, dash=7, gap=4)
        dr.text((1024, 397), "C99 Maxwell FDTD", fill=ORANGE, font=FT_TINY)

        tu_s = "<0.0001" if 0 < tu < 0.0001 else f"{tu:.4f}"
        tf_s = "<0.0001" if 0 < tf < 0.0001 else f"{tf:.4f}"
        dr.text(
            (674, 488),
            f"a = {aw:.4f}λ   |   Integer T = {tu_s}   |   Maxwell FDTD T = {tf_s}",
            fill=STRONG,
            font=FT_BODY_B,
        )

        frames.append(im)
        durations.append(520 if f_idx in (0, 10, 11, 12, 20) else 230)

    out_gif = OUT_DIR / "anim_percolation_and_waveguide.gif"
    frames[0].save(out_gif, save_all=True, append_images=frames[1:], duration=durations, loop=0)
    print(f"Saved {out_gif.name} ({len(frames)} frames, {out_gif.stat().st_size // 1024} KB)")


# ---------------------------------------------------------------------------
# Animation 0 (Hero): 3-Column Photon Paths (Source -> Slits A/B -> Screen)
# ---------------------------------------------------------------------------
def _keep_and_slide_origins(
    c_a: np.ndarray,
    c_b: np.ndarray,
    c_ab: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact mirror-symmetric Keep-and-Slide slit-origin counts for A & B."""
    n_bins = c_a.size
    half = n_bins // 2
    keep_a = np.zeros(n_bins, dtype=np.int64)
    keep_b = np.zeros(n_bins, dtype=np.int64)
    for i in range(n_bins):
        qa = int(c_a[i])
        qb = int(c_b[i])
        s = qa + qb
        if s == 0:
            continue
        k = min(s, int(c_ab[i]))
        num = k * qa
        ka = num // s
        rem = num % s
        if 2 * rem > s or (2 * rem == s and i < half):
            ka += 1
        ka = max(k - qb, min(qa, ka))
        keep_a[i] = ka
        keep_b[i] = k - ka

    excess_origins: list[int] = []
    for i in range(n_bins):
        ex_a = int(c_a[i]) - int(keep_a[i])
        ex_b = int(c_b[i]) - int(keep_b[i])
        if ex_a > 0:
            excess_origins.extend([0] * ex_a)
        if ex_b > 0:
            excess_origins.extend([1] * ex_b)

    routed_a = keep_a.copy()
    routed_b = keep_b.copy()
    cur = 0
    for i in range(n_bins):
        deficit = int(c_ab[i]) - int(keep_a[i] + keep_b[i])
        for _ in range(deficit):
            if excess_origins[cur] == 0:
                routed_a[i] += 1
            else:
                routed_b[i] += 1
            cur += 1

    assert cur == len(excess_origins)
    assert np.array_equal(routed_a + routed_b, c_ab)
    assert int(routed_a.sum()) == int(c_a.sum())
    assert int(routed_b.sum()) == int(c_b.sum())
    return routed_a, routed_b


def _expand_strided_hits(
    xs: np.ndarray,
    counts_a: np.ndarray,
    counts_b: np.ndarray,
    stride: int,
) -> list[tuple[float, int]]:
    """Expand bin counts into (x_lam, origin_slit) ordered by coprime stride."""
    raw: list[tuple[float, int]] = []
    for i in range(xs.size):
        xv = float(xs[i])
        ca = int(counts_a[i])
        cb = int(counts_b[i])
        for _ in range(ca):
            raw.append((xv, 0))
        for _ in range(cb):
            raw.append((xv, 1))
    n_tot = len(raw)
    assert math.gcd(stride, n_tot) == 1
    return [raw[(k * stride) % n_tot] for k in range(n_tot)]


def make_anim_3col_slit_paths() -> None:
    uhp = json.loads((DATA_DIR / "unified_holographic_percolation_results.json").read_text())
    prof = uhp["stage0"]["profiles"]
    xs = np.asarray(prof["bin_centers"], dtype=np.float64)
    c_a = np.asarray(prof["c_left"], dtype=np.int64)
    c_b = np.asarray(prof["c_right"], dtype=np.int64)
    c_ab = np.asarray(prof["c_both"], dtype=np.int64)
    assert int(c_a.sum()) == 2000
    assert int(c_b.sum()) == 2000
    assert int(c_ab.sum()) == 4000

    routed_a, routed_b = _keep_and_slide_origins(c_a, c_b, c_ab)
    zeros_b = np.zeros_like(c_a)
    hits_col = [
        _expand_strided_hits(xs, c_a, zeros_b, 1237),
        _expand_strided_hits(xs, zeros_b, c_b, 1237),
        _expand_strided_hits(xs, routed_a, routed_b, 2477),
    ]
    n_totals = [2000, 2000, 4000]
    col_x0s = [24, 494, 964]
    col_w = 452
    pw = 394
    ch_y0, ch_y1 = 112, 398
    ch_h = ch_y1 - ch_y0
    hy0, hy1 = 434, 656
    h_h = hy1 - hy0
    y_src_rel = 20
    y_wall_rel = 92
    y_det_rel = 272
    slit_half_px = 13
    x_slit_a_rel = int(round(0.34 * pw))
    x_slit_b_rel = int(round(0.66 * pw))
    x_src_rel = pw // 2
    x_lim = 105.0
    y_max = 108.0
    vis_mask = (xs >= -x_lim) & (xs <= x_lim)
    vis_idx = np.nonzero(vis_mask)[0]

    def x_to_rel(x_lam: float) -> float:
        return (x_lam + x_lim) / (2.0 * x_lim) * pw

    # Build static chamber base (dark well + hollow 3x3x3 brick wall + red shutters).
    bases: list[np.ndarray] = []
    for ci in range(3):
        base_im = Image.new("RGB", (pw, ch_h), (18, 22, 28))
        bd = ImageDraw.Draw(base_im)
        for g_x in (-100, -50, 0, 50, 100):
            gx = x_to_rel(float(g_x))
            bd.line([(gx, 0), (gx, y_det_rel)], fill=(28, 34, 44), width=1)
        # Segmented hollow 3x3x3 brick wall with two slit openings A & B
        a_lo, a_hi = x_slit_a_rel - slit_half_px, x_slit_a_rel + slit_half_px
        b_lo, b_hi = x_slit_b_rel - slit_half_px, x_slit_b_rel + slit_half_px
        for seg_lo, seg_hi in ((0, a_lo), (a_hi, b_lo), (b_hi, pw)):
            bx = seg_lo
            while bx < seg_hi:
                bw_seg = min(14, seg_hi - bx)
                bd.rectangle(
                    [bx, y_wall_rel - 6, bx + bw_seg - 1, y_wall_rel + 6],
                    fill=(71, 85, 105),
                    outline=(118, 134, 158),
                    width=1,
                )
                if bw_seg >= 8:
                    bd.rectangle([bx + 4, y_wall_rel - 2, bx + bw_seg - 5, y_wall_rel + 2], fill=(20, 24, 31))
                bx += 14
        # Red shutter bars sealing the closed slit
        if ci == 0:
            bd.rectangle([b_lo + 1, y_wall_rel - 5, b_hi - 1, y_wall_rel + 5], fill=ROSE, outline=STRONG, width=1)
        elif ci == 1:
            bd.rectangle([a_lo + 1, y_wall_rel - 5, a_hi - 1, y_wall_rel + 5], fill=ROSE, outline=STRONG, width=1)
        bd.line([(0, y_det_rel), (pw, y_det_rel)], fill=(110, 126, 150), width=2)
        bases.append(np.asarray(base_im, dtype=np.float32))

    # 28 frames: early single-photon visibility -> smooth build-up -> hold on final frame
    n_frames = 28
    fracs = np.concatenate([
        np.array([0.004, 0.0125, 0.025, 0.05, 0.09, 0.14]),
        np.linspace(0.20, 1.0, n_frames - 6),
    ])
    rng = np.random.default_rng(2026)
    glows = [np.zeros((ch_h, pw, 3), dtype=np.float32) for _ in range(3)]
    prev_ks = [0, 0, 0]
    hit_marks = [np.zeros(pw, dtype=np.float32) for _ in range(3)]
    bin_w = pw / float(vis_idx.size)

    cw, ch = 1440, 720
    frames: list[Image.Image] = []
    durations: list[int] = []
    headers = [
        ("1. A Open, B Closed", SKY),
        ("2. A Closed, B Open", ORANGE),
        ("3. A and B Open (2.000×)", EMERALD),
    ]
    classical_sum = (c_a + c_b).astype(np.float64)

    for fi, frac in enumerate(fracs):
        im = Image.new("RGB", (cw, ch), BG)
        dr = ImageDraw.Draw(im)
        dr.text(
            (24, 14),
            "Conserved Photon Paths: Source → Slits A & B → Screen (1 In = 1 Out, 0 Deleted)",
            fill=STRONG,
            font=FT_TITLE,
        )
        dr.text(
            (24, 42),
            "Top: Photon chords across empty void (red bar = closed slit)   |   Bottom: Shared raw-count scale (2.000× area when both open)",
            fill=MUTED,
            font=FT_BODY,
        )

        for ci in range(3):
            col_x = col_x0s[ci]
            px0 = col_x + 42
            px1 = px0 + pw
            panel_title, accent = headers[ci]
            dr.rounded_rectangle([col_x, 74, col_x + col_w, 696], radius=10, fill=PANEL, outline=DIV, width=2)

            k_now = n_totals[ci] if fi == n_frames - 1 else max(1, int(round(float(frac) * n_totals[ci])))
            dr.text((col_x + 16, 84), panel_title, fill=accent, font=FT_PANEL)
            dr.text((col_x + col_w - 134, 87), f"N = {k_now:,} / {n_totals[ci]:,}", fill=FG, font=FT_TINY)

            # Accumulate new rays into persistent float32 glow buffer.
            batch = hits_col[ci][prev_ks[ci] : k_now]
            layer = Image.new("RGB", (pw, ch_h), (0, 0, 0))
            ld = ImageDraw.Draw(layer)
            active_rays: list[tuple[float, float, int]] = []
            for idx_off, (xv, origin) in enumerate(batch):
                if abs(xv) > x_lim:
                    continue
                slit_c = x_slit_a_rel if origin == 0 else x_slit_b_rel
                sx_j = slit_c + float(rng.uniform(-slit_half_px + 3, slit_half_px - 3))
                dx_rel = x_to_rel(xv)
                dim_col = (14, 44, 62) if origin == 0 else (60, 32, 12)
                ld.line([(x_src_rel, y_src_rel), (sx_j, y_wall_rel), (dx_rel, y_det_rel)], fill=dim_col, width=1)
                ix = max(0, min(pw - 1, int(round(dx_rel))))
                hit_marks[ci][ix] = min(1.0, hit_marks[ci][ix] + 0.14)
                if idx_off >= max(0, len(batch) - 6):
                    active_rays.append((sx_j, dx_rel, origin))
            gain = 0.24 if ci < 2 else 0.16
            glows[ci] += np.asarray(layer, dtype=np.float32) * gain

            ch_arr = np.clip(bases[ci] + glows[ci], 0.0, 255.0).astype(np.uint8)
            ch_im = Image.fromarray(ch_arr, mode="RGB")
            cd = ImageDraw.Draw(ch_im)
            # Hit glow dots along detector screen
            for ix in range(pw):
                hm = float(hit_marks[ci][ix])
                if hm > 0.02:
                    tc = SKY if ci == 0 else (ORANGE if ci == 1 else EMERALD)
                    cc = tuple(int(min(255, 80 + hm * (tc[c] - 40))) for c in range(3))
                    cd.line([(ix, y_det_rel - 2), (ix, y_det_rel + 4)], fill=cc, width=1)
            # Draw up to 6 crisp active photon paths on top
            for sx_j, dx_rel, origin in active_rays:
                act_c = SKY if origin == 0 else ORANGE
                cd.line([(x_src_rel, y_src_rel), (sx_j, y_wall_rel), (dx_rel, y_det_rel)], fill=act_c, width=2)
                cd.ellipse([dx_rel - 3, y_det_rel - 3, dx_rel + 3, y_det_rel + 3], fill=STRONG, outline=act_c)
            # Source glow & slit labels
            cd.ellipse([x_src_rel - 7, y_src_rel - 7, x_src_rel + 7, y_src_rel + 7], fill=(254, 240, 138), outline=ORANGE, width=2)
            cd.text((x_src_rel + 12, y_src_rel - 8), "Source", fill=STRONG, font=FT_TINY)
            cd.text((x_slit_a_rel - 4, y_wall_rel - 22), "A", fill=ROSE if ci == 1 else SKY, font=FT_TINY)
            cd.text((x_slit_b_rel - 4, y_wall_rel - 22), "B", fill=ROSE if ci == 0 else ORANGE, font=FT_TINY)
            if ci == 0:
                cd.text((x_slit_b_rel - 22, y_wall_rel + 8), "CLOSED", fill=ROSE, font=FT_TINY)
            elif ci == 1:
                cd.text((x_slit_a_rel - 22, y_wall_rel + 8), "CLOSED", fill=ROSE, font=FT_TINY)
            im.paste(ch_im, (px0, ch_y0))
            dr.rectangle([px0, ch_y0, px1, ch_y1], outline=DIV, width=1)

            # Bottom locked-Y histogram (exact pixel alignment with detector screen above!)
            dr.text((px0, 411), "Screen hits (shared Y-scale)", fill=MUTED, font=FT_TINY)
            sub_cnt = np.zeros(xs.size, dtype=np.int64)
            sub_a = np.zeros(xs.size, dtype=np.int64)
            sub_b = np.zeros(xs.size, dtype=np.int64)
            for xv, origin in hits_col[ci][:k_now]:
                bi = int(round(xv + 223.5))
                if 0 <= bi < xs.size:
                    sub_cnt[bi] += 1
                    if origin == 0:
                        sub_a[bi] += 1
                    else:
                        sub_b[bi] += 1
            dr.text((px1 - 92, 411), f"Sum = {int(sub_cnt.sum()):,}", fill=STRONG, font=FT_TINY)
            dr.rectangle([px0, hy0, px1, hy1], fill=WELL, outline=DIV, width=1)
            for yv in (0, 25, 50, 75, 100):
                yy = hy1 - (yv / y_max) * h_h
                dr.line([(px0, yy), (px1, yy)], fill=GRID, width=1)
                if ci == 0 or yv in (0, 50, 100):
                    dr.text((col_x + 12, yy - 7), f"{yv:3d}", fill=MUTED, font=FT_TINY)
            for pos_b, bi in enumerate(vis_idx):
                bx0 = px0 + pos_b * bin_w
                bx1 = bx0 + max(1.2, bin_w - 0.15)
                if ci == 0:
                    vh = (float(sub_cnt[bi]) / y_max) * h_h
                    if vh >= 1.0:
                        dr.rectangle([bx0, hy1 - vh, bx1, hy1 - 1], fill=SKY)
                elif ci == 1:
                    vh = (float(sub_cnt[bi]) / y_max) * h_h
                    if vh >= 1.0:
                        dr.rectangle([bx0, hy1 - vh, bx1, hy1 - 1], fill=ORANGE)
                else:
                    ha = (float(sub_a[bi]) / y_max) * h_h
                    hb = (float(sub_b[bi]) / y_max) * h_h
                    if ha >= 0.8:
                        dr.rectangle([bx0, hy1 - ha, bx1, hy1 - 1], fill=SKY)
                    if hb >= 0.8:
                        dr.rectangle([bx0, hy1 - ha - hb, bx1, hy1 - ha], fill=ORANGE)
            if ci == 2 and fi >= n_frames - 8:
                sum_pts = [
                    (px0 + x_to_rel(float(xs[bi])), hy1 - (classical_sum[bi] / y_max) * h_h)
                    for bi in vis_idx
                ]
                draw_dashed_line(dr, sum_pts, STRONG, width=2, dash=6, gap=4)
                dr.text((px0 + 8, hy0 + 8), "Dashed: A + B sum", fill=STRONG, font=FT_TINY)
                dr.text((px0 + 8, hy0 + 24), "Blue = A  |  Orange = B", fill=EMERALD, font=FT_TINY)
                dr.text((px0 + 8, hy0 + 40), "4× peaks, 0× valleys", fill=EMERALD, font=FT_TINY)
                dr.text((px0 + 8, hy0 + 56), "Area = 2.000× exact", fill=EMERALD, font=FT_TINY)
            elif ci == 2:
                dr.text((px0 + 8, hy0 + 8), "Blue = A  |  Orange = B", fill=FG, font=FT_TINY)
            for tx_lam in (-100, -50, 0, 50, 100):
                tx = px0 + x_to_rel(float(tx_lam))
                dr.line([(tx, hy1), (tx, hy1 + 5)], fill=MUTED, width=1)
                lbl_x = f"{tx_lam:+d}" if tx_lam != 0 else "0"
                dr.text((tx - 12, hy1 + 8), lbl_x, fill=MUTED, font=FT_TINY)
            dr.text((px0 + pw // 2 - 44, hy1 + 22), "Screen x (λ)", fill=MUTED, font=FT_TINY)
            prev_ks[ci] = k_now

        # Progress bar
        dr.rectangle([24, ch - 16, cw - 24, ch - 10], fill=(42, 49, 60))
        dr.rectangle([24, ch - 16, 24 + int((cw - 48) * ((fi + 1) / float(n_frames))), ch - 10], fill=EMERALD)
        # Quantize per frame to keep mobile GIF fast & compact while preserving vivid colors.
        frames.append(im.convert("P", palette=Image.Palette.ADAPTIVE, colors=256))
        if fi in (0, 1):
            durations.append(480)
        elif fi == n_frames - 1:
            durations.append(1800)
        else:
            durations.append(130)

    out_gif = OUT_DIR / "anim_3col_slit_paths.gif"
    frames[0].save(
        out_gif,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    print(f"Saved {out_gif.name} ({len(frames)} frames, {out_gif.stat().st_size // 1024} KB)")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    make_anim_3col_slit_paths()
    make_anim_64tick_clock()
    make_anim_spin1_hom_eraser()
    make_anim_emergent_gravity()
    make_anim_aperture_bond_percolation()
    make_anim_percolation_and_waveguide()


if __name__ == "__main__":
    main()

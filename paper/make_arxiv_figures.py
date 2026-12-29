#!/usr/bin/env python3
"""Generate white-background, ~600 DPI publication figures for Paper I.

Uses pure Pillow (PIL) + NumPy (zero matplotlib) reading directly from the
stored verified JSON arrays in data/. Does not modify any baseline files.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
OUT_DIR = Path(__file__).resolve().parent / "figures"

# Okabe-Ito colorblind-safe scientific publication palette (white background).
WHITE = (255, 255, 255)
INK = (15, 23, 42)
AXIS = (30, 41, 59)
GRID = (209, 217, 228)
BORDER = (148, 163, 184)

BLUE = (0, 114, 178)       # #0072B2
SKY_BLUE = (124, 197, 232) # #7CC5E8 (pale high-luminance blue for collinear under-curves)
RED = (213, 94, 0)         # #D55E00 (vermilion)
TEAL = (0, 158, 115)       # #009E73 (bluish green)
AMBER = (230, 159, 0)      # #E69F00
DARK_AMBER = (146, 64, 14) # High-contrast ochre for text on white (>6:1 WCAG)
PURPLE = (170, 68, 153)    # #AA4499 (reddish purple)
SLATE = (51, 65, 85)       # #334155 (high-contrast slate)

FONT_SANS_REG = "/usr/share/fonts/liberation-sans-fonts/LiberationSans-Regular.ttf"
FONT_SANS_BOLD = "/usr/share/fonts/liberation-sans-fonts/LiberationSans-Bold.ttf"
FONT_SANS_ITAL = "/usr/share/fonts/liberation-sans-fonts/LiberationSans-Italic.ttf"
FONT_SANS_BOLD_ITAL = "/usr/share/fonts/liberation-sans-fonts/LiberationSans-BoldItalic.ttf"
FONT_MATH_FALLBACK = "/usr/share/fonts/stix-fonts/STIXTwoMath-Regular.otf"

# Draw at 4x logical units (1900 logical -> 7600 canvas) and downsample 2x to 3800 px (~593 DPI on 6.4 in).
SS_DRAW = 4
FINAL_SCALE = 2

_FONT_CACHE: dict[tuple[str, int], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}
_RICH_TOKEN_RE = re.compile(r"(_\{[^}]+\}|\^\{[^}]+\}|\*[^*]+\*|ℤ)")


def _font(path: str, size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    key = (path, max(8, int(round(size))))
    if key not in _FONT_CACHE:
        try:
            _FONT_CACHE[key] = ImageFont.truetype(path, key[1])
        except OSError:
            _FONT_CACHE[key] = ImageFont.load_default()
    return _FONT_CACHE[key]


def _fmt_num(fmt: str, val: float) -> str:
    s = fmt.format(val)
    if s in ("-0", "-0.0", "-0.00"):
        s = s[1:]
    return s.replace("-", "−")


def _parse_rich(text: str) -> list[tuple[str, str]]:
    """Split text into (kind, content) with kind in {'base', 'ital', 'sub', 'sub_ital', 'sup', 'math'}."""
    out: list[tuple[str, str]] = []
    pos = 0
    for m in _RICH_TOKEN_RE.finditer(text):
        if m.start() > pos:
            out.append(("base", text[pos : m.start()]))
        tok = m.group(0)
        if tok.startswith("_{"):
            inner = tok[2:-1]
            if inner.startswith("*") and inner.endswith("*") and len(inner) >= 3:
                out.append(("sub_ital", inner[1:-1]))
            else:
                out.append(("sub", inner))
        elif tok.startswith("^{"):
            out.append(("sup", tok[2:-1]))
        elif tok.startswith("*") and tok.endswith("*"):
            out.append(("ital", tok[1:-1]))
        else:
            out.append(("math", tok))
        pos = m.end()
    if pos < len(text):
        out.append(("base", text[pos:]))
    return out


def _measure_rich(
    draw: ImageDraw.ImageDraw,
    text: str,
    size: int,
    *,
    bold: bool = False,
) -> tuple[float, float]:
    base_path = FONT_SANS_BOLD if bold else FONT_SANS_REG
    ital_path = FONT_SANS_BOLD_ITAL if bold else FONT_SANS_ITAL
    f_base = _font(base_path, size)
    f_ital = _font(ital_path, size)
    f_sub = _font(base_path, int(round(size * 0.74)))
    f_sub_ital = _font(ital_path, int(round(size * 0.74)))
    f_math = _font(FONT_MATH_FALLBACK, size)
    total_w = 0.0
    for kind, seg in _parse_rich(text):
        if kind in ("sub", "sup"):
            fnt = f_sub
        elif kind == "sub_ital":
            fnt = f_sub_ital
        elif kind == "ital":
            fnt = f_ital
        elif kind == "math":
            fnt = f_math
        else:
            fnt = f_base
        total_w += draw.textlength(seg, font=fnt)
    return total_w, float(size)


def _draw_rich_text(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    text: str,
    size: int,
    color: tuple[int, int, int],
    *,
    bold: bool = False,
    anchor_x: str = "left",
    anchor_y: str = "top",
    bg_halo: bool = False,
) -> None:
    """Draw publication text with uniform _{sub}/^{sup}, *italic* math variables, and STIX ℤ."""
    base_path = FONT_SANS_BOLD if bold else FONT_SANS_REG
    ital_path = FONT_SANS_BOLD_ITAL if bold else FONT_SANS_ITAL
    f_base = _font(base_path, size)
    f_ital = _font(ital_path, size)
    f_sub = _font(base_path, int(round(size * 0.74)))
    f_sub_ital = _font(ital_path, int(round(size * 0.74)))
    f_math = _font(FONT_MATH_FALLBACK, size)

    tw, th = _measure_rich(draw, text, size, bold=bold)
    x, y = float(xy[0]), float(xy[1])
    if anchor_x == "center":
        x -= tw / 2.0
    elif anchor_x == "right":
        x -= tw
    if anchor_y == "middle":
        y -= th * 0.55
    elif anchor_y == "bottom":
        y -= th

    if bg_halo:
        hp = int(round(size * 0.16))
        draw.rectangle([x - hp, y - hp * 0.5, x + tw + hp, y + th + hp * 0.8], fill=WHITE)

    cur_x = x
    for kind, seg in _parse_rich(text):
        if kind == "sub":
            draw.text((cur_x, y + size * 0.34), seg, fill=color, font=f_sub)
            cur_x += draw.textlength(seg, font=f_sub)
        elif kind == "sub_ital":
            draw.text((cur_x, y + size * 0.34), seg, fill=color, font=f_sub_ital)
            cur_x += draw.textlength(seg, font=f_sub_ital)
        elif kind == "sup":
            draw.text((cur_x, y - size * 0.16), seg, fill=color, font=f_sub)
            cur_x += draw.textlength(seg, font=f_sub)
        elif kind == "ital":
            draw.text((cur_x, y), seg, fill=color, font=f_ital)
            cur_x += draw.textlength(seg, font=f_ital)
        elif kind == "math":
            draw.text((cur_x, y - size * 0.04), seg, fill=color, font=f_math)
            cur_x += draw.textlength(seg, font=f_math)
        else:
            draw.text((cur_x, y), seg, fill=color, font=f_base)
            cur_x += draw.textlength(seg, font=f_base)


def _draw_rotated_rich_text(
    img: Image.Image,
    center_x: int,
    center_y: int,
    text: str,
    size: int,
    color: tuple[int, int, int],
    *,
    bold: bool = False,
) -> None:
    tmp_draw = ImageDraw.Draw(img)
    tw, th = _measure_rich(tmp_draw, text, size, bold=bold)
    pad = int(round(size * 0.6))
    w_box = max(16, int(math.ceil(tw)) + 2 * pad)
    h_box = max(16, int(math.ceil(th * 1.45)) + 2 * pad)
    txt_img = Image.new("RGBA", (w_box, h_box), (255, 255, 255, 0))
    td = ImageDraw.Draw(txt_img)
    _draw_rich_text(td, (pad, pad + int(size * 0.15)), text, size, (*color, 255), bold=bold)
    rot = txt_img.rotate(90, expand=True)
    img.paste(rot, (center_x - rot.width // 2, center_y - rot.height // 2), rot)


def _new_canvas(w_log: int, h_log: int) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (w_log * SS_DRAW, h_log * SS_DRAW), WHITE)
    return img, ImageDraw.Draw(img)


def _save_downsampled(img: Image.Image, out_path: Path, w_log: int, h_log: int) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w_final = w_log * FINAL_SCALE
    h_final = h_log * FINAL_SCALE
    final_img = img.resize((w_final, h_final), Image.Resampling.LANCZOS)
    final_img.save(out_path, optimize=True, dpi=(600, 600))


def _clip_segment(
    p0: tuple[float, float],
    p1: tuple[float, float],
    box: tuple[int, int, int, int],
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Liang-Barsky exact line-segment clipping to box (x0, y0, x1, y1)."""
    x0, y0, x1, y1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    t0, t1 = 0.0, 1.0
    for p, q in [
        (-dx, p0[0] - x0),
        (dx, x1 - p0[0]),
        (-dy, p0[1] - y0),
        (dy, y1 - p0[1]),
    ]:
        if abs(p) < 1e-12:
            if q < 0.0:
                return None
        else:
            t = q / p
            if p < 0.0:
                if t > t1:
                    return None
                if t > t0:
                    t0 = t
            else:
                if t < t0:
                    return None
                if t < t1:
                    t1 = t
    return ((p0[0] + t0 * dx, p0[1] + t0 * dy), (p0[0] + t1 * dx, p0[1] + t1 * dy))


def _clip_polylines(
    pts: list[tuple[float, float]],
    box: tuple[int, int, int, int],
) -> list[list[tuple[float, float]]]:
    if len(pts) < 2:
        return []
    runs: list[list[tuple[float, float]]] = []
    cur: list[tuple[float, float]] = []
    for i in range(len(pts) - 1):
        clipped = _clip_segment(pts[i], pts[i + 1], box)
        if clipped is None:
            if len(cur) >= 2:
                runs.append(cur)
            cur = []
            continue
        a, b = clipped
        if not cur:
            cur = [a, b]
        else:
            if math.hypot(a[0] - cur[-1][0], a[1] - cur[-1][1]) < 0.5:
                cur.append(b)
            else:
                if len(cur) >= 2:
                    runs.append(cur)
                cur = [a, b]
    if len(cur) >= 2:
        runs.append(cur)
    return runs


def _polyline_raw(
    draw: ImageDraw.ImageDraw,
    pts: list[tuple[float, float]],
    color: tuple[int, int, int],
    width: int = 8,
    dashed: bool = False,
    dash_px: float = 36.0,
    gap_px: float = 24.0,
) -> None:
    """Draw a polyline with true arc-length dash continuation across vertices."""
    if len(pts) < 2:
        return
    if not dashed:
        draw.line(pts, fill=color, width=width, joint="curve")
        return
    period = dash_px + gap_px
    phase = 0.0
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        dx = x1 - x0
        dy = y1 - y0
        seg = math.hypot(dx, dy)
        if seg < 1e-6:
            continue
        pos = 0.0
        while pos < seg - 1e-9:
            rem = period - phase
            step = min(seg - pos, rem)
            if phase < dash_px:
                draw_len = min(step, dash_px - phase)
                t0 = pos / seg
                t1 = (pos + draw_len) / seg
                draw.line(
                    [(x0 + dx * t0, y0 + dy * t0), (x0 + dx * t1, y0 + dy * t1)],
                    fill=color,
                    width=width,
                )
            pos += step
            phase = (phase + step) % period


def _polyline(
    draw: ImageDraw.ImageDraw,
    pts: list[tuple[float, float]],
    color: tuple[int, int, int],
    *,
    box: tuple[int, int, int, int] | None = None,
    width: float = 2.8,
    dashed: bool = False,
    dash_log: float = 10.5,
    gap_log: float = 7.0,
) -> None:
    w_px = max(2, int(round(width * SS_DRAW)))
    runs = _clip_polylines(pts, box) if box is not None else [pts]
    for run in runs:
        _polyline_raw(
            draw,
            run,
            color,
            width=w_px,
            dashed=dashed,
            dash_px=dash_log * SS_DRAW,
            gap_px=gap_log * SS_DRAW,
        )


def _dotted_polyline(
    draw: ImageDraw.ImageDraw,
    pts: list[tuple[float, float]],
    color: tuple[int, int, int],
    *,
    box: tuple[int, int, int, int] | None = None,
    radius_log: float = 2.8,
    step_log: float = 10.5,
) -> None:
    r = radius_log * SS_DRAW
    step_px = step_log * SS_DRAW
    runs = _clip_polylines(pts, box) if box is not None else [pts]
    for run in runs:
        carry = 0.0
        for i in range(len(run) - 1):
            x0, y0 = run[i]
            x1, y1 = run[i + 1]
            seg = math.hypot(x1 - x0, y1 - y0)
            if seg < 1e-6:
                continue
            pos = carry
            while pos <= seg:
                t = pos / seg
                cx = x0 + (x1 - x0) * t
                cy = y0 + (y1 - y0) * t
                draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color)
                pos += step_px
            carry = pos - seg


def _draw_markers(
    draw: ImageDraw.ImageDraw,
    pts: list[tuple[float, float]],
    color: tuple[int, int, int],
    *,
    box: tuple[int, int, int, int] | None = None,
    r_log: float = 5.4,
    shape: str = "circle",
    fill_white: bool = False,
) -> None:
    r = r_log * SS_DRAW
    ow = max(2, int(round(2.1 * SS_DRAW)))
    fill_c = WHITE if fill_white else color
    for x, y in pts:
        if box is not None and not (box[0] - 1 <= x <= box[2] + 1 and box[1] - 1 <= y <= box[3] + 1):
            continue
        if shape == "circle":
            draw.ellipse([x - r, y - r, x + r, y + r], fill=fill_c, outline=color, width=ow)
        elif shape == "square":
            draw.rectangle([x - r, y - r, x + r, y + r], fill=fill_c, outline=color, width=ow)
        elif shape == "diamond":
            poly = [(x, y - r * 1.15), (x + r * 1.15, y), (x, y + r * 1.15), (x - r * 1.15, y)]
            draw.polygon(poly, fill=fill_c, outline=color, width=ow)


def _draw_hatched_rect(
    draw: ImageDraw.ImageDraw,
    rect: tuple[float, float, float, float],
    fill_color: tuple[int, int, int],
    *,
    stripe_step_log: float = 11.0,
    stripe_w_log: float = 3.0,
) -> None:
    """Draw a filled bar with crisp 45-degree white diagonal hatching for B&W print contrast."""
    x0, y0, x1, y1 = rect
    draw.rectangle([x0, y0, x1, y1], fill=fill_color)
    step = stripe_step_log * SS_DRAW
    sw = max(2, int(round(stripe_w_log * SS_DRAW)))
    w = x1 - x0
    h = y1 - y0
    if w <= 2 or h <= 2:
        return
    box = (int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1)))
    d = -h
    while d < w + h:
        seg = _clip_segment((x0 + d, y1), (x0 + d + h, y0), box)
        if seg is not None:
            draw.line([seg[0], seg[1]], fill=WHITE, width=sw)
        d += step
    draw.rectangle([x0, y0, x1, y1], outline=fill_color, width=max(2, int(round(1.6 * SS_DRAW))))


def _redraw_frame(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int]) -> None:
    draw.rectangle([box[0], box[1], box[2], box[3]], outline=AXIS, width=int(round(1.9 * SS_DRAW)))


def _axes(
    img: Image.Image,
    draw: ImageDraw.ImageDraw,
    box_log: tuple[int, int, int, int],
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    xticks: list[float],
    yticks: list[float],
    xlabel: str,
    ylabel: str,
    title: str,
    *,
    fmt_x: str = "{:.0f}",
    fmt_y: str = "{:.1f}",
    log_x: bool = False,
    log_y: bool = False,
    x_minor_ticks: list[float] | None = None,
    xtick_labels: list[str] | None = None,
    ytick_labels: list[str] | None = None,
    show_yticklabels: bool = True,
    xlabel_offset: int = 52,
    ylabel_offset: int = 98,
    title_size: int = 35,
    label_size: int = 30,
    tick_size: int = 27,
) -> tuple:
    ss = SS_DRAW
    box = (box_log[0] * ss, box_log[1] * ss, box_log[2] * ss, box_log[3] * ss)
    x0, y0, x1, y1 = box

    lx0 = math.log10(xlim[0]) if log_x else xlim[0]
    lx1 = math.log10(xlim[1]) if log_x else xlim[1]
    ly0 = math.log10(ylim[0]) if log_y else ylim[0]
    ly1 = math.log10(ylim[1]) if log_y else ylim[1]

    def mx(val: float) -> float:
        lv = math.log10(val) if log_x else val
        return x0 + (lv - lx0) / (lx1 - lx0) * (x1 - x0)

    def my(val: float) -> float:
        lv = math.log10(val) if log_y else val
        return y1 - (lv - ly0) / (ly1 - ly0) * (y1 - y0)

    for xv in xticks:
        px = mx(xv)
        if x0 - 2 <= px <= x1 + 2:
            draw.line([(px, y0), (px, y1)], fill=GRID, width=int(round(1.2 * ss)))
    for yv in yticks:
        py = my(yv)
        if y0 - 2 <= py <= y1 + 2:
            draw.line([(x0, py), (x1, py)], fill=GRID, width=int(round(1.2 * ss)))

    # Logarithmic minor ticks (explicit list when provided, else base-10 decades).
    if x_minor_ticks is not None:
        for val in x_minor_ticks:
            if xlim[0] < val < xlim[1]:
                px = mx(val)
                draw.line([(px, y1), (px, y1 + 4 * ss)], fill=AXIS, width=int(round(1.3 * ss)))
    elif log_x:
        for exp in range(int(math.floor(lx0)), int(math.ceil(lx1)) + 1):
            for mult in range(2, 10):
                val = mult * (10.0 ** exp)
                if xlim[0] < val < xlim[1]:
                    px = mx(val)
                    draw.line([(px, y1), (px, y1 + 4 * ss)], fill=AXIS, width=int(round(1.2 * ss)))
    if log_y:
        for exp in range(int(math.floor(ly0)), int(math.ceil(ly1)) + 1):
            for mult in range(2, 10):
                val = mult * (10.0 ** exp)
                if ylim[0] < val < ylim[1]:
                    py = my(val)
                    draw.line([(x0 - 4 * ss, py), (x0, py)], fill=AXIS, width=int(round(1.2 * ss)))

    _redraw_frame(draw, box)
    for i, xv in enumerate(xticks):
        px = mx(xv)
        if x0 - 2 <= px <= x1 + 2:
            draw.line([(px, y1), (px, y1 + 7 * ss)], fill=AXIS, width=int(round(1.7 * ss)))
            lbl = xtick_labels[i] if xtick_labels else _fmt_num(fmt_x, xv)
            _draw_rich_text(draw, (px, y1 + 11 * ss), lbl, tick_size * ss, INK, anchor_x="center", anchor_y="top")
    for i, yv in enumerate(yticks):
        py = my(yv)
        if y0 - 2 <= py <= y1 + 2:
            draw.line([(x0 - 7 * ss, py), (x0, py)], fill=AXIS, width=int(round(1.7 * ss)))
            if show_yticklabels:
                lbl = ytick_labels[i] if ytick_labels else _fmt_num(fmt_y, yv)
                _draw_rich_text(draw, (x0 - 12 * ss, py), lbl, tick_size * ss, INK, anchor_x="right", anchor_y="middle")

    if title:
        _draw_rich_text(
            draw,
            ((x0 + x1) / 2.0, y0 - 50 * ss),
            title,
            title_size * ss,
            INK,
            bold=True,
            anchor_x="center",
            anchor_y="top",
        )
    if xlabel:
        _draw_rich_text(
            draw,
            ((x0 + x1) / 2.0, y1 + xlabel_offset * ss),
            xlabel,
            label_size * ss,
            INK,
            anchor_x="center",
            anchor_y="top",
        )
    if ylabel:
        _draw_rotated_rich_text(img, x0 - ylabel_offset * ss, (y0 + y1) // 2, ylabel, label_size * ss, INK)

    return mx, my, box


def _draw_swatch(
    draw: ImageDraw.ImageDraw,
    sx0: float,
    sx1: float,
    ym: float,
    col: tuple[int, int, int],
    st: str,
) -> None:
    ss = SS_DRAW
    cx = (sx0 + sx1) / 2.0
    r = 5.2 * ss
    if st in ("solid", "solid+dot", "solid+sq", "wide_solid"):
        w = 4.6 if st == "wide_solid" else 3.0
        draw.line([(sx0, ym), (sx1, ym)], fill=col, width=int(round(w * ss)))
    if st in ("dashed", "dashed+dot", "dashed+sq"):
        _polyline_raw(draw, [(sx0, ym), (sx1, ym)], col, width=int(round(2.8 * ss)), dashed=True, dash_px=10 * ss, gap_px=6.5 * ss)
    if st == "dotted":
        _dotted_polyline(draw, [(sx0, ym), (sx1, ym)], col, radius_log=2.6, step_log=8.5)
    if st in ("dot", "solid+dot", "dashed+dot"):
        draw.ellipse([cx - r, ym - r, cx + r, ym + r], fill=col, outline=col, width=int(round(1.6 * ss)))
    if st == "open_dot":
        draw.ellipse([cx - r, ym - r, cx + r, ym + r], fill=WHITE, outline=col, width=int(round(2.2 * ss)))
    if st in ("sq", "solid+sq", "dashed+sq"):
        r_sq = 6.0 * ss if st == "dashed+sq" else r
        draw.rectangle([cx - r_sq, ym - r_sq, cx + r_sq, ym + r_sq], fill=WHITE, outline=col, width=int(round(2.1 * ss)))
    if st == "bar":
        bh = 8.2 * ss
        draw.rectangle([sx0, ym - bh, sx1, ym + bh], fill=col, outline=col)
    if st == "bar_hatch":
        bh = 8.2 * ss
        _draw_hatched_rect(draw, (sx0, ym - bh, sx1, ym + bh), col, stripe_step_log=8.5, stripe_w_log=2.4)


def _legend(
    draw: ImageDraw.ImageDraw,
    x_log: float,
    y_log: float,
    items: list[tuple[str, tuple[int, int, int], str]],
    *,
    font_size: int = 25,
    pad: int = 10,
    row_h: int = 33,
    ncol: int = 1,
    align: str = "left",
) -> tuple[float, float]:
    """Draw legend supporting align in {'left', 'right', 'center'}."""
    ss = SS_DRAW
    swatch_w = 38 * ss
    gap_sw = 11 * ss
    col_gap = 22 * ss
    nrows = math.ceil(len(items) / ncol)
    col_widths: list[float] = []
    for c in range(ncol):
        mw = 0.0
        for r in range(nrows):
            idx = r * ncol + c
            if idx < len(items):
                tw, _ = _measure_rich(draw, items[idx][0], font_size * ss)
                mw = max(mw, tw)
        col_widths.append(swatch_w + gap_sw + mw)

    lw = sum(col_widths) + max(0, ncol - 1) * col_gap + 2 * pad * ss
    lh = nrows * row_h * ss + (2 * pad - 4) * ss
    if align == "right":
        x = x_log * ss - lw
    elif align == "center":
        x = x_log * ss - lw / 2.0
    else:
        x = x_log * ss
    y = y_log * ss
    draw.rectangle([x, y, x + lw, y + lh], fill=WHITE, outline=BORDER, width=int(round(1.4 * ss)))

    for idx, (lbl, col, st) in enumerate(items):
        r = idx // ncol
        c = idx % ncol
        cx0 = x + pad * ss + sum(col_widths[:c]) + c * col_gap
        ym = y + pad * ss + r * row_h * ss + (row_h * ss) / 2.0 - 2 * ss
        _draw_swatch(draw, cx0, cx0 + swatch_w, ym, col, st)
        _draw_rich_text(draw, (cx0 + swatch_w + gap_sw, ym), lbl, font_size * ss, INK, anchor_x="left", anchor_y="middle")
    return lw / ss, lh / ss


def _monotonic_beam_colormap(v: float) -> tuple[int, int, int]:
    """Strictly monotonic-luminance perceptual colormap (deep navy -> teal -> gold -> cream)."""
    t = max(0.0, min(1.0, v))
    stops = [
        (0.00, (12, 24, 58)),
        (0.25, (23, 78, 126)),
        (0.50, (24, 138, 138)),
        (0.75, (145, 191, 82)),
        (0.92, (235, 224, 108)),
        (1.00, (254, 249, 195)),
    ]
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if t <= t1:
            u = (t - t0) / (t1 - t0)
            return (
                int(round(c0[0] + u * (c1[0] - c0[0]))),
                int(round(c0[1] + u * (c1[1] - c0[1]))),
                int(round(c0[2] + u * (c1[2] - c0[2]))),
            )
    return stops[-1][1]


def make_fig1() -> None:
    """Fig 1: Locked raw-count double-slit conservation + single/three-slit phase comparison."""
    uhp = json.loads((DATA_DIR / "unified_holographic_percolation_results.json").read_text())
    m5 = json.loads((DATA_DIR / "holographic_milestone5_audit_and_duality.json").read_text())

    w_log, h_log = 1900, 1220
    img, draw = _new_canvas(w_log, h_log)

    prof = uhp["stage0"]["profiles"]
    x_arr = np.asarray(prof["bin_centers"], dtype=np.float64)
    c_l = np.asarray(prof["c_left"], dtype=np.float64)
    c_r = np.asarray(prof["c_right"], dtype=np.float64)
    c_b = np.asarray(prof["c_both"], dtype=np.float64)
    c_alt = np.asarray(prof["c_alt"], dtype=np.float64)
    y_max = 132.0

    top_specs = [
        ((130, 74, 640, 470), c_r, "(a) Left slit closed", "*N* = 2,000", PURPLE),
        ((745, 74, 1255, 470), c_l, "(b) Right slit closed", "*N* = 2,000", BLUE),
        ((1360, 74, 1870, 470), c_b, "(c) Both slits open (2.00×)", "*N* = 4,000", RED),
    ]
    for idx, (box_l, arr, title, badge, col) in enumerate(top_specs):
        mx, my, box = _axes(
            img, draw, box_l, (-140.0, 140.0), (-3.5, y_max),
            [-120, -60, 0, 60, 120], [0, 30, 60, 90, 120],
            "Screen position *x* (*λ*)", "Photon count" if idx == 0 else "",
            title, fmt_y="{:.0f}", show_yticklabels=(idx == 0),
            xlabel_offset=50, ylabel_offset=92,
        )
        if idx == 2:
            sum_pts = [(mx(float(x)), my(float(y))) for x, y in zip(x_arr, c_l + c_r, strict=True)]
            _polyline(draw, sum_pts, AMBER, box=box, width=2.8, dashed=True, dash_log=11.0, gap_log=6.0)
            alt_pts = [(mx(float(x)), my(float(y))) for x, y in zip(x_arr, c_alt, strict=True)]
            _dotted_polyline(draw, alt_pts, SLATE, box=box, radius_log=2.7, step_log=12.0)
        pts = [(mx(float(x)), my(float(y))) for x, y in zip(x_arr, arr, strict=True)]
        _polyline(draw, pts, col, box=box, width=2.9)
        _redraw_frame(draw, box)
        _draw_rich_text(
            draw, ((box_l[2] - 12) * SS_DRAW, (box_l[1] + 12) * SS_DRAW),
            badge, 26 * SS_DRAW, INK, anchor_x="right", anchor_y="top",
        )
        if idx == 2:
            _legend(
                draw, box_l[0] + 10, box_l[1] + 10,
                [
                    ("Simultaneous", RED, "solid"),
                    ("*L* + *R* sum", AMBER, "dashed"),
                    ("Alternating", SLATE, "dotted"),
                ],
                font_size=24, pad=8, row_h=31,
            )

    # Bottom-left: (d) Single-slit diffraction (a = 6λ), u = a sin(θ)/λ, with Exact sinc^2 ON TOP!
    box_d_l = (130, 655, 910, 1100)
    xs_tan = np.asarray(m5["single_slit_a6"]["x_norm"], dtype=np.float64)
    u_sin = xs_tan / np.sqrt(1.0 + (xs_tan / 6.0) ** 2)
    mods_s = m5["single_slit_a6"]["models"]
    mx_d, my_d, box_d = _axes(
        img, draw, box_d_l, (-3.6, 3.6), (0.0, 16.0),
        [-3, -2, -1, 0, 1, 2, 3], [0, 3, 6, 9, 12, 15],
        "Normalized coordinate *u* = *a* sin *θ* / *λ*", "Relative intensity (%)",
        "(d) Single-slit side lobes (*a* = 6*λ*)", fmt_y="{:.0f}", xlabel_offset=50, ylabel_offset=92,
    )
    for key, col, wd, dsh in [
        ("CBR-MATCH2", AMBER, 2.6, False),
        ("CBR-CYCLO", TEAL, 2.7, True),
        ("CBR-ROTOR (Wave Ctrl)", BLUE, 3.2, False),
    ]:
        arr = np.asarray(mods_s[key]["profile_pct"], dtype=np.float64)
        mask = (u_sin >= -3.65) & (u_sin <= 3.65)
        pts = [(mx_d(float(u)), my_d(float(y))) for u, y in zip(u_sin[mask], arr[mask], strict=True)]
        _polyline(draw, pts, col, box=box_d, width=wd, dashed=dsh, dash_log=9.0, gap_log=5.5)
    # Draw Exact sinc^2(u) LAST (ON TOP) so agreement is clearly visible across all lobes!
    u_ref = np.linspace(-3.6, 3.6, 600)
    sinc_pct = np.where(np.abs(u_ref) < 1e-9, 100.0, 100.0 * (np.sin(np.pi * u_ref) / (np.pi * u_ref)) ** 2)
    _polyline(
        draw,
        [(mx_d(float(u)), my_d(float(y))) for u, y in zip(u_ref, sinc_pct, strict=True)],
        INK, box=box_d, width=2.5, dashed=True, dash_log=9.5, gap_log=6.5,
    )
    _redraw_frame(draw, box_d)
    _draw_rich_text(
        draw, ((box_d_l[0] + 12) * SS_DRAW, (box_d_l[1] + 12) * SS_DRAW),
        "Central peak: 100%", 21 * SS_DRAW, SLATE, anchor_x="left", anchor_y="top",
    )
    _draw_rich_text(
        draw, ((box_d_l[0] + 12) * SS_DRAW, (box_d_l[1] + 38) * SS_DRAW),
        "(zoomed 0–16%)", 20 * SS_DRAW, SLATE, anchor_x="left", anchor_y="top",
    )
    _legend(
        draw, box_d_l[2] - 10, box_d_l[1] + 10,
        [
            ("SO(2) phase rotor", BLUE, "solid"),
            ("{2,3,5} cyclotomic", TEAL, "dashed"),
            ("Antipodal ℤ_{2} pairing", AMBER, "solid"),
            ("Exact sinc^{2}(*u*)", INK, "dashed"),
        ],
        font_size=24, pad=8, row_h=31, align="right",
    )

    # Bottom-right: (e) Three-slit Fraunhofer fine scan; equal panel width 780.
    box_e_l = (1090, 655, 1870, 1100)
    f3 = m5["fine_scan_3slit_ff"]
    xs3 = np.asarray(f3["xs"], dtype=np.float64) / float(f3["dx_fringe"])
    mx_e, my_e, box_e = _axes(
        img, draw, box_e_l, (0.0, 1.0), (0.0, 1.38),
        [0.0, 1.0 / 6.0, 1.0 / 3.0, 0.5, 2.0 / 3.0, 5.0 / 6.0, 1.0],
        [0.0, 0.25, 0.50, 0.75, 1.00],
        "Grating order *x* / (*λL* / *d*)", "Normalized intensity",
        "(e) Three-slit grating zeros (1/3 and 2/3)", fmt_y="{:.2f}",
        xtick_labels=["0", "1/6", "1/3", "1/2", "2/3", "5/6", "1"],
        xlabel_offset=50, ylabel_offset=98,
    )
    for zt in [1.0 / 3.0, 2.0 / 3.0]:
        zx = mx_e(zt)
        _polyline(draw, [(zx, my_e(1.02)), (zx, my_e(0.0))], RED, width=1.9, dashed=True, dash_log=6.5, gap_log=5.5)
    arr_m2 = np.asarray(f3["models"]["CBR-MATCH2"]["norm_profile"], dtype=np.float64)
    arr_cy = np.asarray(f3["models"]["CBR-CYCLO"]["norm_profile"], dtype=np.float64)
    arr_ro = np.asarray(f3["models"]["CBR-ROTOR (Wave Ctrl)"]["norm_profile"], dtype=np.float64)
    _polyline(draw, [(mx_e(float(u)), my_e(float(y))) for u, y in zip(xs3, arr_m2, strict=True)],
              AMBER, box=box_e, width=2.7, dashed=False)
    _polyline(draw, [(mx_e(float(u)), my_e(float(y))) for u, y in zip(xs3, arr_cy, strict=True)],
              TEAL, box=box_e, width=2.8, dashed=True, dash_log=9.5, gap_log=5.5)
    _polyline(draw, [(mx_e(float(u)), my_e(float(y))) for u, y in zip(xs3, arr_ro, strict=True)],
              BLUE, box=box_e, width=3.1, dashed=False)
    _redraw_frame(draw, box_e)
    _legend(
        draw, (box_e_l[0] + box_e_l[2]) / 2.0, box_e_l[1] + 10,
        [
            ("SO(2) phase rotor", BLUE, "solid"),
            ("{2,3,5} cyclotomic", TEAL, "dashed"),
            ("Antipodal ℤ_{2} pairing", AMBER, "solid"),
            ("Analytic zero orders", RED, "dashed"),
        ],
        font_size=24, pad=8, row_h=30, ncol=2, align="center",
    )

    _save_downsampled(img, OUT_DIR / "fig1_interference_and_conservation.png", w_log, h_log)


def make_fig2() -> None:
    """Fig 2: Holographic 6/L_box boundary sparsity and 512x512 circular Airy diffraction rings."""
    uhp = json.loads((DATA_DIR / "unified_holographic_percolation_results.json").read_text())
    w_log, h_log = 1900, 740
    img, draw = _new_canvas(w_log, h_log)

    rows = uhp["gate_0h"]["sweep_rows"]
    ls = [float(r["L"]) for r in rows]
    fills = [float(r["fill"]) for r in rows]
    caps = [float(r["cap_fill"]) for r in rows]
    mask_32 = [i for i, lv in enumerate(ls) if lv >= 32.0]
    slope_32 = float(np.polyfit(np.log10([ls[i] for i in mask_32]), np.log10([fills[i] for i in mask_32]), 1)[0])

    box_a_l = (150, 84, 900, 615)
    mx_a, my_a, box_a = _axes(
        img, draw, box_a_l, (2.5, 1400.0), (0.001, 2.2),
        [3, 6, 16, 64, 256, 1024], [0.001, 0.01, 0.1, 1.0],
        "Bounding-box edge *L*_{box} (*a*_{0})", "Active 3D volume fraction",
        "(a) Holographic 6 / *L*_{box} occupancy ceiling",
        x_minor_ticks=[8, 32, 128, 512],
        xtick_labels=["3", "6", "16", "64", "256", "1024"],
        ytick_labels=["10^{−3}", "10^{−2}", "10^{−1}", "1"],
        log_x=True, log_y=True, xlabel_offset=50, ylabel_offset=104,
    )
    _polyline(draw, [(mx_a(2.5), my_a(1.0)), (mx_a(1400.0), my_a(1.0))],
              SLATE, box=box_a, width=2.3, dashed=True, dash_log=10.0, gap_log=6.5)
    _polyline(draw, [(mx_a(6.0), box_a[1]), (mx_a(6.0), box_a[3])],
              AMBER, width=2.2, dashed=True, dash_log=7.5, gap_log=6.0)
    _polyline(draw, [(mx_a(lv), my_a(c)) for lv, c in zip(ls, caps, strict=True)],
              RED, box=box_a, width=2.8, dashed=True, dash_log=10.5, gap_log=6.5)
    pts_a = [(mx_a(lv), my_a(f)) for lv, f in zip(ls, fills, strict=True)]
    _polyline(draw, pts_a, BLUE, box=box_a, width=3.2)
    _draw_markers(draw, pts_a, BLUE, box=box_a, r_log=5.6)
    _redraw_frame(draw, box_a)
    _draw_rich_text(
        draw, (mx_a(6.7), my_a(0.0024)), "*L*_{box} = 6 crossover", 26 * SS_DRAW, DARK_AMBER, bold=True,
    )
    _legend(
        draw, box_a_l[2] - 10, box_a_l[1] + 10,
        [
            (f"Hollow shell (*L*_{{box}} ≥ 32: slope {slope_32:.3f})".replace("-", "−"), BLUE, "solid+dot"),
            ("Holographic bound min(1, 6/*L*_{box})", RED, "dashed"),
            ("Dense *O*(*L*_{box}^{3}) bulk grid", SLATE, "dashed"),
        ],
        font_size=22, pad=8, row_h=30, align="right",
    )

    # Panel (b): 512x512 Airy radial diffraction rings (zoomed 0..6%).
    airy = uhp["stages_1_to_3"]["stage3_airy"]
    u_c = np.asarray(airy["u_centers"], dtype=np.float64)
    rad_p = np.asarray(airy["radial_pct"], dtype=np.float64)
    ref_p = np.asarray(airy["j1_ref_pct"], dtype=np.float64)
    r1_sim = float(airy["r1_dark"])
    ring1_sim = float(airy["ring1_pct"])
    ring2_sim = float(airy["ring2_pct"])

    box_b_l = (1080, 84, 1870, 615)
    mx_b, my_b, box_b = _axes(
        img, draw, box_b_l, (0.7, 3.5), (0.0, 6.4),
        [1.0, 1.5, 2.0, 2.5, 3.0, 3.5], [0, 1, 2, 3, 4, 5, 6],
        "Dimensionless radius *u* = *D* tan *θ* / *λ*", "Intensity (% of central peak)",
        "(b) 512 × 512 Airy rings (10^{7} photons)",
        fmt_x="{:.1f}", fmt_y="{:.0f}", xlabel_offset=50, ylabel_offset=86,
    )
    mask = (u_c >= 0.68) & (u_c <= 3.52)
    pts_sim = [(mx_b(float(u)), my_b(float(y))) for u, y in zip(u_c[mask], rad_p[mask], strict=True)]
    pts_ref = [(mx_b(float(u)), my_b(float(y))) for u, y in zip(u_c[mask], ref_p[mask], strict=True)]
    _polyline(draw, pts_sim, BLUE, box=box_b, width=3.5)
    # High-contrast dashed INK for Exact Airy so it stays distinguishable in grayscale print.
    _polyline(draw, pts_ref, INK, box=box_b, width=2.5, dashed=True, dash_log=9.5, gap_log=6.5)
    _polyline(draw, [(mx_b(1.22), box_b[1]), (mx_b(1.22), box_b[3])],
              TEAL, width=2.0, dashed=True, dash_log=6.5, gap_log=5.5)
    _redraw_frame(draw, box_b)
    _draw_rich_text(draw, (mx_b(1.26), my_b(4.45)), "Exact zero: 1.220", 23 * SS_DRAW, TEAL, bold=True)
    _draw_rich_text(draw, (mx_b(1.26), my_b(3.92)), f"(sim.: *u*_{{1}} = {r1_sim:.3f})", 22 * SS_DRAW, TEAL)
    _draw_rich_text(draw, (mx_b(1.66), my_b(2.60)), f"1st ring: {ring1_sim:.2f}%", 24 * SS_DRAW, INK, bold=True)
    _draw_rich_text(draw, (mx_b(2.50), my_b(1.24)), f"2nd ring: {ring2_sim:.2f}%", 24 * SS_DRAW, INK, bold=True)
    _draw_rich_text(draw, (mx_b(3.46), my_b(4.55)), "Central peak: 100% (zoomed)", 22 * SS_DRAW, SLATE, anchor_x="right")
    _legend(
        draw, box_b_l[2] - 12, box_b_l[1] + 12,
        [
            ("Integer Gaussian phase rotor", BLUE, "solid"),
            ("Exact Airy [2*J*_{1}(*πu*)/(*πu*)]^{2}", INK, "dashed"),
        ],
        font_size=24, pad=9, row_h=32, align="right",
    )

    _save_downsampled(img, OUT_DIR / "fig2_sparsity_and_airy.png", w_log, h_log)


def make_fig3() -> None:
    """Fig 3: Broadband HOM dip, polarization mismatch (shared legend above), and Bell-CHSH S."""
    u7a = json.loads((DATA_DIR / "unified_u7a_polarization_bell_results.json").read_text())
    p4, p5 = u7a["p4"], u7a["p5"]

    w_log, h_log = 1900, 740
    img, draw = _new_canvas(w_log, h_log)

    # Shared horizontal legend cleanly above Panels (a) and (b) — ZERO occlusion of (-0.5, 0.075)!
    dz = [float(v) for v in p4["delays_lam0"]]
    db = [float(v) for v in p4["delay_boson"]]
    df = [float(v) for v in p4["delay_fermion"]]
    dip_val = min(db)
    peak_val = max(df)

    _legend(
        draw, 672, 10,
        [
            (f"Bosons (dip = {dip_val:.3f})", BLUE, "solid+dot"),
            (f"Antisym. singlet (peak = {peak_val:.3f})", RED, "dashed+sq"),
            ("Distinguishable (0.50)", SLATE, "dashed"),
        ],
        font_size=24, pad=8, row_h=30, ncol=3, align="center",
    )

    # (a) Broadband 16-wavelength HOM delay dip.
    box_a_l = (135, 132, 645, 620)
    mx_a, my_a, box_a = _axes(
        img, draw, box_a_l, (-4.25, 4.25), (-0.04, 1.08),
        [-4, -2, 0, 2, 4], [0.0, 0.25, 0.50, 0.75, 1.00],
        "Path delay Δ*z* (*λ*_{0})", "Coincidence probability",
        "(a) Broadband 16-λ HOM dip", fmt_y="{:.2f}", xlabel_offset=50, ylabel_offset=98,
    )
    _polyline(draw, [(mx_a(-4.25), my_a(0.5)), (mx_a(4.25), my_a(0.5))],
              SLATE, box=box_a, width=2.1, dashed=True, dash_log=9.0, gap_log=6.5)
    pts_b = [(mx_a(x), my_a(y)) for x, y in zip(dz, db, strict=True)]
    pts_f = [(mx_a(x), my_a(y)) for x, y in zip(dz, df, strict=True)]
    _polyline(draw, pts_b, BLUE, box=box_a, width=3.0)
    _draw_markers(draw, pts_b, BLUE, box=box_a, r_log=5.4)
    _polyline(draw, pts_f, RED, box=box_a, width=2.7, dashed=True, dash_log=9.5, gap_log=6.0)
    _draw_markers(draw, pts_f, RED, box=box_a, r_log=5.0, shape="square", fill_white=True)
    _redraw_frame(draw, box_a)

    # (b) Coincidence vs polarization mismatch angle (shares y-scale & legend with Panel a).
    box_b_l = (690, 132, 1200, 620)
    ang = [float(v) for v in p4["pol_angles_deg"]]
    pb = [float(v) for v in p4["pol_boson"]]
    pf = [float(v) for v in p4["pol_fermion"]]
    pd = [float(v) for v in p4["pol_dist"]]
    mx_b, my_b, box_b = _axes(
        img, draw, box_b_l, (-3.5, 93.5), (-0.04, 1.08),
        [0, 30, 60, 90], [0.0, 0.25, 0.50, 0.75, 1.00],
        "Polarization mismatch *θ* (°)", "",
        "(b) Polarization distinguishability", fmt_y="{:.2f}",
        show_yticklabels=False, xlabel_offset=50, ylabel_offset=10,
    )
    pts_pb = [(mx_b(x), my_b(y)) for x, y in zip(ang, pb, strict=True)]
    pts_pf = [(mx_b(x), my_b(y)) for x, y in zip(ang, pf, strict=True)]
    _polyline(draw, [(mx_b(x), my_b(y)) for x, y in zip(ang, pd, strict=True)],
              SLATE, box=box_b, width=2.1, dashed=True, dash_log=8.0, gap_log=6.5)
    _polyline(draw, pts_pb, BLUE, box=box_b, width=3.0)
    _draw_markers(draw, pts_pb, BLUE, box=box_b, r_log=5.4)
    _polyline(draw, pts_pf, RED, box=box_b, width=2.7, dashed=True, dash_log=9.5, gap_log=6.0)
    _draw_markers(draw, pts_pf, RED, box=box_b, r_log=5.0, shape="square", fill_white=True)
    _redraw_frame(draw, box_b)

    # (c) Bell-CHSH S comparison bars with uniform [0, 1, 2, 3, 4] axis and crisp non-crossing labels.
    box_c_l = (1280, 132, 1870, 620)
    mx_c, my_c, box_c = _axes(
        img, draw, box_c_l, (0.0, 4.18), (0.0, 4.65),
        [0, 1, 2, 3, 4], [],
        "CHSH parameter *S*", "",
        "(c) Bell–CHSH and efficiency",
        xtick_labels=["0", "1", "2", "3", "4"],
        xlabel_offset=50, ylabel_offset=10,
    )
    _polyline(draw, [(mx_c(2.0), my_c(4.06)), (mx_c(2.0), box_c[3])],
              SLATE, width=2.1, dashed=True, dash_log=8.5, gap_log=6.0)
    _polyline(draw, [(mx_c(math.sqrt(8.0)), my_c(4.06)), (mx_c(math.sqrt(8.0)), box_c[3])],
              TEAL, width=2.1, dashed=True, dash_log=8.5, gap_log=6.0)
    _draw_rich_text(draw, (mx_c(1.94), my_c(4.48)), "LHV (*S* = 2)", 24 * SS_DRAW, SLATE, bold=True, anchor_x="right")
    _draw_rich_text(draw, (mx_c(2.89), my_c(4.48)), "2√2 ≈ 2.828", 24 * SS_DRAW, TEAL, bold=True, anchor_x="left")

    eta_pearle = 100.0 * float(p5["loophole_mock_eta"])
    bars = [
        (3.48, "Local spinor (*η* = 100%)", float(p5["s_local_spinor"]), SLATE),
        (2.48, "Classical LHV (*η* = 100%)", float(p5["s_local_lhv_max"]), AMBER),
        (1.48, "Two-arm Gram (*η* = 100%)", float(p5["s_exact"]), BLUE),
        (0.48, f"Pearle-type (*η* = {eta_pearle:.1f}%, drop)", float(p5["loophole_mock_s_post"]), RED),
    ]
    bh = 35 * SS_DRAW
    for yc, lbl_bar, val, col in bars:
        py = my_c(yc)
        draw.rectangle([mx_c(0.0), py - bh // 2, mx_c(val), py + bh // 2], fill=col)
        _draw_rich_text(
            draw, (mx_c(0.06), py - bh // 2 - 33 * SS_DRAW),
            lbl_bar, 24 * SS_DRAW, INK, bold=True, bg_halo=True,
        )
        _draw_rich_text(
            draw, (mx_c(val) + 9 * SS_DRAW, py),
            f"{val:.3f}", 25 * SS_DRAW, INK, bold=True, anchor_y="middle", bg_halo=True,
        )
    _redraw_frame(draw, box_c)

    _save_downsampled(img, OUT_DIR / "fig3_hom_and_bell.png", w_log, h_log)


def make_fig4() -> None:
    """Fig 4: Emergent sparse-graph 1/r potential, 2x deflection, and HOM Shapiro delay."""
    u7b = json.loads((DATA_DIR / "unified_u7b_emergent_gravity_results.json").read_text())
    g1, g2, g3 = u7b["g1"], u7b["g2"], u7b["g3"]

    w_log, h_log = 1900, 740
    img, draw = _new_canvas(w_log, h_log)

    p0 = g1["profiles"][0]
    p20 = g1["profiles"][1]
    r0 = [float(v) for v in p0["radii"]]
    a0 = [float(v) for v in p0["activity_norm"]]
    r20 = [float(v) for v in p20["radii"]]
    a20 = [float(v) for v in p20["activity_norm"]]
    s0 = float(p0["slope"])
    s20 = float(p20["slope"])

    box_a_l = (140, 84, 635, 615)
    mx_a, my_a, box_a = _axes(
        img, draw, box_a_l, (2.6, 17.5), (0.06, 1.38),
        [3, 5, 10, 15], [0.1, 0.2, 0.5, 1.0],
        "Radius *r* (*a*_{0})", "Normalized activity Φ(*r*)",
        "(a) Emergent 1/*r* shell potential",
        x_minor_ticks=[4, 6, 7, 8, 9, 11, 12, 13, 14, 16, 17],
        xtick_labels=["3", "5", "10", "15"],
        ytick_labels=["0.1", "0.2", "0.5", "1.0"],
        log_x=True, log_y=True, xlabel_offset=50, ylabel_offset=96,
    )
    pts0 = [(mx_a(x), my_a(y)) for x, y in zip(r0, a0, strict=True)]
    pts20 = [(mx_a(x), my_a(y)) for x, y in zip(r20, a20, strict=True)]
    ref_y = [a0[0] * r0[0] / rv for rv in r0]
    _polyline(draw, pts0, BLUE, box=box_a, width=2.9)
    _draw_markers(draw, pts0, BLUE, box=box_a, r_log=4.6)
    _polyline(draw, pts20, TEAL, box=box_a, width=2.7)
    _draw_markers(draw, pts20, TEAL, box=box_a, r_log=5.0, shape="square", fill_white=True)
    # High-contrast INK dashes ON TOP so Ideal 1/r scaling stays clearly visible against 0% vacant.
    _polyline(draw, [(mx_a(x), my_a(y)) for x, y in zip(r0, ref_y, strict=True)],
              INK, box=box_a, width=2.4, dashed=True, dash_log=9.5, gap_log=6.5)
    _redraw_frame(draw, box_a)
    _legend(
        draw, box_a_l[0] + 10, box_a_l[3] - 126,
        [
            (f"0% vacant (slope {s0:.3f})".replace("-", "−"), BLUE, "solid+dot"),
            (f"20% vacant (slope {s20:.3f})".replace("-", "−"), TEAL, "solid+sq"),
            ("Ideal 1/*r* scaling", INK, "dashed"),
        ],
        font_size=23, pad=8, row_h=32,
    )

    # (b) 2x gravitational deflection vs impact parameter b (20%-diluted vacuum).
    box_b_l = (755, 84, 1255, 615)
    bs = [float(v) for v in g2["b_lp"]]
    d2 = [float(v) for v in g2["dx_2x_lam"]]
    dc = [float(v) for v in g2["dx_clock_lam"]]
    dr = [float(v) for v in g2["dx_ruler_lam"]]
    dfit = [float(v) for v in g2["dx_eikonal_fit_lam"]]
    mx_b, my_b, box_b = _axes(
        img, draw, box_b_l, (4.5, 21.5), (0.0, 9.8),
        [5, 10, 15, 20], [0, 2, 4, 6, 8],
        "Impact parameter *b* (*a*_{0})", "Deflection shift (*λ*)",
        "(b) 2× lensing (20% vacant)", fmt_y="{:.0f}", xlabel_offset=50, ylabel_offset=82,
    )
    _polyline(draw, [(mx_b(x), my_b(y)) for x, y in zip(bs, dfit, strict=True)],
              SLATE, box=box_b, width=2.3, dashed=True, dash_log=9.5, gap_log=6.5)
    pts_d2 = [(mx_b(x), my_b(y)) for x, y in zip(bs, d2, strict=True)]
    pts_dc = [(mx_b(x), my_b(y)) for x, y in zip(bs, dc, strict=True)]
    pts_dr = [(mx_b(x), my_b(y)) for x, y in zip(bs, dr, strict=True)]
    _polyline(draw, pts_d2, RED, box=box_b, width=3.1)
    _draw_markers(draw, pts_d2, RED, box=box_b, r_log=5.6)
    # Draw solid blue clock first, then dashed amber ruler ON TOP so BOTH dashed segments & markers show!
    _polyline(draw, pts_dc, BLUE, box=box_b, width=3.0)
    _polyline(draw, pts_dr, AMBER, box=box_b, width=2.7, dashed=True, dash_log=9.0, gap_log=8.0)
    _draw_markers(draw, pts_dr, AMBER, box=box_b, r_log=6.8, shape="square", fill_white=True)
    _draw_markers(draw, pts_dc, BLUE, box=box_b, r_log=4.2)
    _redraw_frame(draw, box_b)
    _legend(
        draw, box_b_l[2] - 10, box_b_l[1] + 10,
        [
            ("Combined clock + ruler (2×)", RED, "solid+dot"),
            ("Clock delay only (1×)", BLUE, "solid+dot"),
            ("Spatial ruler only (1×)", AMBER, "dashed+sq"),
            ("Eikonal integral fit", SLATE, "dashed"),
        ],
        font_size=23, pad=8, row_h=31, align="right",
    )

    # (c) Polychromatic HOM Shapiro delay vs impact parameter b (20%-diluted vacuum).
    box_c_l = (1370, 84, 1870, 615)
    b3 = [float(v) for v in g3["b_lp"]]
    z2 = [float(v) for v in g3["dz_2x_lam0"]]
    z_clk = [float(v) for v in g3["dz_clock_lam0"]]
    z_rul = [float(v) for v in g3["dz_1x_lam0"]]
    zf = [float(v) for v in g3["dz_arsinh_fit_lam0"]]
    zflat = [float(v) for v in g3["dz_flat_lam0"]]
    mx_c, my_c, box_c = _axes(
        img, draw, box_c_l, (3.8, 21.5), (-0.08, 2.52),
        [5, 10, 15, 20], [0.0, 0.5, 1.0, 1.5, 2.0],
        "Impact parameter *b* (*a*_{0})", "Group delay Δ*z* (*λ*_{0})",
        "(c) Shapiro delay (20% vacant)", fmt_y="{:.1f}", xlabel_offset=50, ylabel_offset=90,
    )
    _polyline(draw, [(mx_c(x), my_c(y)) for x, y in zip(b3, zflat, strict=True)],
              SLATE, box=box_c, width=2.0, dashed=True, dash_log=6.5, gap_log=6.0)
    _polyline(draw, [(mx_c(x), my_c(y)) for x, y in zip(b3, zf, strict=True)],
              TEAL, box=box_c, width=2.5, dashed=True, dash_log=9.5, gap_log=6.0)
    pts_z2 = [(mx_c(x), my_c(y)) for x, y in zip(b3, z2, strict=True)]
    pts_zc = [(mx_c(x), my_c(y)) for x, y in zip(b3, z_clk, strict=True)]
    pts_zr = [(mx_c(x), my_c(y)) for x, y in zip(b3, z_rul, strict=True)]
    _polyline(draw, pts_z2, RED, box=box_c, width=3.1)
    _draw_markers(draw, pts_z2, RED, box=box_c, r_log=5.6)
    _polyline(draw, pts_zc, BLUE, box=box_c, width=3.0)
    _polyline(draw, pts_zr, AMBER, box=box_c, width=2.7, dashed=True, dash_log=9.0, gap_log=8.0)
    _draw_markers(draw, pts_zr, AMBER, box=box_c, r_log=6.6, shape="square", fill_white=True)
    _draw_markers(draw, pts_zc, BLUE, box=box_c, r_log=4.0)
    _redraw_frame(draw, box_c)
    _legend(
        draw, box_c_l[2] - 10, box_c_l[1] + 10,
        [
            ("Combined clock + ruler (2×)", RED, "solid+dot"),
            ("Clock delay only (1×)", BLUE, "solid+dot"),
            ("Spatial ruler only (1×)", AMBER, "dashed+sq"),
            ("arsinh analytic fit", TEAL, "dashed"),
            ("Flat control", SLATE, "dashed"),
        ],
        font_size=23, pad=7, row_h=30, align="right",
    )

    _save_downsampled(img, OUT_DIR / "fig4_emergent_gravity.png", w_log, h_log)


def make_fig5() -> None:
    """Fig 5: Curved-space live percolation (locked raw counts) + deflection + log-scale Sorkin."""
    u8 = json.loads((DATA_DIR / "unified_u8_capstone_results.json").read_text())
    x1, x2 = u8["x1"], u8["x2"]

    w_log, h_log = 1900, 1220
    img, draw = _new_canvas(w_log, h_log)

    xr = np.asarray(x1["scr_rel_lam"], dtype=np.float64)
    c_l = np.asarray(x1["counts_a_eta4"], dtype=np.float64)
    c_r = np.asarray(x1["counts_c_eta4"], dtype=np.float64)
    c_b = np.asarray(x1["counts_ac_eta4"], dtype=np.float64)
    c_f = np.asarray(x1["counts_ac_eta0"], dtype=np.float64)
    c_p0 = np.asarray(x1["counts_ac_p0"], dtype=np.float64)
    ymax = 2750.0

    top_specs = [
        ((150, 74, 650, 470), c_r, "(a) Left slit closed", "*N* = 50,000", PURPLE),
        ((755, 74, 1255, 470), c_l, "(b) Right slit closed", "*N* = 50,000", BLUE),
        ((1360, 74, 1870, 470), c_b, "(c) Both slits open (2.00×)", "*N* = 100,000", RED),
    ]
    for idx, (box_l, arr, title, badge, col) in enumerate(top_specs):
        mx, my, box = _axes(
            img, draw, box_l, (float(xr[0]), float(xr[-1])), (-60.0, ymax),
            [-40, -20, 0, 20, 40], [0, 500, 1000, 1500, 2000, 2500],
            "Detector position *x* (*λ*)", "Photon count" if idx == 0 else "",
            title, fmt_y="{:,.0f}", show_yticklabels=(idx == 0),
            xlabel_offset=50, ylabel_offset=114,
        )
        if idx == 2:
            _polyline(draw, [(mx(float(x)), my(float(y))) for x, y in zip(xr, c_f, strict=True)],
                      BLUE, box=box, width=2.6, dashed=True, dash_log=10.0, gap_log=6.5)
            # Dotted teal for decohered p_bond = 0 so all three curves stay distinct in grayscale.
            _dotted_polyline(draw, [(mx(float(x)), my(float(y))) for x, y in zip(xr, c_p0, strict=True)],
                             TEAL, box=box, radius_log=2.7, step_log=9.5)
        _polyline(draw, [(mx(float(x)), my(float(y))) for x, y in zip(xr, arr, strict=True)],
                  col, box=box, width=2.9)
        _redraw_frame(draw, box)
        _draw_rich_text(
            draw, ((box_l[2] - 12) * SS_DRAW, (box_l[1] + 12) * SS_DRAW),
            badge, 24 * SS_DRAW, INK, anchor_x="right", anchor_y="top",
        )
        if idx == 2:
            _legend(
                draw, box_l[0] + 10, box_l[1] + 10,
                [
                    ("Curved gradient", RED, "solid"),
                    ("Flat reference", BLUE, "dashed"),
                    ("Decohered *p*_{bond} = 0", TEAL, "dotted"),
                ],
                font_size=23, pad=8, row_h=30,
            )

    # Bottom-left: (d) Curved live deflection vs impact parameter b.
    box_d_l = (150, 655, 915, 1100)
    bs = [float(v) for v in x1["lensing_b_lp"]]
    d2 = [float(v) for v in x1["lensing_dx_2x_lam"]]
    dc = [float(v) for v in x1["lensing_dx_clock_lam"]]
    dr = [float(v) for v in x1["lensing_dx_ruler_lam"]]
    mx_d, my_d, box_d = _axes(
        img, draw, box_d_l, (4.5, 21.5), (0.0, 7.2),
        [5, 10, 15, 20], [0.0, 1.5, 3.0, 4.5, 6.0],
        "Impact parameter *b* (*a*_{0})", "Deflection shift (*λ*)",
        "(d) Live-routed deflection on 1/*r* midplane", fmt_y="{:.1f}", xlabel_offset=50, ylabel_offset=96,
    )
    pts_d2 = [(mx_d(x), my_d(y)) for x, y in zip(bs, d2, strict=True)]
    pts_dc = [(mx_d(x), my_d(y)) for x, y in zip(bs, dc, strict=True)]
    pts_dr = [(mx_d(x), my_d(y)) for x, y in zip(bs, dr, strict=True)]
    _polyline(draw, pts_d2, RED, box=box_d, width=3.1)
    _draw_markers(draw, pts_d2, RED, box=box_d, r_log=5.6)
    _polyline(draw, pts_dc, BLUE, box=box_d, width=3.0)
    _polyline(draw, pts_dr, AMBER, box=box_d, width=2.7, dashed=True, dash_log=9.0, gap_log=8.0)
    _draw_markers(draw, pts_dr, AMBER, box=box_d, r_log=6.8, shape="square", fill_white=True)
    _draw_markers(draw, pts_dc, BLUE, box=box_d, r_log=4.2)
    _redraw_frame(draw, box_d)
    _legend(
        draw, box_d_l[2] - 12, box_d_l[1] + 12,
        [
            ("Combined clock + ruler (2×)", RED, "solid+dot"),
            ("Clock delay only (1×)", BLUE, "solid+dot"),
            ("Spatial ruler only (1×)", AMBER, "dashed+sq"),
        ],
        font_size=24, pad=9, row_h=32, align="right",
    )

    # Bottom-right: (e) Curved three-slit Sorkin |κ₃| vs bond probability on TRUE log y-scale.
    box_e_l = (1095, 655, 1870, 1100)
    w90 = [r for r in x2["window_rows"] if float(r["window_half_lam"]) == 90.0]
    ser_map = {float(r["p_bond"]): float(r["series_control_k3_norm"]) for r in x2["raw_vs_series_rows"]}
    labels_p = [f"{float(r['p_bond']):.3f}" for r in w90]
    xpos = [float(i) for i in range(len(w90))]
    y_floor = 1e-4
    mx_e, my_e, box_e = _axes(
        img, draw, box_e_l, (-0.5, len(w90) - 0.5), (y_floor, 1.8),
        xpos, [1e-4, 1e-3, 1e-2, 1e-1, 1.0],
        "Bond percolation probability *p*_{bond}", "Third-order parameter |*κ*_{3}|",
        "(e) Curved 3-slit Sorkin vs. series control",
        xtick_labels=labels_p,
        ytick_labels=["≤10^{−4}", "10^{−3}", "10^{−2}", "10^{−1}", "1"],
        log_y=True, xlabel_offset=50, ylabel_offset=116,
    )
    _polyline(draw, [(mx_e(-0.5), my_e(0.005)), (mx_e(len(w90) - 0.5), my_e(0.005))],
              SLATE, width=2.2, dashed=True, dash_log=8.0, gap_log=6.0)

    bw = 44 * SS_DRAW
    gap_b = 10 * SS_DRAW
    for i, r in enumerate(w90):
        pb = float(r["p_bond"])
        k_ex = float(r["k3_l1_norm"])
        k_sr = ser_map[pb]
        cx = mx_e(float(i))
        y_bot = my_e(y_floor)
        if k_ex > y_floor:
            y_ex = my_e(k_ex)
            draw.rectangle([cx - bw - gap_b, y_ex, cx - gap_b, y_bot], fill=BLUE)
            # For 0.0041 right beneath 0.005 line, use a crisp angled leader tick above the line (avoids error-bar look).
            if k_ex > 0.0035:
                bar_cx = cx - bw / 2.0 - gap_b
                lbl_x = bar_cx - 10 * SS_DRAW
                lbl_y = my_e(0.011)
                draw.line([(bar_cx, y_ex - 2 * SS_DRAW), (lbl_x + 4 * SS_DRAW, lbl_y + 2 * SS_DRAW)],
                          fill=BLUE, width=int(round(1.8 * SS_DRAW)))
                _draw_rich_text(
                    draw, (lbl_x, lbl_y),
                    f"{k_ex:.4f}", 22 * SS_DRAW, BLUE, bold=True, anchor_x="center", anchor_y="bottom", bg_halo=True,
                )
            else:
                _draw_rich_text(
                    draw, (cx - bw / 2.0 - gap_b - 6 * SS_DRAW, y_ex - 6 * SS_DRAW),
                    f"{k_ex:.4f}", 22 * SS_DRAW, BLUE, bold=True, anchor_x="center", anchor_y="bottom", bg_halo=True,
                )
        else:
            # Exact zero: no misleading bar stub rising into the log axis; label cleanly above floor.
            _draw_rich_text(
                draw, (cx - bw / 2.0 - gap_b, y_bot - 8 * SS_DRAW),
                "0", 24 * SS_DRAW, BLUE, bold=True, anchor_x="center", anchor_y="bottom",
            )

        if k_sr > y_floor:
            y_sr = my_e(k_sr)
            _draw_hatched_rect(draw, (cx + gap_b, y_sr, cx + bw + gap_b, y_bot), RED)
            sr_lbl = f"{k_sr:.3f}" if k_sr >= 0.01 else f"{k_sr:.4f}"
            _draw_rich_text(
                draw, (cx + bw / 2.0 + gap_b, y_sr - 6 * SS_DRAW),
                sr_lbl, 22 * SS_DRAW, RED, bold=True, anchor_x="center", anchor_y="bottom", bg_halo=True,
            )
        else:
            _draw_rich_text(
                draw, (cx + bw / 2.0 + gap_b, y_bot - 8 * SS_DRAW),
                "0", 24 * SS_DRAW, RED, bold=True, anchor_x="center", anchor_y="bottom",
            )
    _redraw_frame(draw, box_e)
    _legend(
        draw, box_e_l[2] - 10, box_e_l[1] + 10,
        [
            ("Cluster router (quota |*κ*_{3}|)", BLUE, "bar"),
            ("Series control (raw |*κ*_{3}|)", RED, "bar_hatch"),
            ("0.005 threshold", SLATE, "dashed"),
        ],
        font_size=23, pad=8, row_h=31, align="right",
    )

    _save_downsampled(img, OUT_DIR / "fig5_curved_percolation_and_sorkin.png", w_log, h_log)


def make_fig6() -> None:
    """Fig 6: Dual-pol waveguide cutoff, wire-grid Malus, circular TE_11 pore, and 3D eraser."""
    u8 = json.loads((DATA_DIR / "unified_u8_capstone_results.json").read_text())

    w_log, h_log = 1900, 1220
    img, draw = _new_canvas(w_log, h_log)

    # (a) Thick parallel-plate waveguide cutoff using exact 12-cell 4-cell-parity dual-pol Yee FDTD (u8.x3).
    box_a_l = (140, 74, 915, 490)
    ws = u8["x3"]["width_sweep"]
    a_vals = [float(r["a_eff_lam"]) for r in ws]
    t_uhp = [float(r["uhp_t_par_te1"]) for r in ws]
    t_c99 = [float(r["c99_t_tm_par"]) for r in ws]
    mx_a, my_a, box_a = _axes(
        img, draw, box_a_l, (0.22, 1.60), (-0.05, 1.24),
        [0.25, 0.50, 0.75, 1.00, 1.25, 1.50], [0.0, 0.25, 0.50, 0.75, 1.00],
        "Effective slit width *a* / *λ*", "Transmission ratio *T*",
        "(a) Thick slit cutoff (*w*_{*z*} = 0.75*λ*)", fmt_x="{:.2f}", fmt_y="{:.2f}",
        xlabel_offset=50, ylabel_offset=98,
    )
    # T = 1.00 reference line and 8/pi^2 single-mode Parseval ceiling.
    _polyline(draw, [(mx_a(0.22), my_a(1.0)), (mx_a(1.60), my_a(1.0))],
              SLATE, box=box_a, width=1.6, dashed=True, dash_log=5.5, gap_log=6.0)
    _polyline(draw, [(mx_a(0.5), box_a[1]), (mx_a(0.5), box_a[3])],
              SLATE, width=2.1, dashed=True, dash_log=7.5, gap_log=5.5)
    pts_c99 = [(mx_a(x), my_a(y)) for x, y in zip(a_vals, t_c99, strict=True)]
    pts_uhp = [(mx_a(x), my_a(y)) for x, y in zip(a_vals, t_uhp, strict=True)]
    _polyline(draw, pts_c99, RED, box=box_a, width=2.8, dashed=True, dash_log=9.5, gap_log=6.0)
    _draw_markers(draw, pts_c99, RED, box=box_a, r_log=5.6, shape="square", fill_white=True)
    _polyline(draw, pts_uhp, BLUE, box=box_a, width=3.2)
    _draw_markers(draw, pts_uhp, BLUE, box=box_a, r_log=5.3)
    _redraw_frame(draw, box_a)
    _draw_rich_text(draw, (mx_a(0.47), my_a(1.17)), "TE_{1} (TM_{*z*})", 24 * SS_DRAW, SLATE, bold=True, anchor_x="right")
    _draw_rich_text(draw, (mx_a(0.47), my_a(0.92)), "cutoff 0.5*λ*", 23 * SS_DRAW, SLATE, anchor_x="right")
    _draw_rich_text(draw, (mx_a(1.56), my_a(1.03)), "*T* = 1.00", 22 * SS_DRAW, SLATE, anchor_x="right", anchor_y="bottom", bg_halo=True)
    _draw_rich_text(draw, (mx_a(1.08), my_a(0.71)), "8/*π*^{2} ≈ 0.81", 23 * SS_DRAW, BLUE, bold=True, anchor_x="center")
    _legend(
        draw, box_a_l[2] - 12, box_a_l[3] - 96,
        [
            ("Integer odd-mode model", BLUE, "solid+dot"),
            ("Dual-pol TM_{*z*} Yee FDTD", RED, "dashed+sq"),
        ],
        font_size=24, pad=8, row_h=32, align="right",
    )

    # (b) Sub-wavelength wire-grid polarizer Malus law (all 49 angles; 3-layer grayscale-safe styling).
    box_b_l = (1095, 74, 1870, 490)
    x3 = u8["x3"]
    angs = [float(v) for v in x3["malus_angles_deg"]]
    u_tx = [float(v) for v in x3["malus_uhp_tx_frac"]]
    c_tx = [float(v) for v in x3["malus_c99_frac"]]
    c2 = [float(v) for v in x3["malus_exact_cos2"]]
    norm_f = float(x3["c99_malus_norm_factor"])
    mx_b, my_b, box_b = _axes(
        img, draw, box_b_l, (-10.0, 370.0), (-0.06, 1.42),
        [0, 90, 180, 270, 360], [0.0, 0.25, 0.50, 0.75, 1.00],
        "Incident polarization angle *θ* (°)", "Transmitted fraction",
        "(b) Wire-grid Malus law (*a* = 0.3125*λ*)", fmt_y="{:.2f}", xlabel_offset=50, ylabel_offset=98,
    )
    # Wide pale sky-blue Exact cos^2 under-curve + bold dashed INK FDTD + open vermilion circles!
    _polyline(draw, [(mx_b(x), my_b(y)) for x, y in zip(angs, c2, strict=True)],
              SKY_BLUE, box=box_b, width=5.6)
    _polyline(draw, [(mx_b(x), my_b(y)) for x, y in zip(angs, c_tx, strict=True)],
              INK, box=box_b, width=2.8, dashed=True, dash_log=10.5, gap_log=8.5)
    _draw_markers(draw, [(mx_b(x), my_b(y)) for x, y in zip(angs, u_tx, strict=True)],
                  RED, box=box_b, r_log=4.5, shape="circle", fill_white=True)
    _redraw_frame(draw, box_b)
    _legend(
        draw, (box_b_l[0] + box_b_l[2]) / 2.0, box_b_l[1] + 10,
        [
            ("Integer model (49 angles)", RED, "open_dot"),
            ("Exact cos^{2}*θ*", SKY_BLUE, "wide_solid"),
            (f"Dual-pol Yee (÷{norm_f:.3f})", INK, "dashed"),
        ],
        font_size=23, pad=8, row_h=30, ncol=2, align="center",
    )

    # (c) Vector 3D circular waveguide TE_11 far-field (D = 2.6 a_0, RCP) — aligned baseline with Panel (d)!
    hm = np.asarray(u8["x4"]["img_rcp_26lp_65x65"], dtype=np.float64)
    hm_up = hm[::-1, :]
    side_l = 435
    hx0_l = 275
    hy0_l = 655  # Identical y0 = 655 as Panel (d) so titles align perfectly!
    ss = SS_DRAW
    hx0, hy0, side = hx0_l * ss, hy0_l * ss, side_l * ss
    hm_img = Image.new("RGB", (hm_up.shape[1], hm_up.shape[0]))
    hm_img.putdata([_monotonic_beam_colormap(float(v)) for v in hm_up.ravel()])
    hm_big = hm_img.resize((side, side), Image.Resampling.BICUBIC)
    img.paste(hm_big, (hx0, hy0))
    draw.rectangle([hx0, hy0, hx0 + side, hy0 + side], outline=AXIS, width=int(round(1.9 * ss)))

    _draw_rich_text(
        draw, ((hx0_l + side_l / 2.0 + 62) * ss, (hy0_l - 54) * ss),
        "(c) Circular TE_{11} pore RCP (*D* = 2.6 *a*_{0})", 33 * ss, INK, bold=True, anchor_x="center",
    )
    _draw_rich_text(
        draw, ((hx0_l + side_l / 2.0) * ss, (hy0_l + side_l + 50) * ss),
        "Transverse *x* (*λ*)", 30 * ss, INK, anchor_x="center",
    )
    _draw_rotated_rich_text(img, (hx0_l - 98) * ss, (hy0_l + side_l // 2) * ss, "Transverse *y* (*λ*)", 30 * ss, INK)
    for frac, lbl_t in [(0.0, "−24"), (0.5, "0"), (1.0, "+24")]:
        px = hx0 + frac * side
        py = hy0 + (1.0 - frac) * side
        draw.line([(px, hy0 + side), (px, hy0 + side + 7 * ss)], fill=AXIS, width=int(round(1.7 * ss)))
        draw.line([(hx0 - 7 * ss, py), (hx0, py)], fill=AXIS, width=int(round(1.7 * ss)))
        _draw_rich_text(draw, (px, hy0 + side + 11 * ss), lbl_t, 27 * ss, INK, anchor_x="center", anchor_y="top")
        _draw_rich_text(draw, (hx0 - 12 * ss, py), lbl_t, 27 * ss, INK, anchor_x="right", anchor_y="middle")

    # Colorbar with crisp tick marks and rotated label.
    cbx0, cbw = (hx0_l + side_l + 24) * ss, 26 * ss
    for row_y in range(side):
        val = 1.0 - row_y / max(1, side - 1)
        draw.line([(cbx0, hy0 + row_y), (cbx0 + cbw, hy0 + row_y)], fill=_monotonic_beam_colormap(val), width=1)
    draw.rectangle([cbx0, hy0, cbx0 + cbw, hy0 + side], outline=AXIS, width=int(round(1.5 * ss)))
    for frac, lbl_cb in [(0.0, "0.0"), (0.5, "0.5"), (1.0, "1.0")]:
        py = hy0 + (1.0 - frac) * side
        draw.line([(cbx0 + cbw, py), (cbx0 + cbw + 6 * ss, py)], fill=AXIS, width=int(round(1.5 * ss)))
        _draw_rich_text(draw, (cbx0 + cbw + 11 * ss, py), lbl_cb, 26 * ss, INK, anchor_x="left", anchor_y="middle")
    _draw_rotated_rich_text(
        img, cbx0 + cbw + 94 * ss, hy0 + side // 2,
        "Normalized intensity *I* / *I*_{max}", 28 * ss, INK,
    )

    # (d) Curved-space 3D quantum-eraser complementarity (central row).
    box_d_l = (1095, 655, 1870, 1090)
    er = u8["x5"]["curved_3d_eraser"]
    ex = [float(v) for v in er["er_1d_lam"]]
    rp = [float(v) for v in er["row_plus45"]]
    rm = [float(v) for v in er["row_minus45"]]
    rk = [float(v) for v in er["row_marked"]]
    vp = float(er["v_plus45"])
    vm = float(er["v_minus45"])
    vk = float(er["v_marked"])
    mx_d, my_d, box_d = _axes(
        img, draw, box_d_l, (-42.0, 42.0), (0.0, 0.85),
        [-40, -20, 0, 20, 40], [0.0, 0.25, 0.50, 0.75],
        "Central row *x* (*λ*)", "Normalized intensity",
        "(d) Curved 3D quantum-eraser complementarity", fmt_y="{:.2f}", xlabel_offset=50, ylabel_offset=98,
    )
    pts_rp = [(mx_d(x), my_d(y)) for x, y in zip(ex, rp, strict=True)]
    pts_rm = [(mx_d(x), my_d(y)) for x, y in zip(ex, rm, strict=True)]
    pts_rk = [(mx_d(x), my_d(y)) for x, y in zip(ex, rk, strict=True)]
    _polyline(draw, pts_rk, TEAL, box=box_d, width=2.9, dashed=True, dash_log=10.5, gap_log=6.5)
    _polyline(draw, pts_rm, BLUE, box=box_d, width=2.7, dashed=True, dash_log=6.5, gap_log=4.5)
    _draw_markers(draw, pts_rm[::2], BLUE, box=box_d, r_log=4.2, shape="square", fill_white=True)
    _polyline(draw, pts_rp, RED, box=box_d, width=2.9)
    _draw_markers(draw, pts_rp[::2], RED, box=box_d, r_log=4.0)
    _redraw_frame(draw, box_d)
    _legend(
        draw, box_d_l[0] + 10, box_d_l[1] + 10,
        [
            (f"+45° fringe (*V* = {vp:.3f})", RED, "solid+dot"),
            (f"−45° anti-fringe (*V* = {vm:.3f})", BLUE, "dashed+sq"),
            (f"Marked which-way sum (*V* = {vk:.3f})", TEAL, "dashed"),
        ],
        font_size=23, pad=8, row_h=31,
    )

    _save_downsampled(img, OUT_DIR / "fig6_waveguides_and_quantum_eraser.png", w_log, h_log)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    print(f"Generated 6 high-DPI publication figures in {OUT_DIR}")


if __name__ == "__main__":
    main()

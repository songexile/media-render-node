"""Hook text overlay: bold white text with a dark outline, in the Instagram safe area.

The text is whatever the user supplied (`hook_text:` / `--hook-text`); this module never writes any itself.
Safe area: nothing in the top ~16% (profile bar) or the bottom ~26% (caption, buttons), and a side margin
(the like/share column sits on the right).
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

TOP_SAFE = 0.16  # fraction of the height kept clear at the top
BOTTOM_SAFE = 0.26  # ... and at the bottom
SIDE_MARGIN = 0.09
FADE_SECONDS = 0.2

BOLD_FONTS = (
    "DejaVuSans-Bold.ttf",
    "LiberationSans-Bold.ttf",
    "Arial Bold.ttf",
    "arialbd.ttf",
    "segoeuib.ttf",
    "Helvetica.ttc",
)


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in BOLD_FONTS:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)  # Pillow's bundled font; always available


def _wrap(draw: ImageDraw.ImageDraw, text: str, font, max_w: int) -> list[str]:
    lines: list[str] = []
    for para in text.splitlines() or [""]:
        cur = ""
        for word in para.split():
            trial = f"{cur} {word}".strip()
            if cur and draw.textlength(trial, font=font) > max_w:
                lines.append(cur)
                cur = word
            else:
                cur = trial
        lines.append(cur)
    return [ln for ln in lines if ln] or [""]


def safe_box(w: int, h: int) -> tuple[int, int, int, int]:
    """(left, top, right, bottom) pixel box where hook text may be placed."""
    m = round(w * SIDE_MARGIN)
    return m, round(h * TOP_SAFE), w - m, round(h * (1 - BOTTOM_SAFE))


BIG_TOP = 0.17  # big style: band starts just under the profile bar
BIG_BOTTOM = 0.33  # ... and stays inside the top third of the frame
BIG_BAND_ALPHA = 170  # 0-255: semi-opaque dark band behind the text


def _big_layer(text: str, w: int, h: int) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """`big` style: larger font (~1.7x), full-width semi-opaque dark band in the top third."""
    m = round(w * SIDE_MARGIN)
    max_w = w - 2 * m
    top, bottom = round(h * BIG_TOP), round(h * BIG_BOTTOM)
    pad = round(h * 0.012)
    scratch = ImageDraw.Draw(Image.new("L", (8, 8)))
    size = max(12, round(h * 0.09))
    while True:
        font = load_font(size)
        lines = _wrap(scratch, text, font, max_w)
        line_h = round(size * 1.15)
        widest = max(scratch.textlength(ln, font=font) for ln in lines)
        if (widest <= max_w and line_h * len(lines) + 2 * pad <= bottom - top) or size <= 12:
            break
        size -= 2
    stroke = max(2, size // 14)
    bh = line_h * len(lines) + 2 * pad
    band = Image.new("RGBA", (w, bh), (0, 0, 0, BIG_BAND_ALPHA))
    txt = Image.new("RGBA", (w, bh), (0, 0, 0, 0))
    d = ImageDraw.Draw(txt)
    for i, ln in enumerate(lines):
        x = (w - d.textlength(ln, font=font)) / 2
        d.text(
            (x, pad + i * line_h),
            ln,
            font=font,
            fill=(255, 255, 255, 255),
            stroke_width=stroke,
            stroke_fill=(0, 0, 0, 230),
        )
    return np.asarray(Image.alpha_composite(band, txt)), (0, top, w, bh)


def text_layer(
    text: str, w: int, h: int, style: str = "normal"
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Render `text` into an RGBA array covering only its bounding box; returns (rgba, (x, y, w, h)).
    style `big` = larger text on a dark band in the top third (readable on busy neon in half a second)."""
    if style == "big":
        return _big_layer(text, w, h)
    left, top, right, bottom = safe_box(w, h)
    max_w, max_h = right - left, bottom - top
    scratch = ImageDraw.Draw(Image.new("L", (8, 8)))
    size = max(12, round(h * 0.052))
    while True:
        font = load_font(size)
        lines = _wrap(scratch, text, font, max_w)
        line_h = round(size * 1.18)
        widest = max(scratch.textlength(ln, font=font) for ln in lines)
        if (widest <= max_w and line_h * len(lines) <= max_h * 0.5) or size <= 12:
            break
        size -= 2
    stroke = max(2, size // 12)
    bw, bh = round(widest) + 2 * stroke + 4, line_h * len(lines) + 2 * stroke + 4
    img = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    for i, ln in enumerate(lines):
        x = (bw - d.textlength(ln, font=font)) / 2
        d.text(
            (x, stroke + 2 + i * line_h),
            ln,
            font=font,
            fill=(255, 255, 255, 255),
            stroke_width=stroke,
            stroke_fill=(0, 0, 0, 230),
        )
    # centred horizontally in the safe box, in the upper-middle of it (well above the bottom UI)
    x0 = left + (max_w - bw) // 2
    y0 = top + round((max_h - bh) * 0.35)
    return np.asarray(img), (x0, y0, bw, bh)


def overlay_alpha(t: float, duration: float) -> float:
    """1 while the text shows, fading out over the last FADE_SECONDS, 0 after `duration`."""
    if t >= duration:
        return 0.0
    return float(min(1.0, (duration - t) / FADE_SECONDS))


def composite(
    frame: np.ndarray, layer: np.ndarray, box: tuple[int, int, int, int], gain: float
) -> np.ndarray:
    """Return a copy of `frame` with the RGBA `layer` blended in at `box` (gain scales the opacity)."""
    x, y, bw, bh = box
    out = frame.copy()
    a = (layer[..., 3:4].astype(np.float32) / 255.0) * gain
    region = out[y : y + bh, x : x + bw].astype(np.float32)
    out[y : y + bh, x : x + bw] = (region * (1 - a) + layer[..., :3].astype(np.float32) * a).astype(np.uint8)
    return out

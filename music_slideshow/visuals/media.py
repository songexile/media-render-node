"""Load images, soft-upscale, lay out into a 9:16 canvas, apply the era photo look.

All resize/crop is done with cv2/PIL (never moviepy). Images are RGB uint8 arrays.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from ..config import IMAGE_EXTS, LookConfig


def list_images(folder: Path) -> list[Path]:
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def load_image(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        im = im.convert("RGB")
        return np.asarray(im)


def soft_resize(img: np.ndarray, w: int, h: int) -> np.ndarray:
    """Resize; upscaling is cubic plus a light blur so small images look soft, not pixelated."""
    ih, iw = img.shape[:2]
    if w > iw or h > ih:
        out = cv2.resize(img, (w, h), interpolation=cv2.INTER_CUBIC)
        k = max(0.0, min(2.0, (max(w / iw, h / ih) - 1) * 0.35))
        if k > 0.1:
            out = cv2.GaussianBlur(out, (0, 0), k)
        return out
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


def cover_crop(img: np.ndarray, w: int, h: int, focus: tuple[float, float] = (0.5, 0.5)) -> np.ndarray:
    """Scale to cover (w, h) then crop around `focus` (fractions)."""
    ih, iw = img.shape[:2]
    scale = max(w / iw, h / ih)
    nw, nh = max(w, round(iw * scale)), max(h, round(ih * scale))
    big = soft_resize(img, nw, nh)
    x0 = int(round((nw - w) * focus[0]))
    y0 = int(round((nh - h) * focus[1]))
    return big[y0 : y0 + h, x0 : x0 + w]


def layout_full(img: np.ndarray, w: int, h: int, focus=(0.5, 0.5)) -> np.ndarray:
    return cover_crop(img, w, h, focus)


def layout_framed(img: np.ndarray, w: int, h: int) -> np.ndarray:
    """Photo kept whole (fit to width) over a blurred, darkened cover-fill of itself (ref #4)."""
    bg = cover_crop(img, max(16, w // 8), max(16, h // 8))
    bg = cv2.GaussianBlur(bg, (0, 0), 3)
    bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_CUBIC)
    bg = (bg.astype(np.float32) * 0.8 + 12).clip(0, 255).astype(np.uint8)
    ih, iw = img.shape[:2]
    scale = w / iw
    fh = max(1, round(ih * scale))
    if fh > h:  # very tall image: fit to height instead
        scale = h / ih
        fh, fw = h, max(1, round(iw * scale))
    else:
        fw = w
    fg = soft_resize(img, fw, fh)
    y0, x0 = (h - fh) // 2, (w - fw) // 2
    bg[y0 : y0 + fh, x0 : x0 + fw] = fg
    return bg


def layout_stretch(img: np.ndarray, w: int, h: int) -> np.ndarray:
    """Scale non-uniformly so the image fills (w, h) exactly."""
    return soft_resize(img, w, h)


def layout(img: np.ndarray, kind: str, w: int, h: int, focus=(0.5, 0.5)) -> np.ndarray:
    if kind == "full":
        return layout_full(img, w, h, focus)
    if kind == "framed":
        return layout_framed(img, w, h)
    if kind == "stretch":
        return layout_stretch(img, w, h)
    raise ValueError(f"unknown layout {kind}")


# ---------------------------------------------------------------- era look


def jpeg_crunch(img: np.ndarray, quality: int) -> np.ndarray:
    ok, buf = cv2.imencode(
        ".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    )
    if not ok:
        raise ValueError("JPEG encode failed")
    decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if decoded is None:
        raise ValueError("JPEG decode failed")
    return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)


def era_look(img: np.ndarray, rng: np.random.Generator, look: LookConfig) -> np.ndarray:
    """Subtle per-image digicam grade, flash blow-out and JPEG crunch (source resolution)."""
    # JPEG crunch first, at source res, so blocks scale up with the image.
    img = jpeg_crunch(img, int(rng.integers(look.jpeg_quality_min, look.jpeg_quality_max + 1)))
    f = img.astype(np.float32) / 255.0

    # S-curve contrast, crushed blacks.
    c = look.contrast
    f = np.clip((f - 0.5) * c + 0.5 - 0.02, 0, 1)

    # Saturation: per-image swing between washed and oversaturated.
    sat = look.saturation + float(rng.uniform(-1, 1)) * look.saturation_jitter
    gray = f.mean(axis=2, keepdims=True)
    f = np.clip(gray + (f - gray) * sat, 0, 1)

    # Colour cast: cyan in shadows / orange in highlights (sodium + blue hour).
    cast = float(rng.uniform(0, 0.05))
    lum = f.mean(axis=2, keepdims=True)
    f[..., 0:1] += cast * (lum - 0.5)  # red up in highlights, down in shadows
    f[..., 2:3] -= cast * (lum - 0.5)
    f = np.clip(f, 0, 1)

    # Flash blow-out: centre-weighted highlight lift with edge falloff.
    if rng.random() < look.flash_prob:
        h, w = f.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx = w * float(rng.uniform(0.35, 0.65))
        cy = h * float(rng.uniform(0.35, 0.65))
        d = np.sqrt(((xx - cx) / w) ** 2 + ((yy - cy) / h) ** 2)
        glow = np.clip(1.0 - d * 1.6, 0, 1)[..., None]
        s = look.flash_strength
        f = f + glow * s * 0.35 * (1 - f)  # lift toward white
        f = f * (1 - (1 - glow) * s * 0.35)  # darken edges
        f = np.clip(f, 0, 1)
    return (f * 255.0 + 0.5).astype(np.uint8)

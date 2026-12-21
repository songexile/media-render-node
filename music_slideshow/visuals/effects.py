"""Camcorder motion + texture, applied per frame to a pre-laid-out canvas.

zoom_effect() is the port of the old 8-bar zoom; the rest makes stills feel
like footage: handheld shake, low-fps stutter, scanline/interlace texture, grain.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..config import LookConfig

MARGIN = 1.0 + 0.12  # canvas is built this much larger than the output frame for camera headroom


@dataclass
class ShotMotion:
    zoom_mode: str  # "in" | "out"
    zoom_amount: float
    shake: float  # fraction of width
    phases: np.ndarray  # 6 random phases for smooth noise
    freqs: np.ndarray
    stutter: bool
    scanlines: bool
    drift: tuple  # slow pan (dx, dy) as fraction of width over the shot


def make_motion(rng: np.random.Generator, look: LookConfig, zoom_section: bool) -> ShotMotion:
    """zoom_section: True in the 'zoom' 8-bar sections (as in the original engine)."""
    mode = str(rng.choice(["in", "out"]))
    phases, freqs = rng.uniform(0, 2 * np.pi, 6), rng.uniform(1.1, 3.3, 6)
    drift = (float(rng.uniform(-1, 1)) * 0.01, float(rng.uniform(-1, 1)) * 0.01)
    stutter = bool(rng.random() < look.stutter_prob)
    scan = bool(rng.random() < look.scanline_prob)
    if look.camcorder:
        amt = look.zoom_amount if zoom_section else look.zoom_amount * 0.3
        return ShotMotion(mode, amt, look.shake, phases, freqs, stutter, scan, drift)
    # No camcorder: no shake, stutter, scanlines or drift. Optional smooth push-in only.
    amt = look.push_in_amount if look.push_in else 0.0
    return ShotMotion("in" if look.push_in else mode, amt, 0.0, phases, freqs, False, False, (0.0, 0.0))


def is_static(look: LookConfig) -> bool:
    """True when no motion or texture is enabled: frames are the laid-out canvas, untouched."""
    return not (look.camcorder or look.push_in)


def zoom_factor(progress: float, mode: str, amount: float) -> float:
    p = progress if mode == "in" else 1.0 - progress
    return 1.0 + p * amount


def camera_frame(
    canvas: np.ndarray, out_w: int, out_h: int, t: float, duration: float, m: ShotMotion
) -> np.ndarray:
    """Crop/transform the oversized canvas to the output frame at time t (seconds in shot)."""
    ch, cw = canvas.shape[:2]
    progress = min(1.0, t / duration) if duration > 0 else 0.0
    z = zoom_factor(progress, m.zoom_mode, m.zoom_amount)
    # smooth handheld noise
    n = np.sin(m.freqs * t * 2 * np.pi * 0.7 + m.phases)
    dx = (n[0] + 0.5 * n[1]) * m.shake * out_w + m.drift[0] * progress * out_w
    dy = (n[2] + 0.5 * n[3]) * m.shake * out_w + m.drift[1] * progress * out_w
    rot = n[4] * 0.25 if m.shake > 0 else 0.0  # degrees
    # scale canvas->output at base (canvas is MARGIN bigger), times zoom
    s = (out_w / cw) * MARGIN * z
    cx, cy = cw / 2 + dx / s, ch / 2 + dy / s
    M = cv2.getRotationMatrix2D((cx, cy), rot, s)
    M[0, 2] += out_w / 2 - cx
    M[1, 2] += out_h / 2 - cy
    return cv2.warpAffine(canvas, M, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def scanlines(frame: np.ndarray, strength: float, frame_idx: int) -> np.ndarray:
    """Light interlace texture: alternate rows darkened (field flips each frame) + slight chroma offset."""
    out = frame.astype(np.float32)
    out[(frame_idx % 2) :: 2] *= 1.0 - strength
    out[:, 1:, 0] = out[:, :-1, 0] * 0.5 + out[:, 1:, 0] * 0.5  # red channel smear by 1px
    return out.clip(0, 255).astype(np.uint8)


def grain(frame: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    if sigma <= 0:
        return frame
    h, w = frame.shape[:2]
    luma = rng.standard_normal((h, w, 1), dtype=np.float32) * sigma
    chroma = rng.standard_normal((h, w, 3), dtype=np.float32) * (sigma * 0.25)
    return (frame.astype(np.float32) + luma + chroma).clip(0, 255).astype(np.uint8)


# ---------------------------------------------------------------- Ken Burns (stills, opt-in)

KB_ZOOM = 0.08  # 1.00 -> 1.08 over the shot
KB_PAN = 0.5  # share of the available slack (the extra zoom leaves) used by the pan


@dataclass(frozen=True)
class KenBurns:
    zoom_in: bool
    dx: float  # pan direction in -1..1 (x), -1..1 (y)
    dy: float


def kenburns_params(seed: int) -> KenBurns:
    """Deterministic from the shot seed: push in or pull out, plus a gentle pan direction (8 compass dirs)."""
    rng = np.random.default_rng([seed, 31337])
    ang = float(rng.integers(0, 8)) * np.pi / 4
    return KenBurns(bool(rng.random() < 0.7), float(np.cos(ang)), float(np.sin(ang)))


def kenburns_frame(canvas: np.ndarray, t: float, duration: float, kb: KenBurns) -> np.ndarray:
    """Window of the exact-size canvas: zoom 1.00 -> 1.08 (or reverse) while drifting along the pan direction.
    One cubic warp per frame at float sub-pixel positions: smooth, no jitter; the view never leaves the
    canvas (no border artefacts) because the pan stays inside the slack the zoom creates."""
    h, w = canvas.shape[:2]
    p = min(1.0, max(0.0, t / duration)) if duration > 0 else 0.0
    q = p if kb.zoom_in else 1.0 - p
    p = p * p * (3 - 2 * p)  # ease in/out
    q = q * q * (3 - 2 * q)
    z = 1.0 + KB_ZOOM * q
    slack_x, slack_y = w * (1 - 1 / z) / 2, h * (1 - 1 / z) / 2
    # pan offset runs from -dir to +dir over the shot, scaled by the slack at the *largest* zoom so it is
    # always inside the window at every moment
    off = (2 * p - 1) * KB_PAN
    cx = w / 2 + kb.dx * off * min(slack_x, w * KB_ZOOM / 2)
    cy = h / 2 + kb.dy * off * min(slack_y, h * KB_ZOOM / 2)
    cx = float(np.clip(cx, w / (2 * z), w - w / (2 * z)))
    cy = float(np.clip(cy, h / (2 * z), h - h / (2 * z)))
    M = np.array([[z, 0.0, w / 2 - z * cx], [0.0, z, h / 2 - z * cy]], dtype=np.float64)
    return cv2.warpAffine(canvas, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

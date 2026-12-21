"""Preview sheet + cover frames for a batch of finished reels.

* `preview_sheet.jpg`: one contact sheet with the FIRST FRAME of every reel in the batch (labelled).
* `<reel>_cover.jpg` beside each mp4: the best on-style frame, chosen by this rule (no CLIP, CPU-cheap):
  sample the video every 0.5 s starting at 0.5 s (so never the opener's first frame), score each sample
  `0.6 * sharpness + 0.25 * exposure + 0.15 * neon taste`, take the best (ties: earliest).
    sharpness = variance of the Laplacian, scaled 0-1 across the samples of that video;
    exposure  = 1 for a mid-tone frame, falling to 0 for black / blown-out frames;
    neon taste = the style's `opener.rank.neon` weight x the cliplib neon heuristic (0 for styles without it).
  If the reel has hook text, the cover shows it: a frame inside the text window already has it, any other
  frame gets the same `visuals.text` overlay composited on top. Hook text is only the caller's text.
"""

from __future__ import annotations

import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import cliplib as CLB
from .config import HOOK_TEXT_SECONDS, OpenerRules
from .visuals import text as T

SHEET_NAME = "preview_sheet.jpg"
THUMB = (216, 384)
LABEL_H = 22
PAD = 10
MAX_COLS = 4
BG = (24, 24, 28)
SAMPLE_STEP = 0.5
MAX_SAMPLES = 40
W_SHARP, W_EXPOSURE, W_TASTE = 0.6, 0.25, 0.15


@dataclass
class Reel:
    video: Path
    label: str = ""
    hook_text: str = ""  # only ever the user's text
    text_style: str = "normal"
    text_mode: str = "intro"
    rules: OpenerRules | None = None
    skip: float = 0.0  # seconds of title card at the head: the sheet / cover look at the body after it


def _ffmpeg() -> str:
    from .render import ffmpeg_exe

    return ffmpeg_exe()


def _seek(skip: float) -> list[str]:
    return ["-ss", f"{skip:.4f}"] if skip > 0 else []


def first_frame(video: Path, out: Path, skip: float = 0.0) -> bool:
    r = subprocess.run(
        [
            _ffmpeg(),
            "-v",
            "error",
            "-y",
            *_seek(skip),
            "-i",
            str(video),
            "-frames:v",
            "1",
            "-q:v",
            "2",
            str(out),
        ],
        capture_output=True,
        timeout=120,
    )
    return r.returncode == 0 and out.exists()


def sheet_layout(n: int) -> tuple[int, int, int, int]:
    """(cols, rows, width, height) of the contact sheet for n reels."""
    cols = max(1, min(n, MAX_COLS))
    rows = -(-n // cols)
    w = PAD + cols * (THUMB[0] + PAD)
    h = PAD + rows * (THUMB[1] + LABEL_H + PAD)
    return cols, rows, w, h


def thumb_origin(i: int, cols: int) -> tuple[int, int]:
    r, c = divmod(i, cols)
    return PAD + c * (THUMB[0] + PAD), PAD + r * (THUMB[1] + LABEL_H + PAD)


def contact_sheet(reels: Sequence[Reel], out: Path) -> Path | None:
    """First frame of every reel on one image. Reels whose frame cannot be read leave an empty cell."""
    if not reels:
        return None
    cols, _, w, h = sheet_layout(len(reels))
    sheet = Image.new("RGB", (w, h), BG)
    draw = ImageDraw.Draw(sheet)
    with tempfile.TemporaryDirectory(prefix="sheet-") as tmp:
        for i, reel in enumerate(reels):
            x, y = thumb_origin(i, cols)
            f = Path(tmp) / f"f{i}.jpg"
            if first_frame(reel.video, f, reel.skip):
                im = Image.open(f).convert("RGB")
                im.thumbnail(THUMB)
                sheet.paste(im, (x + (THUMB[0] - im.width) // 2, y + (THUMB[1] - im.height) // 2))
            draw.text((x, y + THUMB[1] + 4), (reel.label or reel.video.stem)[:34], fill=(220, 220, 220))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=90)
    return out


def sample_frames(video: Path, tmp: Path, skip: float = 0.0) -> list[tuple[float, Path]]:
    """(time, jpg) every SAMPLE_STEP s from SAMPLE_STEP on (frame 0 is the opener's own first frame). `skip`
    = title card seconds: times are then counted from the body start (the card is never a cover)."""
    r = subprocess.run(
        [_ffmpeg(), "-v", "error", "-y", *_seek(skip), "-i", str(video), "-vf", f"fps={1 / SAMPLE_STEP:g}"]
        + ["-frames:v", str(MAX_SAMPLES), "-q:v", "2", str(tmp / "s%03d.jpg")],
        capture_output=True,
        timeout=300,
    )
    files = sorted(tmp.glob("s*.jpg")) if r.returncode == 0 else []
    # fps=2 emits frames at t = 0, 0.5, 1.0 ...; index k is at k * SAMPLE_STEP
    return [(k * SAMPLE_STEP, f) for k, f in enumerate(files) if k > 0] or [(0.0, f) for f in files[:1]]


def _sharpness(img: Image.Image) -> float:
    import cv2

    g = np.asarray(img.convert("L").resize((270, 480)), np.uint8)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def _exposure(img: Image.Image) -> float:
    m = float(np.asarray(img.convert("L").resize((64, 64)), np.float32).mean()) / 255.0
    return float(max(0.0, 1.0 - abs(m - 0.5) / 0.5))


def score_frames(frames: Sequence[Path], rules: OpenerRules | None) -> list[float]:
    imgs = [Image.open(f).convert("RGB") for f in frames]
    sharp = np.array([_sharpness(i) for i in imgs])
    sharp = sharp / sharp.max() if sharp.max() > 0 else sharp
    neon_w = float((rules.rank.get("neon", 0.0)) if rules else 0.0)
    out = []
    for k, im in enumerate(imgs):
        taste = min(1.0, neon_w * CLB.neon_heuristic(im)) if neon_w else 0.0
        out.append(W_SHARP * sharp[k] + W_EXPOSURE * _exposure(im) + W_TASTE * taste)
    return out


def text_window(reel: Reel, duration: float) -> float:
    """Seconds (from 0) during which the render shows full-strength hook text."""
    if not reel.hook_text:
        return 0.0
    shown = duration if reel.text_mode == "full" else min(HOOK_TEXT_SECONDS, duration)
    return max(0.0, shown - T.FADE_SECONDS)


def make_cover(reel: Reel, out: Path, duration: float | None = None) -> Path | None:
    with tempfile.TemporaryDirectory(prefix="cover-") as t:
        tmp = Path(t)
        samples = sample_frames(reel.video, tmp, reel.skip)
        if not samples:
            return None
        scores = score_frames([f for _, f in samples], reel.rules)
        best = max(range(len(samples)), key=lambda k: (round(scores[k], 6), -k))
        when, src = samples[best]
        img = Image.open(src).convert("RGB")
        body = (duration - reel.skip) if duration else None
        if reel.hook_text and when >= text_window(reel, body if body else 1e9) - 1e-9:
            layer, box = T.text_layer(reel.hook_text, img.width, img.height, reel.text_style)
            img = Image.fromarray(T.composite(np.asarray(img), layer, box, 1.0))
        out.parent.mkdir(parents=True, exist_ok=True)
        img.save(out, quality=92)
    return out


def cover_path(video: Path) -> Path:
    return video.with_name(video.stem + "_cover.jpg")


def write_previews(reels: Sequence[Reel], sheet_dir: Path, log=print) -> dict:
    """Sheet for the whole batch in `sheet_dir` + a cover beside every reel. Never raises for one bad reel."""
    done = [r for r in reels if r.video.is_file()]
    res: dict = {"sheet": None, "covers": {}}
    if not done:
        return res
    try:
        sheet = contact_sheet(done, Path(sheet_dir) / SHEET_NAME)
        res["sheet"] = str(sheet) if sheet else None
    except Exception as e:
        log(f"WARNING: preview sheet failed: {type(e).__name__}: {e}")
    for r in done:
        try:
            dur = _duration(r.video)
            c = make_cover(r, cover_path(r.video), dur)
            if c:
                res["covers"][str(r.video)] = str(c)
        except Exception as e:
            log(f"WARNING: cover for {r.video.name} failed: {type(e).__name__}: {e}")
    return res


def _duration(video: Path) -> float | None:
    from . import clips as CL

    info = CL.probe_clip(video)
    return info.duration if info else None

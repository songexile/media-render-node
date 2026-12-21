"""Opt-in title card at the start of a reel (`--title-card TEXT`), MC-26.

Style `wmm2007`: the Windows (XP) Movie Maker "Two-Line Title, Fly Out" preset, measured from the card at
3:02 of https://youtu.be/zmQ3RiydX84 (see out/title_card/SPEC.md on render-node). Solid #0F4180, white
Liberation Sans Regular (Arial metrics, bundled in `music_slideshow/fonts/`, SIL OFL 1.1) with a soft
drop shadow; 2 empty frames, a 0.70 s linear fade in place, a hold, then line 1 flies out to the right
(linear, opaque, clipped by the frame edge) and line 2 follows 0.27 s later; blue tail, hard cut.
No zoom, no Ken Burns, no shake, no stroke / glow.

The text is ALWAYS the user's own words: nothing here invents, completes or defaults it.

Pure helpers (timing, layout, beat snap) + `card_frames`, which yields RGB uint8 frames for the encoder
pipe in `render.render_plan`. `lofi` light / heavy render the typography at a 360p-like 9:16 size,
encode that with a coarse MPEG-4 part 2 pass (macroblocks, 4:2:0 chroma bleed), decode it and upscale it
bilinearly (soft, like 360p YouTube). Applied to the card frames only, never to the slideshow body.
"""

from __future__ import annotations

import math
import subprocess
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .config import TITLE_DURATION, TITLE_MIN, TitleCardConfig

# --- measured from the 3:02 reference (540x360, 30 fps) ------------------------------------------
REF_W, REF_H = 540, 360
BG = (15, 65, 128)  # #0F4180, solid, no gradient
FG = (255, 255, 255)
REF_TITLE_SIZE = 61  # px at 540 wide
REF_SUB_SIZE = 35
REF_L1_CY = 183.5  # visual centre of line 1 (of 360)
REF_L2_CY = 235.0
MAX_LINE_FRAC = 0.86  # a wider line shrinks until it fits
MIN_FONT = 8
SHADOW_OPACITY = 0.40
SHADOW_OFFSET_REF = (2, 1)  # px at 540 wide, down-right
SHADOW_BLUR_REF = 1.5
FLY_PX_PER_SEC_AT_REF = 600.0  # 20 px / frame at 30 fps at 4 s; scaled by width, and by 4/duration below 4 s

# clock at the reference 4.00 s
REF_DURATION = TITLE_DURATION
FADE_START = 0.07  # 2 empty frames
FADE_IN = 0.70
HOLD_END = 2.67  # line 1 starts flying
FLY_L2_DELAY = 0.27
L2_FLY_END = 3.77  # line 2 gone; blue tail to 4.00

BUNDLED_FONT = Path(__file__).resolve().parent / "fonts" / "LiberationSans-Regular.ttf"
SYSTEM_FONT = Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf")


@dataclass(frozen=True)
class LoFi:
    """Intermediate size (width; height follows the output aspect) + MPEG-4 part 2 quantiser."""

    width: int
    qscale: int


# same settings for every card length (only the clock changes): a 2 s and a 4 s card look alike
LOFI: dict[str, LoFi | None] = {"none": None, "light": LoFi(480, 9), "heavy": LoFi(360, 22)}
LOFI_GOP = 30


def font_path() -> Path:
    """The bundled Liberation Sans Regular; the system copy only if the bundled file is missing. Never
    downloads anything."""
    for p in (BUNDLED_FONT, SYSTEM_FONT):
        if p.is_file():
            return p
    raise FileNotFoundError(f"Liberation Sans Regular not found (expected {BUNDLED_FONT})")


@lru_cache(maxsize=64)
def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size=size)


# ------------------------------------------------------------------------------------ timing


@dataclass(frozen=True)
class CardTiming:
    duration: float
    fade_start: float
    fade_in: float
    fly1_start: float  # = hold end
    fly2_start: float
    fly2_end: float  # nominal end of line 2's flight (the reference measurement), then the blue tail

    @property
    def tail(self) -> float:
        return self.duration - self.fly2_end


def card_timing(duration: float) -> CardTiming:
    """<= 4 s: every clock time (empty frames, fade, hold, fly starts, stagger, tail) scales by duration / 4.
    > 4 s: the 4 s fade / fly clock is kept and the hold gets longer.
    Below 4 s, fly speed is also scaled by 4/duration so both lines fully exit before the blue tail."""
    if duration < TITLE_MIN - 1e-9:
        raise ValueError(f"title card must be at least {TITLE_MIN:g} s (got {duration:g})")
    if duration <= REF_DURATION:
        f = duration / REF_DURATION
        return CardTiming(
            duration, FADE_START * f, FADE_IN * f, HOLD_END * f, (HOLD_END + FLY_L2_DELAY) * f, L2_FLY_END * f
        )
    extra = duration - REF_DURATION
    return CardTiming(
        duration,
        FADE_START,
        FADE_IN,
        HOLD_END + extra,
        HOLD_END + FLY_L2_DELAY + extra,
        L2_FLY_END + extra,
    )


def line_alpha(t: float, tm: CardTiming) -> float:
    """Linear fade in (both lines together, already in place); opaque afterwards, also while flying."""
    if t < tm.fade_start:
        return 0.0
    if t < tm.fade_start + tm.fade_in:
        return (t - tm.fade_start) / tm.fade_in
    return 1.0


def fly_speed(width: int, duration: float = REF_DURATION) -> float:
    """Pixels per second: 600 at 540-wide for a 4 s card, times width/540. Below 4 s, also times 4/duration
    so both lines cover the same distance as the reference card and fully exit before the blue tail."""
    scale = (REF_DURATION / duration) if duration < REF_DURATION - 1e-12 else 1.0
    return FLY_PX_PER_SEC_AT_REF * (width / REF_W) * scale


def fly_offset(t: float, fly_start: float, width: int, duration: float = REF_DURATION) -> float:
    """Pixels to the right at time t: linear, no easing. `duration` only changes the speed below 4 s."""
    return 0.0 if t <= fly_start else fly_speed(width, duration) * (t - fly_start)


# ------------------------------------------------------------------------------------ beat snap


def snap_to_beats(
    duration: float, bpm: float | None, *, max_shift_beats: float = 0.5, floor: float = TITLE_MIN
) -> tuple[float, int | None]:
    """(seconds, beats): `duration` moved to the nearest whole number of beats (4.00 s at 136 BPM -> 9 beats
    = 3.971 s). Never snaps down through `floor` (takes one beat more instead); a shift larger than
    `max_shift_beats` (only possible after that) or no usable BPM = unchanged, beats None."""
    if not bpm or bpm <= 0 or not math.isfinite(bpm):
        return duration, None
    beat = 60.0 / bpm
    n = max(1, round(duration / beat))
    if n * beat < floor - 1e-9:
        n = math.ceil((floor - 1e-9) / beat)
    snapped = n * beat
    if abs(snapped - duration) > max_shift_beats * beat + 1e-9:
        return duration, None
    return round(snapped, 6), n


def resolve_duration(card: TitleCardConfig, bpm: float | None, grid_ok: bool) -> tuple[float, int | None]:
    """Card seconds actually used + whole beats (None = not snapped). `card.snap` None = auto: snap when a
    beat grid is in use (`grid_ok`); True = snap whenever a BPM is known; False = never."""
    want = grid_ok if card.snap is None else card.snap
    if not want:
        return card.duration, None
    return snap_to_beats(card.duration, bpm)


# ------------------------------------------------------------------------------------ layout


def split_lines(text: str, sub: str = "") -> tuple[str, str]:
    """(line 1, line 2). `sub` is line 2; without it a newline in `text` makes line 2. Only the user's own
    words are rearranged (whitespace trimmed), never changed."""
    parts = [p.strip() for p in text.replace("\r\n", "\n").split("\n") if p.strip()]
    if sub.strip():
        return " ".join(parts), sub.strip()
    if len(parts) <= 1:
        return (parts[0] if parts else ""), ""
    return parts[0], " ".join(parts[1:])


def _text_width(text: str, path: str, size: int) -> int:
    x0, _, x1, _ = ImageDraw.Draw(Image.new("L", (4, 4))).textbbox((0, 0), text, font=_font(path, size))
    return int(x1 - x0)


def fit_font_size(text: str, size: int, max_width: int, path: str) -> int:
    """The designed size if the line fits in `max_width`, else the largest smaller size that does (>= 8)."""
    while size > MIN_FONT and _text_width(text, path, size) > max_width:
        size -= 1
    return max(MIN_FONT, size)


@dataclass(frozen=True)
class CardLayout:
    width: int
    height: int
    scale: float  # width / 540: typography scales by WIDTH (the 3:2 card is never stretched)
    line1: str
    line2: str
    size1: int
    size2: int
    cx: float
    cy1: float
    cy2: float


def card_layout(width: int, height: int, line1: str, line2: str, path: str | None = None) -> CardLayout:
    """Line 1 at the reference's place relative to the vertical centre (3.5 px below it at 360 high),
    line 2 the reference gap below; extra blue above and below on a 9:16 frame."""
    fp = str(path or font_path())
    scale = width / REF_W
    cy1 = height / 2 + (REF_L1_CY - REF_H / 2) * scale
    cy2 = cy1 + (REF_L2_CY - REF_L1_CY) * scale
    max_w = int(width * MAX_LINE_FRAC)
    s1 = fit_font_size(line1, max(MIN_FONT, round(REF_TITLE_SIZE * scale)), max_w, fp) if line1 else 0
    s2 = fit_font_size(line2, max(MIN_FONT, round(REF_SUB_SIZE * scale)), max_w, fp) if line2 else 0
    return CardLayout(width, height, scale, line1, line2, s1, s2, width / 2, cy1, cy2)


@dataclass
class _Line:
    glyph: np.ndarray  # (h, w) float32 0..1
    shadow: np.ndarray  # (h, w) float32 0..SHADOW_OPACITY
    x: int  # layer top-left at fly offset 0
    y: int
    fly_start: float


def _line_layer(text: str, size: int, path: str, cx: float, cy: float, scale: float, fly: float) -> _Line:
    font = _font(path, size)
    x0, y0, x1, y1 = ImageDraw.Draw(Image.new("L", (4, 4))).textbbox((0, 0), text, font=font)
    tw, th = x1 - x0, y1 - y0
    pad = int(8 * scale) + int(math.ceil(SHADOW_BLUR_REF * scale)) + 4
    lw, lh = int(tw + 2 * pad), int(th + 2 * pad)
    glyph = Image.new("L", (lw, lh), 0)
    ImageDraw.Draw(glyph).text((pad - x0, pad - y0), text, font=font, fill=255)
    shadow = Image.new("L", (lw, lh), 0)
    sox, soy = round(SHADOW_OFFSET_REF[0] * scale), round(SHADOW_OFFSET_REF[1] * scale)
    ImageDraw.Draw(shadow).text((pad - x0 + sox, pad - y0 + soy), text, font=font, fill=255)
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=max(0.01, SHADOW_BLUR_REF * scale)))
    return _Line(
        np.asarray(glyph, np.float32) / 255.0,
        np.asarray(shadow, np.float32) / 255.0 * SHADOW_OPACITY,
        int(round(cx - (pad + tw / 2))),
        int(round(cy - (pad + th / 2))),
        fly,
    )


class CardRenderer:
    """Frames of one card at one size. Line layers (glyph + blurred shadow) are drawn once; each frame
    only composites them with the current alpha and fly offset."""

    def __init__(
        self, line1: str, line2: str, width: int, height: int, duration: float, path: str | None = None
    ):
        fp = str(path or font_path())
        self.w, self.h = width, height
        self.timing = card_timing(duration)
        self.layout = card_layout(width, height, line1, line2, fp)
        lay, tm = self.layout, self.timing
        self.lines: list[_Line] = []
        if lay.line1:
            self.lines.append(
                _line_layer(lay.line1, lay.size1, fp, lay.cx, lay.cy1, lay.scale, tm.fly1_start)
            )
        if lay.line2:
            self.lines.append(
                _line_layer(lay.line2, lay.size2, fp, lay.cx, lay.cy2, lay.scale, tm.fly2_start)
            )
        self.bg = np.empty((height, width, 3), np.uint8)
        self.bg[:] = BG

    def frame(self, t: float) -> np.ndarray:
        out = self.bg.copy()
        a = line_alpha(t, self.timing)
        if a <= 0:
            return out
        for ln in self.lines:
            x = ln.x + int(round(fly_offset(t, ln.fly_start, self.w, self.timing.duration)))
            lh, lw = ln.glyph.shape
            ax0, ay0 = max(0, x), max(0, ln.y)
            ax1, ay1 = min(self.w, x + lw), min(self.h, ln.y + lh)
            if ax1 <= ax0 or ay1 <= ay0:
                continue  # flown out of the frame
            sl = (slice(ay0 - ln.y, ay1 - ln.y), slice(ax0 - x, ax1 - x))
            sa = ln.shadow[sl][..., None] * np.float32(a)
            ga = ln.glyph[sl][..., None] * np.float32(a)
            reg = out[ay0:ay1, ax0:ax1].astype(np.float32) * (1.0 - sa)  # black shadow
            reg = reg * (1.0 - ga) + np.float32(255.0) * ga  # white text
            out[ay0:ay1, ax0:ax1] = np.clip(reg + 0.5, 0, 255).astype(np.uint8)
        return out


# ------------------------------------------------------------------------------------ frames


def n_frames(duration: float, fps: int) -> int:
    """Card frames on the output timeline (the body's first shot starts on the next one)."""
    return int(math.floor(duration * fps + 0.5 + 1e-9))


def lofi_size(level: str, width: int, height: int) -> tuple[int, int] | None:
    """Intermediate (w, h) of a lo-fi level, both even (yuv420p), same aspect as the output; None = none.
    1080x1920: light 480x854, heavy 360x640."""
    lf = LOFI[level]
    if lf is None:
        return None
    lw = lf.width - lf.width % 2
    lh = 2 * round(lf.width * height / width / 2)
    return lw, max(2, lh)


def card_frames(
    card: TitleCardConfig, duration: float, width: int, height: int, fps: int, path: str | None = None
) -> Iterator[np.ndarray]:
    """Exactly `n_frames(duration, fps)` RGB uint8 (height, width, 3) frames of the card."""
    n = n_frames(duration, fps)
    line1, line2 = split_lines(card.text, card.sub)
    size = lofi_size(card.lofi, width, height)
    if size is None:
        r = CardRenderer(line1, line2, width, height, duration, path)
        for i in range(n):
            yield r.frame(i / fps)
        return
    lf = LOFI[card.lofi]
    assert lf is not None
    yield from _lofi_frames(CardRenderer(line1, line2, *size, duration, path), n, width, height, fps, lf)


def lofi_commands(
    tmp: Path, src: tuple[int, int], dst: tuple[int, int], fps: int, n: int, lf: LoFi
) -> tuple[list[str], list[str]]:
    """(encode, decode) ffmpeg commands: rgb24 pipe at the small size -> coarse MPEG-4 part 2 (4:2:0) ->
    decoded and upscaled bilinearly (soft, not lanczos) to the output size, rgb24 on stdout."""
    from .render import ffmpeg_exe

    exe = ffmpeg_exe()
    enc = [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24"]
    enc += ["-s", f"{src[0]}x{src[1]}", "-r", str(fps), "-i", "-", "-c:v", "mpeg4", "-q:v", str(lf.qscale)]
    enc += ["-g", str(LOFI_GOP), "-bf", "0", "-pix_fmt", "yuv420p", "-an", str(tmp)]
    dec = [exe, "-loglevel", "error", "-i", str(tmp), "-vf", f"scale={dst[0]}:{dst[1]}:flags=bilinear"]
    dec += ["-frames:v", str(n), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    return enc, dec


def _lofi_frames(r: CardRenderer, n: int, w: int, h: int, fps: int, lf: LoFi) -> Iterator[np.ndarray]:
    with tempfile.TemporaryDirectory(prefix="titlecard-") as td:
        tmp = Path(td) / "card.mp4"
        enc, dec = lofi_commands(tmp, (r.w, r.h), (w, h), fps, n, lf)
        proc = subprocess.Popen(enc, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None and proc.stderr is not None
        try:
            for i in range(n):
                proc.stdin.write(r.frame(i / fps).tobytes())
            proc.stdin.close()
            err = proc.stderr.read().decode(errors="replace")
            if proc.wait() != 0:
                raise RuntimeError(f"title card lo-fi encode failed: {err}")
        finally:
            if proc.poll() is None:
                proc.kill()
        dp = subprocess.Popen(dec, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        assert dp.stdout is not None
        size = w * h * 3
        last: np.ndarray | None = None
        got = 0
        try:
            while got < n:
                buf = dp.stdout.read(size)
                if len(buf) < size:
                    break
                last = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
                got += 1
                yield last
        finally:
            dp.stdout.close()
            if dp.poll() is None:
                dp.kill()
            dp.wait()
        if last is None:
            raise RuntimeError("title card lo-fi decode produced no frames")
        for _ in range(n - got):  # a short decode repeats the last (blue) frame: the length never changes
            yield last


def describe(card: TitleCardConfig, duration: float, beats: int | None) -> dict:
    """Title-card fields for --json / manifests / dry runs (text = the user's own words)."""
    return {
        "title_card": card.text,
        "title_sub": card.sub,
        "title_style": card.style,
        "title_duration": round(duration, 4),
        "title_duration_requested": card.duration,
        "title_beats": beats,
        "title_snap": card.snap if card.snap is not None else "auto",
        "title_lofi": card.lofi,
    }

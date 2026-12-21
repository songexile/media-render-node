"""cut times -> timeline (plan) -> frames -> ffmpeg (video + audio segment) -> MP4.

Frames are generated with numpy/cv2 and piped to ffmpeg; moviepy is not needed for
rendering. Everything random derives from the variant seed: same YAML + seed =
identical plan and identical frames.
"""

from __future__ import annotations

import datetime as _dt
import math
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import soundfile as sf

from . import cliplib as CLB
from . import clips as CL
from . import hook as HK
from . import loudness as LN
from . import title_card as TC
from .audio import beats as B
from .config import HOOK_TEXT_SECONDS, PRESETS, ConfigError, ProjectConfig
from .visuals import effects as E
from .visuals import media as M
from .visuals import text as T

FLASH_GUARD_SHOTS = 2  # flash opener: the first body shots after the burst never show the hero
LOOP_FADE = 0.15  # seconds: audio tail crossfade into the pre-roll (+ picture dissolve with loop_seam hero)


def cut_frame(t: float, fps: int) -> int:
    """Output frame on which a cut at t seconds appears: the NEAREST frame (|error| <= half a frame).
    The old ceil put every cut 0-33 ms after its beat; nearest halves the worst case and centres it."""
    return int(math.floor(t * fps + 0.5 + 1e-9))


@dataclass
class Shot:
    start: float  # seconds from clip start
    end: float
    image: Path
    layout: str
    seed: int
    zoom_section: bool
    first: bool = False  # shot 1 (hook.push_in_first applies to it only)
    clip: Path | None = None  # video clip instead of `image` (muted, trimmed to this shot)
    clip_in: float = 0.0  # in-point (s) inside the clip
    clip_len: float = 0.0  # full length of the source clip (s); shorter than the shot = loops
    ambient: bool = False  # the ambient intro shot: its own audio is used (see Plan.intro)


@dataclass
class Plan:
    track: str
    bpm: float
    bpm_source: str
    seed: int
    start: float
    length: float
    layout: str
    shots: list[Shot] = field(default_factory=list)
    loop: bool = False  # whole bars + continuous audio wrap (see seam)
    intro: float = 0.0  # ambient intro seconds actually used; `length` is then intro + song section
    seam: str = "cut"  # loop picture seam: cut (last shot ends on the bar line, no dissolve) | hero
    # opt-in title card BEFORE the shots (`cfg.title_card`): seconds actually used (after the beat snap),
    # 0 = no card. Shots and `length` stay relative to the body; the output is `title + length` long, the
    # song plays from `start` at output t = 0 (under the card) and shot 1 starts at output t = `title`.
    title: float = 0.0
    title_beats: int | None = None
    # MC-27 split format: a second plan rendered into the BOTTOM half (this plan = the top half), each half
    # stretch-fit into its own w x ~h/2 box, `divider` px of black between them. Same length / audio.
    bottom: Plan | None = None
    divider: int = 0

    @property
    def total(self) -> float:
        """Output seconds: title card + body."""
        return self.title + self.length

    def cut_list(self) -> list[float]:
        """Shot starts on the OUTPUT timeline (after the title card, if any)."""
        return [s.start + self.title for s in self.shots]

    def image_order(self) -> list[str]:
        return [s.image.name for s in self.shots]


def pick_images(images: Sequence[Path], n: int, rng: np.random.Generator) -> list[Path]:
    """n images in seeded shuffled order, cycling without back-to-back repeats."""
    if not images:
        raise ValueError("no images to render from")
    pool = list(images)
    out: list[Path] = []
    while len(out) < n:
        order = [pool[i] for i in rng.permutation(len(pool))]
        if out and len(pool) > 1 and order[0] == out[-1]:
            order[0], order[-1] = order[-1], order[0]
        out.extend(order)
    return out[:n]


def build_plan(
    cfg: ProjectConfig,
    analysis: B.Analysis,
    images: Sequence[Path],
    seed: int,
    layout: str | None = None,
    scores: Mapping[Path, float] | None = None,
    clips: Sequence[CL.ClipInfo] | None = None,
    align_body: bool = False,
    cuts: Sequence[float] | None = None,
) -> Plan:
    """`align_body`: with the flash opener, the shots after the opener prefix (from the first beat cut on)
    take the image and framing seed of the plain plan at the same time, so a flash render and a plain /
    clip-opener render of the same seed show the same body (used by `render-ab`).
    `cuts`: an explicit segment-relative cut list (starts with 0.0, all < length) instead of
    `hook.cuts_for` (the `variants` command's half / double / drop-switch / onset / phrase modes)."""
    rng = np.random.default_rng(seed)
    cuts = list(cuts) if cuts is not None else HK.cuts_for(cfg, analysis)
    if layout is None:
        if cfg.fit == "stretch":
            layout = "stretch"
        elif cfg.fit == "crop":
            layout = "full"
        else:  # blur: alternates across variants
            layout = str(cfg.layouts[seed % len(cfg.layouts)])
    if cfg.hook.best_first and len(cuts) > 0:
        # shot 1 = best image of the pool; the rest shuffle with the seed (best image not repeated)
        best = HK.best_image(images, scores)
        rest = [p for p in images if p != best] or [best]
        chosen = [best, *pick_images(rest, len(cuts) - 1, rng)] if len(cuts) > 1 else [best]
    else:
        chosen = pick_images(images, len(cuts), rng)
    fp = HK.flash_plan(cfg, analysis)
    n_burst = 0
    if fp is not None and len(chosen) > fp[1] + 2:
        # flash opener: hero (one beat, like every other still) | burst of different stills | normal shots.
        # The hero never comes back after the burst. Stills only (see HK.flash_burst_media for where clips
        # could be mixed in later).
        n_burst = fp[1]
        hero = chosen[0]
        others = [p for p in images if p != hero] or [hero]
        order = [others[i] for i in rng.permutation(len(others))]
        burst = HK.flash_burst_media([order[i % len(order)] for i in range(n_burst)], n_burst)
        chosen = [hero, *burst, *chosen[n_burst + 1 :]]
        for j in range(n_burst + 1, min(n_burst + 1 + FLASH_GUARD_SHOTS, len(chosen))):
            # the first body shots never re-show the hero (no "hero return") or repeat their neighbour
            near = {hero, chosen[j - 1], *(chosen[j + 1 : j + 2])}
            if chosen[j] in near:
                chosen[j] = next((p for p in others if p not in near), chosen[j])
    hero_seam = cfg.loop and cfg.loop_seam == "hero"
    if hero_seam and len(chosen) >= 3:
        # seamless loop: the last shot IS the hero (shot 1), so the replay starts on the frame it ends on
        if chosen[-2] == chosen[0]:  # no back-to-back repeat before the closing hero
            chosen[-2], chosen[-3] = chosen[-3], chosen[-2]
        chosen[-1] = chosen[0]
    elif cfg.loop and len(chosen) >= 3 and chosen[-1] == chosen[0]:
        # cut seam: the replay is a hard cut on the bar line, so the last image must differ from the first
        alt = next((p for p in images if p not in (chosen[0], chosen[-2])), None)
        if alt is not None:
            chosen[-1] = alt
    bar = B.bar_seconds(analysis.bpm) * 8  # 8 bars, using the *resolved* bpm
    ends = cuts[1:] + [cfg.length]
    shots: list[Shot] = []
    for _i, (a, b, img) in enumerate(zip(cuts, ends, chosen, strict=False)):
        abs_t = cfg.start + a
        seed_i = int(rng.integers(0, 2**31 - 1))
        if hero_seam and _i > 0 and _i == len(chosen) - 1 and img == chosen[0] and len(chosen) >= 3:
            seed_i = shots[0].seed  # closing hero is treated exactly like shot 1 (same framing and look)
        shots.append(Shot(a, b, img, layout, seed_i, zoom_section=int(abs_t // bar) % 2 == 0, first=_i == 0))
    if align_body and n_burst:
        plain_cfg = replace(cfg, hook=replace(cfg.hook, flash_intro=False), ambient_intro=0.0)
        plain = build_plan(plain_cfg, analysis, images, seed, layout, scores, None)
        by_start = {round(s.start, 3): s for s in plain.shots}
        closing = len(shots) - 1 if (hero_seam and len(chosen) >= 3) else -1
        for j in range(n_burst + 1, len(shots)):
            twin = by_start.get(round(shots[j].start, 3))
            if twin is None or j == closing:
                continue
            if j <= n_burst + FLASH_GUARD_SHOTS and twin.image in (shots[0].image, shots[j - 1].image):
                continue  # never re-show the hero (or repeat the previous still) right after the burst
            shots[j].image, shots[j].seed = twin.image, twin.seed
    intro = 0.0
    if cfg.ambient_intro > 0:
        src = ambient_clip(clips or [], cfg.ambient_intro)
        intro = round(min(cfg.ambient_intro, src.duration), 3)
        if clips:
            assign_clips(shots, cfg, clips, seed, n_burst, ambient=(src.path, intro))
        for s in shots:  # song section sits after the intro on the output timeline
            s.start, s.end = s.start + intro, s.end + intro
        shots.insert(
            0,
            Shot(0.0, intro, src.path, layout, 0, False, clip=src.path, clip_len=src.duration, ambient=True),
        )
    elif clips:
        assign_clips(shots, cfg, clips, seed, n_burst)
    title, title_beats = title_timing(cfg, analysis)
    return Plan(
        str(cfg.track),
        analysis.bpm,
        analysis.bpm_source,
        seed,
        cfg.start,
        cfg.length + intro,
        layout,
        shots,
        cfg.loop,
        intro,
        cfg.loop_seam,
        title,
        title_beats,
    )


def title_timing(cfg: ProjectConfig, analysis: B.Analysis) -> tuple[float, int | None]:
    """(card seconds, whole beats or None) of the opt-in title card; (0, None) when it is off. Auto snap =
    a beat grid is in use (a fitted grid and cut_mode not `onsets`)."""
    if cfg.title_card is None:  # off unless the user gave --title-card (their own words)
        return 0.0, None
    grid_ok = analysis.grid is not None and cfg.cut_mode != "onsets"
    return TC.resolve_duration(cfg.title_card, analysis.bpm, grid_ok)


def ambient_clip(clips: Sequence[CL.ClipInfo], want: float) -> CL.ClipInfo:
    """Clip for the ambient intro: the first loaded clip long enough for `want` seconds, else the longest
    (the intro is then shortened to its length). Clear error when there are no clips."""
    if not clips:
        raise ConfigError(
            "ambient_intro needs a video clip but none was found: put clips in media/clips/ or pass --clips"
        )
    return next((c for c in clips if c.duration >= want - 0.05), max(clips, key=lambda c: c.duration))


def assign_clips(
    shots: list[Shot],
    cfg: ProjectConfig,
    clips: Sequence[CL.ClipInfo],
    seed: int,
    n_burst: int,
    ambient: tuple[Path, float] | None = None,
) -> None:
    """Turn some shots into clip shots (in place). Uses its own seeded rng, so the still plan is unchanged.

    n = round(clips_ratio * shots), at least 1 when ratio > 0; `clip_opener` makes shot 1 one of them.
    With loop_seam hero the closing shot repeats shot 1 exactly (same clip, same in-point, no new window),
    so the loop still meets. Shots sharing a source take sequential,
    non-overlapping windows in timeline order (`clips.assign_windows`).
    Burst shots (the `n_burst` quarter-beat flashes after shot 1) stay stills.
    `ambient` = (source, seconds) of the ambient intro: it plays the start of that source, so windows on it
    begin after it, and it counts as the opener (`clip_opener` adds no extra clip shot).
    """
    n = len(shots)
    rng = np.random.default_rng([seed, 9001])
    want = round(cfg.clips_ratio * n)
    if cfg.clips_ratio > 0:
        want = max(1, want)
    chosen: list[int] = []
    opener: tuple[Path, float] | None = None
    if cfg.clip_opener and ambient is None:
        chosen.append(0)
        # clip library index (`library clips scan`): open on the best-ranked window; no index = in-point 0
        opener = CLB.pick_opener(clips, shots[0].end - shots[0].start, cfg.opener_rules) if shots else None
    burst = set(range(1, n_burst + 1))
    last_closes = cfg.loop and cfg.loop_seam == "hero" and n >= 3
    eligible = [i for i in range(1, n) if i not in burst and not (last_closes and i == n - 1)]
    extra = max(0, want - len(chosen))
    if extra and eligible:
        picks = rng.choice(len(eligible), size=min(extra, len(eligible)), replace=False)
        chosen += sorted(eligible[int(j)] for j in picks)
    order = [int(j) for j in rng.permutation(len(clips))]
    by_src: dict[Path, list[int]] = {}
    infos: dict[Path, CL.ClipInfo] = {c.path: c for c in clips}
    fixed = {0: opener[0]} if (opener is not None and 0 in chosen) else {}
    wrap = n - 1 if (cfg.loop and not last_closes) else None  # loop: last shot sits next to shot 0
    src_of = CL.spread_sources(chosen, [c.path for c in clips], order, fixed, wrap_last=wrap)
    for i in chosen:
        info = infos[src_of[i]]
        shots[i].clip, shots[i].clip_len = info.path, info.duration
        by_src.setdefault(info.path, []).append(i)
    for path, idxs in by_src.items():  # timeline order per source: hero (shot 0) gets the first window
        idxs.sort()
        blocked: list[tuple[float, float]] = []
        if opener is not None and idxs[0] == 0 and opener[0] == path:
            shots[0].clip_in = opener[1]  # picked window; later shots on this source skip its span
            blocked.append((opener[1], opener[1] + shots[0].end - shots[0].start))
            idxs = idxs[1:]
        needs = [shots[i].end - shots[i].start for i in idxs]
        floor = ambient[1] if ambient and ambient[0] == path else 0.0
        for i, t in zip(idxs, CL.assign_windows(infos[path].duration, needs, floor, blocked), strict=True):
            shots[i].clip_in = t
    if 0 in chosen and last_closes:  # closing hero: same clip + in-point as shot 1
        src, dst = shots[0], shots[n - 1]
        dst.clip, dst.clip_in, dst.clip_len = src.clip, src.clip_in, src.clip_len


# ----------------------------------------------------------------- frames


class ShotRenderer:
    """Holds the prepared canvas for one shot and produces frames."""

    def __init__(self, shot: Shot, cfg: ProjectConfig, w: int, h: int, fps: int):
        look = cfg.look
        # Ken Burns covers every still, so push_in_first would double-zoom shot 1: it only applies when
        # motion is none.
        kb_on = cfg.motion == "kenburns"
        if shot.first and cfg.hook.push_in_first and not look.push_in and not kb_on:
            look = replace(look, push_in=True)  # the push_in code path, shot 1 only (no era/camcorder/shake)
        self.shot, self.w, self.h, self.fps, self.look = shot, w, h, fps, look
        self.stream: CL.ClipStream | None = None
        self.kb: E.KenBurns | None = None
        self.duration = shot.end - shot.start
        if shot.clip is not None:  # decoded by ffmpeg (trim + fit + mute), no per-frame Python processing
            n = max(1, round(self.duration * fps) + 2)
            cmd = CL.clip_command(shot.clip, shot.clip_in, n, shot.clip_len, shot.layout, w, h, fps)
            self.stream = CL.ClipStream(cmd, w, h)
            self.static = True
            self.canvas = np.zeros((h, w, 3), np.uint8)
            return
        rng = np.random.default_rng(shot.seed)
        img = M.load_image(shot.image)
        if look.era_look:
            img = M.era_look(img, rng, look)
        focus = (float(rng.uniform(0.3, 0.7)), 0.5)
        self.static = E.is_static(look)
        self.kb = E.kenburns_params(shot.seed) if (kb_on and self.static) else None
        if self.static:
            self.canvas = M.layout(img, shot.layout, w, h, focus)  # plain cut, exact output size
        else:
            cw, ch = round(w * E.MARGIN), round(h * E.MARGIN)
            self.canvas = M.layout(img, shot.layout, cw, ch, focus)
        self.motion = E.make_motion(rng, look, shot.zoom_section)
        self.duration = shot.end - shot.start

    def frame(self, k: int, global_idx: int) -> np.ndarray:
        """k = frame index within the shot."""
        if self.stream is not None:
            return self.stream.read()
        if self.kb is not None:
            return E.kenburns_frame(self.canvas, k / self.fps, self.duration, self.kb)
        if self.static:
            return self.canvas
        t = k / self.fps
        m = self.motion
        if m.stutter:
            step = max(1, round(self.fps / self.look.stutter_fps))
            t = ((k // step) * step) / self.fps
        f = E.camera_frame(self.canvas, self.w, self.h, t, self.duration, m)
        if m.scanlines:
            f = E.scanlines(f, self.look.scanline_strength, global_idx)
        if not self.look.camcorder:
            return f
        rng = np.random.default_rng([self.shot.seed, global_idx])
        return E.grain(f, self.look.grain, rng)

    def close(self) -> None:
        if self.stream is not None:
            self.stream.close()
            self.stream = None


def iter_frames(plan: Plan, cfg: ProjectConfig, w: int, h: int, fps: int, t0: float = 0.0):
    """Body frames. `t0` > 0 (title card): the body sits at output t0.. (frames from cut_frame(t0) on, cuts
    on the nearest frame of t0 + shot.start, hook text timed from the body start); no hero-seam dissolve
    (the replay starts on the card)."""
    g0 = cut_frame(t0, fps) if t0 > 0 else 0
    n_total = round((plan.length + t0) * fps)
    layer = box = None
    if cfg.hook.text:  # user-supplied hook text only; shown for the first HOOK_TEXT_SECONDS
        layer, box = T.text_layer(cfg.hook.text, w, h, cfg.hook.text_style)
    full_text = cfg.hook.text_mode == "full"  # hook_text_mode: full = on screen for the whole video
    text_s = plan.length if full_text else min(HOOK_TEXT_SECONDS, plan.length)
    # picture dissolve into frame 0 only for the hero seam (the cut seam is a hard cut on the bar line); no
    # seamless loop over an ambient intro
    n_fade = (
        round(LOOP_FADE * fps) if plan.loop and plan.seam == "hero" and plan.intro <= 0 and t0 <= 0 else 0
    )
    first_frame: np.ndarray | None = None
    shots = plan.shots
    si = 0
    renderer = ShotRenderer(shots[0], cfg, w, h, fps)
    shot_first = g0
    try:
        for g in range(g0, n_total):
            t = g / fps - t0
            while si + 1 < len(shots) and g >= cut_frame(shots[si + 1].start + t0, fps):
                si += 1
                renderer.close()
                renderer = ShotRenderer(shots[si], cfg, w, h, fps)
                shot_first = g
            frame = renderer.frame(g - shot_first, g)
            if layer is not None and box is not None and t < text_s:
                frame = T.composite(frame, layer, box, 1.0 if full_text else T.overlay_alpha(t, text_s))
            if n_fade:
                if g == g0:
                    first_frame = frame.copy()
                elif first_frame is not None and g >= n_total - n_fade:
                    # short crossfade into the first frame: the loop point is a soft dissolve, not a jump
                    a = (g - (n_total - n_fade) + 1) / (n_fade + 1)
                    frame = (frame * (1 - a) + first_frame * a).astype(np.uint8)
            yield frame
    finally:
        renderer.close()


# ----------------------------------------------------------------- export


def ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg  # bundled with moviepy

    return imageio_ffmpeg.get_ffmpeg_exe()


LOOP_SR = 44100


def loop_audio(track: Path, start: float, length: float, xf: float) -> np.ndarray:
    """(samples, 2) float32 for [start, start+length] whose last `xf` s are an equal-power crossfade into the
    audio just BEFORE `start`; played in a loop, the last sample continues straight into the first one."""
    n_x = round(xf * LOOP_SR)
    n = round(length * LOOP_SR)
    raw = subprocess.run(
        [
            ffmpeg_exe(),
            "-v",
            "error",
            "-ss",
            f"{start - xf:.4f}",
            "-t",
            f"{length + xf:.4f}",
            "-i",
            str(track),
            "-f",
            "f32le",
            "-ac",
            "2",
            "-ar",
            str(LOOP_SR),
            "-",
        ],
        check=True,
        capture_output=True,
    ).stdout
    y = np.frombuffer(raw, np.float32).reshape(-1, 2)
    y = np.concatenate([y, np.zeros((max(0, n + n_x - len(y)), 2), np.float32)])[: n + n_x]
    pre, seg = y[:n_x], y[n_x:].copy()
    w = np.sin(0.5 * np.pi * (np.arange(1, n_x + 1) / n_x))[:, None].astype(np.float32)
    seg[-n_x:] = seg[-n_x:] * np.sqrt(np.clip(1 - w**2, 0, 1)) + pre * w
    return seg


def fit_to_frames(y: np.ndarray, n_frames: int, fps: int, max_ratio: float = 0.01) -> np.ndarray:
    """Loop audio resampled to exactly the picture's duration (n_frames / fps). A whole-bar length is rarely
    a whole number of frames (8.2759 s = 248.28 frames at 30 fps): played in a loop the file restarts at the
    end of the picture, so without this the last few ms of the bar are cut off (or silence is added) at the
    seam. The stretch is < half a frame (0.1% at 8 s: inaudible, ~2 cents) and keeps the wrap continuous
    (FFT resampling treats the loop as periodic, which it is). Larger mismatches are left alone."""
    from scipy.signal import resample

    n = round(n_frames / fps * LOOP_SR)
    if n == len(y) or not len(y) or abs(n - len(y)) / len(y) > max_ratio:
        return y
    return np.asarray(resample(y, n, axis=0), dtype=np.float32)


AMBIENT_FADE = 0.15  # s: equal-power crossfade from the clip's own audio into the song at the join


def decode_pcm(path: Path, start: float, length: float) -> np.ndarray:
    """(samples, 2) float32 at LOOP_SR for [start, start+length]; empty when the file has no audio."""
    raw = subprocess.run(
        [ffmpeg_exe(), "-v", "error", "-ss", f"{start:.4f}", "-t", f"{length:.4f}", "-i", str(path)]
        + ["-vn", "-f", "f32le", "-ac", "2", "-ar", str(LOOP_SR), "-"],
        capture_output=True,
    ).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2)


def _fit(y: np.ndarray, n: int) -> np.ndarray:
    return np.concatenate([y, np.zeros((max(0, n - len(y)), 2), np.float32)])[:n]


def ambient_audio(
    track: Path,
    start: float,
    song_len: float,
    clip: Path,
    clip_in: float,
    intro: float,
    xf: float,
    song_lufs: float | None = None,
    intro_lufs: float | None = None,
    true_peak: float = -1.0,
    report: dict | None = None,
) -> np.ndarray:
    """Soundtrack of an ambient-intro render: the clip's own audio for [0, intro), the song from `start` for
    the next `song_len` s. The join (output t = intro) is the song's `start` sample; the last `xf` s of the
    intro equal-power crossfade from the clip into the song's pre-roll (the audio just before `start`), so
    the downbeat itself is the song at full level. `xf` = 0 (no pre-roll) = hard cut on the downbeat."""
    n_i, n_x, n_s = round(intro * LOOP_SR), round(xf * LOOP_SR), round(song_len * LOOP_SR)
    amb = _fit(decode_pcm(clip, clip_in, intro), n_i)  # no audio stream = silence
    song = _fit(decode_pcm(track, start - xf, song_len + xf), n_s + n_x)
    if intro_lufs is not None:  # intro quieter than the song so the drop punches without a huge jump
        amb, rep = LN.normalise(amb, intro_lufs, true_peak)
        if report is not None:
            report["intro"] = rep
    if song_lufs is not None:
        song, rep = LN.normalise(song, song_lufs, true_peak, measure_from=n_x)  # pre-roll gets the same gain
        if report is not None:
            report["song"] = rep
    out = np.concatenate([amb, song[n_x:]])
    if n_x:
        w = np.sin(0.5 * np.pi * (np.arange(1, n_x + 1) / n_x))[:, None].astype(np.float32)
        out[n_i - n_x : n_i] = amb[-n_x:] * np.sqrt(np.clip(1 - w**2, 0, 1)) + song[:n_x] * w
    return out


def render_plan(
    plan: Plan,
    cfg: ProjectConfig,
    out_path: Path,
    preset: str | None = None,
    progress: Callable[[int, int], None] | None = None,
    loudness: dict | None = None,
    silent: bool = False,
    on_stage: Callable[[str], None] | None = None,
) -> Path:
    """`loudness`, when given, is filled with the applied song/intro loudness (see loudness.normalise).
    `silent`: no song audio; the mp4 gets a silent stereo AAC track instead (IG-style players expect an
    audio stream; the song is added later in the app's music library). Default off.
    Title card (`plan.title` > 0, `cfg.title_card`): its frames come first (hard cut in and out, lo-fi
    look on the card only, never graded), the song runs from `plan.start` under it, the body follows;
    `on_stage("title")` / `on_stage("rendering")` mark the two parts for the live progress file."""
    p = PRESETS[preset or cfg.preset]
    w, h, fps = p["width"], p["height"], p["fps"]
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    card = cfg.title_card if plan.title > 0 else None
    title = plan.title if card is not None else 0.0
    if title and plan.intro > 0:
        raise ConfigError("a title card cannot be combined with an ambient intro")
    total = plan.length + title  # output seconds; audio runs from plan.start for all of it
    n_total = round(total * fps)
    n_card = TC.n_frames(title, fps) if card is not None else 0
    fade_out = 0.4
    # loop: the tail crossfades into the audio that PRECEDES `start` (the pre-roll), so the last sample is
    # continuous with the first sample of the replay. No head fade-in (it would dip at the seam).
    xf = min(LOOP_FADE, plan.start) if plan.loop else 0.0
    tmp = tempfile.TemporaryDirectory(prefix="loopaudio-")
    vmap = "[v]" if (n_card and cfg.grade) else "0:v"
    if silent:
        audio_in = ["-f", "lavfi", "-i", f"anullsrc=r={LOOP_SR}:cl=stereo"]
        a_args = ["-map", vmap, "-map", "1:a"]
    elif plan.intro > 0:
        # ambient intro: clip audio, then the song. `loop` only closes on the hero still here (no seamless
        # audio wrap: the video starts on clip audio), so the tail is a plain short fade out.
        ixf = min(AMBIENT_FADE, plan.start, plan.intro)
        ixf = ixf if ixf >= 0.05 else 0.0  # no pre-roll before the start: hard cut on the downbeat
        a = plan.shots[0]
        assert a.clip is not None
        wav = Path(tmp.name) / "ambient.wav"
        sf.write(
            wav,
            ambient_audio(
                cfg.track,
                plan.start,
                plan.length - plan.intro,
                a.clip,
                a.clip_in,
                plan.intro,
                ixf,
                cfg.target_lufs,
                cfg.intro_lufs if cfg.target_lufs is not None else None,
                cfg.true_peak_db,
                loudness,
            ),
            LOOP_SR,
        )
        fo = LOOP_FADE if plan.loop else fade_out
        audio_in = ["-i", str(wav)]
        a_args = ["-map", vmap, "-map", "1:a", "-af", f"afade=t=out:st={plan.length - fo:.3f}:d={fo}"]
    elif plan.loop and xf >= 0.05:
        loop_wav = Path(tmp.name) / "loop.wav"
        y = fit_to_frames(loop_audio(cfg.track, plan.start, total, xf), n_total, fps)
        if cfg.target_lufs is not None:  # one static gain: the loop seam stays sample-continuous
            y, rep = LN.normalise(y, cfg.target_lufs, cfg.true_peak_db)
            if loudness is not None:
                loudness["song"] = rep
        sf.write(loop_wav, y, LOOP_SR)
        audio_in = ["-i", str(loop_wav)]
        a_args = ["-map", vmap, "-map", "1:a"]
    else:  # no pre-roll available (start ~ 0): fall back to a short fade out
        fo = LOOP_FADE if plan.loop else fade_out
        audio_in = ["-ss", f"{plan.start:.3f}", "-t", f"{total:.3f}", "-i", str(cfg.track)]
        if cfg.target_lufs is not None:  # decode -> normalise -> mux (fades below still apply on top)
            y, rep = LN.normalise(
                _fit(decode_pcm(cfg.track, plan.start, total), round(total * LOOP_SR)),
                cfg.target_lufs,
                cfg.true_peak_db,
            )
            if loudness is not None:
                loudness["song"] = rep
            song_wav = Path(tmp.name) / "song.wav"
            sf.write(song_wav, y, LOOP_SR)
            audio_in = ["-i", str(song_wav)]
        a_args = [
            "-map",
            vmap,
            "-map",
            "1:a",
            "-af",
            f"afade=t=in:d=0.02,afade=t=out:st={total - fo:.3f}:d={fo}",
        ]
    if vmap == "[v]":
        # the colour grade is a body look: the card keeps its own blue (hard cut at frame n_card)
        assert cfg.grade is not None
        vf = [
            "-filter_complex",
            f"[0:v]split=2[c][b];[c]trim=end_frame={n_card},setpts=PTS-STARTPTS,format=yuv420p[c2];"
            f"[b]trim=start_frame={n_card},setpts=PTS-STARTPTS,{cfg.grade.video_filter()}[b2];"
            "[c2][b2]concat=n=2:v=1:a=0[v]",
        ]
    else:
        vf = ["-vf", cfg.grade.video_filter()] if cfg.grade else []
    cmd = [
        ffmpeg_exe(),
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
        *audio_in,
        *a_args,
        *vf,
        "-c:v",
        "libx264",
        "-preset",
        p["x264_preset"],
        "-crf",
        str(p["crf"]),
        "-pix_fmt",
        "yuv420p",
        "-r",
        str(fps),
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        "44100",
        "-ac",
        "2",
        "-movflags",
        "+faststart",
        "-t",
        f"{n_total / fps:.4f}",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None and proc.stderr is not None  # PIPEs requested above
    try:
        for i, frame in enumerate(_output_frames(plan, cfg, w, h, fps, n_card, on_stage)):
            proc.stdin.write(np.ascontiguousarray(frame).tobytes())
            if progress and i % 15 == 0:
                progress(i, n_total)
        proc.stdin.close()
        err = proc.stderr.read().decode(errors="replace")
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed: {err}")
    except OSError:  # BrokenPipeError on Linux, EINVAL/OSError on Windows
        err = proc.stderr.read().decode(errors="replace")
        out_path.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg exited early: {err}") from None
    except BaseException:
        out_path.unlink(missing_ok=True)  # never leave a partial MP4 behind
        raise
    finally:
        if proc.poll() is None:
            proc.kill()
        tmp.cleanup()
    return out_path


def _output_frames(
    plan: Plan,
    cfg: ProjectConfig,
    w: int,
    h: int,
    fps: int,
    n_card: int,
    on_stage: Callable[[str], None] | None,
):
    """Title card frames (if any) then the body. Without a card this is exactly `iter_frames`."""
    if plan.bottom is not None:
        yield from split_frames(plan, cfg, w, h, fps)
        return
    if n_card and cfg.title_card is not None:
        if on_stage:
            on_stage("title")
        yield from TC.card_frames(cfg.title_card, plan.title, w, h, fps)
        if on_stage:
            on_stage("rendering")
        yield from iter_frames(plan, cfg, w, h, fps, t0=plan.title)
        return
    yield from iter_frames(plan, cfg, w, h, fps)


def split_heights(h: int, divider: int) -> tuple[int, int]:
    """(top, bottom) pixel heights of the two halves around a `divider`-px bar (both even for yuv420)."""
    top = ((h - divider) // 2) // 2 * 2
    return top, h - divider - top


def split_frames(plan: Plan, cfg: ProjectConfig, w: int, h: int, fps: int):
    """MC-27 split: top plan frames over bottom plan frames (black divider between). Each half is rendered by
    the normal shot path at its own size (stretch fit, no motion), so there is no scaling animation."""
    assert plan.bottom is not None
    ht, hb = split_heights(h, max(0, plan.divider))
    bar = np.zeros((h - ht - hb, w, 3), np.uint8)
    for a, b in zip(
        iter_frames(plan, cfg, w, ht, fps), iter_frames(plan.bottom, cfg, w, hb, fps), strict=False
    ):
        yield np.vstack([a, bar, b]) if bar.shape[0] else np.vstack([a, b])


def variant_path(
    cfg: ProjectConfig, out_dir: Path, i: int, date: str | None = None, preview: bool = False
) -> Path:
    date = date or _dt.date.today().isoformat()
    suffix = "_preview" if preview else ""
    return Path(out_dir) / cfg.name / f"{date}_v{i}{suffix}.mp4"


def load_clips_for(cfg: ProjectConfig) -> list[CL.ClipInfo]:
    """Clips are only looked at when asked for (ratio > 0, opener or ambient intro); a missing/empty folder
    changes nothing (sourcing clips is out of scope: the user drops files in the folder)."""
    wanted = cfg.clips_ratio > 0 or cfg.clip_opener or cfg.ambient_intro > 0
    return CL.load_clips(cfg.clips) if wanted else []


def render_variants(
    cfg: ProjectConfig,
    images: Sequence[Path],
    out_dir: Path,
    variants: int | None = None,
    preview: bool = False,
    analysis: B.Analysis | None = None,
    progress: Callable[[int, int], None] | None = None,
    layout: str | None = None,
    date: str | None = None,
    scores: Mapping[Path, float] | None = None,
    plans: list[Plan] | None = None,
    timings: list[float] | None = None,
    loudness: list[dict] | None = None,
    on_variant: Callable[[str, int, Path], None] | None = None,
    on_stage: Callable[[str], None] | None = None,
) -> list[Path]:
    """Render variant i with seed cfg.seed + i (i = 1..N). Each variant's Plan is appended to `plans`, its
    wall-clock render seconds to `timings`, its applied loudness report to `loudness`. `on_variant("start" |
    "done", i, path)` is called around each encode (live progress, see progress.py)."""
    analysis = analysis or B.analyse(
        cfg.track, cfg.bpm, Path(out_dir) / ".cache", cfg.bpm_range, cfg.expected_bpm
    )
    cfg, _ = HK.resolve_timing(cfg, analysis)  # `start: auto` -> concrete start
    outs = []
    clips = load_clips_for(cfg)
    for i in range(1, (variants or cfg.variants) + 1):
        t0 = time.monotonic()
        plan = build_plan(cfg, analysis, images, cfg.seed + i, layout, scores, clips)
        if plans is not None:
            plans.append(plan)
        rep: dict = {}
        vpath = variant_path(cfg, out_dir, i, date=date, preview=preview)
        if on_variant:
            on_variant("start", i, vpath)
        outs.append(
            render_plan(plan, cfg, vpath, "preview" if preview else None, progress, rep, on_stage=on_stage)
        )
        if on_variant:
            on_variant("done", i, outs[-1])
        if loudness is not None:
            loudness.append(rep)
        if timings is not None:
            timings.append(round(time.monotonic() - t0, 2))
    return outs

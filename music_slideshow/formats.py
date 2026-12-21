"""Reel formats (MC-27 part 4): cuts | loop | longshot | build | split.

Every format is clip-led and video-first (approved clips only, user library clips first, then picker keeps
taste-ranked, stills only for the gaps: clipled.plan_material) and keeps the house look: cut on the fixed beat
grid, no captions, no hook text unless the user gave it, stretch fit, NO zoom / Ken Burns / shake / push-in /
scale animation (motion none), the existing colour grades only (look none | valencia_xpro), loop on (whole
bars, seamless audio wrap, cut seam: render.Plan loop machinery).

* cuts      the existing default: from drop1, ~15 s (whole bars), a cut on every beat.
* loop      a short seamless loop: whole bars nearest 6 s inside 5-7.2 s (at 72 BPM 2 bars = 6.67 s; at 136
            BPM 3 bars = 5.29 s), from drop1, a cut on every beat; the end flows into the start (loop seam).
* longshot  ONE long clip, no cuts: the audio starts on the drop downbeat (drop1) and the whole reel is one
            shot of the best taste-scored approved clip that is long enough (>= 2 bars; length = whole bars
            <= the clip, max ~8 s). The first-shot-one-beat rule does NOT apply here (a single shot is the
            point of the format).
* build     builds to the drop: the audio starts k whole bars before a drop (the drop after a `build` section
            when the song has one, else drop1; k*bar nearest 2 s, at least 1 bar), so the drop lands ~2 s
            in. Before the drop: shot 1 is exactly one beat (house rule), then sparse cuts every 4 beats;
            from the drop on a cut on every beat. ~12 s in total.
* split     two halves stacked (top / bottom, each stretch-fit into its half, thin black divider): the top
            cuts on beat 1 and then every 2 beats on the odd beats (1, 3, 5 ...), the bottom every 2 beats on
            the even beats (0, 2, 4 ...), so the frame changes on every beat and shot 1 (top) lasts exactly
            one beat. No clip appears in both halves. ~7 s (whole bars).

MC-34 (user, 6 Dec 2026: "make 2 beats the default"):
* CUT GRID `cut_beats` N (config/formats.yaml, default 2; `--cut-beats N`): shot 1 lasts exactly ONE beat
  (cut at beat 1), then cuts land on every beat that is a multiple of N counted from beat 0 of the reel
  (N=2: beats 0, 1, 2, 4, 6 ... = shots of 1, 1, 2, 2 ... beats; every later cut sits on beat 1 or 3 of a
  bar and the loop seam is a regular N-beat shot ending on the bar line). N=1 = the old every-beat plan,
  exactly. Applies to `cuts`, `loop` and `build` after the drop (`build_drop_cut_beats`, default 2; before
  the drop build keeps its sparse 4-beat cuts). `split` is unchanged (each half already cuts every 2 beats,
  offset by one beat); `longshot` has no cuts.
* CLIP FLOOR `min_clip_share` (default 0.8; `--min-clip-share`, 0 = off): the planned clip_share (footage
  share of the reel's TIME, `clipled.clip_share`) must reach the floor or the plan falls back, in order:
  (1) format: `floor_fallback_formats` (longshot, then loop) in the same niche; (2) niche: other UNPAUSED
  niches by planned footage supply (most distinct clip segments first; requested format, then the fallback
  formats; at most `floor_max_niches`); (3) nothing reaches it: the best achievable plan is rendered with
  stills padding and the miss is logged loudly (`stills-padded`). `clip_floor` metadata on every entry.
* MULTI-MOMENT `min_moment_gap_s` (default 2.0): extra non-overlapping segments of long approved clips fill
  the gaps before stills (clipled.extra_segments).
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import clipled as CLD
from . import render as R
from .audio import beats as B

FORMATS = ("cuts", "loop", "longshot", "build", "split")
DEFAULT_FORMAT = "cuts"
LOOKS = ("none", "valencia_xpro")
DESCRIPTIONS = {
    "cuts": "fast cuts: drop1, ~15 s, first shot one beat, then a cut every 2 beats (the default)",
    "loop": "seamless 5-7 s loop: whole bars nearest 6 s, 1-beat first shot, then every 2 beats; "
    "end flows into start",
    "longshot": "one long approved clip, no cuts, the drop lands on it (single shot by design)",
    "build": "drop lands ~2 s in: shot 1 one beat, sparse cuts (every 4 beats) before the drop, "
    "every 2 beats after",
    "split": "two clips stacked top/bottom (stretch each half), top cuts odd beats, bottom even beats",
}
CUTS_TARGET_S = 15.0
LOOP_TARGET_S, LOOP_MIN_S, LOOP_MAX_S = 6.0, 5.0, 7.2
LONGSHOT_MIN_BARS, LONGSHOT_MAX_S = 2, 8.0
BUILD_PRE_S, BUILD_TARGET_S, BUILD_SPARSE_BEATS = 2.0, 12.0, 4
SPLIT_TARGET_S = 7.5
SPLIT_DIVIDER_PX = 8  # at 1080x1920 (scaled for previews)
# MC-34 defaults (config/formats.yaml overrides them; CLI flags override the config)
DEFAULT_CUT_BEATS = 2
DEFAULT_BUILD_DROP_CUT_BEATS = 2
DEFAULT_MIN_CLIP_SHARE = 0.8
DEFAULT_MIN_MOMENT_GAP_S = 2.0
DEFAULT_FLOOR_FORMATS = ("longshot", "loop")
DEFAULT_FLOOR_MAX_NICHES = 6
CONFIG_NAME = "formats.yaml"
SETTINGS_DEFAULTS: dict[str, Any] = {
    "cut_beats": DEFAULT_CUT_BEATS,
    "build_drop_cut_beats": DEFAULT_BUILD_DROP_CUT_BEATS,
    "min_clip_share": DEFAULT_MIN_CLIP_SHARE,
    "min_moment_gap_s": DEFAULT_MIN_MOMENT_GAP_S,
    "floor_fallback_formats": list(DEFAULT_FLOOR_FORMATS),
    "floor_max_niches": DEFAULT_FLOOR_MAX_NICHES,
}


class FormatError(ValueError):
    """Bad input / format not possible for this niche (exit 2)."""


def load_settings(config_dir: Path | None) -> dict[str, Any]:
    """config/formats.yaml merged over SETTINGS_DEFAULTS (a missing / broken file = the defaults)."""
    import yaml

    out: dict[str, Any] = {k: (list(v) if isinstance(v, list) else v) for k, v in SETTINGS_DEFAULTS.items()}
    p = Path(config_dir or "config") / CONFIG_NAME
    if p.is_file():
        try:
            raw = yaml.safe_load(p.read_text()) or {}
        except (OSError, yaml.YAMLError):
            raw = {}
        out.update({k: v for k, v in raw.items() if k in SETTINGS_DEFAULTS and v is not None})
    out["cut_beats"] = check_cut_beats(out["cut_beats"])
    out["build_drop_cut_beats"] = check_cut_beats(out["build_drop_cut_beats"])
    out["min_clip_share"] = max(0.0, min(1.0, float(out["min_clip_share"])))
    out["min_moment_gap_s"] = max(0.0, float(out["min_moment_gap_s"]))
    out["floor_max_niches"] = max(0, int(out["floor_max_niches"]))
    out["floor_fallback_formats"] = [f for f in out["floor_fallback_formats"] if f in FORMATS]
    return out


def resolve_settings(config_dir: Path | None, args: Any = None) -> dict[str, Any]:
    """Settings for a command: CLI flags (attributes cut_beats, build_drop_cut_beats, min_clip_share,
    min_moment_gap_s; None = not given) beat config/formats.yaml, which beats the defaults. `--cut-beats N`
    alone also sets the build post-drop interval (so `--cut-beats 1` is the old plan everywhere) unless
    `--build-drop-cut-beats` is given too."""
    st = load_settings(config_dir)
    cb = getattr(args, "cut_beats", None)
    bd = getattr(args, "build_drop_cut_beats", None)
    if cb is not None:
        st["cut_beats"] = check_cut_beats(cb)
        st["build_drop_cut_beats"] = check_cut_beats(cb)
    if bd is not None:
        st["build_drop_cut_beats"] = check_cut_beats(bd)
    ms = getattr(args, "min_clip_share", None)
    if ms is not None:
        if not 0.0 <= float(ms) <= 1.0:
            raise FormatError("--min-clip-share must be between 0 and 1 (0 = no floor)")
        st["min_clip_share"] = float(ms)
    gap = getattr(args, "min_moment_gap_s", None)
    if gap is not None:
        if float(gap) < 0:
            raise FormatError("--min-moment-gap must be >= 0 s")
        st["min_moment_gap_s"] = float(gap)
    return st


def check_cut_beats(n: Any) -> int:
    try:
        k = int(n)
    except (TypeError, ValueError):
        raise FormatError(f"cut beats must be a whole number of beats (1, 2, 4 ...), not {n!r}") from None
    if k < 1 or k > 16:
        raise FormatError(f"cut beats must be 1..16, not {k}")
    return k


def every_n(beats: Sequence[float], n: int) -> list[float]:
    """MC-34 cut grid from the every-beat offsets (beat 0 first): beat 0, beat 1 (shot 1 = exactly one
    beat), then every beat index that is a multiple of n. n=1 returns `beats` unchanged."""
    n = max(1, int(n))
    return [b for i, b in enumerate(beats) if i < 2 or i % n == 0]


@dataclass
class Timing:
    format: str
    start: float
    length: float
    cuts: list[float]
    section: str
    bottom_cuts: list[float] | None = None
    notes: list[str] = field(default_factory=list)


def _beats(a: B.Analysis, start: float, length: float) -> list[float]:
    """Every grid beat from the start (offsets, beat 1 = 0.0) inside [0, length)."""
    from . import variants as VA

    return [round(c, 4) for c in VA.cuts_for_mode(a, start, length, "beat")]


def _bar(a: B.Analysis) -> float:
    if a.grid is None:
        raise FormatError("no beat grid: formats need a fixed-tempo grid (check `sections SONG`)")
    return float(a.grid.bar_period)


def _drop(a: B.Analysis, song: Path, prefer_build: bool = False) -> tuple[float, str]:
    """(start of the drop, name). prefer_build: the first drop right after a `build` section."""
    from . import variants as VA

    secs = list(a.sections or [])
    if prefer_build:
        for i, s in enumerate(secs[1:], 1):
            if s.label == "drop" and secs[i - 1].label == "build":
                return float(s.start), s.name or f"drop@{s.start:.2f}"
    return VA.resolve_start(a, "drop1", song), "drop1"


def loop_bars(bar: float) -> int:
    """Whole bars nearest LOOP_TARGET_S inside [LOOP_MIN_S, LOOP_MAX_S] (else simply nearest the target)."""
    inside = [n for n in range(1, 17) if LOOP_MIN_S <= n * bar <= LOOP_MAX_S]
    pool = inside or list(range(1, 17))
    return min(pool, key=lambda n: (abs(n * bar - LOOP_TARGET_S), n))


def longshot_bars(bar: float, clip_seconds: float) -> int:
    """Whole bars that fit in the clip (<= LONGSHOT_MAX_S, at least LONGSHOT_MIN_BARS); 0 = too short."""
    n = int(min(clip_seconds, max(LONGSHOT_MAX_S, LONGSHOT_MIN_BARS * bar)) // bar + 1e-9)
    while n > 0 and n * bar > clip_seconds + 1e-6:
        n -= 1
    return n if n >= LONGSHOT_MIN_BARS else 0


def plan_timing(
    fmt: str,
    a: B.Analysis,
    song: Path,
    clip_seconds: float | None = None,
    cut_beats: int = DEFAULT_CUT_BEATS,
    build_drop_cut_beats: int | None = None,
) -> Timing:
    """Start / length / cut offsets for one format on this song (pure; beat-exact on the grid).
    `cut_beats` (MC-34, default 2): cuts / loop cut every N beats after the one-beat first shot (`every_n`);
    `build_drop_cut_beats` (None = cut_beats): build's interval after the drop. N=1 = the old plans."""
    cut_beats = check_cut_beats(cut_beats)
    drop_n = check_cut_beats(cut_beats if build_drop_cut_beats is None else build_drop_cut_beats)
    if fmt not in FORMATS:
        raise FormatError(f"unknown format {fmt!r}; use one of {', '.join(FORMATS)}")
    bar = _bar(a)
    snap = lambda n: round(n * bar, 4)  # noqa: E731
    if fmt == "cuts":
        start, name = _drop(a, song)
        length = snap(max(1, round(CUTS_TARGET_S / bar)))
        return Timing(
            fmt, start, length, every_n(_beats(a, start, length), cut_beats), name,
            notes=[f"cut every {cut_beats} beat(s) after a 1-beat first shot"],
        )  # fmt: skip
    if fmt == "loop":
        start, name = _drop(a, song)
        length = snap(loop_bars(bar))
        return Timing(
            fmt, start, length, every_n(_beats(a, start, length), cut_beats), name,
            notes=[f"{loop_bars(bar)} bars", f"cut every {cut_beats} beat(s) after a 1-beat first shot"],
        )  # fmt: skip
    if fmt == "longshot":
        start, name = _drop(a, song)
        n = longshot_bars(bar, clip_seconds if clip_seconds is not None else LONGSHOT_MAX_S)
        if not n:
            raise FormatError(
                f"longshot needs an approved clip of >= {LONGSHOT_MIN_BARS} bars ({2 * bar:.1f} s)"
            )
        return Timing(fmt, start, snap(n), [0.0], name, notes=[f"one shot, {n} bars; first-shot rule n/a"])
    if fmt == "build":
        drop, name = _drop(a, song, prefer_build=True)
        k = max(1, round(BUILD_PRE_S / bar))
        while k > 1 and drop - k * bar < 0:
            k -= 1
        start = round(drop - k * bar, 4)
        if start < 0:
            raise FormatError("build: no room before the drop for a build-up bar")
        pre = snap(k)
        length = snap(max(k + 1, round(BUILD_TARGET_S / bar)))
        if start + length > a.duration - 0.05:
            length = snap(max(k + 1, int((a.duration - 0.05 - start) // bar)))
        beats = _beats(a, start, length)
        pre_beats = [b for b in beats if b < pre - 1e-3]
        sparse = [pre_beats[0]] + pre_beats[1::BUILD_SPARSE_BEATS] if pre_beats else []
        post = [b for b in beats if b >= pre - 1e-3][::drop_n]  # from the drop downbeat, every drop_n beats
        cuts = sorted(set(sparse + post))
        return Timing(
            fmt, start, length, cuts, f"{name}-{k}bar",
            notes=[f"drop at {pre:.2f}s ({k} bar)", f"after the drop a cut every {drop_n} beat(s)"],
        )  # fmt: skip
    # split
    start, name = _drop(a, song)
    length = snap(max(2, round(SPLIT_TARGET_S / bar)))
    beats = _beats(a, start, length)
    top = [beats[0]] + beats[1::2]
    bottom = beats[0::2]
    return Timing(
        fmt, start, length, top, name, bottom_cuts=bottom, notes=["top odd beats, bottom even beats"]
    )


def check_no_motion(cfg) -> None:
    """The plan-level no-zoom invariant: motion none, no push-in / Ken Burns / camcorder / era look."""
    bad = []
    if getattr(cfg, "motion", "none") != "none":
        bad.append(f"motion={cfg.motion}")
    if cfg.hook.push_in_first or cfg.look.push_in:
        bad.append("push_in")
    if cfg.look.camcorder or cfg.look.era_look:
        bad.append("camcorder/era look")
    if bad:
        raise FormatError("formats never zoom / move: " + ", ".join(bad))


# ------------------------------------------------------------------ material + render


def _now() -> _dt.datetime:
    return _dt.datetime.now(_dt.UTC)


def _iso(t: _dt.datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def longshot_pick(
    cands: Sequence[tuple[dict, float, str]], taste: Mapping[int, float], bar: float
) -> dict | None:
    """The best taste-scored approved clip long enough for a longshot; its whole approved file is usable
    (library windows of one grabbed clip share the file). Tie-break: user library clips, longer, number."""
    best: tuple | None = None
    for s, _c, _src in cands:
        dur = float(s.get("file_duration") or s.get("duration") or 0.0)
        if not longshot_bars(bar, dur):
            continue
        key = (float(taste.get(int(s["n"]), 0.5)), -CLD.footage_tier(s), dur, -int(s["n"]))
        if best is None or key > best[0]:
            best = (key, s)
    return None if best is None else best[1]


def longshot_window(shot: Mapping[str, Any], length: float) -> dict:
    """The shot re-windowed to `length` s inside its approved file, centred on its own window."""
    dur = float(shot.get("file_duration") or shot.get("duration") or length)
    mid = (float(shot["file_in"]) + float(shot["file_out"])) / 2.0
    a = min(max(0.0, mid - length / 2.0), max(0.0, dur - length))
    return {**shot, "file_in": round(a, 3), "file_out": round(a + length, 3)}


def footage_for(
    fo: CLD.Footage, niche: str, exclude_vibes: Sequence[str] = ()
) -> list[tuple[dict, float, str]]:
    """Approved clips of the niche, minus any clip that ALSO carries an excluded (paused) vibe tag, so a
    paused niche's footage never shows up in another niche's auto reel
    (e.g. a gym clip also tagged travel)."""
    bad = {int(s["n"]) for v in exclude_vibes if v in fo.vocab for s, _c, _src in fo.for_vibe(v)}
    return [c for c in fo.for_vibe(niche) if int(c[0]["n"]) not in bad]


def feasible(
    fmt: str, fo: CLD.Footage, niche: str, a: B.Analysis, exclude_vibes: Sequence[str] = ()
) -> tuple[bool, str]:
    """Can this niche make this format from APPROVED footage? (ok, reason)."""
    cands = footage_for(fo, niche, exclude_vibes)
    if not cands:
        return False, f"{niche}: no approved tagged clips"
    if fmt == "longshot" and longshot_pick(cands, fo.taste(), _bar(a)) is None:
        return False, f"{niche}: no approved clip >= {LONGSHOT_MIN_BARS} bars for a longshot"
    return True, ""


def hook_opts_label(e: Mapping[str, Any]) -> str:
    return (
        f"format={e['format']}+niche={e['niche']}+song_id={e['song_id']}+start={e['section']}"
        f"+len={e['duration']:g}+look={e['look']}+clip_share={e['clip_share']:g}"
    )


@dataclass
class Planned:
    """One planned reel (material drawn, nothing rendered): what the clip floor compares."""

    niche: str
    fmt: str
    tm: Timing
    picks: list[CLD.Pick]
    bottom_picks: list[CLD.Pick]
    info: dict[str, Any]
    binfo: dict[str, Any]
    share: float
    cands: list[tuple[dict, float, str]]


def seg_len_of(cuts: Sequence[float], length: float) -> float:
    """The longest shot of a cut list (s): the segment length extra moments are cut at."""
    ends = [*cuts[1:], length]
    return round(max((b - a for a, b in zip(cuts, ends, strict=False)), default=length), 4)


def _images_for(fo: CLD.Footage, niche: str, lib) -> list[tuple[str, Path]]:
    from .song import style_pool

    img_themes = list(fo.vocab[niche].images)
    if lib is None or not img_themes:
        return []
    return [(i, Path(lib.path_of(i))) for i in style_pool(lib, img_themes)]


def plan_reel(
    song: Path,
    analysis: B.Analysis,
    fo: CLD.Footage,
    niche: str,
    fmt: str,
    *,
    lib=None,
    seed: int = 1,
    cut_beats: int = DEFAULT_CUT_BEATS,
    build_drop_cut_beats: int | None = None,
    min_moment_gap_s: float | None = DEFAULT_MIN_MOMENT_GAP_S,
    exclude_vibes: Sequence[str] = (),
    images: Sequence[tuple[str, Path]] | None = None,
) -> Planned:
    """Plan (never render) one reel of `fmt` for `niche`: timing + material + planned clip_share.
    min_moment_gap_s None = no extra segments (the pre-MC-34 draw)."""
    if fmt not in FORMATS:
        raise FormatError(f"unknown format {fmt!r}; use one of {', '.join(FORMATS)}")
    if niche not in fo.vocab:
        raise FormatError(f"unknown niche (vibe) {niche!r}")
    ok, why = feasible(fmt, fo, niche, analysis, exclude_vibes)
    if not ok:
        raise FormatError(why)
    bar = _bar(analysis)
    cands = footage_for(fo, niche, exclude_vibes)
    taste = fo.taste()
    rng = np.random.default_rng([seed, int(hashlib.sha1(f"{niche}|{fmt}".encode()).hexdigest()[:8], 16)])
    imgs = list(images) if images is not None else _images_for(fo, niche, lib)
    lshot: dict | None = None
    if fmt == "longshot":
        lshot = longshot_pick(cands, taste, bar)
        assert lshot is not None
        tm = plan_timing(fmt, analysis, song, float(lshot.get("file_duration") or lshot["duration"]))
    else:
        tm = plan_timing(fmt, analysis, song, cut_beats=cut_beats, build_drop_cut_beats=build_drop_cut_beats)
    if tm.start + tm.length > analysis.duration - 0.05:
        raise FormatError(f"{fmt}: start {tm.start:.2f}s + {tm.length:.2f}s runs past the song end")
    bottom_picks: list[CLD.Pick] = []
    binfo: dict[str, Any] = {}
    gap = min_moment_gap_s
    if lshot is not None:
        picks = [CLD.Pick("shot", shot=longshot_window(lshot, tm.length), conf=1.0, tag_source="")]
        info: dict[str, Any] = {
            "cuts": 1,
            "matching_shots": len(cands),
            "footage_cuts": 1,
            "distinct_shots": 1,
            "filler_stills": 0,
            "repeated_shots": 0,
            "clips_ratio": 1.0,
        }
    else:
        sl = seg_len_of(tm.cuts, tm.length)
        picks, info = CLD.plan_material(
            len(tm.cuts), cands, imgs, rng, taste=taste, seg_len=sl if gap is not None else None, min_gap=gap
        )
        if tm.bottom_cuts is not None:
            bsl = seg_len_of(tm.bottom_cuts, tm.length)
            top_used = {int(p.shot["n"]) for p in picks if p.shot is not None}
            top_files = {str(p.shot["file"]) for p in picks if p.shot is not None}
            rest = [c for c in cands if int(c[0]["n"]) not in top_used and str(c[0]["file"]) not in top_files]
            bottom_picks, binfo = CLD.plan_material(
                len(tm.bottom_cuts), rest, imgs, rng, taste=taste,
                seg_len=bsl if gap is not None else None, min_gap=gap,
            )  # fmt: skip
            if len(bottom_picks) < len(tm.bottom_cuts):  # no clip left and no stills: reuse top clips
                bottom_picks, binfo = CLD.plan_material(
                    len(tm.bottom_cuts), cands, imgs, rng, avoid=frozenset(top_used), taste=taste
                )
                tm.notes.append("bottom half reuses top clips (not enough approved clips / stills)")
    share = CLD.clip_share(picks, tm.cuts, tm.length)
    if tm.bottom_cuts is not None:
        share = round((share + CLD.clip_share(bottom_picks, tm.bottom_cuts, tm.length)) / 2.0, 4)
    return Planned(niche, fmt, tm, picks, bottom_picks, info, binfo, share, cands)


def segment_supply(cands: Sequence[tuple[dict, float, str]], seg_len: float, min_gap: float | None) -> int:
    """Distinct footage segments a niche can give at this shot length: its approved clips + the extra
    non-overlapping segments of their approved ranges (MC-34; min_gap None = clips only)."""
    if not cands:
        return 0
    picks = [CLD.Pick("shot", shot=s, conf=c, tag_source=src) for s, c, src in cands]
    if min_gap is None or seg_len <= 0:
        return len(picks)
    return len(picks) + len(CLD.extra_segments(picks, 10_000, seg_len, min_gap))


def _paused_vibes(fo: CLD.Footage, config_dir: Path | None) -> set[str]:
    """Vibes of a paused niche (config/themes.yaml), resolved against this vocabulary; {} when unknown."""
    from . import niches as NI

    cdir = Path(config_dir) if config_dir is not None else Path("config")
    if not (cdir / "themes.yaml").is_file():
        return set()
    try:
        paused = NI.load(cdir)
    except Exception:
        return set()
    return {v for v in fo.vocab if v in paused.vibes or paused.any_part(v)}


def floor_meta(floor: float, req: Planned, got: Planned, fallback: str, tried: list[dict]) -> dict:
    return {
        "requested": round(float(floor), 4),
        "planned_share": got.share,
        "requested_plan_share": req.share,
        "fallback": fallback,
        "met": got.share >= floor - 1e-9,
        "original_format": req.fmt,
        "original_niche": req.niche,
        "format": got.fmt,
        "niche": got.niche,
        "tried": tried,
    }


def plan_with_floor(
    song: Path,
    analysis: B.Analysis,
    fo: CLD.Footage,
    niche: str,
    fmt: str,
    *,
    min_clip_share: float | None,
    lib=None,
    seed: int = 1,
    cut_beats: int = DEFAULT_CUT_BEATS,
    build_drop_cut_beats: int | None = None,
    min_moment_gap_s: float | None = DEFAULT_MIN_MOMENT_GAP_S,
    exclude_vibes: Sequence[str] = (),
    config_dir: Path | None = None,
    fallback_formats: Sequence[str] = DEFAULT_FLOOR_FORMATS,
    max_niches: int = DEFAULT_FLOOR_MAX_NICHES,
    skip_niches: Collection[str] = (),
    log: Callable[[str], None] = print,
    requested: Planned | None = None,
) -> tuple[Planned, dict]:
    """The requested plan, or the clip-floor fallback (module doc, MC-34): (1) a format with fewer shots
    (fallback_formats, in order) in the same niche, (2) another UNPAUSED niche by footage supply (requested
    format first, then the fallback formats; at most max_niches niches; `skip_niches` too), (3) the best
    achievable plan, stills-padded, logged loudly. Planning only (cheap); every try is bounded and listed in
    meta["tried"]. min_clip_share None / 0 = no floor (meta fallback none, met None). `requested`: an
    already planned reel to judge instead of planning (niche, fmt) here (`themes` passes its own plan)."""
    kw: dict[str, Any] = dict(
        lib=lib, seed=seed, cut_beats=cut_beats, build_drop_cut_beats=build_drop_cut_beats,
        min_moment_gap_s=min_moment_gap_s,
    )  # fmt: skip
    paused = _paused_vibes(fo, config_dir) | set(exclude_vibes)
    excl = sorted(paused)
    if niche in paused:
        raise FormatError(f"{niche} is paused (unpause it first)")
    req = requested or plan_reel(song, analysis, fo, niche, fmt, exclude_vibes=excl, **kw)
    floor = float(min_clip_share or 0.0)
    if floor <= 0:
        meta = floor_meta(0.0, req, req, "none", [])
        meta["met"] = None
        return req, meta
    tried = [{"niche": niche, "format": fmt, "share": req.share}]
    if req.share >= floor - 1e-9:
        return req, floor_meta(floor, req, req, "none", tried)
    seen: list[Planned] = [req]

    def attempt(v: str, f: str) -> Planned | None:
        if any(t["niche"] == v and t["format"] == f for t in tried):
            return None
        try:
            p = plan_reel(song, analysis, fo, v, f, exclude_vibes=excl, **kw)
        except FormatError as e:
            tried.append({"niche": v, "format": f, "share": None, "error": str(e)})
            return None
        tried.append({"niche": v, "format": f, "share": p.share})
        seen.append(p)
        return p

    for f in fallback_formats:  # (1) fewer shots, same niche
        p = attempt(niche, f)
        if p is not None and p.share >= floor - 1e-9:
            log(
                f"clip floor {floor:.2f}: {fmt} {niche} planned {req.share:.2f} -> "
                f"fallback format:{f} ({p.share:.2f})"
            )
            return p, floor_meta(floor, req, p, f"format:{f}", tried)
    sl = seg_len_of(req.tm.cuts, req.tm.length)
    others = [v for v in fo.vocab if v != niche and v not in paused and v not in skip_niches]
    supply = {v: segment_supply(footage_for(fo, v, excl), sl, min_moment_gap_s) for v in others}
    ranked = sorted((v for v in others if supply[v] > 0), key=lambda v: (-supply[v], v))[: max(0, max_niches)]
    for v in ranked:  # (2) a better-stocked unpaused niche
        for f in [fmt, *[x for x in fallback_formats if x != fmt]]:
            p = attempt(v, f)
            if p is not None and p.share >= floor - 1e-9:
                tag = f"niche:{v}" if f == fmt else f"niche:{v},format:{f}"
                log(
                    f"clip floor {floor:.2f}: {fmt} {niche} planned {req.share:.2f} -> "
                    f"fallback {tag} ({p.share:.2f})"
                )
                return p, floor_meta(floor, req, p, tag, tried)
    best = max(seen, key=lambda p: p.share)  # (3) first plan with the best share (requested on ties)
    log(
        f"WARNING: CLIP FLOOR MISSED: {fmt} {niche} planned {req.share:.2f} < {floor:.2f}; no format / niche "
        f"fallback reaches it ({len(tried)} plans tried); rendering {best.fmt} {best.niche} at "
        f"{best.share:.2f} with stills padding"
    )
    return best, floor_meta(floor, req, best, "stills-padded", tried)


def render_format(
    song: Path,
    analysis: B.Analysis,
    fo: CLD.Footage,
    niche: str,
    fmt: str,
    out: Path,
    *,
    lib=None,
    look: str = "none",
    seed: int = 1,
    preview: bool = False,
    dry_run: bool = False,
    clips_dir: Path = Path("media/clips"),
    render: Callable[..., Any] | None = None,
    render_id: str | None = None,
    exclude_vibes: Sequence[str] = (),
    now: _dt.datetime | None = None,
    log: Callable[[str], None] = print,
    cut_beats: int = DEFAULT_CUT_BEATS,
    build_drop_cut_beats: int | None = None,
    min_moment_gap_s: float | None = DEFAULT_MIN_MOMENT_GAP_S,
    min_clip_share: float | None = None,
    config_dir: Path | None = None,
    fallback_formats: Sequence[str] = DEFAULT_FLOOR_FORMATS,
    max_niches: int = DEFAULT_FLOOR_MAX_NICHES,
    planned: Planned | None = None,
    clip_floor: dict | None = None,
) -> dict[str, Any]:
    """Plan (and unless dry_run render) one reel of `fmt` for `niche`; returns its manifest entry.
    MC-34: `cut_beats` / `build_drop_cut_beats` (cut grid), `min_moment_gap_s` (extra segments),
    `min_clip_share` (None = no floor, the library default; the commands pass config/formats.yaml 0.8):
    below it plan_with_floor falls back and the entry's niche / format are the ones actually rendered,
    `clip_floor` says what happened. `planned` + `clip_floor`: an already decided plan (queue fill)."""
    from . import variants as VA
    from .grade import parse_grade_flag

    if fmt not in FORMATS:
        raise FormatError(f"unknown format {fmt!r}; use one of {', '.join(FORMATS)}")
    if look not in LOOKS:
        raise FormatError(f"unknown look {look!r}; use one of {', '.join(LOOKS)}")
    if niche not in fo.vocab:
        raise FormatError(f"unknown niche (vibe) {niche!r}")
    if planned is None:
        planned, clip_floor = plan_with_floor(
            song, analysis, fo, niche, fmt, min_clip_share=min_clip_share, lib=lib, seed=seed,
            cut_beats=cut_beats, build_drop_cut_beats=build_drop_cut_beats, min_moment_gap_s=min_moment_gap_s,
            exclude_vibes=exclude_vibes, config_dir=config_dir, fallback_formats=fallback_formats,
            max_niches=max_niches, log=log,
        )  # fmt: skip
    niche, fmt = planned.niche, planned.fmt
    tm, picks, bottom_picks = planned.tm, planned.picks, planned.bottom_picks
    info, binfo, cands = planned.info, planned.binfo, planned.cands
    CLD.assert_approved([*picks, *bottom_picks], fo.approved, clips_dir)
    sid = CLD.song_id(song)
    t = now or _now()
    rid = render_id or f"{sid}-{fmt}-{niche}-{t.strftime('%m%d-%H%M%S')}"
    spec = VA.VariantSpec(
        id=rid,
        index=1,
        section_id=tm.section,
        start_source=tm.section,
        start=tm.start,
        duration=tm.length,
        cut_mode="beat",
        theme_key=niche,
        themes=[niche],
        seed=seed,
    )
    cfg = VA.variant_config(song, spec, None, clips_dir)
    cfg.clips_ratio = 0.0
    cfg.grade = parse_grade_flag(look) if look != "none" else None
    check_no_motion(cfg)
    plan = CLD.build_plan(cfg, analysis, tm.cuts, picks, seed)
    if tm.bottom_cuts is not None:
        plan.bottom = CLD.build_plan(cfg, analysis, tm.bottom_cuts, bottom_picks, seed + 1)
        plan.divider = SPLIT_DIVIDER_PX // (2 if preview else 1)
    share = planned.share
    all_picks = [*picks, *bottom_picks]
    n_cuts = len(tm.cuts) + len(tm.bottom_cuts or [])
    n_foot = sum(1 for p in all_picks if p.kind == "shot")
    secs = 0.0
    rep: dict[str, Any] = {}
    if not dry_run:
        out.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        (render or R.render_plan)(plan, cfg, out, "preview" if preview else None, None, rep)
        secs = round(time.monotonic() - t0, 2)
        log(f"{fmt} {niche}: {out} ({secs:.1f}s render, clip share {share:.2f})")
    ids = CLD.plan_ids(all_picks)
    eff_cut = 0 if fmt == "longshot" else (2 if fmt == "split" else int(cut_beats))
    entry: dict[str, Any] = {
        "id": rid,
        "file": str(out),
        "song_id": sid,
        "song": str(song),
        "song_hash": CLD.song_hash(song) if Path(song).is_file() else "",
        "niche": niche,
        "theme": niche,
        "format": fmt,
        "look": look,
        "layout": "split" if fmt == "split" else "full",
        "section": tm.section,
        "start": round(tm.start, 4),
        "duration": round(plan.total, 4),
        "bpm": round(analysis.bpm, 3),
        "cuts": tm.cuts,
        "bottom_cuts": tm.bottom_cuts,
        "n_cuts": n_cuts,
        "first_shot_seconds": round(tm.cuts[1] - tm.cuts[0], 4) if len(tm.cuts) > 1 else round(tm.length, 4),
        "cut_beats": eff_cut,
        "build_drop_cut_beats": (
            int(cut_beats if build_drop_cut_beats is None else build_drop_cut_beats)
            if fmt == "build"
            else None
        ),
        "clip_share": share,
        "clips_ratio": round(n_foot / n_cuts, 4) if n_cuts else 0.0,
        "footage_cuts": n_foot,
        "filler_stills": sum(1 for p in all_picks if p.kind == "image"),
        "extra_segments": sum(1 for p in all_picks if p.seg_in is not None),
        "matching_shots": len(cands),
        "material": {"top": info, "bottom": binfo or None},
        **ids,
        "seed": seed,
        "fit": "stretch",
        "motion": "none",
        "captions": False,
        "hook_text": "",
        "loop": plan.loop,
        "preview": preview,
        "dry_run": dry_run,
        "created_at": _iso(t),
        "render_seconds": secs,
        "loudness": rep,
        "notes": tm.notes,
        "style": "clip_led",
        "clip_floor": clip_floor,
    }
    entry["hook_opts"] = hook_opts_label(entry)
    return entry


def floor_text(e: Mapping[str, Any]) -> str:
    """'clips 86% | fallback none' for Telegram captions / logs (fallback '-' when no floor ran)."""
    cf = e.get("clip_floor") or {}
    fb = cf.get("fallback") if cf.get("met") is not None else "off"
    return f"clips {round(100 * float(e.get('clip_share') or 0.0))}% | fallback {fb or 'none'}"

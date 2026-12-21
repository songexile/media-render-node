"""python -m music_slideshow <command>"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from pathlib import Path
from typing import Any

from .clips import CLIP_EXTS
from .config import (
    CUT_MODES,
    DROP_CUTS,
    FITS,
    HOOK_TEXT_STYLES,
    LOOP_SEAMS,
    MOTIONS,
    SNAP_MODES,
    ConfigError,
    hook_preset,
    load_project,
    parse_cut_every,
    parse_start_spec,
)


class CliError(Exception):
    """A command failed. exit_code: 1 = failed check/run, 2 = bad input."""

    def __init__(self, code: str, message: str, exit_code: int = 2):
        super().__init__(message)
        self.code, self.message, self.exit_code = code, message, exit_code


def _emit(args, **fields) -> None:
    """Fields for the --json result object (ignored in human mode)."""
    args.result.update(fields)


def _project(path: str, cut_mode: str | None = None, fit: str | None = None, args=None):
    cfg = load_project(path, root=Path.cwd(), style=getattr(args, "style", None))
    if cut_mode:
        cfg.cut_mode = cut_mode
    if fit:
        cfg.fit = fit
    if args is not None:
        _apply_hook_args(cfg, args)
    return cfg.validate()


def _add_hook_args(p) -> None:
    g = p.add_argument_group("hook / timing options (all opt-in)")
    g.add_argument(
        "--style",
        default=None,
        metavar="NAME|FILE|none",
        help="look preset: a styles/NAME.yaml (nomad_night, dark_gym, default, or your own) or a path to a "
        ".yaml; `none` = raw engine defaults. Sets fit, motion, captions, cut mode, hook text STYLE, "
        "loudness, theme hints and opener taste as data; never hook text. Also `style:` in the project "
        "YAML. Explicit flags (--fit crop ...) and project keys beat the style. Default: styles/default.yaml",
    )
    g.add_argument(
        "--start",
        default=None,
        metavar="SEC|auto|dropN|loopN",
        help="where in the song to start. A number of seconds is SNAPPED to the nearest grid downbeat (the "
        "adjustment is printed; --snap off keeps the raw number). `drop1`/`drop2`.. = that drop's "
        "phrase-start downbeat; `auto` = the best drop; `loop1`/`loop2`.. = a ranked loop window from "
        "`sections SONG`: start AND length = its exact bars on the fitted grid (may be under 7 s). A number "
        "always wins over YAML `start: auto`. To A/B 8 s vs 15 s fairly pin the SAME start on both runs",
    )
    g.add_argument(
        "--loop-section",
        type=int,
        default=None,
        metavar="N",
        help="alias for --start loopN: the Nth ranked loop window (see `sections SONG`), length = its "
        "grid-exact 2/4/8 bars (the 7 s minimum does not apply), seamless loop on",
    )
    g.add_argument(
        "--snap",
        choices=SNAP_MODES,
        default=None,
        help="numeric --start: snap to the nearest grid downbeat (default) or beat, or `off` to keep the "
        "raw number. Tokens (dropN, loopN, auto) are always on the grid",
    )
    g.add_argument(
        "--length",
        type=float,
        default=None,
        metavar="SEC",
        help="clip length, 7-20 s (A/B lengths with the same numeric --start, not `auto`). Ignored by "
        "loopN (the window sets it); with --loop a grid-exact 2/4/8-bar length under 7 s is kept",
    )
    g.add_argument(
        "--loop",
        action="store_true",
        default=None,
        help="seamless loop (separate from --hook): length = whole bars on the grid, the audio tail "
        "crossfades into the pre-roll (0.15 s) so the end flows into the start, and the picture restarts "
        "on a hard cut on the bar line (--loop-seam). make-song loops by default (--no-loop). Compare 8 s "
        "loops vs 15 s with the same numeric --start",
    )
    g.add_argument(
        "--no-loop",
        action="store_true",
        default=None,
        help="no seamless loop (make-song loops by default in image mode); plain 0.4 s fade out",
    )
    g.add_argument(
        "--loop-seam",
        choices=LOOP_SEAMS,
        default=None,
        help="picture at the loop point: cut (default: the last shot ends exactly on the bar line = video "
        "end, the replay starts on a fresh cut, last image != first) | hero (old: last shot repeats shot 1 "
        "+ 0.15 s dissolve)",
    )
    g.add_argument(
        "--cut-every",
        default=None,
        metavar="1|2|4|auto|off",
        help="cut every N beats counted from beat 1 of the clip (replaces --cut-mode / every_n_beats; yaml "
        "and style key cut_every:). auto = every beat below 140 BPM, every 2 beats at 140+. The first cut "
        "always comes by 1 beat after the start (still openers)",
    )
    g.add_argument(
        "--hook",
        action="store_true",
        default=None,
        help="preset: --best-first + --fast-intro 2 (adds no text; push-in is retired from the preset)",
    )
    g.add_argument("--best-first", action="store_true", default=None, help="shot 1 = top-scoring image")
    g.add_argument(
        "--push-in-first",
        action="store_true",
        default=None,
        help="slow push-in on shot 1 only (explicit opt-in; NOT in --hook)",
    )
    g.add_argument(
        "--hook-text",
        default=None,
        metavar="TEXT",
        help="overlay text (first ~2 s unless --hook-text-mode full); your own words, never auto-generated",
    )
    g.add_argument(
        "--hook-text-mode",
        choices=["intro", "full"],
        default=None,
        help="intro (default) = hook text for the first ~2 s; full = keep it on screen for the whole video",
    )
    g.add_argument(
        "--hook-text-style",
        choices=HOOK_TEXT_STYLES,
        default=None,
        help="normal (default) | big: larger text on a semi-opaque dark band in the top third. Only "
        "affects your own --hook-text; never adds text",
    )
    g.add_argument(
        "--flash-intro",
        action="store_true",
        default=None,
        help="opener: hero still for one beat (like every other still), burst of 3-6 quarter-beat shots, "
        "then beat cuts; the hero never comes back (stills only; off by default, not part of --hook, "
        "replaces --fast-intro there)",
    )
    g.add_argument(
        "--motion",
        choices=MOTIONS,
        default=None,
        help="none (default: stills stay still) | kenburns: subtle 1.00->1.08 push-in/pan on stills, "
        "seeded and smooth (recommended for Reels so stills are not frozen; overrides --push-in-first)",
    )
    g.add_argument(
        "--clips",
        default=None,
        metavar="DIR",
        help="folder of your own video clips (default media/clips; mp4/mov/webm/mkv; clip audio is muted, "
        "except the --ambient-intro opener; the song is the only other sound). "
        "No folder or no clips = nothing changes",
    )
    g.add_argument(
        "--clips-ratio",
        type=float,
        default=None,
        metavar="R",
        help="0-1: fraction of shots that are clips (default 0; at least 1 if R>0 and clips exist)",
    )
    g.add_argument(
        "--clip-opener",
        action="store_true",
        default=None,
        help="shot 1 is a clip (moving first frame) whenever any clip is available; with --loop the "
        "closing shot repeats it",
    )
    g.add_argument(
        "--ambient-intro",
        type=float,
        default=None,
        metavar="SEC",
        help="open with SEC seconds of a clip playing WITH ITS OWN AUDIO, then the song comes in exactly on "
        "--start (0.15 s crossfade) and the cuts follow the beat. Output = SEC + length. Needs a clip in "
        "--clips (shortened to the clip's length; error if none). Later clips start after the intro window. "
        "With --loop the seamless audio/picture seam is not applied (the video starts on clip audio). "
        "Default 0 = off; max 20",
    )
    g.add_argument(
        "--drop-cuts",
        choices=DROP_CUTS,
        default=None,
        help="off | half_beat: half-beat cuts for the first bar after --start (the drop with --start auto). "
        "Off unless the style enables it (nomad_night does); this flag beats the style",
    )
    g.add_argument(
        "--fast-intro", type=float, default=None, metavar="SEC", help="cut every half-beat for the first SEC"
    )


def _add_title_card_args(p) -> None:
    """render / make / make-song / variants: the opt-in title card (off unless --title-card is given)."""
    from .config import TITLE_DURATION, TITLE_LOFI, TITLE_MIN, TITLE_STYLES

    g = p.add_argument_group("title card (opt-in; the text is only ever your own words)")
    g.add_argument(
        "--title-card",
        default=None,
        metavar="TEXT",
        help="turn the card on with YOUR hook line: solid-blue Movie Maker 2007 card before shot 1, song "
        "audio runs under it from the start. A newline makes a second line. Not --hook-text (an overlay)",
    )
    g.add_argument(
        "--title-sub", default=None, metavar="TEXT", help="your optional second line (needs --title-card)"
    )
    g.add_argument(
        "--title-style",
        default=None,
        metavar="NAME",
        help=f"card preset: {', '.join(TITLE_STYLES)} (default; XP Movie Maker 'Two-Line Title, Fly Out')",
    )
    g.add_argument(
        "--title-duration",
        type=float,
        default=None,
        metavar="S",
        help=f"card seconds (default {TITLE_DURATION:g}, min {TITLE_MIN:g}); shorter scales fade / hold / "
        "fly clock, longer only extends the hold",
    )
    g.add_argument(
        "--title-lofi",
        choices=TITLE_LOFI,
        default=None,
        help="360p-YouTube compression look on the CARD only "
        "(default heavy for wmm2007; none = sharp; light = milder)",
    )
    g.add_argument(
        "--title-snap-beats",
        dest="title_snap",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="snap the card length to whole beats (default: on when a beat grid is used, off for "
        "onset / phrase cuts)",
    )


def _title_card_from_args(args):
    """TitleCardConfig from the --title-* flags, or None when --title-card is absent. The text is exactly
    what the user typed; a --title-* flag without --title-card is an error (nothing is ever defaulted)."""
    from .config import TitleCardConfig

    text = getattr(args, "title_card", None)
    extra = {
        "--title-sub": getattr(args, "title_sub", None),
        "--title-style": getattr(args, "title_style", None),
        "--title-duration": getattr(args, "title_duration", None),
        "--title-lofi": getattr(args, "title_lofi", None),
        "--title-snap-beats": getattr(args, "title_snap", None),
    }
    if text is None:
        given = [k for k, v in extra.items() if v is not None]
        if given:
            raise CliError("bad_args", f"{', '.join(given)} needs --title-card TEXT (your own words)")
        return None
    card = TitleCardConfig(
        text=text,
        sub=extra["--title-sub"] or "",
        style=extra["--title-style"] or "wmm2007",
        duration=extra["--title-duration"] if extra["--title-duration"] is not None else 4.0,
        lofi=extra["--title-lofi"] or "heavy",
        snap=extra["--title-snap-beats"],
    )
    try:
        return card.validate()
    except ConfigError as e:
        raise CliError("bad_args", str(e)) from None


def _add_grade_args(p) -> None:
    """render / make / make-song / variants: optional colour grade, independent of style."""
    from .grade import GRADE_FLAGS

    p.add_argument(
        "--grade",
        choices=GRADE_FLAGS,
        default=None,
        help="colour grade on the slideshow BODY only (not the title card). none / off = no grade; "
        "valencia, xpro or valencia_xpro = the 2012 Instagram Valencia/X-Pro look. Default: none, "
        "unless the style sets one (insta_2012 does). This flag overrides the style",
    )


def _apply_grade_arg(cfg, args) -> None:
    raw = getattr(args, "grade", None)
    if raw is None:
        return
    from .grade import GradeError, parse_grade_flag

    try:
        cfg.grade = parse_grade_flag(raw)
    except GradeError as e:
        raise CliError("bad_args", str(e)) from None


def _add_loudness_args(p) -> None:

    g = p.add_argument_group("loudness (on by default)")
    g.add_argument(
        "--target-lufs",
        default=None,
        metavar="LUFS|off",
        help="song section integrated loudness, -30..0 (default -14); `off` leaves levels as they are",
    )
    g.add_argument(
        "--intro-lufs",
        default=None,
        metavar="LUFS|off",
        help="with --ambient-intro: clip audio loudness, -30..0 (default -17: a few dB under the song, "
        "not a huge jump); `off` = leave the clip audio as it is",
    )
    g.add_argument(
        "--true-peak",
        type=float,
        default=None,
        metavar="DBTP",
        help="true-peak ceiling of the limiter, -3..0 (default -1)",
    )
    g.add_argument(
        "--no-loudness", action="store_true", default=None, help="same as --target-lufs off (no normalising)"
    )


def _apply_loudness_args(cfg, args) -> None:
    from .loudness import parse_target

    if getattr(args, "target_lufs", None) is not None:
        cfg.target_lufs = parse_target(args.target_lufs)
    if getattr(args, "intro_lufs", None) is not None:
        cfg.intro_lufs = parse_target(args.intro_lufs)
    if getattr(args, "true_peak", None) is not None:
        cfg.true_peak_db = args.true_peak
    if getattr(args, "no_loudness", None):
        cfg.target_lufs = None


def _loud_text(rep: dict) -> str:
    """One stderr line: measured song / intro loudness of a render."""
    if not rep:
        return "loudness: off (levels unchanged)"
    parts = []
    for k in ("intro", "song"):
        r = rep.get(k)
        if r and r.get("lufs") is not None:
            parts.append(
                f"{k} {r['lufs']:g} LUFS (was {r['in_lufs']:g}, {r['gain_db']:+g} dB, TP {r['true_peak']:g})"
            )
    return "loudness: " + ("; ".join(parts) if parts else "silent, unchanged")


def _apply_hook_args(cfg, args) -> None:
    """CLI overrides on top of the project YAML. Only flags actually given change anything."""
    if getattr(args, "start", None) is not None:
        cfg.start, cfg.start_auto, cfg.start_token = parse_start_spec(args.start)
    if getattr(args, "loop_section", None) is not None:
        n = args.loop_section
        if n < 1:
            raise CliError("bad_args", "--loop-section must be >= 1")
        if cfg.start_token and cfg.start_token != f"loop{n}":
            raise CliError("bad_args", f"--loop-section {n} conflicts with --start {cfg.start_token}")
        cfg.start, cfg.start_auto, cfg.start_token = 0.0, False, f"loop{n}"
    if getattr(args, "snap", None) is not None:
        cfg.start_snap = args.snap
    if getattr(args, "length", None) is not None:
        cfg.length = args.length
    if getattr(args, "loop", None):
        cfg.loop = True
    if getattr(args, "no_loop", None):
        if getattr(args, "loop", None):
            raise CliError("bad_args", "--loop and --no-loop together")
        cfg.loop = False
    if getattr(args, "loop_seam", None) is not None:
        cfg.loop_seam = args.loop_seam
    if getattr(args, "cut_every", None) is not None:
        try:
            cfg.cut_every = parse_cut_every(args.cut_every)
        except ConfigError as e:
            raise CliError("bad_args", str(e)) from None
    if getattr(args, "hook", None):
        cfg.hook = hook_preset(cfg.hook)  # explicit flags below still override
    if getattr(args, "best_first", None):
        cfg.hook.best_first = True
    if getattr(args, "hook_text", None):
        cfg.hook.text = args.hook_text
    if getattr(args, "push_in_first", None):
        cfg.hook.push_in_first = True
    if getattr(args, "flash_intro", None):
        cfg.hook.flash_intro = True
    if getattr(args, "hook_text_style", None) is not None:
        cfg.hook.text_style = args.hook_text_style
    if getattr(args, "hook_text_mode", None) is not None:
        cfg.hook.text_mode = args.hook_text_mode
    if getattr(args, "fast_intro", None) is not None:
        cfg.hook.fast_intro = args.fast_intro
    if getattr(args, "motion", None) is not None:
        cfg.motion = args.motion
    if getattr(args, "drop_cuts", None) is not None:
        cfg.drop_cuts = args.drop_cuts
    if getattr(args, "clips", None) is not None:
        cfg.clips = [Path(args.clips)]
    if getattr(args, "clips_ratio", None) is not None:
        cfg.clips_ratio = args.clips_ratio
    if getattr(args, "clip_opener", None):
        cfg.clip_opener = True
    if getattr(args, "ambient_intro", None) is not None:
        cfg.ambient_intro = args.ambient_intro
    card = _title_card_from_args(args)
    if card is not None:
        cfg.title_card = card
    _apply_grade_arg(cfg, args)
    _apply_loudness_args(cfg, args)


def _progress(bar):
    def cb(i: int, total: int) -> None:
        bar.update(max(0, int(i * 100 / total) - bar.n))

    return cb


def _add_progress_args(sp) -> None:
    sp.add_argument(
        "--quiet",
        action="store_true",
        help="no terminal progress bar (the live progress JSON is still written)",
    )
    sp.add_argument(
        "--progress-file",
        default=None,
        metavar="FILE",
        help="live progress JSON (default <out>/progress/current.json; read by the picker Renders panel)",
    )


def _tracker(args, command: str):
    """A RenderProgress for this command: writes the progress JSON and drives the stderr bar."""
    from . import progress as PG

    path = Path(args.progress_file) if args.progress_file else PG.default_path(args.out)
    return PG.RenderProgress(path, command, quiet=args.quiet)


def cmd_beats(args) -> int:
    from . import hook as HK
    from .audio import beats as B

    cfg = _project(args.project, args=args)
    out_dir = Path(args.out)
    a = B.analyse(cfg.track, cfg.bpm, out_dir / ".cache", cfg.bpm_range, cfg.expected_bpm)
    cfg, timing = HK.resolve_timing(cfg, a)
    cuts = HK.cuts_for(cfg, a)
    print(f"track: {cfg.track.name}  duration: {a.duration:.1f}s")
    print(
        f"BPM: {a.bpm:.3f} ({a.bpm_source})"
        + (f", grid error {a.grid.grid_error_ms:.1f} ms" if a.grid else "")
    )
    print(HK.describe_timing(timing))
    for w in timing["warnings"]:
        print(f"WARNING: {w}")
    print(f"segment: {cfg.start:.1f}s + {cfg.length:.1f}s, mode={cfg.cut_mode}")
    print(f"{len(cuts)} cuts (segment-relative): " + ", ".join(f"{c:.2f}" for c in cuts))
    dest = out_dir / cfg.name / "beats.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        json.dumps(
            {
                "bpm": a.bpm,
                "bpm_source": a.bpm_source,
                "start": cfg.start,
                "length": cfg.length,
                "cut_mode": cfg.cut_mode,
                "cuts": cuts,
                "beats": a.beats,
                "onsets": a.onsets,
            },
            indent=1,
        )
    )
    print(f"wrote {dest}")
    _emit(
        args,
        track=str(cfg.track),
        bpm=a.bpm,
        bpm_source=a.bpm_source,
        start=cfg.start,
        start_source=timing["start_source"],
        length=cfg.length,
        cut_mode=cfg.cut_mode,
        cuts=cuts,
        n_cuts=len(cuts),
        beats_json=str(dest),
        warnings=timing["warnings"],
        notes=timing["notes"],
        grid=None if a.grid is None else a.grid.to_dict(),
        options=HK.options_dict(cfg),
    )
    return 0


def cmd_check_beats(args) -> int:
    from . import check as C
    from . import hook as HK
    from .audio import beats as B
    from .config import PRESETS

    cfg = _project(args.project, args.cut_mode, args=args)
    out_dir = Path(args.out)
    auto = B.analyse(cfg.track, None, out_dir / ".cache", cfg.bpm_range, cfg.expected_bpm)
    a = B.analyse(cfg.track, cfg.bpm, out_dir / ".cache", cfg.bpm_range, cfg.expected_bpm)
    expected = cfg.expected_bpm or cfg.bpm or B.bpm_hint_from_name(cfg.track)
    cfg, timing = HK.resolve_timing(cfg, a)
    print(HK.describe_timing(timing))
    if a.grid is not None and a.grid.xcheck_bpm:
        print(
            f"cross-check (librosa tempogram): {a.grid.xcheck_bpm:.1f} BPM, "
            f"{'agrees' if a.grid.xcheck_agrees else 'DISAGREES'} with the grid up to an octave"
        )
    print(f"BPM detected (auto, folded into {cfg.bpm_min:g}-{cfg.bpm_max:g}): {auto.bpm:.1f}")
    print(f"BPM used: {a.bpm:.1f} ({a.bpm_source})  expected: {expected if expected else 'n/a'}")
    cuts = HK.cuts_for(cfg, a)
    fine_until, subdiv = HK.fine_window(cfg, a)
    rep = C.check_plan(cuts, a, cfg.start, PRESETS[cfg.preset]["fps"], fine_until, subdiv)
    print(C.format_report(f"plan [{cfg.cut_mode}]", rep))
    ok = rep.ok or cfg.cut_mode != "beats"
    vrep = None
    if args.video:
        intro = 0.0
        if cfg.ambient_intro > 0:  # same clip choice + shortening as the render
            from . import clips as CL
            from . import render as R

            src = R.ambient_clip(CL.load_clips(cfg.clips), cfg.ambient_intro)
            intro = min(cfg.ambient_intro, src.duration)
        vrep = C.check_video(Path(args.video), a, cfg.start, cuts, fine_until, subdiv, intro)
        print(C.format_report(f"video {Path(args.video).name}", vrep))
        ok = ok and (vrep.ok or cfg.cut_mode != "beats")
    warnings = list(timing["warnings"])
    if expected and abs(auto.bpm - expected) > 3 and not cfg.bpm:
        warnings.append(f"detected {auto.bpm:.1f} differs from expected {expected}; set bpm: in the yaml")
        print(f"WARNING: {warnings[-1]}")
        ok = False
    res = {
        "bpm_detected": auto.bpm,
        "bpm_used": a.bpm,
        "bpm_expected": expected,
        "plan": {"ok": rep.ok, "n_cuts": len(rep.cuts), "worst_offset_s": rep.worst},
        "video": None
        if vrep is None
        else {"ok": vrep.ok, "n_cuts": len(vrep.cuts), "worst_offset_s": vrep.worst},
        "cuts": cuts,
        "start": cfg.start,
        "start_source": timing["start_source"],
        "warnings": warnings,
        "options": HK.options_dict(cfg),
    }
    _emit(args, **res)
    if not ok:
        raise CliError(
            "check_failed", "beat check failed: " + "; ".join(warnings or ["cuts off the beat"]), 1
        )
    return 0


def cmd_measure_beats(args) -> int:
    from . import beatmetrics as BM

    video = Path(args.video)
    if not video.is_file():
        raise CliError("no_video", f"video not found: {video}")
    cuts, start = None, args.start
    if args.cuts_json:
        try:
            cuts, st = BM.load_cuts(Path(args.cuts_json))
        except (OSError, ValueError) as e:
            raise CliError("bad_args", f"cannot read cuts: {e}") from None
        start = start if start is not None else st
    song = Path(args.song) if args.song else None
    if song is not None and not song.is_file():
        raise CliError("no_song", f"song file not found: {song}")
    if song is not None and start is None:
        raise CliError("bad_args", "--song needs --start SEC (or a cuts json that carries `start`)")
    m = BM.measure_video(video, cuts, song, start, Path(args.out) / ".cache", args.frame_rule)
    print(BM.summary(m))
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save).write_text(json.dumps(m, indent=1))
        print(f"wrote {args.save}")
    _emit(args, **m)
    return 0


def cmd_render(args) -> int:
    with _tracker(args, "render") as tr:
        return _cmd_render(args, tr)


def _cmd_render(args, tr) -> int:
    from . import hook as HK
    from . import render as R
    from .visuals.media import list_images

    cfg = _project(args.project, args.cut_mode, args.fit, args)
    imgs = list_images(Path(args.images) if args.images else cfg.images)
    if not imgs:
        raise CliError("no_images", f"no images found in {args.images or cfg.images}")
    scores = None
    if cfg.hook.best_first:  # rank: --scores file, else CLIP taste (--taste-rank), else file-name order
        from . import hook as HK

        if args.scores:
            scores = HK.scores_for(imgs, HK.load_scores_file(Path(args.scores)))
        elif args.taste_rank:
            from .paths import Paths

            scores = HK.taste_scores(imgs, _embedder(Paths(Path.cwd())))
    n = args.variants if args.variants is not None else (1 if args.preview else None)
    from .audio import beats as B

    out_dir = Path(args.out)
    tr.start(cfg.track)
    analysis = B.analyse(cfg.track, cfg.bpm, out_dir / ".cache", cfg.bpm_range, cfg.expected_bpm)
    _, timing = HK.resolve_timing(cfg, analysis)
    print(HK.describe_timing(timing))
    for w in timing["warnings"]:
        print(f"WARNING: {w}")
    tr.plan([f"v{i}" for i in range(1, (n or cfg.variants) + 1)])
    tr.stage("rendering")
    plans: list[R.Plan] = []
    timings: list[float] = []
    loud: list[dict] = []
    outs = R.render_variants(
        cfg,
        imgs,
        Path(args.out),
        variants=n,
        preview=args.preview,
        progress=tr.frame,
        scores=scores,
        plans=plans,
        analysis=analysis,
        timings=timings,
        loudness=loud,
        on_variant=tr.variant_event,
        on_stage=tr.stage,
    )
    tr.finish()
    _print_title(cfg, plans[0])
    for o, sec, ld in zip(outs, timings, loud, strict=True):
        print(o)
        print(f"  rendered in {sec:.1f}s; {_loud_text(ld)}", file=sys.stderr)
    if plans[0].intro > 0:
        print(
            f"ambient intro: {plans[0].intro:g}s of clip audio, song starts at {plans[0].start:.3f}s "
            f"(output t={plans[0].intro:g}s); total {plans[0].length:g}s",
            file=sys.stderr,
        )
    _emit(
        args,
        track=str(cfg.track),
        outputs=[str(o) for o in outs],
        seed=cfg.seed,
        bpm=plans[0].bpm,
        bpm_source=plans[0].bpm_source,
        start=plans[0].start,
        start_source=timing["start_source"],
        warnings=timing["warnings"],
        length=plans[0].length,
        duration=round(plans[0].total, 4),
        **_title_fields(cfg, plans[0]),
        variants=[
            {"file": str(o), "render_seconds": sec, "loudness": ld, **HK.plan_summary(pl)}
            for o, pl, sec, ld in zip(outs, plans, timings, loud, strict=True)
        ],
        options=HK.options_dict(cfg),
    )
    return 0


def _title_fields(cfg, plan) -> dict:
    """--json / manifest fields of the title card (empty without a card). Text = the user's own words."""
    from . import title_card as TC

    if cfg.title_card is None:
        return {}
    return TC.describe(cfg.title_card, plan.title, plan.title_beats)


def _print_title(cfg, plan) -> None:
    if cfg.title_card is None:
        return
    snap = f" = {plan.title_beats} beats" if plan.title_beats else " (not snapped)"
    print(
        f"title card: {cfg.title_card.style}, {plan.title:.3f}s{snap}, lofi {cfg.title_card.lofi}; song from "
        f"{plan.start:.3f}s under it, shot 1 at output t={plan.title:.3f}s; total {plan.total:.3f}s",
        file=sys.stderr,
    )


def cmd_render_ab(args) -> int:
    from tqdm import tqdm

    from . import ab as AB
    from . import hook as HK
    from .audio import beats as B
    from .visuals.media import list_images

    openers = AB.parse_openers(args.openers)
    cfg = _project(args.project, args.cut_mode, args.fit, args)
    imgs = list_images(Path(args.images) if args.images else cfg.images)
    if not imgs:
        raise CliError("no_images", f"no images found in {args.images or cfg.images}")
    scores = None
    if cfg.hook.best_first:
        if args.scores:
            scores = HK.scores_for(imgs, HK.load_scores_file(Path(args.scores)))
        elif args.taste_rank:
            from .paths import Paths

            scores = HK.taste_scores(imgs, _embedder(Paths(Path.cwd())))
    out_dir = Path(args.out)
    analysis = B.analyse(cfg.track, cfg.bpm, out_dir / ".cache", cfg.bpm_range, cfg.expected_bpm)
    rcfg, timing = HK.resolve_timing(cfg, analysis)
    print(HK.describe_timing(timing))
    for w in timing["warnings"]:
        print(f"WARNING: {w}")
    bar = tqdm(total=100, unit="%", leave=False)
    res = AB.run_ab(
        cfg,
        imgs,
        out_dir,
        openers,
        preview=args.preview,
        analysis=analysis,
        scores=scores,
        progress=_progress(bar),
    )
    bar.close()
    previews: dict = {"sheet": None, "covers": {}}
    if not args.no_preview:
        from . import preview as PV

        previews = _write_previews(
            [
                PV.Reel(
                    r.file,
                    r.opener,
                    cfg.hook.text,
                    cfg.hook.text_style,
                    cfg.hook.text_mode,
                    cfg.opener_rules,
                )
                for r in res
            ],
            out_dir / cfg.name,
        )
    for r in res:
        print(r.file)
        print(
            f"  {r.opener}: {r.duration:g}s, song at {r.start:.3f}s, rendered in {r.render_seconds:.1f}s; "
            f"{_loud_text(r.loudness)}",
            file=sys.stderr,
        )
    print(f"logged {len(res)} rows to {out_dir / 'log.csv'} (opener column; fill in posted/views yourself)")
    _emit(
        args,
        track=str(cfg.track),
        seed=res[0].seed,
        start=rcfg.start,
        start_source=timing["start_source"],
        length=rcfg.length,
        warnings=timing["warnings"],
        openers=openers,
        outputs=[r.as_dict() for r in res],
        log=str(out_dir / "log.csv"),
        options=HK.options_dict(cfg),
        preview_sheet=previews["sheet"],
        covers=previews["covers"],
    )
    return 0


def _embedder(paths):
    from .discover.score import OpenClipEmbedder
    from .paths import load_yaml

    sc = load_yaml(paths.config / "scoring.yaml")
    return OpenClipEmbedder(sc.get("model", "ViT-B-32"), sc.get("pretrained", "laion2b_s34b_b79k"))


def cmd_serpapi_credits(args) -> int:
    """Searches left on the SerpAPI account (MC-33). Key read in-process; prints only numbers / a date."""
    import os

    from dotenv import load_dotenv

    from .discover import fetch as F

    load_dotenv()
    key = os.getenv("SERPAPI_KEY") or os.getenv("SerpAPI")
    if not key:
        raise CliError("discover_setup", "SERPAPI_KEY not set (put it in .env)")
    res = F.serpapi_account(key)
    if not res.get("ok"):
        raise CliError("serpapi_account", str(res.get("error")), 1)
    for k, v in res.items():
        if k != "ok":
            print(f"{k}: {v}")
    _emit(args, **{k: v for k, v in res.items() if k != "ok"})
    return 0


def cmd_discover(args) -> int:
    from dotenv import load_dotenv

    from .discover import fetch as F
    from .discover.run import run_discover
    from .paths import Paths

    paths = Paths(Path.cwd())
    if not args.fixture and not args.live:
        raise CliError(
            "live_not_requested",
            "refusing to spend SerpAPI searches without --live (or use --fixture FILE to replay a recording)",
        )
    if args.pinned:
        from .discover.run import PinnedQueryError, pinned_queries

        try:
            pinned_queries(paths.queries_file, args.theme, args.max_searches)
        except PinnedQueryError as e:
            raise CliError("bad_pinned", str(e)) from None
    if not args.fixture:
        load_dotenv()  # only read the API key when a live run was explicitly requested
    try:
        client = F.make_client(
            fixture=Path(args.fixture) if args.fixture else None,
            tbs=(args.tbs or None),
        )
    except RuntimeError as e:
        raise CliError("discover_setup", str(e)) from None
    c = run_discover(
        paths,
        client,
        _embedder(paths),
        args.theme,
        args.max_searches,
        on_search=lambda i, n, q, k: print(f"[{i}/{n}] {q!r}: {k} results"),
        workers=args.download_workers,  # None -> discover.download_workers in config/scoring.yaml
        pinned=args.pinned,
    )
    print(c)
    print(f"next: python -m music_slideshow review  ({c['pending']} images pending)")
    _emit(args, counts=c, live=bool(args.live and not args.fixture))
    return 0


def cmd_review(args) -> int:
    from .discover import fetch as F
    from .discover import queries as Q
    from .discover import score as S
    from .library import contact as CT
    from .library import review as RV
    from .library import triage as TR
    from .library.index import Library
    from .paths import Paths

    override_auto = bool(getattr(args, "override_auto_rejected", False))
    if override_auto and not (args.apply or args.apply_numbers is not None):
        raise CliError("bad_args", "--override-auto-rejected only works with --apply or --apply-numbers")

    paths = Paths(Path.cwd())
    store = F.CandidateStore(paths.candidates)
    if args.eval:
        return _review_eval(args, paths, store)
    sp = paths.candidates / "scores.json"
    if not sp.exists():
        raise CliError("nothing_to_review", "nothing to review: run `discover` first")
    scores = S.load_scores(sp)
    lib, stats = Library(paths.library), Q.QueryStats(paths.library / "query_stats.json")
    ctx = TR.make_context(paths, _embedder(paths))
    themes = list(ctx.themes)

    def on_apply(dec):
        ids = [i for i, d in dec.items() if d.get("action") == "keep" and i in store.items]
        embs = {}
        if ids:
            e = ctx.cache.get(ids, [store.folder / store.items[i]["file"] for i in ids], ctx.embedder)
            embs = dict(zip(ids, e, strict=False))
        res = RV.apply_decisions(dec, store, scores, lib, stats, embs, override_auto_rejected=override_auto)
        if any(not d.get("auto") for d in dec.values()):
            m = TR.retrain(ctx, lib, store)  # taste model follows every batch of user decisions
            if m:
                print(f"taste model retrained on {m.n_pos} keeps / {m.n_neg} rejects -> {ctx.model_path}")
            else:
                print("taste model not trained yet (needs at least one keep and one reject)")
        return res

    if args.apply:
        res = on_apply(json.loads(Path(args.apply).read_text()))
        print(res)
        _emit(args, mode="apply", result=res)
        return 0
    if args.apply_numbers is not None:
        order_file = paths.review_dir / "review_order.json"
        if not order_file.exists():
            raise CliError("no_review_order", "no review_order.json: run `review --sheet` first")
        try:
            dec, notes = CT.numbers_to_decisions(
                args.apply_numbers, json.loads(order_file.read_text()), themes
            )
        except CT.NumberSyntaxError as e:
            raise CliError("bad_numbers", f"review: {e}") from None
        print(f"using {order_file}")
        for n in notes:
            print(n)
        res = on_apply(dec)
        print(res)
        _emit(args, mode="apply_numbers", notes=notes, result=res)
        return 0

    items = TR.triage_pending(ctx, store)
    by_bucket = {b: sum(i.bucket == b for i in items) for b in (TR.AUTO_KEEP, TR.AUTO_REJECT, TR.ASK_USER)}
    print(f"triage of {len(items)} pending: {by_bucket}")
    if args.auto:
        dec = TR.auto_decisions(items)
        print(f"--auto: applying {len(dec)} confident decisions ->", on_apply(dec))
        items = [i for i in items if i.bucket == TR.ASK_USER]
    else:
        print("suggest only: nothing applied (use --auto to apply auto_keep/auto_reject)")
    if args.sheet:
        per = int(ctx.cfg.get("triage", {}).get("per_sheet", 12))
        if args.mode == "uncertain":
            items = TR.sort_uncertain(items)
        nums = CT.assign_numbers([i.id for i in items], paths.review_dir / "review_numbers.json")
        files, order = CT.write_contact_sheets(
            items, lambda i: store.folder / store.items[i]["file"], paths.review_dir, per, numbers=nums
        )
        _emit(
            args,
            mode="sheet",
            buckets=by_bucket,
            sheets=[str(f) for f in files],
            numbered_images=len(order),
        )
        print(f"wrote {len(files)} sheets ({len(order)} numbered images) to {paths.review_dir}")
        for f in files:
            print(f)
        print('then: review --apply-numbers "keep all except 21, 39"')
        return 0
    tri = {i.id: i for i in items}
    html_items = RV.pending_items(store, scores, tri)
    RV.write_sheet(paths.review_dir / "sheet.html", html_items, themes)
    _emit(args, mode="serve", buckets=by_bucket)
    RV.serve(paths.review_dir, store, on_apply, open_browser=not args.no_browser)
    return 0


def _review_eval(args, paths, store) -> int:
    from .library import evaluate as EV
    from .library import triage as TR
    from .library.index import Library

    ctx = TR.make_context(paths, _embedder(paths))
    lib = Library(paths.library)
    res = EV.leave_one_out(ctx, lib, store)
    print(json.dumps(res, indent=1))
    out = paths.out / "review_eval"
    out.mkdir(parents=True, exist_ok=True)
    (out / "loo.json").write_text(json.dumps(res, indent=1))
    orphans = paths.media / "orphaned_live_run"
    if orphans.is_dir():
        rep = EV.report_unlabeled(ctx, orphans, out)
        print({k: v for k, v in rep.items() if k != "items"})
        print(f"contact sheets per bucket in {out}")
    _emit(args, mode="eval", leave_one_out=res, report_dir=str(out))
    return 0


def cmd_make(args) -> int:
    with _tracker(args, "make") as tr:
        return _cmd_make(args, tr)


def _cmd_make(args, tr) -> int:
    from . import hook as HK
    from .library.index import Library
    from .make import MakeError, make
    from .paths import Paths

    cfg = _project(args.project, fit=args.fit, args=args)
    lib = Library(Paths(Path.cwd()).library)
    warnings: list[str] = []

    def log(msg: str) -> None:
        warnings.append(msg)
        print(msg)

    tr.start(cfg.track)
    tr.plan([f"v{i}" for i in range(1, (args.variants or cfg.variants) + 1)])
    try:
        r = make(
            cfg,
            lib,
            Path(args.out),
            preview=args.preview,
            variants=args.variants,
            progress=tr.frame,
            log=log,
            on_variant=tr.variant_event,
            on_stage=tr.stage,
        )
    except MakeError as e:
        raise CliError("make_failed", f"make: {e}") from None
    tr.finish()
    print(f"theme: {r['theme']}")
    for o, pl in zip(r["variants"], r["plans"], strict=True):
        print(o)
        print(f"  rendered in {pl['render_seconds']:.1f}s; {_loud_text(pl['loudness'])}", file=sys.stderr)
    if r["caption"]:
        print(r["caption"])
    _emit(
        args,
        theme=r["theme"],
        start=r["timing"]["start"],
        start_source=r["timing"]["start_source"],
        length=r["timing"]["length"],
        outputs=[str(o) for o in r["variants"]],
        caption=str(r["caption"]) if r["caption"] else None,
        image_ids=r["images"],
        fresh_left=r["fresh_left"],
        seed=cfg.seed,
        variants=r["plans"],
        warnings=warnings,
        options=HK.options_dict(cfg),
    )
    return 0


def _parse_hook_texts(items: list[str] | None, valid: dict[str, str]) -> dict[str, str]:
    """`--hook-text-for NAME=TEXT` (repeatable) -> {style label: text}. NAME is a style as typed in
    --styles or its name; anything else is an error (a typo must not silently drop the text)."""
    out: dict[str, str] = {}
    for item in items or []:
        name, sep, text = item.partition("=")
        name = name.strip()
        if not sep or not name:
            raise CliError("bad_args", f"--hook-text-for needs NAME=TEXT (got {item!r})")
        if name not in valid:
            raise CliError(
                "bad_args",
                f"--hook-text-for {name!r}: not one of the requested styles ({', '.join(sorted(valid))})",
            )
        out[valid[name]] = text
    return out


def _write_previews(reels, sheet_dir: Path) -> dict:
    from . import preview as PV

    res = PV.write_previews(reels, sheet_dir, log=lambda m: print(m, file=sys.stderr))
    if res["sheet"]:
        print(f"preview sheet: {res['sheet']}", file=sys.stderr)
    for cover in res["covers"].values():
        print(f"cover: {cover}", file=sys.stderr)
    return res


def cmd_make_song(args) -> int:
    from tqdm import tqdm

    from . import hook as HK
    from . import preview as PV
    from . import song as SG
    from . import styles as ST
    from .config import ProjectConfig
    from .library.index import Library
    from .paths import Paths

    song = Path(args.song)
    if not song.is_file():
        raise CliError("no_song", f"song file not found: {song}")
    if args.variants < 1:
        raise CliError("bad_args", "--variants must be >= 1")
    if args.styles and args.style:
        raise CliError("bad_args", "use --styles A,B (or the single-style alias --style A), not both")
    tokens = [t.strip() for t in (args.styles or args.style or "").split(",") if t.strip()] or [""]
    styles = [(t, ST.resolve_style(t, Path.cwd())) for t in tokens]  # unknown style = ConfigError (exit 2)
    from . import niches as NI

    paused = NI.load(Paths(Path.cwd()).config)
    for _tok, sty in styles:
        if sty is not None and NI.style_paused(sty.themes, paused.names):
            raise CliError("paused", NI.refusal(ST.label(sty), "style"), 2)
    labels = [ST.label(s) for _, s in styles]
    if len(set(labels)) != len(labels):
        raise CliError("bad_args", f"--styles lists a style twice: {', '.join(labels)}")
    valid = {**{t: ST.label(s) for t, s in styles if t}, **{lb: lb for lb in labels}}
    per_style = _parse_hook_texts(args.hook_text_for, valid)
    cfgs: list[tuple[str, ProjectConfig]] = []
    for (_, style), lb in zip(styles, labels, strict=True):
        cfg = ProjectConfig(track=song, name=song.stem, title=song.stem, start_auto=True)
        ST.apply_style(cfg, style)
        # image-mode reels loop by default (whole bars, seamless wrap); an ambient intro starts on clip audio,
        # so it cannot wrap. --no-loop turns it off.
        cfg.loop = not getattr(args, "ambient_intro", None)
        if args.fit:
            cfg.fit = args.fit
        if args.cut_mode:
            cfg.cut_mode = args.cut_mode
        _apply_hook_args(cfg, args)  # includes the shared --hook-text; per-style text replaces it below
        cfg.hook.text = per_style.get(lb, args.hook_text or "")
        cfg.variants = args.variants
        cfgs.append((lb, cfg.validate()))
    lib = Library(Paths(Path.cwd()).library)
    warnings: list[str] = []

    def log(msg: str) -> None:
        warnings.append(msg)
        print(msg, file=sys.stderr)

    bar = tqdm(total=100, unit="%", leave=False)
    rows = SG.run_make_song(
        song,
        cfgs,
        lib,
        Path(args.out),
        variants=args.variants,
        min_shots=args.min_shots,
        preview=args.preview,
        dry_run=args.dry_run,
        progress=_progress(bar),
        log=log,
        paused=paused.names,
    )
    bar.close()
    previews: dict = {"sheet": None, "covers": {}}
    if not args.no_preview and not args.dry_run:
        previews = _write_previews(
            [
                PV.Reel(
                    Path(r.path),
                    f"{r.style} v{r.variant}",
                    cfg.hook.text,
                    cfg.hook.text_style,
                    cfg.hook.text_mode,
                    cfg.opener_rules,
                    skip=float(r.title.get("title_duration", 0.0)) if r.title else 0.0,
                )
                for r in rows
                if r.path
                for lb, cfg in cfgs
                if lb == r.style
            ],
            Path(args.out) / song.stem,
        )
        for r in rows:
            r.cover = previews["covers"].get(r.path or "", "")
    print(SG.table(rows), file=sys.stderr)
    for r in rows:
        if r.title and r.variant == 1:
            t = r.title
            snap = f" = {t['title_beats']} beats" if t["title_beats"] else " (not snapped)"
            print(
                f"{r.style}: title card {t['title_style']} {t['title_duration']:.3f}s{snap}, "
                f"lofi {t['title_lofi']}{' (dry run: not rendered)' if args.dry_run else ''}",
                file=sys.stderr,
            )
    for r in rows:
        if r.path:
            print(r.path)
            print(
                f"  {r.style} v{r.variant}: rendered in {r.render_seconds:.1f}s; {_loud_text(r.loudness)}",
                file=sys.stderr,
            )
    done = [r for r in rows if r.status != "skipped"]
    _emit(
        args,
        song=str(song),
        styles=labels,
        variants=args.variants,
        min_shots=args.min_shots,
        results=[r.as_dict() for r in rows],
        outputs=[r.path for r in rows if r.path],
        skipped=[r.style for r in rows if r.status == "skipped"],
        log=str(Path(args.out) / "log.csv"),
        warnings=warnings,
        options={lb: HK.options_dict(c) for lb, c in cfgs},
        preview_sheet=previews["sheet"],
    )
    if not done:
        raise CliError(
            "all_styles_skipped",
            "every style was skipped (too few library images): " + "; ".join(r.reason for r in rows),
            1,
        )
    return 0


def cmd_queries(args) -> int:
    from .discover import queries as Q
    from .discover import suggest as SG
    from .library.index import Library
    from .paths import Paths, load_yaml

    paths = Paths(Path.cwd())
    templates = load_yaml(paths.config / "queries.yaml")
    themes = load_yaml(paths.config / "themes.yaml")["themes"]
    lib = Library(paths.library)
    stats = Q.QueryStats(paths.library / "query_stats.json")
    existing = [q for _, q in Q.read_queries(paths.queries_file)] if paths.queries_file.exists() else []
    existing += [r.get("query", "") for r in lib.data["rejections"]]
    fresh = {t: c["fresh"] for t, c in lib.counts_per_theme().items()}
    fresh = {t: fresh.get(t, 0) for t in themes}
    items = SG.suggest(
        lib.images, templates, stats, existing, args.theme, args.n, fresh=fresh, theme_cfg=themes
    )
    # which lines to run first in a --budget round: spread over themes, fewest fresh images first
    share = float((templates.get("suggest") or {}).get("explore_share", SG.DEFAULTS["explore_share"]))
    first, plan = SG.plan_round(items, args.budget, fresh, share)
    out = paths.media / "queries_suggested.txt"
    SG.write_suggestions(out, items, first, plan, args.budget, stats.proven())
    for s in items:
        print(f"{s.score:5.2f}  {s.theme} | {s.query}   [{s.source}]")
    print(
        f"{len(items)} proposals -> {out} (nothing searched; copy approved lines into {paths.queries_file})"
    )
    print(f"budget plan for --max-searches {args.budget}: " + ", ".join(f"{t}={k}" for t, k in plan.items()))
    _emit(
        args,
        file=str(out),
        proposals=[{"theme": s.theme, "query": s.query, "score": s.score, "source": s.source} for s in items],
        budget=args.budget,
        budget_plan=plan,
        searched=0,
    )
    return 0


def cmd_export_data(args) -> int:
    from . import transfer as TR

    res = TR.export_data(Path.cwd(), Path(args.archive) if args.archive else None, args.include_clips)
    print(f"wrote {res['archive']} ({res['files']} files, {res['bytes'] / 1e6:.1f} MB)")
    if not args.include_clips:
        print("clip videos not included (add --include-clips to pack media/clips/ videos)")
    _emit(args, **res)
    return 0


def cmd_import_data(args) -> int:
    from . import transfer as TR

    res = TR.import_data(Path.cwd(), Path(args.archive))
    print(f"imported {res['extracted']} files into {Path.cwd()}")
    for n in res["skipped"]:
        print(f"WARNING: skipped {n} (not an allowed location)", file=sys.stderr)
    _emit(args, **res)
    return 0


def _clips_scan(args, paths) -> int:
    from . import cliplib as CLB
    from . import clips as CL
    from .paths import load_yaml

    d = Path(args.clips) if args.clips else paths.media / "clips"
    if not d.is_dir():
        raise CliError(
            "no_clips_dir", f"clips folder not found: {d} (create it and drop clips in, or pass --clips)"
        )
    if not CL.find_clip_files([d]):  # nothing to do: do not load CLIP for that
        print(f"no clips found in {d} (looked for {', '.join(CLIP_EXTS)}); nothing to index")
        _emit(args, action="clips-scan", dir=str(d), found=0, scanned=0, skipped=0, unreadable=[], removed=[])
        return 0
    try:
        emb = _embedder(paths)
    except ImportError as e:
        raise CliError(
            "clip_missing", f"CLIP is not installed ({e}): pip install -r requirements-clip.txt", 1
        ) from None
    res = CLB.scan(d, emb, load_yaml(paths.config / "scoring.yaml"), force=args.force, log=print)
    print(
        f"{res['scanned']} scanned, {res['skipped']} unchanged, {len(res['unreadable'])} unreadable"
        f" -> {res['index']}"
    )
    _emit(args, action="clips-scan", **res)
    return 0


def cmd_clips(args) -> int:
    from . import cliplib as CLB
    from . import grab as GR
    from .paths import Paths, load_yaml

    paths = Paths(Path.cwd())
    out_dir = Path(args.out_dir) if args.out_dir else paths.media / "clips"
    try:
        start = GR.parse_time(args.from_, "from")
        end = GR.parse_time(args.to, "to")
        GR.validate_range(start, end)
        tags = GR.parse_tags(args.tags)
        clip, downloaded = GR.download(args.url, start, end, out_dir, force=args.force, log=print)
    except GR.GrabError as e:
        raise CliError(e.code, e.message, e.exit_code) from None
    print(f"clip: {clip}")
    res: dict = dict(
        action="clips-grab",
        url=args.url,
        file=str(clip),
        section=GR.section_arg(start, end),
        start=start,
        end=end,
        downloaded=downloaded,
        tags=tags,
        scanned=False,
    )
    if tags:
        res["sidecar"] = str(GR.write_sidecar(clip, tags))
        print(f"manual tags {tags} -> {res['sidecar']} (they win over the auto tags)")
    if args.no_scan:
        _emit(args, **res)
        return 0
    try:
        emb = _embedder(paths)
    except ImportError as e:
        _emit(args, **res)
        raise CliError(
            "clip_missing",
            f"downloaded {clip.name} but CLIP is not installed ({e}); pip install -r requirements-clip.txt "
            "then `library clips scan`",
            1,
        ) from None
    scan = CLB.scan_files(
        out_dir, [clip], emb, load_yaml(paths.config / "scoring.yaml"), force=downloaded, log=print
    )
    if scan["unreadable"]:
        _emit(args, **res)
        raise CliError(
            "unreadable_clip", f"{clip.name} downloaded but ffprobe cannot read it (empty section?)", 1
        )
    rec = CLB.effective(CLB.load_index(out_dir).get(clip.name, {}), CLB.load_tags(out_dir).get(clip.name))
    auto = {k: rec.get(k) for k in ("has_person", "motion_first_0_5s", "neon", "setting", "energy")}
    print("tags: " + ", ".join(f"{k}={v}" for k, v in auto.items()))
    _emit(args, **{**res, "scanned": True, "duration": rec.get("duration"), "effective": auto})
    return 0


def cmd_niches(args) -> int:
    """niches list | pause NAME | unpause NAME (config/themes.yaml `paused: true`; nothing else changes)."""
    from . import niches as NI
    from .paths import Paths

    cdir = Paths(Path.cwd()).config
    try:
        if args.action == "list":
            if args.name:
                raise CliError("bad_args", "niches list takes no name", 2)
            info = NI.listing(cdir)
            print(NI.listing_text(info))
            _emit(args, **info)
            return 0
        if not args.name:
            raise CliError("bad_args", f"niches {args.action} NAME (e.g. gym)", 2)
        res = NI.set_paused(cdir, args.name, args.action == "pause", dry_run=args.dry_run)
    except NI.NicheError as e:
        raise CliError("niches", e.message, e.exit_code) from None
    what = f"{res['word']} ({', '.join([*res['themes'], *res['vibes']])})"
    if args.dry_run:
        print(f"dry run: would {args.action} {what}; nothing written")
    elif not res["changed"]:
        print(f"{what}: already {'paused' if res['paused'] else 'active'}; nothing changed")
    else:
        print(f"{'paused' if res['paused'] else 'unpaused'} {what} in {cdir / NI.THEMES_FILE}")
    _emit(args, **res)
    return 0


def cmd_stats(args) -> int:
    import datetime as _dt

    from . import stats as ST

    out_dir = Path(args.out)
    try:
        if args.action == "add":
            if not args.reel:
                raise CliError("bad_args", "usage: stats add <variant_id | output path> --views N ...")
            values = {m: getattr(args, m) for m in ST.METRICS}
            reel, _ = ST.add(out_dir, args.reel, values, _dt.date.today().isoformat())
            print(
                f"stats saved for {reel.variant_id} ({reel.style}/{reel.opener}/{reel.length}) "
                f"-> {ST.stats_path(out_dir)}"
            )
            _emit(
                args,
                action="stats-add",
                variant_id=reel.variant_id,
                path=reel.path,
                stats=ST.read_stats(out_dir)[reel.variant_id],
            )
            return 0
        if args.reel:
            raise CliError("bad_args", "stats report takes no reel argument")
        rep = ST.report(out_dir)
        print(ST.format_report(rep))
        _emit(args, action="stats-report", **rep)
        return 0
    except ST.StatsError as e:
        raise CliError(e.code, e.message, 2) from None


def cmd_variants(args) -> int:
    with _tracker(args, "variants") as tr:
        return _cmd_variants(args, tr)


def _cmd_variants(args, tr) -> int:
    from . import variants as VA
    from .audio import beats as B
    from .config import FITS as _FITS
    from .library.index import Library
    from .paths import Paths, load_yaml
    from .song import style_pool

    song = Path(args.song)
    if not song.is_file():
        raise CliError("no_song", f"song file not found: {song}")
    if args.count < 1:
        raise CliError("bad_args", "--count must be >= 1")
    if args.fit and args.fit not in _FITS:
        raise CliError("bad_args", f"--fit must be one of {_FITS}")
    if args.clips_ratio is not None and not (0.0 <= args.clips_ratio <= 1.0):
        raise CliError("bad_args", "--clips-ratio must be 0-1")
    try:
        modes = VA.parse_cut_modes(args.cut_mode)
    except VA.VariantsError as e:
        raise CliError("bad_args", str(e)) from None
    card = _title_card_from_args(args)  # None unless --title-card (the user's own words)
    from .grade import GradeError, parse_grade_flag

    try:
        grade_override = parse_grade_flag(args.grade) if args.grade is not None else VA.GRADE_UNSET
    except GradeError as e:
        raise CliError("bad_args", str(e)) from None
    paths = Paths(Path.cwd())
    known = (
        list(load_yaml(paths.config / "themes.yaml").get("themes") or {})
        if (paths.config / "themes.yaml").is_file()
        else []
    )
    lib = Library(paths.library)
    tags = sorted({t for r in lib.images.values() for t in r.get("tags", ())} | set(known))
    limit = [t.strip() for t in (args.themes or "").split(",") if t.strip()] or None
    if limit:
        unknown = [t for t in limit if t not in tags]
        if unknown:
            raise CliError("bad_args", f"--themes: unknown theme(s) {', '.join(unknown)}")
    from . import niches as NI

    paused = NI.load(paths.config)
    if limit and any(paused.has(t) for t in limit):
        raise CliError("paused", NI.refusal(next(t for t in limit if paused.has(t)), "theme"), 2)
    if paused:
        held = [t for t in tags if paused.has(t)]
        tags = [t for t in tags if not paused.has(t)]
        if held:
            print(f"paused (not picked): {', '.join(held)}", file=sys.stderr)
    pools = {t: style_pool(lib, [t]) for t in (limit or tags)}
    if not args.dry_run:  # a dry run never touches the progress file (the last job stays visible)
        tr.start(song)
    analysis = B.analyse(song, None, Path(args.out) / ".cache")
    clips_dir = Path(args.clips)
    footage = None
    if getattr(args, "clip_led", False):
        from . import clipled as CLD

        footage = CLD.Footage.load(paths.media / "shots", paths.config, clips_dir)
        if not footage.doc.get("shots"):
            raise CliError(
                "no_shots",
                "--clip-led found no APPROVED clip in the shot catalogue: approve moments in the clips "
                "picker, "
                "then run `shots build` and `shots tag`",
            )
    clip_map = VA.clip_themes_of(clips_dir)
    clip_themes = set().union(*clip_map.values()) if clip_map else set()
    try:
        batch = VA.plan_variants(
            analysis,
            pools,
            args.count,
            seed=args.seed,
            duration=args.duration,
            cut_modes=modes,
            min_shots=args.min_shots,
            themes=limit,
            clip_themes=clip_themes,
            clips_ratio=args.clips_ratio,
            track=song,
        )
    except VA.VariantsError as e:
        raise CliError("bad_args", str(e)) from None
    for w in batch.warnings:
        print(f"WARNING: {w}", file=sys.stderr)
    tr.stage("planning")
    if not batch.specs:
        _emit(args, song=str(song), count=0, warnings=batch.warnings, skipped_themes=batch.skipped_themes)
        raise CliError("no_themes", "no theme has enough approved library images; nothing to render", 1)
    if len(batch.specs) < args.count:
        print(f"WARNING: only {len(batch.specs)} of {args.count} variants could be planned", file=sys.stderr)
    if args.dry_run:
        planned = VA.spec_dicts(batch)
        for sp, d in zip(batch.specs, planned, strict=True):
            t = VA.title_plan(sp, card, analysis)
            d.update(t)
            if grade_override is not VA.GRADE_UNSET:
                d["grade"] = None if grade_override is None else grade_override.preset  # type: ignore[attr-defined]
            tline = ""
            if t:
                snap = f"={t['title_beats']} beats" if t["title_beats"] else " not snapped"
                tline = f" + title {t['title_duration']:.3f}s{snap} lofi {t['title_lofi']}"
            print(
                f"{sp.id}: {sp.section_id} @ {sp.start:.2f}s {sp.duration:g}s {sp.cut_mode} "
                f"[{sp.theme_key}] seed {sp.seed} clips {sp.clips_ratio:g}{tline}",
                file=sys.stderr,
            )
        _emit(
            args,
            song=str(song),
            count=len(batch.specs),
            planned=planned,
            grid_trusted=batch.trusted,
            warnings=batch.warnings,
        )
        return 0
    vdir = Path(args.out) / song.stem / "variants"
    tr.plan([sp.id for sp in batch.specs], [str(vdir / f"{sp.id}.mp4") for sp in batch.specs])
    tr.stage("rendering")
    man = VA.run_variants(
        song,
        batch,
        lib,
        Path(args.out),
        analysis,
        preview=args.preview,
        silent=args.silent,
        fit=args.fit,
        clips_dir=clips_dir,
        clip_map=clip_map,
        progress=tr.frame,
        log=lambda m: print(m, file=sys.stderr),
        on_variant=tr.variant_event,
        on_stage=tr.stage,
        title_card=card,
        grade=grade_override,
        footage=footage,
    )
    tr.finish(manifest=str(vdir / "manifest.json"), sheet=man["sheet"])
    man["count_requested"] = args.count
    if len(man["variants"]) < args.count:
        man["warnings"].append(f"only {len(man['variants'])} of {args.count} variants rendered")
    mpath = Path(args.out) / song.stem / "variants" / "manifest.json"
    mpath.write_text(json.dumps(man, indent=2, default=str), encoding="utf-8")
    for ent in man["variants"]:
        print(ent["file"])
    if man["sheet"]:
        print(f"contact sheet: {man['sheet']}", file=sys.stderr)
    print(f"manifest: {mpath} ({man['total_render_seconds']:.1f}s total)", file=sys.stderr)
    _emit(
        args,
        song=str(song),
        count=len(man["variants"]),
        count_requested=args.count,
        outputs=[e["file"] for e in man["variants"]],
        manifest=str(mpath),
        sheet=man["sheet"],
        silent=args.silent,
        grid_trusted=batch.trusted,
        total_render_seconds=man["total_render_seconds"],
        warnings=man["warnings"],
        variants=man["variants"],
    )
    return 0


def _analyse_song(args, song_arg: str):
    from .audio import beats as B

    song = Path(song_arg)
    if not song.is_file():
        raise CliError("no_song", f"song file not found: {song}")
    a = B.analyse(song, None, Path(args.out) / ".cache")
    if a.grid is None:
        raise CliError("no_grid", f"no steady pulse found in {song.name}: cannot fit a beat grid", 1)
    return song, a


def cmd_sections(args) -> int:
    from . import gridtools as GT

    song, a = _analyse_song(args, args.song)
    print(f"track: {song.name}  duration: {a.duration:.1f}s")
    print(GT.format_report(a, top=args.top))
    data = GT.sections_json(a)
    dest = Path(args.out) / song.stem / "sections.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(data, indent=1))
    print(f"wrote {dest}")
    _emit(args, track=str(song), sections_json=str(dest), **data)
    return 0


def cmd_check_grid(args) -> int:
    from . import gridtools as GT
    from . import hook as HK
    from .config import ProjectConfig

    song, a = _analyse_song(args, args.song)
    spec = args.start
    if spec is None:  # default: the first drop, else the start of the track
        spec = "drop1" if a.structure().drops() else "0"
    sec, auto, token = parse_start_spec(spec)
    cfg = ProjectConfig(
        track=song, start=sec, start_auto=auto, start_token=token, length=args.length, start_snap="off"
    )
    cfg, timing = HK.resolve_timing(cfg, a)
    length = cfg.length if token.startswith("loop") else args.length
    print(HK.describe_timing(timing))
    res = GT.check_grid(a, song, cfg.start, length, Path(args.out) / song.stem)
    print(
        f"BPM {a.grid.bpm:.3f}  offset {a.grid.offset:.4f}s  median grid error {a.grid.grid_error_ms:.1f} ms"
    )
    print(f"wrote {res['wav']}  (song + clicks on every grid beat; higher double click = downbeat)")
    print(f"wrote {res['png']}  (low-band onset envelope with the grid; no video rendered)")
    _emit(args, track=str(song), grid=GT.grid_summary(a), start_source=timing["start_source"], **res)
    return 0


def cmd_doctor(args) -> int:
    from . import doctor as DR

    rep = DR.run(Path.cwd())
    print(DR.format_report(rep))
    _emit(args, **{k: v for k, v in rep.items() if k != "ok"})
    return 0 if rep["ok"] else 1


def cmd_library(args) -> int:
    from .library.index import Library
    from .paths import Paths

    paths = Paths(Path.cwd())
    if args.action == "clips":
        if args.sub != "scan":
            raise CliError("bad_args", "usage: library clips scan [--clips DIR] [--force]")
        return _clips_scan(args, paths)
    if args.sub:
        raise CliError("bad_args", f"unexpected argument {args.sub!r}")
    lib = Library(paths.library)
    if args.action == "backfill-flags":
        from . import styles as ST
        from .library import flags as FL
        from .paths import load_yaml

        extra = ST.all_groups(Path.cwd())  # inline CLIP groups of styles/*.yaml (e.g. dark_gym)
        todo = len(lib.images) if args.force else len(FL.missing_ids(lib, extra))
        if not todo:
            print("every library image already has taste flags")
            _emit(args, action="backfill-flags", written=0)
            return 0
        n = FL.backfill(
            lib,
            _embedder(paths),
            load_yaml(paths.config / "scoring.yaml"),
            force=args.force,
            log=print,
            extra=extra,
        )
        print(f"wrote people/neon/device_only/empty_skyline flags on {n} images (CPU, cached embeddings)")
        _emit(args, action="backfill-flags", written=n)
        return 0
    if args.action == "prune":
        ids = lib.synthetic_ids()
        if not args.synthetic:
            raise CliError("bad_args", "library prune needs --synthetic")
        if not args.yes:
            print(f"dry run: would remove {len(ids)} synthetic placeholder images (use --yes to do it)")
            for i in ids:
                print(f"  {i}  {lib.images[i].get('file')}")
            _emit(args, action="prune", dry_run=True, would_remove=ids)
            return 0
        lib.prune_synthetic()
        lib.save()
        print(f"removed {len(ids)} synthetic placeholder images")
        _emit(args, action="prune", dry_run=False, removed=ids)
        return 0
    n_syn = len(lib.synthetic_ids())
    n_rej = len(lib.data["rejections"])
    print(f"{len(lib.images)} approved images ({n_syn} synthetic), {n_rej} rejections logged")
    per_theme = lib.counts_per_theme()
    for t, c in per_theme.items():
        print(f"  {t}: {c['total']} total, {c['fresh']} fresh")
    _emit(args, approved=len(lib.images), synthetic=n_syn, rejections=n_rej, themes=per_theme)
    return 0


class _LazyEmbedder:
    """Loads CLIP only when something actually has to be embedded (cached runs stay model-free)."""

    def __init__(self, paths):
        self._paths, self._e = paths, None

    def _get(self):
        if self._e is None:
            self._e = _embedder(self._paths)
        return self._e

    def embed_paths(self, paths):
        from .discover.score import embed_readable

        return embed_readable(self._get(), paths)  # real CLIP: its own embed_paths; fakes: pre-filtered

    def embed_images(self, paths):
        return self._get().embed_images(paths)

    def embed_texts(self, texts):
        return self._get().embed_texts(texts)


def _id_list(path: str) -> list[str]:
    """Candidate ids from a JSON file: a list, or a {number: id} map such as review_order.json."""
    data = json.loads(Path(path).read_text())
    vals = list(data.values()) if isinstance(data, dict) else list(data)
    return [str(v["id"] if isinstance(v, dict) else v) for v in vals]


def cmd_rank_exemplars(args) -> int:
    import numpy as np

    from .discover import fetch as F
    from .discover import score as S
    from .library import exemplars as EX
    from .library.embcache import EmbCache
    from .library.index import Library
    from .paths import Paths, load_yaml

    paths = Paths(Path.cwd())
    store = F.CandidateStore(paths.candidates)
    lib = Library(paths.library)
    cfg = load_yaml(paths.config / "scoring.yaml")
    emb_fn = _LazyEmbedder(paths)
    lib_emb, lib_ids = lib.embeddings()
    sources = [
        dict(zip(lib_ids, lib_emb, strict=True)),
        EX.load_npz_cache(paths.candidates / "emb_cache.npz"),
    ]
    sources += [EX.load_npz_cache(Path(c)) for c in args.cache or []]
    tags = args.tag or ["gym_aesthetic"]
    ex_ids = EX.exemplar_ids(lib, tags, manual_only=not args.include_auto)
    ex_found, ex_emb, ex_missing = EX.gather_embeddings(
        ex_ids,
        [lib.path_of(i) for i in ex_ids],
        sources,
        emb_fn,
        EmbCache(paths.library / "exemplar_cache.npz"),
    )
    if not ex_found:
        raise CliError("no_exemplars", f"no kept library images tagged {', '.join(tags)} (with an embedding)")
    theme = args.theme or tags[0]
    scores = (
        {s.id: s for s in S.load_scores(paths.candidates / "scores.json")}
        if (paths.candidates / "scores.json").exists()
        else {}
    )
    recheck = set(args.recheck_auto_rejected or [])

    def rechecked(cid: str) -> bool:
        """An auto-reject whose scoring reason the caller asked to re-check under the theme's rules
        (never an overlay-filter drop)."""
        from .discover.overlay import is_overlay_drop

        c = store.items.get(cid) or {}
        return (
            c.get("status") == "auto_rejected"
            and cid in scores
            and scores[cid].reject_reason in recheck
            and not is_overlay_drop(c)
        )

    pool = (
        _id_list(args.pool)
        if args.pool
        else [i for i, c in store.items.items() if not c.get("status") or rechecked(i)]
    )
    excluded: set[str] = set()
    for f in args.exclude or []:
        excluded |= set(_id_list(f))
    counts = {
        "pool": len(pool),
        "excluded": 0,
        "already_decided": 0,
        "auto_rejected_at_scoring": 0,
        "rechecked": 0,
    }
    ids: list[str] = []
    for cid in dict.fromkeys(pool):
        c = store.items.get(cid)
        if cid in excluded:
            counts["excluded"] += 1
        elif c and rechecked(cid):
            counts["rechecked"] += 1  # re-vetoed below with the theme's rules; the store is not changed
            ids.append(cid)
        elif not c or c.get("status"):
            counts["already_decided"] += 1
        elif cid in scores and scores[cid].reject_reason:
            counts["auto_rejected_at_scoring"] += 1
        else:
            ids.append(cid)
    found, emb, missing = EX.gather_embeddings(
        ids,
        [store.folder / store.items[i]["file"] for i in ids],
        sources,
        emb_fn,
        EmbCache(paths.candidates / "emb_cache.npz"),
    )
    extra_paths: dict[str, Path] = {}
    for d in args.extra_dir or []:
        dp = Path(d)
        files = sorted(p for p in dp.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"))
        x_ids = [f"extra:{p.relative_to(dp.parent)}" for p in files]
        xf, xe, xm = EX.gather_embeddings(x_ids, files, [], emb_fn, EmbCache(dp / "emb_cache.npz"))
        extra_paths.update(zip(x_ids, files, strict=True))
        if len(xf):
            found, emb = found + xf, (np.concatenate([emb, xe]) if len(emb) else xe)
        missing += xm
    flags, redo = EX.theme_flags(
        found, emb, {cid: scores[cid].flags for cid in found if cid in scores}, cfg, theme, emb_fn.embed_texts
    )
    rej_ids: list[str] = []
    rej_emb = None
    if args.reject_weight:
        rej_all = EX.manual_reject_ids(lib, store.items, theme)
        rej_ids, rej_emb, _ = EX.gather_embeddings(
            rej_all,
            [store.folder / store.items[i]["file"] for i in rej_all],
            sources,
            emb_fn,
            EmbCache(paths.candidates / "emb_cache.npz"),
        )
    accepted, vetoed = EX.rank_by_exemplars(
        found,
        emb,
        ex_found,
        ex_emb,
        flags,
        cfg,
        top_k=args.top_k,
        dup_cosine=args.dup_cosine,
        theme=theme,
        rej_ids=rej_ids,
        rej_emb=rej_emb,
        reject_weight=args.reject_weight,
    )
    counts.update(
        exemplars=len(ex_found),
        exemplars_missing=len(ex_missing),
        ranked=len(accepted),
        vetoed=len(vetoed),
        skipped_missing=len(missing),
        extra_images=len(extra_paths),
        rejects=len(rej_ids),
    )
    print(f"exemplars: {len(ex_found)} ({'+'.join(tags)}); theme {theme} (recomputed: {redo}); {counts}")
    for n, r in enumerate(accepted[: args.top], 1):
        print(f"{n:3d}  {r.score:.4f}  {r.id}  nearest {r.nearest_exemplar}")
    result = {
        "method": f"score = 0.5*mean(top-{args.top_k} cosine to exemplars) + 0.5*cosine to exemplar centroid"
        f" - {args.reject_weight}*mean(top-{args.top_k} cosine to manual rejects)",
        "reject_weight": args.reject_weight,
        "exemplars": ex_found,
        "theme": theme,
        "theme_recomputed_flags": redo,
        "counts": counts,
        "ranked": [r.to_dict() for r in accepted],
        "vetoed": [r.to_dict() for r in vetoed],
        "skipped_missing": missing,
        "extra_paths": {k: str(v) for k, v in extra_paths.items()},
    }
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=1))
        print(f"wrote {args.out}")
    _emit(args, counts=counts, top=[r.id for r in accepted[: args.top]], out=args.out)
    return 0


def _flow_call(fn, *a, **kw):
    """Run a review_flow function; its FlowError becomes the CLI's CliError (same code / exit code)."""
    from .library import review_flow as RF

    try:
        return fn(*a, **kw)
    except RF.FlowError as e:
        raise CliError(e.code, e.message, e.exit_code) from None


def _tg_notify_sheet(args, s: dict) -> bool:
    """Post a newly built sheet to the owner's Telegram (MC-27a). Never raises: Telegram down = a warning."""
    from .optional import load

    TG = load("telegram_io")
    if TG is None:
        return False

    if s.get("reused") or not TG.auto_notify(getattr(args, "tg_notify", "auto")):
        return False
    try:
        TG.notify_sheet(Path.cwd(), Path(args.out), s["id"], TG.make_sender())
    except Exception as e:  # noqa: BLE001 - the sheet is built either way
        token = TG.load_config().token
        print(f"WARNING: Telegram sheet notice not sent: {TG.redact(str(e), token)}", file=sys.stderr)
        return False
    return True


def cmd_taste(args) -> int:
    """MC-33 taste scorer: train (labels = your manual keeps / rejects), score (clip moments + a theme's
    pending candidates), report (held-out metrics, thresholds). Offline; nothing is kept / rejected."""
    from .library import taste_flow as TF
    from .paths import Paths

    paths = Paths(Path.cwd())

    def factory():
        import torch

        torch.set_num_threads(max(1, args.threads))
        from .discover.score import OpenClipEmbedder
        from .paths import load_yaml

        sc = load_yaml(paths.config / "scoring.yaml")
        return OpenClipEmbedder(
            sc.get("model", "ViT-B-32"), sc.get("pretrained", "laion2b_s34b_b79k"), batch=8
        )

    log = lambda m: print(m, file=sys.stderr)  # noqa: E731
    try:
        if args.action == "train":
            r = TF.train(Path.cwd(), Path(args.out), factory, log=log)
            if not r.get("trained"):
                raise CliError("no_labels", f"taste scorer not trained: {r.get('reason')}", 1)
            for line in TF.report_lines(TF.report(Path.cwd())):
                print(line)
            _emit(args, **{k: v for k, v in r.items() if k != "config"})
            return 0
        if args.action == "score":
            res: dict = {}
            if not args.no_clips:
                res["clips"] = TF.score_clips(Path.cwd(), factory, log=log)
            if args.theme:
                res["pending"] = TF.score_pending(
                    Path.cwd(), Path(args.out), args.theme, factory, use_clip=not args.no_clip, log=log
                )
            print(json.dumps(res, indent=1, default=str)[:4000])
            _emit(args, **res)
            return 0
        r = TF.report(Path.cwd())
        for line in TF.report_lines(r):
            print(line)
        _emit(args, **r)
        return 0
    except FileNotFoundError as e:
        raise CliError("no_taste_model", str(e), 1) from None


def cmd_review_sheet(args) -> int:
    from .library import review_flow as RF
    from .paths import Paths

    paths = Paths(Path.cwd())
    if args.show_hidden:
        h = _flow_call(RF.hidden_list, Path.cwd(), Path(args.out), args.theme, lambda: _embedder(paths))
        print(
            f"{args.theme}: {len(h['hidden'])} of {h['pending']} pending hidden by the taste scorer "
            f"(p_keep < {h['hide_below']}); still pending on disk. Show them: review-sheet --theme "
            f"{args.theme} --fresh --include-hidden"
        )
        for r in h["hidden"][:200]:
            print(f"  {r['id']}  p_keep {r['p_keep']:.3f}  {r['query']}")
        _emit(args, **h)
        return 0
    stage_dir = (
        None if args.no_stage else (Path(args.stage_dir) if args.stage_dir else RF.default_stage_dir())
    )
    s = _flow_call(
        RF.make_sheet,
        Path.cwd(),
        Path(args.out),
        args.theme,
        lambda: _embedder(paths),
        n=args.n,
        reject_weight=args.reject_weight,
        fresh=args.fresh,
        reshow=args.reshow,
        stage_dir=stage_dir,
        include_hidden=args.include_hidden,
    )
    line = {
        "sheet_id": s["id"],
        "theme": s["theme"],
        "count": s["count"],
        "rescues": s["rescues"],
        "reused": s["reused"],
        "media_path": s["media_path"],
        "sheet_path": str((Path.cwd() / s["sheet"]).resolve()),
        "pool": s["pool"],
        "caption": RF.caption(s),
        "ranking": s.get("ranking"),
        "taste_hidden": s.get("taste_hidden", 0),
    }
    line["tg_notified"] = _tg_notify_sheet(args, s)
    print(f"caption: {line['caption']}")
    print(f"MEDIA path for the gateway: {s['media_path']}")
    print("REVIEW_SHEET " + json.dumps(line))
    _emit(
        args,
        **line,
        keeps=s["keeps"],
        rejects=s["rejects"],
        reject_weight=s["reject_weight"],
        w0_overlap=s.get("w0_overlap"),
        query_mix=s.get("query_mix"),
        vetoed_by=s.get("vetoed_by"),
        created=s["created"],
    )
    return 0


def cmd_overlay_scan(args) -> int:
    """Overlay filter offline (no SerpAPI, no CLIP): report only, `--eval FILTER_LOG`, or opt-in `--apply`."""
    import os
    import time

    from .discover import fetch as F
    from .discover import overlay as OV
    from .paths import Paths, load_yaml

    paths = Paths(Path.cwd())
    if args.eval and args.apply:
        raise CliError("bad_args", "--eval only measures (it never writes statuses); drop --apply")
    try:
        cfg = OV.OverlayConfig.from_scoring(load_yaml(paths.config / "scoring.yaml"))
        if args.drop is not None:
            cfg.drop = args.drop
        if args.flag is not None:
            cfg.flag = args.flag
        if not 0 < cfg.flag <= cfg.drop:
            raise ValueError(f"need 0 < flag ({cfg.flag}) <= drop ({cfg.drop})")
    except (TypeError, ValueError) as e:
        raise CliError("bad_config", f"overlay thresholds: {e}") from None
    workers = args.workers or min(4, os.cpu_count() or 1)
    if workers < 1:
        raise CliError("bad_args", "--workers must be >= 1")
    store = F.CandidateStore(paths.candidates)  # read-only unless --apply
    if args.eval:
        try:
            log = json.loads(Path(args.eval).read_text())
            gold = [d["id"] for d in log["visual_dropped_ids"]] + list(log["kept_ids"])
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise CliError("bad_eval_file", f"cannot read {args.eval}: {e}") from None
        if not OV.available():
            raise CliError(
                "overlay_unavailable", "pip install rapidocr-onnxruntime (see requirements.txt)", 1
            )
        files = {i: store.folder / store.items[i]["file"] for i in gold if store.items.get(i, {}).get("file")}
        res = OV.evaluate(log, files, cfg, workers=workers)
        res["summary"]["filter_log"] = str(args.eval)
        dest = Path(args.report) if args.report else Path(args.out) / "overlay_filter" / "eval.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(res, indent=1, ensure_ascii=False))
        sm = res["summary"]
        print(
            f"overlay eval: {sm['images']} images in {sm['wall_seconds']}s ({sm['images_per_second']}/s, "
            f"{workers} workers); drop recall {sm['positives_dropped']}/{sm['positives']}, false drops "
            f"{sm['negatives_dropped']}/{sm['negatives']}; flagged {sm['positives_flagged']} positives / "
            f"{sm['negatives_flagged']} negatives; combined recall {sm['combined_recall']} -> {dest}"
        )
        _emit(args, mode="eval", report=str(dest), summary=sm)
        return 0

    wanted = set(_id_list(args.ids)) if args.ids else None
    ids = [
        cid
        for cid, c in store.items.items()
        if not c.get("status")
        and (args.theme is None or c.get("theme_hint") == args.theme)
        and (wanted is None or cid in wanted)
        and (args.rescan or "overlay" not in c)
        and (store.folder / c.get("file", "")).is_file()
    ]
    if args.limit:
        ids = ids[: args.limit]
    if ids and not OV.available():
        raise CliError("overlay_unavailable", "pip install rapidocr-onnxruntime (see requirements.txt)", 1)
    t = time.perf_counter()
    results = OV.scan([(i, store.folder / store.items[i]["file"]) for i in ids], cfg, workers=workers)
    wall = time.perf_counter() - t
    summary = OV.summarize(results)
    timing = {
        "wall_s": round(wall, 2),
        "images_per_second": round(len(results) / wall, 2) if wall > 0 and results else None,
        "workers": workers,
    }
    applied = None
    if args.apply:
        from .discover import queries as Q
        from .discover import score as S
        from .library import review_flow as RF
        from .library.index import Library

        store = F.CandidateStore(paths.candidates)  # fresh copy: we hold the lock now
        sheets = RF.State(Path(args.out) / RF.FLOW).sheets
        open_ids = {i for s in sheets if s.get("status") == "open" for i in s.get("ids") or []}
        sp = paths.candidates / "scores.json"
        taste = {s.id: s.taste for s in S.load_scores(sp)} if sp.exists() else {}
        lib, stats = Library(paths.library), Q.QueryStats(paths.library / "query_stats.json")
        applied = OV.apply_results(results, store.items, lib, stats, taste, protected=open_ids)
        store.save()
        lib.save()
        stats.save()
    dest = Path(args.report) if args.report else Path(args.out) / "overlay_scan" / "report.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "mode": "apply" if args.apply else "report",
        "summary": summary,
        "timing": timing,
        "applied": applied,
        "config": {"drop": cfg.drop, "flag": cfg.flag},
        "results": [r.to_dict() for r in results],
    }
    dest.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(
        f"overlay-scan: {summary['scanned']} pending images in {timing['wall_s']}s -> "
        f"drop {summary['drop']}, "
        f"flagged {summary['flagged']}, keep {summary['keep']}"
        + (f"; applied {applied}" if applied is not None else " (report only; --apply writes statuses)")
        + f" -> {dest}"
    )
    _emit(args, mode=report["mode"], report=str(dest), summary=summary, timing=timing, applied=applied)
    return 0


def cmd_review_reply(args) -> int:
    from .library import review_flow as RF
    from .paths import Paths

    paths = Paths(Path.cwd())
    r = _flow_call(
        RF.reply,
        Path.cwd(),
        Path(args.out),
        args.sheet,
        lambda: _embedder(paths),
        drop=args.drop,
        keep=args.keep,
        dry_run=args.dry_run,
    )
    _emit(args, **r)
    return 0


def cmd_clips_harvest(args) -> int:
    from . import clips_harvest as HV

    src = Path(args.src)
    out = Path(args.harvest_out) if args.harvest_out else Path(args.out) / src.name
    try:
        if getattr(args, "append", False):
            res = HV.harvest_append(src, out, log=print, dry_run=args.dry_run)
            for s in res.get("sheets") or []:
                print(f"sheet: {s}")
            print(
                f"appended {res['added']} moments ({res['moments_before']} -> {res['moments_after']}); "
                f"new videos: {len(res['new_sources'])}"
            )
            _emit(args, action="clips-harvest-append", **res)
            return 0
        if args.dry_run:
            raise CliError("bad_args", "--dry-run only works with --append")
        res = HV.harvest(src, out, args.min_sec, args.max_sec, args.limit, args.scene_threshold, log=print)
    except HV.HarvestError as e:
        raise CliError(e.code, e.message, e.exit_code) from None
    for s in res["sheets"]:
        print(f"sheet: {s}")
    print(f"moments: {res['sidecar']}")
    _emit(args, action="clips-harvest", **res)
    return 0


def cmd_clips_harvest_keep(args) -> int:
    from . import cliplib as CLB
    from . import clips_harvest as HV
    from .paths import Paths, load_yaml

    paths = Paths(Path.cwd())
    clips_dir = Path(args.clips_dir) if args.clips_dir else paths.media / "clips"
    try:
        side = HV.find_sidecar(Path(args.out), args.sheet, args.sidecar)
        res = HV.keep_moments(side, clips_dir, args.keep, args.drop, args.page, args.dry_run, log=print)
    except HV.HarvestError as e:
        raise CliError(e.code, e.message, e.exit_code) from None
    res.update(action="clips-harvest-keep", scanned=False)
    how = f"--keep {args.keep!r}" if args.keep is not None else f"--drop {args.drop!r}"
    if args.page is not None:
        how += f" --page {args.page}"
    if not args.dry_run:
        doc = json.loads(side.read_text())
        picks = Path.cwd() / "docs" / "picks_log.md"
        if picks.parent.is_dir():
            by_n = {m["n"]: m for m in doc["moments"]}
            with picks.open("a", encoding="utf-8") as f:
                f.write(HV.picks_entry(res, by_n, how))
    if args.dry_run or args.no_scan or not res["files"]:
        _emit(args, **res)
        return 0
    try:
        emb = _embedder(paths)
    except ImportError as e:
        _emit(args, **res)
        raise CliError(
            "clip_missing",
            f"copied the moments but CLIP is not installed ({e}); pip install -r requirements-clip.txt "
            "then `library clips scan`",
            1,
        ) from None
    scan = CLB.scan_files(
        clips_dir, [Path(f) for f in res["files"]], emb, load_yaml(paths.config / "scoring.yaml"), log=print
    )
    res.update(scanned=True, index=scan["index"], unreadable=scan["unreadable"])
    print(f"indexed {scan['scanned']} ({scan['skipped']} unchanged) -> {scan['index']}")
    _emit(args, **res)
    return 0


def cmd_clips_picker(args) -> int:
    from . import clips_harvest as HV
    from . import clips_picker as PK
    from .paths import Paths

    paths = Paths(Path.cwd())
    clips_dir = Path(args.clips_dir) if args.clips_dir else paths.media / "clips"
    try:
        side = HV.find_sidecar(Path(args.out), args.picker_out or args.sheet, args.sidecar)
        state = PK.PickerState(
            side, clips_dir, picks_log=Path.cwd() / "docs" / "picks_log.md", out_root=Path(args.out),
            pool_dir=paths.media / "shots", config_dir=paths.config,
        )  # fmt: skip
    except HV.HarvestError as e:
        raise CliError(e.code, e.message, e.exit_code) from None
    _emit(args, action="clips-picker", sidecar=str(side), picks=str(state.picks_path))
    try:
        token = args.token if args.token is not None else os.environ.get("MS_PICKER_TOKEN", "")
        PK.run_server(state, args.host, args.port, token=token or "")
    except OSError as e:
        raise CliError("bind_failed", f"cannot listen on {args.host}:{args.port} ({e})", 1) from None
    return 0


def cmd_shots(args) -> int:
    """MC-32 shot pool: inventory (share vs local), build (idempotent), tag (CPU CLIP), tags (show)."""
    from . import shots as SH
    from . import vibes as VB
    from .paths import Paths

    paths = Paths(Path.cwd())
    pdir = Path(args.pool) if args.pool else paths.media / "shots"
    try:
        if args.action == "inventory":
            return _shots_inventory(args, paths, pdir)
        if args.action == "build":
            hv = Path(args.harvest)
            doc = json.loads(hv.read_text()) if hv.is_file() else None
            if doc is None:
                print(
                    f"WARNING: no harvest sidecar at {hv}; only media/clips go into the pool", file=sys.stderr
                )
            res = SH.build_pool(
                pdir, doc, Path(args.src), Path(args.clips), workers=args.workers, limit=args.limit,
                log=lambda m: print(m, file=sys.stderr),
            )  # fmt: skip
            print(json.dumps(res["totals"], indent=1))
            _emit(args, **res)
            return 0
        if args.action == "tag":
            vocab = VB.load_vocab(paths.config)
            if not vocab:
                raise CliError("no_vibes", "config/themes.yaml has no `vibes:` vocabulary")

            def factory():
                import torch

                torch.set_num_threads(max(1, args.threads))
                from .discover.score import OpenClipEmbedder
                from .paths import load_yaml

                sc = load_yaml(paths.config / "scoring.yaml")
                return OpenClipEmbedder(
                    sc.get("model", "ViT-B-32"), sc.get("pretrained", "laion2b_s34b_b79k"), batch=2
                )

            res = VB.auto_tag(
                pdir, factory, vocab, VB.other_prompts(paths.config), force=args.force,
                threshold=args.threshold, limit=args.limit, log=lambda m: print(m, file=sys.stderr),
            )  # fmt: skip
            doc = SH.load_pool(pdir)
            c = VB.counts(doc, VB.load_user(pdir))
            for k, v in c.items():
                print(f"{k:16s} {v}")
            _emit(args, **res, counts=c)
            return 0
        if args.action == "tags":
            doc = SH.load_pool(pdir)
            user = VB.load_user(pdir)
            from .library import review_flow as RF

            nums = RF.parse_list(" ".join(args.numbers)) if args.numbers else []
            if not nums:
                c = VB.counts(doc, user)
                rv = VB.review_counts(doc, user, SH.reviewed_numbers(Path(args.harvest), Path(args.clips)))
                print(f"{'vibe':16s} {'all':>5s} {'unreviewed':>10s} {'approved':>8s}")
                for k, v in c.items():
                    print(f"{k:16s} {v:5d} {rv['unreviewed'].get(k, 0):10d} {rv['approved'].get(k, 0):8d}")
                print(
                    f"moments {rv['moments']}: approved {rv['approved_moments']}, unreviewed waiting "
                    f"{rv['unreviewed_moments']} (picks.json stores keeps only: unreviewed = not kept)"
                )
                _emit(args, shots=len(doc["shots"]), counts=c, user_tagged=len(user), review=rv)
                return 0
            vocab = VB.load_vocab(paths.config)
            VB.check(doc, nums, [next(iter(vocab), "x")], vocab)
            out = {}
            for n in nums:
                tags = VB.effective(doc["shots"][str(n)], user.get(str(n)))
                print(VB.describe(doc["shots"][str(n)], tags))
                out[n] = tags
            _emit(args, tags=out)
            return 0
    except SH.ShotsError as e:
        raise CliError(e.code, e.message, e.exit_code) from None
    except VB.TagError as e:
        raise CliError("bad_tag", e.message, e.exit_code) from None
    raise CliError("bad_args", f"unknown shots action {args.action}")


def _shots_inventory(args, paths, pdir: Path) -> int:
    from . import shots as SH

    if args.listing:
        text = Path(args.listing).read_text(errors="replace")
    elif args.fetch:
        if not (args.share and args.remote_dir):
            raise CliError("bad_args", "--fetch needs --share //HOST/SHARE and --remote-dir DIR")
        text = SH.smb_list(args.share, args.remote_dir, Path(args.auth).expanduser())
        if args.save_listing:
            Path(args.save_listing).parent.mkdir(parents=True, exist_ok=True)
            Path(args.save_listing).write_text(text)
    else:
        raise CliError("bad_args", "give --listing FILE (smbclient ls output) or --fetch")
    hv = Path(args.harvest)
    doc = json.loads(hv.read_text()) if hv.is_file() else None
    pool = SH.load_pool(pdir) if (pdir / SH.INDEX_NAME).is_file() else None
    picks_p = hv.parent / "picks.json"
    picks = json.loads(picks_p.read_text()) if picks_p.is_file() else None
    inv = SH.inventory(SH.parse_smb_listing(text), Path(args.src), doc, Path(args.clips), pool, picks)
    if args.copy_new and inv["new"]:
        if not args.fetch:
            raise CliError("bad_args", "--copy-new needs --fetch (it copies from the share)")
        inv["copy"] = SH.smb_copy_new(
            args.share, args.remote_dir, Path(args.auth).expanduser(), inv["new"], Path(args.src)
        )
    for k, v in inv.items():
        print(f"{k:22s} {v if not isinstance(v, list) else (len(v), v[:5])}")
    _emit(args, **inv)
    return 0


def cmd_themes(args) -> int:
    """MC-32: one song -> one clip-led reel per theme (vibe), same section / length / cut grid; one A-D
    sheet."""
    import tempfile

    from . import clipled as CLD
    from . import niches as NI
    from .audio import beats as B
    from .library.index import Library
    from .paths import Paths

    song = Path(args.song)
    if not song.is_file():
        raise CliError("no_song", f"song file not found: {song}")
    paths = Paths(Path.cwd())
    fo = CLD.Footage.load(paths.media / "shots", paths.config, Path(args.clips))
    if not fo.doc.get("shots"):
        raise CliError(
            "no_shots",
            "no APPROVED clip in the shot catalogue: approve moments in the clips picker (Save to library), "
            "then run `shots build` and `shots tag`",
        )
    print(
        f"footage: {len(fo.doc['shots'])} approved clip shots ({fo.skipped_unapproved} unreviewed catalogue "
        "moments are never used)",
        file=sys.stderr,
    )
    try:
        paused = NI.load(paths.config)
        vibes, warns = CLD.choose_vibes(fo, args.themes, args.n, args.min_shots, paused=paused.vibes)
    except CLD.ClipLedError as e:
        raise CliError("bad_args", str(e)) from None
    for w in warns:
        print(f"WARNING: {w}", file=sys.stderr)
    analysis = B.analyse(song, None, Path(args.out) / ".cache")
    dest = Path(args.dest)
    fmt = getattr(args, "format", "cuts") or "cuts"
    try:
        if fmt != "cuts":  # MC-27 formats: one reel of that format per theme (formats.py)
            from . import cli_mc27

            batch = cli_mc27.themes_format_batch(
                song, analysis, fo, vibes, Library(paths.library), dest, fmt, args, sorted(paused.vibes)
            )
        else:
            from . import formats as F

            try:
                st = F.resolve_settings(paths.config, args)
            except F.FormatError as e:
                raise CliError("bad_args", str(e)) from None
            batch = CLD.render_themes(
            song, analysis, fo, vibes, Library(paths.library), dest, start_spec=args.start,
            duration=args.duration, cut_mode=args.cut_mode, seed=args.seed, preview=args.preview,
            dry_run=args.dry_run, clips_dir=Path(args.clips), log=lambda m: print(m, file=sys.stderr),
            cut_beats=st["cut_beats"], min_moment_gap_s=st["min_moment_gap_s"],
            min_clip_share=st["min_clip_share"], config_dir=paths.config, paused_vibes=sorted(paused.vibes),
            fallback_formats=st["floor_fallback_formats"], max_niches=st["floor_max_niches"],
            )  # fmt: skip
    except CLD.ClipLedError as e:
        raise CliError("bad_args", str(e)) from None
    batch["warnings"] = warns
    for line in CLD.plan_summary(batch):
        print(line, file=sys.stderr)
    sheet = dest / batch["song_id"] / "batches" / f"{batch['batch_id']}_sheet.jpg"
    with tempfile.TemporaryDirectory(prefix="themes-sheet-") as tmp:
        frames = []
        for ent in batch["renders"]:
            f = Path(ent["file"])
            got = CLD.reel_frames(f, CLD.sheet_times(ent), Path(tmp)) if f.is_file() else []
            frames.append(got or [Path(x) for x in ent["plan_thumbs"]])
        CLD.contact_sheet(batch, frames, sheet)
    batch["sheet"] = str(sheet)
    real = not (args.dry_run or args.preview)
    if args.send_telegram and not real:
        print("WARNING: --send-telegram ignored for --dry-run / --preview", file=sys.stderr)
    tg: dict = {}
    if args.send_telegram and real:
        from .optional import load

        TG = load("telegram_io")
        if TG is None:
            print("WARNING: --send-telegram ignored (telegram_io is not installed)", file=sys.stderr)
        else:
            try:
                sender = TG.make_sender()
            except TG.TgError as err:
                tg = {"sent": False, "errors": [err.message]}
            else:
                tg = CLD.send_batch(batch, sheet, sender, log=lambda m: print(m, file=sys.stderr))
            batch["telegram"] = tg
    manifest = CLD.write_manifest(batch, dest)
    if real:
        from . import make as MK

        extra: dict[str, Any] = {"sheet": str(sheet), "manifest": str(manifest)}
        if tg:
            extra.update(
                sent=bool(tg.get("sent")), sent_at=tg.get("sent_at"), message_ids=tg.get("message_ids")
            )
        from .optional import load

        telegram_mod = load("telegram_io")
        if telegram_mod is not None:
            telegram_mod.register_batch(Path(args.out), batch, extra)
        if not args.no_log:
            for ent in batch["renders"]:
                MK.append_log(Path(args.out) / "log.csv", CLD.log_row(ent))
    for ent in batch["renders"]:
        print(ent["file"])
    print(f"sheet: {sheet}\nmanifest: {manifest}", file=sys.stderr)
    if tg:
        print(f"telegram: sent={tg.get('sent')} message_ids={tg.get('message_ids')}", file=sys.stderr)
    _emit(args, **{k: v for k, v in batch.items()}, manifest=str(manifest))
    if args.send_telegram and real and not tg.get("sent"):
        return 1
    return 0


def _tg_text(value: str) -> str:
    """`-` = read the message from stdin (a here-doc keeps the user's words out of the shell)."""
    return sys.stdin.read() if value == "-" else value


def _tg_sent(res: dict, what: str) -> str:
    if res.get("dry_run"):
        return f"dry run: {what} not sent"
    return f"sent {what} (message_id {res.get('message_id')})"


def _tg_maybe_sender(TG, dry_run: bool):
    try:
        return TG.make_sender(dry_run)
    except TG.TgError:
        return None


def _tg_run(args, TG) -> int:
    a = args.action
    root, out = Path.cwd(), Path(args.out)
    if a in ("send-text", "notify-done"):
        text = _tg_text(args.text).strip()
        if not text:
            raise CliError("bad_args", "empty text", 2)
        res = TG.make_sender(args.dry_run).send_text(text)
        print(
            f"sent text (message_id {res.get('message_id')})" if not args.dry_run else "dry run: nothing sent"
        )
        _emit(args, tg=a, **res)
        return 0
    if a == "send-video":
        p = Path(args.path)
        if not p.is_file():
            raise CliError("bad_args", f"no such file: {p}", 2)
        res = TG.make_sender(args.dry_run).send_video(p, args.caption or "")
        print(_tg_sent(res, f"{p.name} ({res.get('fallback') or 'video'})"))
        _emit(args, tg=a, file=str(p), **res)
        return 0
    if a == "notify-sheet":
        res = TG.notify_sheet(root, out, args.sheet, TG.make_sender(args.dry_run))
        print(_tg_sent(res, f"sheet {res['sheet_id']}"))
        _emit(args, tg=a, **res)
        return 0
    if a in ("msg", "picks"):
        cfg = TG.load_config()
        text = _tg_text(args.text)
        parsed_kind = TG.parse_message(text).kind
        sender = _tg_maybe_sender(TG, args.dry_run) if parsed_kind == "skip" and not args.dry_run else None
        ids = TG.sender_ids(from_id=args.from_id)
        if getattr(args, "chat_id", None):
            ids["chat"] = str(args.chat_id).strip()
        cap = getattr(args, "reply_to_caption_text", None)
        r = TG.route(
            root,
            out,
            text,
            cfg.allowed,
            ids,
            platform=os.environ.get("HERMES_SESSION_PLATFORM", ""),
            dry_run=args.dry_run,
            sender=sender,
            picks_only=a == "picks",
            reply_to=getattr(args, "reply_to", None),
            reply_caption=cap,
        )
        print(r.text)
        if args.send and not args.dry_run:
            TG.make_sender().send_text(r.text)
        extra = {k: v for k, v in r.extra.items() if k not in ("tg", "reply", "kind", "argv", "applied")}
        _emit(args, tg=a, reply=r.text, kind=r.action, argv=r.argv, applied=r.applied, **extra)
        return r.exit_code
    if a == "posted":
        res = TG.mark_posted(root, out, args.file, args.variant, args.url, dry_run=args.dry_run)
        print(res["reply"])
        _emit(args, tg=a, **res)
        return 0
    if a == "skip":
        sender = None if (args.dry_run or args.no_send) else TG.make_sender()
        res = TG.skip(root, out, sender=sender, dry_run=args.dry_run)
        print(res["reply"])
        _emit(args, tg=a, **res)
        return 0
    if a == "remind":
        res = TG.remind(
            root, out, TG.make_sender(args.dry_run), at_nz_hour=args.at_nz_hour, force=args.force,
            dry_run=args.dry_run,
        )  # fmt: skip
        print(res.get("caption") or res.get("text") or res.get("reason"))
        _emit(args, tg=a, **res)
        return 0
    if a == "callback":
        if args.update:
            raw = json.loads(_tg_text(args.update))
            cb = raw.get("callback_query", raw) if isinstance(raw, dict) else {}
        else:
            cb = {"id": args.callback_id, "data": args.data or "", "from": {"id": args.from_id},
                  "message": {"message_id": args.message_id, "chat": {"id": args.chat_id}}}  # fmt: skip
        cfg = TG.load_config()
        res = TG.handle_callback(
            root, out, cb, TG.make_sender(args.dry_run), cfg.allowed, dry_run=args.dry_run
        )
        print(res.get("reply") or res["action"])
        _emit(args, tg=a, **res)
        return 0 if res["action"] not in ("refused", "error", "unknown_reel") else 2
    if a == "status":
        st = TG.PostingState(out)
        c = TG.candidate(root, out, st)
        print(f"next to post: {c.variant_id} {c.file}" if c else "next to post: none (all posted / skipped)")
        print(f"posted {len(st.data['posted'])}, skipped {len(st.data['skipped'])}; state {st.path}")
        _emit(args, tg=a, candidate=c.to_dict() if c else None, state=st.data)
        return 0
    raise CliError("bad_args", f"unknown tg action {a}", 2)


def cmd_tg(args) -> int:
    from .optional import load

    TG = load("telegram_io")
    if TG is None:
        raise CliError("missing_module", "telegram_io is not installed in this checkout", 2)

    try:
        return _tg_run(args, TG)
    except TG.TgError as e:
        raise CliError("telegram", e.message, e.exit_code) from None
    except CliError:
        raise
    except Exception as e:  # never a traceback that could carry the token / URL
        msg = TG.redact(f"{type(e).__name__}: {e}", TG.load_config().token)
        raise CliError("telegram", msg, 1) from None


# commands that may load CLIP: they share out/review_flow/.lock so only one runs at a time (2 vCPU / 3.8 GB)
CLIP_LOCK_COMMANDS = {"review-sheet", "review-reply", "rank-exemplars", "review", "discover"}
CLIP_LOCK_LIBRARY_ACTIONS = {"backfill-flags", "clips"}


def _needs_clip_lock(args) -> bool:
    if args.command in CLIP_LOCK_COMMANDS:
        return True
    if args.command == "overlay-scan":
        return bool(getattr(args, "apply", False))  # writes the candidate store; report / eval are read-only
    if args.command == "library" and getattr(args, "action", None) in CLIP_LOCK_LIBRARY_ACTIONS:
        return True
    if args.command == "shots":
        return getattr(args, "action", None) == "tag"  # loads CLIP
    if args.command == "taste":
        return getattr(args, "action", None) != "report"  # train / score may load CLIP and write caches
    if args.command == "clips" and getattr(args, "action", None) == "picker":
        return False  # a long-running server; its Save copies only (no CLIP scan)
    if args.command == "clips" and getattr(args, "dry_run", False):
        return False
    return args.command == "clips" and not getattr(args, "no_scan", False)


def _run_locked(args) -> int:
    """args.func(args), holding the shared CLIP lock for commands that may load CLIP."""
    if not _needs_clip_lock(args):
        return args.func(args)
    from .library import review_flow as RF

    try:
        # always <cwd>/out/review_flow/.lock: some commands (rank-exemplars) reuse `--out` for a file
        lock = RF.clip_lock(Path.cwd() / "out", args.command)
        lock.__enter__()
    except RF.FlowError as e:
        raise CliError(e.code, e.message, e.exit_code) from None
    try:
        return args.func(args)
    finally:
        lock.__exit__(None, None, None)


class _Parser(argparse.ArgumentParser):
    """Bad arguments exit 2 as usual; with --json they also produce the JSON error object."""

    json_mode = False

    def error(self, message: str):
        if _Parser.json_mode:
            raise CliError("bad_args", message)
        super().error(message)


def _add_tg(sub) -> None:
    """Telegram commands; omitted from a checkout that left telegram_io out."""
    tg = sub.add_parser(
        "tg",
        help="Telegram (MC-27a): picks router, sheet / done notices, daily 'post this one first' reminder",
        description="Bot API over HTTPS (stdlib); token + chat id read in-process from ~/.hermes/.env "
        "(TELEGRAM_BOT_TOKEN, first TELEGRAM_ALLOWED_USERS id; env vars override). Never prints the token. "
        "`tg msg --text -` routes the user's own message: keep / drop numbers -> one review-reply call "
        "with an explicit sheet id; posted <link>; skip. --dry-run everywhere = print, send / apply nothing.",
    )
    tsub = tg.add_subparsers(dest="action", required=True)

    def _tgp(name: str, help_: str):
        sp = tsub.add_parser(name, help=help_)
        sp.add_argument(
            "--dry-run", action="store_true", help="print what would happen; send / apply nothing"
        )
        sp.add_argument("--json", dest="json_sub", action="store_true", default=argparse.SUPPRESS)
        return sp

    t = _tgp("send-text", "send a short text to the owner's chat")
    t.add_argument("text", help="the text, or - for stdin")
    t = _tgp("notify-done", 'job notice, e.g. "variants done, 10 items, see out/song/variants"')
    t.add_argument("text", help="the text, or - for stdin")
    t = _tgp("send-video", "send an mp4 (over 49 MB: a text with the path instead)")
    t.add_argument("path")
    t.add_argument("--caption", default="")
    t = _tgp("notify-sheet", "send a review sheet's JPEG with its id, theme, count and the reply format")
    t.add_argument("sheet", help="sheet id (full or short, e.g. lonely_2011-1254-10)")
    for name, h in (
        ("msg", "route the user's Telegram message: keep/drop numbers, posted <link>, skip"),
        ("picks", "like msg, but only keep/drop picks"),
    ):
        t = _tgp(name, h)
        t.add_argument(
            "--text", required=True, help="the user's message verbatim, or - to read it from stdin"
        )
        t.add_argument(
            "--from-id",
            default=None,
            help="Telegram user id of the sender (default: Hermes' HERMES_SESSION_ACTOR_ID / USER_ID / "
            "CHAT_ID)",
        )
        t.add_argument("--send", action="store_true", help="also send the reply text via the bot")
        t.add_argument(
            "--reply-to",
            default=None,
            metavar="MESSAGE_ID",
            help="songs2: Telegram message id the user replied to (posted <link> as a reply to a reel's "
            "video names that reel); the Hermes plugin passes it",
        )
        t.add_argument(
            "--reply-to-caption-text",
            default=None,
            metavar="TEXT",
            help="songs2: the replied-to message's caption / text (Hermes shows it as [Replying to: "
            '"..."]; a leading [Replying to: "..."] line in --text works the same)',
        )
        t.add_argument("--chat-id", default=None, help="songs2: Telegram chat id of the message (plugin)")
    t = _tgp("posted", "mark a render posted (default: the last reminded one); fills log.csv posted/notes")
    t.add_argument("--file", default=None)
    t.add_argument("--variant", default=None, help="variant id, e.g. demo_song-v05")
    t.add_argument("--url", default=None, help="the post link")
    t = _tgp("skip", "skip the last reminded render and send the next one")
    t.add_argument("--no-send", action="store_true", help="only mark it skipped")
    t = _tgp("remind", "send today's 'post this one first' (newest render not posted / skipped)")
    t.add_argument(
        "--at-nz-hour",
        type=int,
        default=None,
        metavar="H",
        help="do nothing unless it is H:xx in NZ (cron guard)",
    )
    t.add_argument("--force", action="store_true", help="ignore the hour guard and the once-a-day limit")
    _tgp("status", "show the next render to post and the posting state (sends nothing)")
    t = _tgp(
        "callback",
        "songs1: handle one Posted-button tap (a Telegram callback_query JSON on stdin or --data ...); "
        "answers it, marks / undoes, edits the keyboard",
    )
    t.add_argument("--update", default=None, help="callback_query JSON (or a whole update), - = stdin")
    t.add_argument("--data", default=None, help="callback data, e.g. ms:p:ig:<token>")
    t.add_argument("--callback-id", default="")
    t.add_argument("--from-id", default="")
    t.add_argument("--chat-id", default="")
    t.add_argument("--message-id", default=None)
    tg.set_defaults(func=cmd_tg)


def build_parser() -> argparse.ArgumentParser:
    p = _Parser(prog="music_slideshow")
    p.add_argument("--out", default="out", help="output directory (default: out)")
    p.add_argument(
        "--json",
        dest="json_main",
        action="store_true",
        help="stdout = one JSON object (logs go to stderr); exit 0 ok, 1 failed check, 2 bad input",
    )
    sub = p.add_subparsers(dest="command", required=True)

    b = sub.add_parser("beats", help="print BPM + cut list, write JSON")
    b.add_argument("project")
    _add_hook_args(b)
    b.set_defaults(func=cmd_beats)

    k = sub.add_parser(
        "check-beats", help="BPM detected vs expected + cut/beat alignment (optionally of a render)"
    )
    k.add_argument("project")
    k.add_argument("--video", default=None, help="a rendered MP4 to check")
    k.add_argument("--cut-mode", choices=CUT_MODES, default=None, help="override the project's cut_mode")
    _add_hook_args(k)
    k.set_defaults(func=cmd_check_beats)

    mb = sub.add_parser(
        "measure-beats",
        help="beat-sync metrics of a rendered MP4: BPM from its audio, cut offsets, first cut, bars, seam",
        description="Beats are re-detected from the reel's audio (librosa, independent of the render grid). "
        "Cuts come from --cuts-json (a {cuts, start} file or a --json result with `cuts`) or from frame "
        "differences. --song + --start add the song's own grid (bar lines). Never renders.",
    )
    mb.add_argument("video")
    mb.add_argument("--cuts-json", default=None, metavar="FILE", help="planned cut list (segment seconds)")
    mb.add_argument("--song", default=None, help="source song (for its bar grid)")
    mb.add_argument("--start", type=float, default=None, metavar="SEC", help="song start of the reel")
    mb.add_argument(
        "--frame-rule",
        choices=("nearest", "ceil"),
        default="nearest",
        help="how planned cuts map to frames: nearest (renders since BEAT_V2) | ceil (older renders)",
    )
    mb.add_argument("--save", default=None, metavar="FILE", help="also write the metrics JSON here")
    mb.set_defaults(func=cmd_measure_beats)

    r = sub.add_parser("render", help="render variants from a folder of images")
    r.add_argument("project")
    r.add_argument("--preview", action="store_true", help="540x960 ultrafast")
    r.add_argument("--variants", type=int, default=None)
    r.add_argument(
        "--fit", choices=FITS, default=None, help="non-9:16 images: blur fill (default), stretch, crop"
    )
    r.add_argument("--cut-mode", choices=CUT_MODES, default=None, help="override the project's cut_mode")
    r.add_argument("--images", default=None, help="override the project's image folder")
    r.add_argument(
        "--scores", default=None, help='best-first ranking: JSON {"file name": score} (else file-name order)'
    )
    r.add_argument(
        "--taste-rank", action="store_true", help="best-first ranking with the CLIP taste model (CPU)"
    )
    _add_hook_args(r)
    _add_title_card_args(r)
    _add_grade_args(r)
    _add_loudness_args(r)
    _add_progress_args(r)
    r.set_defaults(func=cmd_render)

    ab = sub.add_parser(
        "render-ab",
        help="one video per opener (flash | clip_motion | ambient): same song section, hook text and body",
    )
    ab.add_argument("project")
    ab.add_argument(
        "--openers",
        default="flash,clip_motion,ambient",
        metavar="LIST",
        help="comma list of: flash (hero 1 beat + quarter-beat burst, no hero return), clip_motion "
        "(auto-picked moving clip window as frame 1, clip muted), ambient (--ambient-intro SEC, default 3, "
        "clip audio then the song). "
        "Each opener forces its own flash/clip-opener/ambient switch; files are <date>_<opener>.mp4 and each "
        "gets a log.csv row with an `opener` column",
    )
    ab.add_argument("--preview", action="store_true", help="540x960 ultrafast")
    ab.add_argument(
        "--no-preview",
        action="store_true",
        help="skip the contact sheet (preview_sheet.jpg, first frame of every reel) and the per-reel "
        "<name>_cover.jpg (best on-style frame, with your hook text if you set one)",
    )

    ab.add_argument(
        "--fit", choices=FITS, default=None, help="non-9:16 images: blur fill (default), stretch, crop"
    )
    ab.add_argument("--cut-mode", choices=CUT_MODES, default=None, help="override the project's cut_mode")
    ab.add_argument("--images", default=None, help="override the project's image folder")
    ab.add_argument("--scores", default=None, help="best-first ranking: JSON {file name: score}")
    ab.add_argument("--taste-rank", action="store_true", help="best-first ranking with the CLIP taste model")
    _add_hook_args(ab)
    _add_loudness_args(ab)
    ab.set_defaults(func=cmd_render_ab)

    d = sub.add_parser("discover", help="queries -> fetch -> score -> candidates + review sheet")
    d.add_argument("--theme", default=None)
    d.add_argument(
        "--max-searches", type=int, default=10, help="hard cap on SerpAPI searches per round (default 10)"
    )
    d.add_argument("--live", action="store_true", help="really call SerpAPI (costs searches)")
    d.add_argument("--fixture", default=None, help="replay a recorded SerpAPI JSON instead of searching")
    d.add_argument(
        "--download-workers",
        type=int,
        default=None,
        help="images downloaded at once (default 16 from discover.download_workers in config/scoring.yaml, "
        "clamped to 1..24); keep/dup decisions stay in result order",
    )
    d.add_argument(
        "--tbs",
        default=None,
        help="SerpAPI google_images tbs filter, e.g. cdr:1,cd_max:12/31/2012 for pages before 2013",
    )
    d.add_argument(
        "--pinned",
        action="store_true",
        help="send EXACTLY the --theme lines of media/queries.txt in file order (no ranking, no skipping "
        "already-searched, no other themes, no padding); more lines than --max-searches = exit 2, "
        "nothing sent",
    )
    d.set_defaults(func=cmd_discover)
    sc = sub.add_parser(
        "serpapi-credits",
        help="remaining SerpAPI searches (free account endpoint, spends nothing; prints numbers only)",
    )
    sc.set_defaults(func=cmd_serpapi_credits)

    v = sub.add_parser("review", help="open the review sheet; apply keep/reject/tag choices")
    v.add_argument("--apply", default=None, help="apply a saved decisions.json instead of serving")
    v.add_argument("--no-browser", action="store_true")
    v.add_argument("--auto", action="store_true", help="APPLY the confident auto_keep/auto_reject buckets")
    v.add_argument("--sheet", action="store_true", help="write numbered contact-sheet JPGs")
    v.add_argument(
        "--mode",
        choices=("best", "uncertain"),
        default="best",
        help="--sheet order: best = highest p_keep first; uncertain = borderline items first (teaches most)",
    )
    v.add_argument(
        "--eval", action="store_true", help="leave-one-out on your labels + report on media/orphaned_live_run"
    )
    v.add_argument(
        "--apply-numbers", default=None, metavar="TEXT", help='e.g. "keep all except 21, 39; 5=boy_racer"'
    )
    v.add_argument(
        "--override-auto-rejected",
        action="store_true",
        help="with --apply/--apply-numbers: manual keep/reject may replace status auto_rejected "
        "(kept/rejected are never overwritten)",
    )
    v.set_defaults(func=cmd_review)

    m = sub.add_parser("make", help="hands-off: theme -> fresh images -> variants -> caption + log")
    m.add_argument("project")
    m.add_argument("--preview", action="store_true")
    m.add_argument("--variants", type=int, default=None)
    m.add_argument(
        "--fit", choices=FITS, default=None, help="non-9:16 images: blur fill (default), stretch, crop"
    )
    _add_hook_args(m)
    _add_title_card_args(m)
    _add_grade_args(m)
    _add_loudness_args(m)
    _add_progress_args(m)
    m.set_defaults(func=cmd_make)

    ms = sub.add_parser(
        "make-song",
        help="MAIN RECIPE: song file -> N variants per style from the library, no project yaml",
        description="One command from a song file: analyse the beat (cached), then render --variants N per "
        "style from library images tagged with that style's theme hints into out/<song>/<style>/. "
        "A style with fewer than --min-shots matching library images is skipped with a warning, "
        "never padded. "
        "Hook text is only what you pass: --hook-text is shared, --hook-text-for NAME=TEXT overrides it for "
        "one style; a style with neither gets no text. --start defaults to auto (a number wins). "
        "No searches are spent.",
    )
    ms.add_argument("song", help="audio file (mp3/wav/...)")
    ms.add_argument(
        "--styles",
        default=None,
        metavar="LIST",
        help="comma list of style names (styles/NAME.yaml) or yaml paths; default = the default style only",
    )
    ms.add_argument("--variants", type=int, default=1, help="variants per style (default 1)")
    ms.add_argument(
        "--hook-text-for",
        action="append",
        default=None,
        metavar="STYLE=TEXT",
        help="hook text for ONE style (repeatable); beats --hook-text for that style only",
    )
    ms.add_argument(
        "--min-shots",
        type=int,
        default=12,
        metavar="N",
        help="skip a style whose library pool (images tagged with its theme hints) has fewer than N images "
        "(default 12, enough distinct stills for a 15 s beat-cut list)",
    )
    ms.add_argument("--preview", action="store_true", help="540x960 ultrafast, not logged to log.csv")
    ms.add_argument(
        "--no-preview",
        action="store_true",
        help="skip the contact sheet (preview_sheet.jpg, first frame of every reel) and the per-reel "
        "<name>_cover.jpg (best on-style frame, with your hook text if you set one)",
    )

    ms.add_argument("--dry-run", action="store_true", help="check pools and timing, render nothing")
    ms.add_argument("--fit", choices=FITS, default=None, help="override the style's fit")
    ms.add_argument("--cut-mode", choices=CUT_MODES, default=None, help="override the style's cut mode")
    _add_hook_args(
        ms
    )  # --start defaults to auto here (a number wins); --style is accepted but --styles is the way
    _add_title_card_args(ms)
    _add_grade_args(ms)
    _add_loudness_args(ms)
    ms.set_defaults(func=cmd_make_song)

    va = sub.add_parser(
        "variants",
        help="one song -> N DIFFERENT reels (section, length, cut style, theme, seed, clips) + manifest",
        description="Combinatorial explorer (not make-song --variants, which copies ONE start + style N "
        "times). Every reel differs in a seeded, recorded way: song section (drops, build, intro, ranked "
        "loop windows; starts snapped to the grid), length (7 s loop / 15 s / 30 s mix, or --duration), cut "
        "style (beat / half / double / drop-switch / onset / phrase; onset + phrase when the beat grid is "
        "not trusted), theme (approved library images; thin themes skipped, never padded), shot-order seed "
        "and, when on-theme clips exist, a modest clip share on some reels. Always stretch fit (unless "
        "--fit), no zoom / Ken Burns / shake, no captions, no hook text. Writes out/<song>/variants/vNN.mp4, "
        "manifest.json and variants_sheet.jpg. No searches are spent.",
    )
    va.add_argument("--song", required=True, help="audio file (mp3/wav/...)")
    va.add_argument("--count", type=int, default=10, help="number of reels (default 10)")
    va.add_argument(
        "--themes",
        default=None,
        metavar="A,B",
        help="limit the theme palette (config/themes.yaml tags); default = every theme with enough images",
    )
    va.add_argument(
        "--silent",
        action="store_true",
        help="no song audio (silent stereo AAC track); the manifest records the start to set in Instagram",
    )
    va.add_argument(
        "--duration",
        type=float,
        default=None,
        metavar="S",
        help="pin every reel to S seconds (whole bars on a trusted grid); default = mix of 7 / 15 / 30 s",
    )
    va.add_argument(
        "--cut-mode",
        default=None,
        metavar="MODE[,MODE]",
        help="beat (every beat) | half (every half beat) | double (every 2 beats) | drop-switch (2 beats "
        "before the drop, then faster) | onset (detected onsets) | phrase (pauses / energy changes, no "
        "grid). One value pins every reel; a comma list limits the mix; default = planner mix",
    )
    va.add_argument(
        "--clips-ratio",
        type=float,
        default=None,
        metavar="R",
        help="share of shots that are ON-THEME video clips on every other eligible reel (default 0.25 when "
        "clips exist; 0 = stills only). No usable clips = stills, never an error",
    )
    va.add_argument("--clips", default="media/clips", help="clip folder (default media/clips)")
    va.add_argument("--fit", choices=FITS, default=None, help="override the stretch fit")
    va.add_argument("--min-shots", type=int, default=12, metavar="N", help="skip themes with < N images")
    va.add_argument("--seed", type=int, default=1, help="base seed; variant i uses seed + i")
    va.add_argument("--preview", action="store_true", help="540x960 ultrafast encodes")
    va.add_argument("--dry-run", action="store_true", help="print the plan, render nothing")
    va.add_argument(
        "--clip-led",
        action="store_true",
        help="MC-32: APPROVED clips (media/clips) tagged with a vibe of the reel's theme are the main "
        "material; the theme's stills only fill in when it has fewer matching approved clips than cuts",
    )
    _add_title_card_args(va)
    _add_grade_args(va)
    _add_progress_args(va)
    va.set_defaults(func=cmd_variants)

    q = sub.add_parser("queries", help="propose new search phrases (offline, no searches spent)")
    q.add_argument("action", choices=["suggest"])
    q.add_argument("--theme", default=None)
    q.add_argument("--n", type=int, default=20, help="number of proposals (default 20)")
    q.add_argument("--budget", type=int, default=10, help="searches per round to plan across themes")
    q.set_defaults(func=cmd_queries)

    cl = sub.add_parser(
        "clips",
        help="clip tools: `grab URL --from M:SS --to M:SS` downloads one section, then indexes + tags it; "
        "`harvest --src DIR` cuts local videos into 1-3 s moments + sheets (no quality scoring); "
        "`harvest-keep --keep LIST` copies the user's picks into media/clips/; "
        "`picker` serves a LAN web page to preview and pick harvest moments",
        description="clips grab: yt-dlp section download (only the requested range) into media/clips/, "
        "then the clip index/tagging (has_person, motion_first_0_5s, neon, setting, energy) runs on it. "
        "Times are SECONDS of the video: SEC, M:SS or H:MM:SS, so 0:23 = 23 s (never 23 minutes); yt-dlp "
        "always receives `*START-END` in plain seconds. Only grab clips you have the right to use.",
    )
    csub = cl.add_subparsers(dest="action", required=True)
    cg = csub.add_parser(
        "grab",
        help="download one section of a video (yt-dlp), then index + tag it",
        description=cl.description,
    )
    cg.add_argument("url")
    cg.add_argument(
        "--from", dest="from_", required=True, metavar="TIME", help="start: SEC or M:SS (0:23 = 23 s)"
    )
    cg.add_argument("--to", required=True, metavar="TIME", help="end: SEC or M:SS (0:53 = 53 s)")
    cg.add_argument(
        "--tags",
        nargs="+",
        default=None,
        metavar="K=V",
        help="manual tags (win over the auto tags; saved as <clip>.tags.yaml): has_person=yes neon=0.8 "
        "setting=alley motion_first_0_5s=0.1 energy=0.05 avoid=no",
    )
    cg.add_argument("--out-dir", default=None, metavar="DIR", help="clip folder (default media/clips)")
    cg.add_argument("--no-scan", action="store_true", help="download only; run `library clips scan` later")
    cg.add_argument("--force", action="store_true", help="download again even if the file exists")
    cg.set_defaults(func=cmd_clips)

    ch = csub.add_parser(
        "harvest",
        help="cut a local folder of videos into 1-3 s moments + numbered sheets (NO quality scoring)",
        description="One moment per scene: ffmpeg scene detection (scene > 0.3, fragments < 0.5 s merged), "
        "then the highest-motion 1-3 s window of each scene is cut to <out>/moments/. NO quality scoring: no "
        "aesthetic / CLIP / taste score and no blur, dark, watermark, shake or low-res filter; grainy old "
        "footage is kept. Only black windows and fully static windows are dropped (and counted). Writes "
        "<out>/sheet_01.jpg.. (35 per page, numbers run across pages), <out>/moments.json and "
        "<out>/harvest.log. The user picks numbers; apply them with `clips harvest-keep`.",
    )
    ch.add_argument(
        "--src", required=True, metavar="DIR", help="local folder of videos (`._*` files ignored)"
    )
    ch.add_argument(
        "--out",
        dest="harvest_out",
        default=None,
        metavar="DIR",
        help="output folder (default out/<src name>)",
    )
    ch.add_argument("--min-sec", type=float, default=1.0, help="shortest moment (default 1)")
    ch.add_argument("--max-sec", type=float, default=3.0, help="longest moment (default 3)")
    ch.add_argument("--limit", type=int, default=None, metavar="N", help="harvest at most N source videos")
    ch.add_argument(
        "--scene-threshold", type=float, default=0.3, help="ffmpeg scene score for a hard cut (default 0.3)"
    )
    ch.add_argument(
        "--append",
        action="store_true",
        help="only videos the existing moments.json does not cover; their moments get the NEXT numbers "
        "(existing numbers, picks and keeps never change; uses the original run's settings)",
    )
    ch.add_argument("--dry-run", action="store_true", help="with --append: list the new videos only")
    ch.set_defaults(func=cmd_clips_harvest)

    ck = csub.add_parser(
        "harvest-keep",
        help="copy the user's picked harvest moments into media/clips/ and index them (no reject step)",
        description="Apply the USER's numbers from a harvest sheet (never pick them yourself). Same number "
        "grammar as review-reply: '14 25', '#14, #25', '3-6 and 9', 'none'. --keep LIST keeps only those; "
        "--drop LIST keeps every other moment (of --page P if given, else of the whole harvest). Unknown "
        "numbers = exit 2 and nothing is applied. The copies are registered in the clip index (CLIP tags: "
        "person/neon/setting/motion); nothing is rejected for grain or low resolution and no theme is set.",
    )
    ck.add_argument("--sheet", default=None, help="latest (default) | harvest folder | name under out/")
    ck.add_argument("--sidecar", default=None, metavar="FILE", help="a harvest moments.json")
    ck.add_argument("--keep", default=None, help='numbers to keep, e.g. "1-6 9" or none')
    ck.add_argument("--drop", default=None, help='numbers to drop, e.g. "14 25" or none (= keep all)')
    ck.add_argument("--page", type=int, default=None, help="limit --keep/--drop to the numbers of one page")
    ck.add_argument("--clips-dir", default=None, metavar="DIR", help="clip folder (default media/clips)")
    ck.add_argument("--no-scan", action="store_true", help="copy only; run `library clips scan` later")
    ck.add_argument("--dry-run", action="store_true", help="show what would be copied; change nothing")
    ck.set_defaults(func=cmd_clips_harvest_keep)

    cp = csub.add_parser(
        "picker",
        help="local web page to preview harvest moments and pick numbers (LAN tool, not a public app)",
        description="A picker for `clips harvest` moments: one page with every moment under the same "
        "numbers as the sheets (hover / tap plays it muted and looped), filters by source and kept, and "
        "keyboard keys. Picks are stored at once in <harvest dir>/picks.json, so every browser on the LAN "
        "sees the same keeps. 'Save to library' runs the harvest-keep copy (keep_moments) on those numbers "
        "(copy only; tag later with `library clips scan`); 'Dry-run preview' changes nothing. Serves only "
        "the harvest folder's moments, thumbs and sheets; no login, so bind 0.0.0.0 only on a trusted home "
        "network, never expose it to the internet. Prints the URL, serves until Ctrl-C.",
    )
    cp.add_argument(
        "--host",
        default=os.environ.get("MS_PICKER_HOST") or "127.0.0.1",
        help="address to bind (default 127.0.0.1, or $MS_PICKER_HOST; 0.0.0.0 = whole LAN)",
    )
    cp.add_argument("--port", type=int, default=8765, help="port (default 8765)")
    cp.add_argument(
        "--token",
        default=None,
        help="optional bearer token (or $MS_PICKER_TOKEN); required on every path except /healthz",
    )
    cp.add_argument("--sheet", default=None, help="latest (default) | harvest folder | name under out/")
    cp.add_argument("--sidecar", default=None, metavar="FILE", help="a harvest moments.json")
    cp.add_argument(
        "--out",
        dest="picker_out",
        default=None,
        metavar="DIR",
        help="the harvest folder (the one with moments.json); same as --sheet DIR",
    )
    cp.add_argument("--clips-dir", default=None, metavar="DIR", help="Save copies here (default media/clips)")
    cp.set_defaults(func=cmd_clips_picker)
    for sp in csub.choices.values():
        sp.add_argument("--json", dest="json_sub", action="store_true", help="JSON result on stdout")

    sh = sub.add_parser(
        "shots",
        help="MC-32 footage catalogue (media/shots): inventory | build | tag | tags",
        description="The catalogue describes and tags footage; it never approves it (the clips picker does). "
        "inventory: share listing vs media/clips_raw vs harvest vs picker keeps vs media/clips vs catalogue "
        "(+ unreviewed moments). build: every harvest moment (number = picker number) + approved library "
        "clips "
        "(9001+) -> media/shots/index.json (idempotent; nothing dropped, black / static / near-duplicate are "
        "flags; no quality score). tag: CPU CLIP vibe tags (3 thumbs per shot, batch 2) + filename / "
        "brightness hints; the user's tags (picker chips, `tg msg tag ...`) always win. tags [N ...]: show "
        "tags of moments, or the counts per vibe (+ unreviewed per vibe).",
    )
    shs = sh.add_subparsers(dest="action", required=True)
    sp = shs.add_parser("inventory", help="share vs local vs harvested vs kept vs pool (read-only)")
    sp.add_argument("--listing", default=None, metavar="FILE", help="saved `smbclient -c ls` output")
    sp.add_argument(
        "--fetch", action="store_true", help="run a read-only smbclient ls (needs --share, --remote-dir)"
    )
    sp.add_argument("--share", default=None, help="//HOST/SHARE")
    sp.add_argument("--remote-dir", default=None, help="folder on the share, e.g. misc/inbox")
    sp.add_argument("--auth", default="~/.smbcred", help="smbclient auth file (never read or printed)")
    sp.add_argument("--save-listing", default=None, metavar="FILE", help="keep the fetched listing here")
    sp.add_argument(
        "--copy-new", action="store_true", help="copy files missing locally (no overwrite, no deletes)"
    )
    sp.add_argument("--src", default="media/clips_raw/inbox", help="local copy of the share")
    sp.add_argument("--harvest", default="out/inbox/moments.json")
    sp.add_argument("--clips", default="media/clips")
    sp = shs.add_parser("build", help="add new shots to the pool (idempotent)")
    sp.add_argument("--harvest", default="out/inbox/moments.json", help="harvest sidecar (moments.json)")
    sp.add_argument("--src", default="media/clips_raw/inbox", help="the harvested videos (fallback decode)")
    sp.add_argument("--clips", default="media/clips", help="clip library (user keeps + grabs)")
    sp.add_argument("--workers", type=int, default=2, help="parallel ffmpeg decodes (default 2)")
    sp.add_argument("--limit", type=int, default=None, help="add at most N new shots this run")
    sp = shs.add_parser(
        "tag", help="auto vibe tags (CPU CLIP, one process, batch 2); never touches user tags"
    )
    sp.add_argument("--force", action="store_true", help="re-embed every shot (default: only new ones)")
    sp.add_argument(
        "--threshold", type=float, default=0.22, help="min confidence of an auto tag (default 0.22)"
    )
    sp.add_argument("--threads", type=int, default=2, help="torch CPU threads (default 2)")
    sp.add_argument("--limit", type=int, default=None)
    sp = shs.add_parser("tags", help="show the tags of moments (numbers) or the counts per vibe")
    sp.add_argument("numbers", nargs="*", help="picker moment numbers, e.g. 12 14-16 (library clips 9001+)")
    sp.add_argument("--harvest", default="out/inbox/moments.json", help="for the unreviewed counts")
    sp.add_argument("--clips", default="media/clips")
    for sp in shs.choices.values():
        sp.add_argument("--pool", default=None, help="pool folder (default media/shots)")
        sp.add_argument("--json", dest="json_sub", action="store_true", help="JSON result on stdout")
    sh.set_defaults(func=cmd_shots)

    th = sub.add_parser(
        "themes",
        help="MC-32: one song -> one CLIP-LED reel per theme (vibe) + one A-D contact sheet (+ Telegram)",
        description="Renders the song once per theme with the SAME start / length / cut grid / seed so "
        "the themes compare. Material = ONLY approved clips (media/clips, approved in the clips picker) "
        "tagged with that vibe, no shot twice; stills only fill in when a vibe has fewer approved tagged "
        "clips than cuts. Cut on the beat, first shot one beat, stretch, no zoom / Ken Burns / shake, no "
        "captions, no hook text, loop. Each reel goes to <dest>/<song_id>/<theme>/<render_id>.mp4 (never "
        "overwritten); batch manifest + sheet in <dest>/<song_id>/batches/; records in "
        "out/posting/renders.json and out/log.csv.",
    )
    th.add_argument("--song", required=True)
    th.add_argument("--themes", default="auto", help="a,b,c vibes, or auto (default) = the N best-supplied")
    th.add_argument("--n", type=int, default=4, help="themes for auto (default 4)")
    th.add_argument(
        "--duration", type=float, default=15.0, help="seconds, snapped to whole bars (default 15)"
    )
    th.add_argument("--start", default="drop1", help="drop1 (default) / loop1 / build / seconds (snapped)")
    th.add_argument("--cut-mode", default="beat", choices=["beat", "half", "double"])
    th.add_argument("--seed", type=int, default=1)
    th.add_argument("--min-shots", type=int, default=12, help="auto skips vibes with fewer tagged shots")
    th.add_argument("--dest", default="out/themes", help="render root (e.g. out/mc32/renders)")
    th.add_argument("--clips", default="media/clips")
    th.add_argument(
        "--preview", action="store_true", help="540x960 quick encodes (not registered for posting)"
    )
    th.add_argument("--dry-run", action="store_true", help="plan + sheet from thumbs; render / send nothing")
    th.add_argument(
        "--send-telegram", action="store_true", help="send the sheet, then the reels, to the owner"
    )
    th.add_argument("--no-log", action="store_true", help="do not append out/log.csv rows")
    th.add_argument(
        "--format",
        default="cuts",
        choices=["cuts", "loop", "longshot", "build", "split"],
        help="MC-27 reel format (default cuts = the classic clip-led reel; see `formats list`)",
    )
    from .cli_mc27 import add_mc34_flags

    add_mc34_flags(
        th
    )  # MC-34: --cut-beats (beat grid only) / --build-drop-cut-beats / --min-clip-share / ...
    th.set_defaults(func=cmd_themes)

    ni = sub.add_parser(
        "niches",
        help="pause / unpause a niche (theme + vibe) for auto-picking; list what is paused",
        description="niches pause gym: `paused: true` on themes.gym_aesthetic and vibes.gym in "
        "config/themes.yaml. A paused niche is never auto-picked (themes --themes auto, variants, make-song "
        "pool, tg remind) and naming it (--themes gym, --style dark_gym) is refused until `niches unpause "
        "gym`. Images, clips, tags and sheets are never touched. Unknown name = refused, nothing applied.",
    )
    ni.add_argument("action", choices=["list", "pause", "unpause"])
    ni.add_argument("name", nargs="?", default=None, help="theme key, vibe or alias (gym, gym_aesthetic ...)")
    ni.add_argument("--dry-run", action="store_true", help="show what would change; write nothing")
    ni.set_defaults(func=cmd_niches)

    st = sub.add_parser(
        "stats",
        help="log post-performance numbers per reel (add) and rank openers/styles/lengths (report)",
        description="stats add REEL --views N --watch SEC --skip PCT --likes N --saves N --shares N stores "
        "YOUR "
        "numbers in <out>/stats.csv, linked to <out>/log.csv by variant_id (REEL may be the variant_id, the "
        "exact output path or the file name). stats report ranks openers, styles and lengths by mean watch "
        "time, then lower skip %, plus like/save rate. Numbers are never invented; no stats = a clear note.",
    )
    st.add_argument("action", choices=["add", "report"])
    st.add_argument("reel", nargs="?", default=None, help="add: variant_id, output path or file name")
    st.add_argument("--views", type=float, default=None, metavar="N")
    st.add_argument("--watch", type=float, default=None, metavar="SEC", help="mean watch time in seconds")
    st.add_argument("--skip", type=float, default=None, metavar="PCT", help="skip/swipe-away rate, 0-100")
    st.add_argument("--likes", type=float, default=None, metavar="N")
    st.add_argument("--saves", type=float, default=None, metavar="N")
    st.add_argument("--shares", type=float, default=None, metavar="N")
    st.set_defaults(func=cmd_stats)

    dr = sub.add_parser(
        "doctor",
        help="check ffmpeg / yt-dlp / python / CLIP / folders; report thin library areas per style/tag",
        description="Exit 0 when the machine can render (ffmpeg + render packages present), 1 when a "
        "required "
        "tool is missing. yt-dlp, torch/open_clip and empty folders only warn. The gap report counts usable "
        "stills per style and theme tag (make-song needs 12 per style) and clips per tag when "
        "media/clips/index.json exists. Writes nothing except a probe file in out/.",
    )
    dr.set_defaults(func=cmd_doctor)

    se = sub.add_parser(
        "sections",
        help="BPM + fixed beat grid, sections (intro/build/drop/breakdown/...) and ranked loop windows",
        description="Analyse SONG (cached in <out>/.cache) with a constant-tempo grid fitted to the kicks: "
        "prints BPM (and the rejected octave with the reason), grid offset and grid-fit error in ms, a table "
        "of sections whose starts are EXACT grid downbeats (bars, duration, energy, loop candidate), and the "
        "top loop windows (2/4/8 bars; seam score 0-1, 1 = perfect). Use them with --start drop1 / "
        "--start loop1 / --loop-section N on render, make, make-song, render-ab. Writes "
        "<out>/<song>/sections.json. No video, no searches.",
    )
    se.add_argument("song", help="audio file (mp3/wav/...)")
    se.add_argument("--top", type=int, default=10, metavar="N", help="loop candidates to print (default 10)")
    se.set_defaults(func=cmd_sections)

    cg = sub.add_parser(
        "check-grid",
        help="no video: click-track wav on the fitted grid + png of the kick envelope with grid lines",
        description="Check the beat grid by ear and eye. Writes <out>/<song>/check_grid_<start>.wav (an "
        "excerpt of the song with a click on every grid beat and a higher double click on downbeats) and "
        "a .png of the low-band onset envelope with beat (grey) / downbeat (red) lines and detected kick "
        "onsets. A good grid makes the clicks sound locked to the kicks. Renders no video.",
    )
    cg.add_argument("song", help="audio file (mp3/wav/...)")
    cg.add_argument(
        "--start",
        default=None,
        metavar="drop1|SEC|loopN|auto",
        help="excerpt start (default: the first drop, else 0). A number is used as given, not snapped",
    )
    cg.add_argument("--length", type=float, default=10.0, metavar="SEC", help="excerpt length (default 10)")
    cg.set_defaults(func=cmd_check_grid)

    lib_p = sub.add_parser("library", help="counts per theme")
    lib_p.add_argument(
        "action",
        nargs="?",
        choices=["prune", "backfill-flags", "clips"],
        help="prune: remove records (dry run); backfill-flags: store people/neon zero-shot flags on records "
        "(CPU, uses cached embeddings; the make hook opener ranks on them); "
        "`clips scan`: index video clips into <clips dir>/index.json (CLIP person/neon/setting + motion + "
        "opener windows; manual overrides in tags.yaml)",
    )
    lib_p.add_argument("sub", nargs="?", choices=["scan"], help="with `clips`: scan")
    lib_p.add_argument(
        "--clips", default=None, metavar="DIR", help="with `clips scan`: clip folder (default media/clips)"
    )
    lib_p.add_argument(
        "--force", action="store_true", help="recompute all records (backfill-flags, clips scan)"
    )
    lib_p.add_argument("--synthetic", action="store_true", help="with prune: synthetic placeholders")
    lib_p.add_argument("--yes", action="store_true", help="really delete")
    lib_p.set_defaults(func=cmd_library)
    rk = sub.add_parser(
        "rank-exemplars",
        help="rank pending candidates by CLIP image similarity to the user's kept images (no keep/drop)",
    )
    rk.add_argument("--tag", action="append", help="exemplar tag (repeatable, default gym_aesthetic)")
    rk.add_argument("--include-auto", action="store_true", help="also use auto-kept images as exemplars")
    rk.add_argument(
        "--theme",
        default=None,
        help="theme whose theme_overrides (config/scoring.yaml) set the vetoes (default: first --tag)",
    )
    rk.add_argument(
        "--recheck-auto-rejected",
        action="append",
        metavar="REASON",
        help="also re-check candidates auto-rejected at scoring for REASON (e.g. nsfw) with the theme's"
        " rules; the candidate index is not changed (repeatable)",
    )
    rk.add_argument(
        "--pool", default=None, metavar="JSON", help="candidate ids (list or {n: id}); default all pending"
    )
    rk.add_argument("--exclude", action="append", metavar="JSON", help="ids to leave out (repeatable)")
    rk.add_argument("--extra-dir", action="append", metavar="DIR", help="extra images (e.g. video frames)")
    rk.add_argument(
        "--cache", action="append", metavar="NPZ", help="extra read-only embedding cache (ids+emb)"
    )
    rk.add_argument("--top", type=int, default=30, help="how many to print (default 30)")
    rk.add_argument("--top-k", type=int, default=3, help="exemplar neighbours averaged (default 3)")
    rk.add_argument("--dup-cosine", type=float, default=0.90, help="near-duplicate veto (default 0.90)")
    rk.add_argument(
        "--reject-weight",
        type=float,
        default=0.25,
        metavar="W",
        help="score -= W * mean top-k cosine to the user's manual rejects of the theme (default 0.25; 0 ="
        " keep-only ranking)",
    )
    rk.add_argument("--out", default=None, metavar="JSON", help="write the full ranking here")
    rk.set_defaults(func=cmd_rank_exemplars)
    rs = sub.add_parser(
        "review-sheet",
        help="phone review: the open numbered sheet for a theme, or a new one from its backlog (no search)",
    )
    rs.add_argument(
        "--theme", default="gym_aesthetic", help="theme (candidate theme_hint), default gym_aesthetic"
    )
    rs.add_argument(
        "--next",
        action="store_true",
        help="default behaviour: return the open sheet for the theme if there is one, else build a new one",
    )
    rs.add_argument(
        "--fresh", action="store_true", help="build a new sheet from ids not shown yet even if one is open"
    )
    rs.add_argument(
        "--reshow",
        action="store_true",
        help="with --fresh: ids on still-unanswered sheets may be shown again (answered ones never are)",
    )
    rs.add_argument("--n", type=int, default=30, help="images on the sheet (default 30, 5 per row)")
    rs.add_argument(
        "--reject-weight",
        type=float,
        default=0.25,
        metavar="W",
        help="score -= W * similarity to the user's manual rejects of the theme (default 0.25; 0 = off)",
    )
    rs.add_argument(
        "--stage-dir",
        default=None,
        metavar="DIR",
        help="where the gateway copy goes (default: Hermes' image cache ~/.hermes/cache/images)",
    )
    rs.add_argument("--no-stage", action="store_true", help="do not copy the sheet anywhere")
    rs.add_argument(
        "--tg-notify",
        choices=("auto", "on", "off"),
        default="auto",
        help="post a NEW sheet to the owner's Telegram (auto = when a bot token is configured, not inside a "
        "Hermes turn and not under pytest; $MS_TG_NOTIFY=0 turns auto off). Never fails the command.",
    )
    rs.add_argument(
        "--show-hidden",
        action="store_true",
        help="list the theme's pending candidates the taste scorer hides (p_keep < hide_below); "
        "builds nothing",
    )
    rs.add_argument(
        "--include-hidden",
        action="store_true",
        help="build the sheet without the taste hide threshold (unhide; ordering stays best-first)",
    )
    rs.set_defaults(func=cmd_review_sheet)
    ta = sub.add_parser(
        "taste",
        help="taste scorer (MC-33): train on your keeps/rejects, score clip moments / pending, "
        "report metrics",
    )
    ta.add_argument("action", choices=("train", "score", "report"))
    ta.add_argument("--theme", default=None, help="score: also this theme's pending candidates")
    ta.add_argument("--no-clips", action="store_true", help="score: skip the clip moments")
    ta.add_argument("--no-clip", action="store_true", help="score --theme: cached embeddings only (no CLIP)")
    ta.add_argument("--threads", type=int, default=2, help="torch threads when CLIP must load (default 2)")
    ta.set_defaults(func=cmd_taste)
    rr = sub.add_parser(
        "review-reply", help="apply the user's numbers to a review-sheet (keep/drop), retrain, log the picks"
    )
    rr.add_argument("--sheet", default="latest", help="sheet id, or `latest` (newest open sheet, default)")
    g = rr.add_mutually_exclusive_group(required=True)
    g.add_argument(
        "--drop", default=None, metavar="LIST", help='reject these numbers, keep the rest ("14 25", "none")'
    )
    g.add_argument(
        "--keep",
        default=None,
        metavar="LIST",
        help='keep only these numbers, reject the rest ("1-6 9", "none")',
    )
    rr.add_argument("--dry-run", action="store_true", help="print what would happen, apply nothing")
    rr.set_defaults(func=cmd_review_reply)
    ov = sub.add_parser(
        "overlay-scan",
        help="overlay filter offline: baked-in text / site marks / signatures / camera-phone UI / typography",
        description="Runs the CPU text detector over pending candidates (no SerpAPI, no CLIP). Default = "
        "report only (JSON + counts + timing in out/overlay_scan/report.json). --apply writes the result: "
        "drop -> auto_rejected (overlay_*), flagged -> stays pending, marked TEXT? on sheets; only "
        "candidates without a status and not on an open review sheet. --eval FILTER_LOG measures against a "
        "human pass (visual_dropped_ids vs kept_ids) and writes nothing but the report. Thresholds: "
        "overlay: in config/scoring.yaml.",
    )
    ov.add_argument("--theme", default=None, help="only candidates with this theme_hint")
    ov.add_argument("--ids", default=None, metavar="JSON", help="only these ids (a JSON list or {n: id} map)")
    ov.add_argument("--limit", type=int, default=0, help="scan at most N images")
    ov.add_argument("--rescan", action="store_true", help="also images that already carry an overlay result")
    ov.add_argument("--workers", type=int, default=0, help="processes (default min(4, CPUs))")
    ov.add_argument("--drop", type=float, default=None, help="override overlay.drop for this run")
    ov.add_argument("--flag", type=float, default=None, help="override overlay.flag for this run")
    ov.add_argument("--report", default=None, metavar="FILE", help="where the JSON report goes")
    ov.add_argument(
        "--eval", default=None, metavar="FILTER_LOG", help="score against a filter_log.json (read-only)"
    )
    ov.add_argument(
        "--apply", action="store_true", help="write statuses (drop -> auto_rejected); default: report only"
    )
    ov.set_defaults(func=cmd_overlay_scan)
    from .optional import load

    if load("telegram_io") is not None:
        _add_tg(sub)

    ex = sub.add_parser(
        "export-data", help="pack library/ + clip index/tags (+ optional clip videos) into a tar.gz"
    )
    ex.add_argument(
        "archive", nargs="?", default=None, help="output .tar.gz (default music_slideshow_data-DATE)"
    )
    ex.add_argument(
        "--include-clips", action="store_true", help="also pack the clip VIDEOS in media/clips/ (large)"
    )
    ex.set_defaults(func=cmd_export_data)

    im = sub.add_parser(
        "import-data", help="unpack an export-data archive into this repo (never touches .env)"
    )
    im.add_argument("archive")
    im.set_defaults(func=cmd_import_data)

    from . import cli_mc27

    cli_mc27.register(sub)  # MC-27: jobs, ig, bandit, formats, queue
    from .optional import load

    songs_cli = load("cli_songs")
    if songs_cli is not None:
        songs_cli.register(sub)  # songs1: song registry + posted memory

    for sp in sub.choices.values():  # `--json` is accepted after the command too
        sp.add_argument("--json", dest="json_sub", action="store_true", help="JSON result on stdout")
    return p


def _error_object(code: str, message: str) -> dict:
    return {"ok": False, "error": {"code": code, "message": message}}


def main(argv=None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    _Parser.json_mode = "--json" in raw
    real_stdout = sys.stdout
    payload: dict | None = None
    try:
        try:
            args = build_parser().parse_args(raw)
        except CliError as e:  # bad arguments under --json
            payload, code = _error_object(e.code, e.message), e.exit_code
            print(f"error: {e.message}", file=sys.stderr)
            return code
        as_json = bool(args.json_main or getattr(args, "json_sub", False))
        args.json, args.result = as_json, {}
        # in --json mode every human line (print) goes to stderr; stdout carries only the JSON object
        ctx = contextlib.redirect_stdout(sys.stderr) if as_json else contextlib.nullcontext()
        try:
            with ctx:
                code = _run_locked(args)
            payload = {"ok": code == 0, "command": args.command, **args.result}
            if code != 0:
                payload.update(_error_object("failed", f"{args.command} failed"))
            return code
        except CliError as e:
            print(e.message, file=sys.stderr)
            payload = {"command": args.command, **args.result, **_error_object(e.code, e.message)}
            return e.exit_code
        except ConfigError as e:
            print(f"config error: {e}", file=sys.stderr)
            payload = {"command": args.command, **_error_object("config_error", str(e))}
            return 2
        except Exception as e:
            if not as_json:
                raise
            print(f"{type(e).__name__}: {e}", file=sys.stderr)
            payload = {"command": args.command, **_error_object("runtime_error", f"{type(e).__name__}: {e}")}
            return 1
    finally:
        if _Parser.json_mode and payload is not None:
            print(json.dumps(payload, default=str), file=real_stdout)

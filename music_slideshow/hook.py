"""Opening-hook helpers: best-image ranking, auto start, loop length, CLI overrides.

All of this is opt-in (see HookConfig). Hook TEXT is only ever what the user supplied.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .config import LENGTH_MAX, LENGTH_MIN, ConfigError, OpenerRules


def boosted_score(
    score: float, flags: Mapping[str, float] | None = None, rules: OpenerRules | None = None
) -> float:
    """Taste score + the active style's opener rules over the record's zero-shot `flags` (library/flags.py):
    `image_scale` x (rank weights - penalise weights) x flag probability. No rules (the neutral default
    style) = just the score. Clip-only signals (motion, static, setting:*) are ignored here."""
    if not rules or not flags:
        return float(score)
    extra = sum(w * float(flags.get(name, 0.0)) for name, w in rules.weights().items())
    return float(score) + rules.image_scale * extra


def library_scores(lib, ids: Sequence[str], rules: OpenerRules | None = None) -> dict[Path, float]:
    """Path -> ranking score for library images (stored taste score + the style's opener rules if flagged)."""
    return {
        lib.path_of(i): boosted_score(lib.images[i].get("score", 0.0), lib.images[i].get("flags"), rules)
        for i in ids
    }


def load_scores_file(path: Path) -> dict[str, float]:
    """`{"file name or stem": score}` JSON written by the user; used by `render --scores`."""
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return {str(k): float(v) for k, v in raw.items()}
    except (OSError, ValueError, AttributeError) as e:
        from .config import ConfigError

        raise ConfigError(f"cannot read scores file {path}: {e}") from None


def scores_for(images: Sequence[Path], by_name: Mapping[str, float]) -> dict[Path, float]:
    """Match a name->score map to image paths (by file name, then stem). Unlisted images score 0."""
    return {p: float(by_name.get(p.name, by_name.get(p.stem, 0.0))) for p in images}


def taste_scores(
    images: Sequence[Path], embedder, root: Path | None = None, library: Path | None = None
) -> dict[Path, float]:
    """Score stills with the learned taste model (CLIP prior + logistic regression, plus the people nudge).

    CPU only. Falls back to the reference prior when no taste model has been trained yet.
    """
    from .discover.score import Scorer
    from .library import triage as TR
    from .library.taste import TasteModel
    from .paths import Paths, load_yaml

    paths = Paths(Path(root) if root else Path.cwd())
    cfg = load_yaml(paths.config / "scoring.yaml")
    themes = load_yaml(paths.config / "themes.yaml")["themes"]
    refs = sorted(p for p in paths.references.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    scorer = Scorer(embedder, themes, cfg, refs, paths.root)
    emb = embedder.embed_images(list(images))
    ids = [str(i) for i in range(len(images))]
    items = TR.triage_embeddings(
        ids, emb, scorer, TasteModel.load((library or paths.library) / "taste_model.npz"), cfg
    )
    return {p: it.p_keep for p, it in zip(images, items, strict=True)}


def best_image(images: Sequence[Path], scores: Mapping[Path, float] | None) -> Path:
    """Highest score wins; ties (and the no-scores fallback) go to the first file name in sorted order."""
    if not images:
        raise ValueError("no images to rank")
    sc = scores or {}
    return min(images, key=lambda p: (-sc.get(p, 0.0), p.name, str(p)))


def cut_grid(cfg, a) -> tuple[str, int]:
    """(cut_mode, every_n) actually used: `cut_every` (1 / 2 / 4 / auto, counted from beat 1 of the segment)
    replaces cut_mode + every_n_beats when set; auto = every beat below CUT_EVERY_FAST_BPM, else 2."""
    from .config import cut_every_beats

    n = cut_every_beats(getattr(cfg, "cut_every", ""), a.bpm)
    if n <= 0:
        return cfg.cut_mode, cfg.every_n_beats
    return ("beats", 1) if n == 1 else ("every_n_beats", n)


def flash_plan(cfg, a) -> tuple[list[float], int] | None:
    """(cut list, burst size) of the flash opener for a resolved config, or None (off / clip too short)."""
    from .audio import beats as B

    if not cfg.hook.flash_intro:
        return None
    mode, every = cut_grid(cfg, a)
    return B.flash_cuts(a, cfg.start, cfg.length, mode, every, cfg.min_gap_beats, cfg.hook.flash_burst)


def fast_window(cfg, a) -> float:
    """Seconds of half-beat cuts at the start: the longer of `--fast-intro` and, when the style/project
    enables `drop_cuts: half_beat`, the first DROP_BARS bar(s) after `start` (the drop when start is auto)."""
    from .audio import beats as B
    from .config import DROP_BARS

    w = cfg.hook.fast_intro
    if cfg.drop_cuts == "half_beat":
        w = max(w, min(cfg.length, DROP_BARS * B.bar_seconds(a.bpm)))
    return w


def cuts_for(cfg, a) -> list[float]:
    """Segment-relative cut list for a (resolved) project config, honouring hook.flash_intro / fast_intro.

    flash_intro replaces the fast_intro region (the first bar or two) when it fits.
    """
    from .audio import beats as B
    from .config import FIRST_CUT_MAX_BEATS

    fp = flash_plan(cfg, a)
    if fp is not None:
        return fp[0]
    mode, every = cut_grid(cfg, a)
    cuts = B.cut_times(a, cfg.start, cfg.length, mode, every, cfg.min_gap_beats, fast_window(cfg, a))
    if cfg.clip_opener or cfg.ambient_intro > 0:  # a moving clip may hold the opening; a still may not
        return cuts
    # min_gap_beats (no strobing) wins when the project asks for longer shots than a beat
    return B.cap_first_cut(cuts, a, cfg.start, cfg.length, max(FIRST_CUT_MAX_BEATS, cfg.min_gap_beats))


def fine_window(cfg, a) -> tuple[float, int]:
    """(seconds, subdivisions per beat) where off-beat cuts are legitimate: the fast intro (half beats) or the
    flash opener (quarter beats, up to the drop). Used by check-beats."""
    fp = flash_plan(cfg, a)
    if fp is not None:
        n = fp[1]
        return fp[0][n + 1], 4  # the first normal cut, right after the burst
    return fast_window(cfg, a), 2


# Flash opener burst content. Stills only for now. TODO(clips): later, short video clips may be mixed into the
# burst; this is the single place to do it (return clip paths/frames instead of, or next to, the stills).
def flash_burst_media(stills: Sequence[Path], n: int, clips: Sequence[Path] | None = None) -> list[Path]:
    """The `n` burst items, in order. `clips` is reserved for later (video-clip ingest) and ignored today."""
    del clips  # no-op for now: clip ingest is a later phase
    return list(stills[:n])


def options_label(cfg) -> str:
    """Every option that distinguishes a variant for A/B (hook options, loop, length), as `a+b+c`."""
    parts = [] if cfg.hook.options() == "none" else cfg.hook.options().split("+")
    if cfg.style not in ("", "default"):
        parts.append(f"style={cfg.style}")
    if cfg.drop_cuts != "off":
        parts.append(f"drop_cuts={cfg.drop_cuts}")
    if cfg.start_auto:
        parts.append("start=auto")
    elif cfg.start_token:
        parts.append(f"start={cfg.start_token}")
    if cfg.cut_every:
        parts.append(f"cut_every={cfg.cut_every}")
    if cfg.loop:
        parts.append("loop" if cfg.loop_seam == "cut" else f"loop={cfg.loop_seam}")
    if cfg.motion != "none":
        parts.append(f"motion={cfg.motion}")
    if cfg.clip_opener:
        parts.append("clip_opener")
    if cfg.clips_ratio > 0:
        parts.append(f"clips={cfg.clips_ratio:g}")
    if cfg.ambient_intro > 0:
        parts.append(f"ambient_intro={cfg.ambient_intro:g}")
    if cfg.target_lufs is None:
        parts.append("loudness=off")
    if cfg.title_card is not None:  # the label never repeats the user's text
        parts.append(f"title={cfg.title_card.style}:{cfg.title_card.lofi}")
    parts.append(f"len={cfg.length:g}")
    return "+".join(parts)


def options_dict(cfg) -> dict:
    """Options in use, for --json output and manifests."""
    return {
        "label": options_label(cfg),
        "hook": dataclasses.asdict(cfg.hook),
        "loop": cfg.loop,
        "length": cfg.length,
        "start": cfg.start,
        "start_auto": cfg.start_auto,
        "start_token": cfg.start_token,
        "cut_mode": cfg.cut_mode,
        "cut_every": cfg.cut_every or "off",
        "loop_seam": cfg.loop_seam,
        "fit": cfg.fit,
        "captions": cfg.captions,
        "motion": cfg.motion,
        "drop_cuts": cfg.drop_cuts,
        "style": cfg.style or "none",
        "clips_ratio": cfg.clips_ratio,
        "clip_opener": cfg.clip_opener,
        "ambient_intro": cfg.ambient_intro,
        "target_lufs": cfg.target_lufs,
        "intro_lufs": cfg.intro_lufs,
        "true_peak_db": cfg.true_peak_db,
        "title_card": dataclasses.asdict(cfg.title_card) if cfg.title_card is not None else None,
    }


def plan_summary(plan) -> dict:
    """seed, cuts and image names of one rendered variant."""
    return {
        "seed": plan.seed,
        "layout": plan.layout,
        "cuts": plan.cut_list(),
        "images": plan.image_order(),
        "clips": [s.clip.name if s.clip else None for s in plan.shots],
        "ambient_intro": plan.intro,  # seconds actually used (0 = off)
        "song_start": plan.start,
        "title_duration": plan.title,  # title card seconds actually used (0 = no card), after the beat snap
        "title_beats": plan.title_beats,
        "duration": round(plan.total, 4),  # output seconds (title card + body)
    }


def resolve_timing(cfg: Any, a: Any) -> tuple[Any, dict]:
    """(cfg copy with concrete start/length, info).

    Start sources (a numeric start wins over `auto`; tokens need the beat grid):
    - `drop1`, `drop2`...: the Nth drop, a phrase-start downbeat; `auto`: the best drop (downbeat-snapped).
    - `loop1`, `loop2`...: the Nth ranked loop window: start AND length = bars x bar period on the grid,
      with `loop` switched on. Under LENGTH_MIN is fine because the window is grid-exact.
    - a number: snapped to the nearest grid downbeat (`start_snap` downbeat|beat|off), the adjustment is
      reported in `info["notes"]`.
    `loop: true` puts the end on a bar line of the fitted grid (a grid-exact 2/4/8 bar length is kept).
    """
    from .audio import beats as B

    info: dict = {
        "start": cfg.start,
        "start_source": "manual",
        "length": cfg.length,
        "length_requested": cfg.length,
        "loop": cfg.loop,
        "warnings": [],
        "notes": [],
    }
    grid = getattr(a, "grid", None)
    token = getattr(cfg, "start_token", "")
    if token:
        if grid is None:
            raise ConfigError(
                f"--start {token} needs a beat grid, but no steady pulse was found in this track"
            )
        kind, n = token[:4], int(token[4:])
        if kind == "drop":
            drops = a.structure().drops()
            if n > len(drops):
                raise ConfigError(
                    f"--start {token}: the track has {len(drops)} drop(s) "
                    f"({', '.join(f'{d.name} at {d.start:.2f}s' for d in drops) or 'none'}); "
                    "see `sections SONG`"
                )
            d = drops[n - 1]
            info["start"], info["start_source"] = round(d.start, 4), token
            info["notes"].append(f"{token}: bar {d.start_bar + 1}, downbeat at {d.start:.3f}s")
            cfg = dataclasses.replace(cfg, start=info["start"], start_auto=False, start_token="")
        else:
            if n > len(a.loops):
                raise ConfigError(
                    f"--start {token}: only {len(a.loops)} loop candidate(s) found; see `sections SONG`"
                )
            lp = a.loops[n - 1]
            info["start"], info["start_source"] = round(lp.start, 4), token
            info["length"], info["loop"] = round(lp.bars * grid.bar_period, 4), True
            info["notes"].append(
                f"{token}: {lp.bars} bars at {lp.start:.3f}s = {info['length']:.3f}s "
                f"(seam {lp.seam_score:.2f})"
            )
            cfg = dataclasses.replace(
                cfg, start=info["start"], length=info["length"], loop=True, start_auto=False, start_token=""
            )
    elif cfg.start_auto:
        info["start"] = round(B.auto_start(a, cfg.length), 3)
        info["start_source"] = "auto"
        cfg = dataclasses.replace(cfg, start=info["start"], start_auto=False)
    elif grid is not None and cfg.start_snap != "off":
        pos = grid.position(cfg.start)
        snapped = grid.snap_downbeat(cfg.start) if cfg.start_snap == "downbeat" else grid.snap_beat(cfg.start)
        if abs(snapped - cfg.start) > 0.0005:
            sp = grid.position(snapped)
            what = "downbeat" if cfg.start_snap == "downbeat" else "beat"
            info["notes"].append(
                f"{cfg.start:.3f} is {pos['after_ms']:.0f} ms after beat {pos['beat']} of bar {pos['bar']}; "
                f"snapped to {snapped:.3f} ({what}, bar {sp['bar']} beat {sp['beat']}; "
                f"--snap off keeps the raw number)"
            )
            info["start"], info["start_source"] = round(snapped, 4), "snapped"
            cfg = dataclasses.replace(cfg, start=info["start"])
    if cfg.loop:
        info["length"] = B.loop_length(a, cfg.start, cfg.length, LENGTH_MIN, LENGTH_MAX)
        cfg = dataclasses.replace(cfg, length=info["length"])
        off = min((abs(b - cfg.start) for b in a.beats), default=0.0)
        if off > 0.05:
            info["warnings"].append(
                f"loop: start {cfg.start:.2f}s is {off * 1000:.0f} ms off the beat grid, "
                "so the loop seam will not be on a beat"
            )
    return cfg, info


def describe_timing(info: dict) -> str:
    src = info["start_source"]
    how = {
        "auto": "auto: best drop, snapped to a downbeat",
        "manual": "manual",
        "snapped": "snapped to the grid",
    }
    loop = ""
    if info.get("loop"):
        loop = f" [loop: end on a bar line, asked {info['length_requested']:g}s]"
    head = f"start: {info['start']:.2f}s ({how.get(src, src)})  length: {info['length']:g}s{loop}"
    return "\n".join([head, *(f"  {n}" for n in info.get("notes", []))])

"""make-song: one song, several styles, N variants each, from the existing library (no searches, no yaml).

Per style: pool = library images tagged with the style's theme hints (all images when it has none). A style
with fewer than `min_shots` such images is SKIPPED (never padded with off-theme images). Renders go to
`out/<song-stem>/<style>/<stem>_<style>_<date>_v<i>.mp4`, one log.csv row each. Hook text is whatever the
caller put in each style's config (user-supplied only); nothing here writes text.
"""

from __future__ import annotations

import dataclasses
import datetime as _dt
import math
import zlib
from collections.abc import Callable, Collection, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import hook as HK
from . import make as MK
from . import render as R
from . import title_card as TC
from .audio import beats as B
from .config import ProjectConfig
from .library.index import Library

DEFAULT_MIN_SHOTS = MK.MakeConfig().min_pool  # 12: enough distinct stills for a 15 s beat-cut list


@dataclass
class SongRow:
    style: str
    variant: int | None  # None = whole style skipped
    status: str  # rendered | planned | skipped
    path: str | None = None
    duration: float | None = None
    start: float | None = None
    start_source: str = ""
    hook_text: str = ""  # only ever the user's text
    found: int = 0  # images in the style's pool
    required: int = 0  # --min-shots
    reason: str = ""
    render_seconds: float | None = None
    hook_opts: str = ""
    opener: str = ""
    seed: int | None = None
    loudness: dict = field(default_factory=dict)
    cover: str = ""  # cover frame beside the mp4 (set by the CLI after rendering)
    cuts: list[float] = field(default_factory=list)  # shot start times (s, output timeline; measure-beats)
    bpm: float | None = None
    loop: bool = False
    title: dict = field(default_factory=dict)  # title card plan (empty = no card); text = the user's own

    def as_dict(self) -> dict:
        return asdict(self)


def style_pool(lib: Library, hints: Sequence[str], paused: Collection[str] = ()) -> list[str]:
    """Approved library images carrying any hinted theme tag (every image when there are no hints). With no
    hints, images whose tags are ALL `paused` themes (niches.py) are left out: a paused niche is never
    auto-picked."""
    want, stop = set(hints), set(paused)

    def ok(tags: set[str]) -> bool:
        if want:
            return bool(want & tags)
        return not (stop and tags and tags <= stop)

    return sorted(i for i, r in lib.images.items() if not r.get("synthetic") and ok(set(r.get("tags", ()))))


def opener_of(cfg: ProjectConfig) -> str:
    if cfg.hook.flash_intro:
        return "flash"
    if cfg.ambient_intro > 0:
        return "ambient"
    if cfg.clip_opener:
        return "clip_motion"
    return ""


def run_make_song(
    song: Path,
    cfgs: Sequence[tuple[str, ProjectConfig]],
    lib: Library,
    out_dir: Path,
    variants: int = 1,
    min_shots: int = DEFAULT_MIN_SHOTS,
    preview: bool = False,
    dry_run: bool = False,
    progress: Callable[[int, int], None] | None = None,
    date: str | None = None,
    log: Callable[[str], None] = print,
    analysis: B.Analysis | None = None,
    on_stage: Callable[[str], None] | None = None,
    paused: Collection[str] = (),
) -> list[SongRow]:
    """`cfgs` = [(style label, ready ProjectConfig)]. Returns one row per rendered/planned variant and one
    `skipped` row per style whose pool is too thin."""
    out_dir = Path(out_dir)
    stem = Path(song).stem
    mcfg = MK.MakeConfig()
    day = date or _dt.date.today().isoformat()
    first = cfgs[0][1]
    analysis = analysis or B.analyse(
        first.track, first.bpm, out_dir / ".cache", first.bpm_range, first.expected_bpm
    )
    rows: list[SongRow] = []
    for label, cfg in cfgs:
        ids = style_pool(lib, cfg.themes, paused)
        if len(ids) < min_shots:
            hint = ",".join(cfg.themes) or "any"
            msg = f"{label}: only {len(ids)} library images tagged [{hint}], need {min_shots}"
            log(f"WARNING: skipping style {msg} (not padding with off-theme images)")
            rows.append(
                SongRow(
                    label,
                    None,
                    "skipped",
                    found=len(ids),
                    required=min_shots,
                    reason=msg,
                    hook_text=cfg.hook.text,
                )
            )
            continue
        rcfg, timing = HK.resolve_timing(cfg, analysis)
        for w in timing["warnings"]:
            log(f"WARNING: {label}: {w}")
        n_cuts = len(HK.cuts_for(rcfg, analysis))
        pool_n = min(len(ids), mcfg.max_pool, max(mcfg.min_pool, math.ceil(n_cuts * mcfg.pool_factor)))
        rng = np.random.default_rng([cfg.seed, zlib.crc32(label.encode())])
        pool = MK.pick_ids(lib, ids, pool_n, mcfg, rng)
        n = variants or cfg.variants
        t_sec, t_beats = R.title_timing(rcfg, analysis)
        tinfo = TC.describe(cfg.title_card, t_sec, t_beats) if cfg.title_card is not None else {}
        base = dict(
            style=label,
            hook_text=cfg.hook.text,
            found=len(ids),
            required=min_shots,
            hook_opts=HK.options_label(cfg),
            opener=opener_of(cfg),
            title=tinfo,
        )
        if dry_run:
            for i in range(1, n + 1):
                rows.append(
                    SongRow(
                        variant=i,
                        status="planned",
                        duration=round(rcfg.length + t_sec, 3),
                        start=timing["start"],
                        start_source=timing["start_source"],
                        seed=cfg.seed + i,
                        **base,  # type: ignore[arg-type]
                    )
                )
            continue
        rcfg2 = dataclasses.replace(cfg, name=f"{stem}/{label}")
        tag = MK.free_date_tag(out_dir, rcfg2.name, f"{stem}_{label}_{day}")
        plans: list[R.Plan] = []
        timings: list[float] = []
        loud: list[dict] = []
        outs = R.render_variants(
            rcfg2,
            [lib.path_of(i) for i in pool],
            out_dir,
            variants=n,
            preview=preview,
            analysis=analysis,
            progress=progress,
            date=tag,
            scores=HK.library_scores(lib, pool, cfg.opener_rules) if cfg.hook.best_first else None,
            plans=plans,
            timings=timings,
            loudness=loud,
            on_stage=on_stage,
        )
        for i, (o, pl, sec, ld) in enumerate(zip(outs, plans, timings, loud, strict=True), 1):
            rows.append(
                SongRow(
                    variant=i,
                    status="rendered",
                    path=str(o),
                    duration=round(pl.total, 3),
                    start=pl.start,
                    start_source=timing["start_source"],
                    render_seconds=sec,
                    seed=pl.seed,
                    loudness=ld,
                    cuts=pl.cut_list(),
                    bpm=round(pl.bpm, 3),
                    loop=pl.loop,
                    **base,  # type: ignore[arg-type]
                )
            )
            if not preview:  # previews are throwaway: they never pollute the stats log
                MK.append_log(
                    out_dir / "log.csv",
                    {
                        "date": day,
                        "track": cfg.title,
                        "theme": ";".join(cfg.themes),
                        "variant_files": str(o),
                        "image_ids": ";".join(pool),
                        "seed": pl.seed,
                        "variant_id": f"{stem}-{label}-{tag.removeprefix(f'{stem}_{label}_')}-v{i}",
                        "hook_opts": base["hook_opts"],
                        "opener": base["opener"],
                        "style": label,
                    },
                )
    return rows


def table(rows: Sequence[SongRow]) -> str:
    """Summary table (stderr)."""
    head = ["style", "var", "status", "dur", "start", "hook text", "pool", "file / reason"]
    body = []
    for r in rows:
        body.append(
            [
                r.style,
                "-" if r.variant is None else str(r.variant),
                r.status,
                "-" if r.duration is None else f"{r.duration:g}s",
                "-" if r.start is None else f"{r.start:.2f}s",
                repr(r.hook_text) if r.hook_text else "(none)",
                f"{r.found}/{r.required}",
                r.path or r.reason or "(dry run)",
            ]
        )
    widths = [max(len(x[c]) for x in [head, *body]) for c in range(len(head))]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    return "\n".join(fmt.format(*x).rstrip() for x in [head, *body])

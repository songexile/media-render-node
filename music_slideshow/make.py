"""make (Sprint 3): the hands-off command.

pick theme -> pick fresh library images -> render variants -> (optional caption) -> log row -> usage history.
Everything tunable lives in MakeConfig (defaults here; override via `make:` in the project YAML
is not needed for v1, see QUESTIONS.md).
"""

from __future__ import annotations

import csv
import datetime as _dt
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import hook as HK
from . import render as R
from .audio import beats as B
from .config import ProjectConfig
from .library.index import Library

# Sensible default columns (user answer, QUESTIONS.md #3). The user fills in the stats by hand.
LOG_COLUMNS = [
    "date",
    "track",
    "theme",
    "variant_files",
    "image_ids",
    "seed",
    "posted",
    "views",
    "saves",
    "likes",
    "shares",
    "comments",
    "notes",
    "variant_id",  # <name>-<date tag>-v<i>: one row per rendered variant (post)
    "hook_opts",  # hook options used (A/B key), e.g. best_first+fast_intro=2+push_in_first+loop+len=8
    "opener",  # render-ab opener name (flash | clip_motion | ambient); empty for plain variants
    "style",  # style name (styles/*.yaml) of make-song renders; empty otherwise
]
LEGACY_COLUMNS = LOG_COLUMNS[:13]  # before the A/B columns: migrated in place on the next append
NO_OPENER_COLUMNS = LOG_COLUMNS[:15]  # before the `opener` column: also migrated in place
NO_STYLE_COLUMNS = LOG_COLUMNS[:16]  # before the `style` column: also migrated in place


@dataclass
class MakeConfig:
    last_n_clips: int = 10  # exclude images used in the last N clips
    pool_factor: float = 1.5  # image pool per run = factor x shots; variants draw from it
    min_pool: int = 12
    max_pool: int = 40  # cap so a 500-image library lasts
    warn_fresh_below: int = 30  # warn when a theme has fewer fresh images than this
    score_weight: float = 4.0  # how strongly taste score steers image picking
    perf_prior_views: float = 100.0  # smoothing for performance weighting of themes


class MakeError(RuntimeError):
    pass


def read_log(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def theme_weights(themes: Sequence[str], log_rows: list[dict], cfg: MakeConfig) -> dict[str, float]:
    """Uniform until the log has views; then smoothed mean views per theme (relative)."""
    views: dict[str, list[float]] = {}
    for r in log_rows:
        try:
            v = float(r.get("views") or "")
        except ValueError:
            continue
        views.setdefault(r.get("theme", ""), []).append(v)
    if not views:
        return {t: 1.0 for t in themes}
    overall = float(np.mean([v for vs in views.values() for v in vs]))
    out = {}
    for t in themes:
        vs = views.get(t, [])
        k = cfg.perf_prior_views
        out[t] = (sum(vs) + overall * k) / (len(vs) + k) if vs else overall
        out[t] = max(out[t], 1e-6)
    return out


def choose_theme(
    lib: Library,
    allow: Sequence[str],
    pool_needed: int,
    log_rows: list[dict],
    cfg: MakeConfig,
    rng: np.random.Generator,
) -> str:
    all_themes = sorted({t for r in lib.images.values() for t in r["tags"]})
    cands = [t for t in all_themes if not allow or t in allow]
    cands = [t for t in cands if len(lib.fresh_ids(t, cfg.last_n_clips)) >= pool_needed]
    if not cands:
        raise MakeError(
            f"no theme has {pool_needed} fresh images (themes with tags: {all_themes}); run discover + review"
        )
    last = lib.data["clips"][-1]["theme"] if lib.data["clips"] else None
    if last in cands and len(cands) > 1:
        cands.remove(last)  # never the same theme twice in a row
    w = theme_weights(cands, log_rows, cfg)
    p = np.array([w[t] for t in cands])
    p = p / p.sum()
    return cands[int(rng.choice(len(cands), p=p))]


def pick_pool(lib: Library, theme: str, n: int, cfg: MakeConfig, rng: np.random.Generator) -> list[str]:
    """Weighted sample without replacement: prefers high taste scores, with randomness."""
    return pick_ids(lib, lib.fresh_ids(theme, cfg.last_n_clips), n, cfg, rng)


def pick_ids(
    lib: Library, ids: Sequence[str], n: int, cfg: MakeConfig, rng: np.random.Generator
) -> list[str]:
    ids = list(ids)
    scores = np.array([lib.images[i]["score"] for i in ids], dtype=float)
    z = (scores - scores.mean()) / (scores.std() + 1e-9)
    w = np.exp(cfg.score_weight * 0.25 * z)
    w /= w.sum()
    idx = rng.choice(len(ids), size=min(n, len(ids)), replace=False, p=w)
    return [ids[i] for i in idx]


def free_date_tag(out_dir: Path, name: str, date: str) -> str:
    tag, n = date, 1
    while any((Path(out_dir) / name).glob(f"{tag}_v*.mp4")):
        n += 1
        tag = f"{date}-{n}"
    return tag


def caption_text(cfg: ProjectConfig) -> str:
    return f"{cfg.title} - {cfg.artist}" if cfg.artist else cfg.title


def append_log(path: Path, row: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with open(path, newline="", encoding="utf-8") as f:
            header = next(csv.reader(f), [])
        if header in (
            LEGACY_COLUMNS,
            NO_OPENER_COLUMNS,
            NO_STYLE_COLUMNS,
        ):  # add the new columns, keep every existing row
            old = read_log(path)
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
                w.writeheader()
                w.writerows({c: r.get(c, "") for c in LOG_COLUMNS} for r in old)
        elif header != LOG_COLUMNS:
            # old/foreign layout: keep it, start a fresh log rather than writing misaligned rows
            path.replace(path.with_name(f"{path.stem}.old-{_dt.datetime.now():%Y%m%d%H%M%S}{path.suffix}"))
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
        if new:
            w.writeheader()
        w.writerow({c: row.get(c, "") for c in LOG_COLUMNS})
    from .optional import load

    SG = load("songs")
    if SG is not None:
        SG.note_log_row(path, row)  # songs1: every logged render -> its song in out/posting/songs.json


def make(
    cfg: ProjectConfig,
    lib: Library,
    out_dir: Path,
    mcfg: MakeConfig | None = None,
    preview: bool = False,
    variants: int | None = None,
    analysis: B.Analysis | None = None,
    date: str | None = None,
    progress=None,
    log=print,
    record: bool | None = None,
    on_variant=None,
    on_stage=None,
) -> dict:
    """record: write the log row + usage history. Default: yes, except for --preview runs."""
    record = (not preview) if record is None else record
    mcfg = mcfg or MakeConfig()
    out_dir = Path(out_dir)
    analysis = analysis or B.analyse(cfg.track, cfg.bpm, out_dir / ".cache", cfg.bpm_range, cfg.expected_bpm)
    rcfg, timing = HK.resolve_timing(cfg, analysis)
    log(HK.describe_timing(timing))
    for w in timing["warnings"]:
        log(f"WARNING: {w}")
    n_cuts = len(HK.cuts_for(rcfg, analysis))
    pool_n = min(mcfg.max_pool, max(mcfg.min_pool, math.ceil(n_cuts * mcfg.pool_factor)))
    # seed the choice from the project seed + how many clips were made, so reruns move on
    rng = np.random.default_rng([cfg.seed, len(lib.data["clips"])])
    rows = read_log(out_dir / "log.csv")
    theme = choose_theme(lib, cfg.themes, pool_n, rows, mcfg, rng)
    pool_ids = pick_pool(lib, theme, pool_n, mcfg, rng)
    fresh_left = len(lib.fresh_ids(theme, mcfg.last_n_clips)) - len(pool_ids)
    if fresh_left < mcfg.warn_fresh_below:
        log(f"WARNING: {theme}: {fresh_left} fresh images left after this run, run discover")
    paths = [lib.path_of(i) for i in pool_ids]
    if cfg.hook.best_first and cfg.opener_rules:
        unflagged = [i for i in pool_ids if not lib.images[i].get("flags")]
        if unflagged:
            log(
                f"WARNING: {len(unflagged)} of {len(pool_ids)} pool images have no people/neon flags, "
                "so the opener ranks on taste score alone; run `library backfill-flags` once"
            )

    day = date or _dt.date.today().isoformat()
    tag = free_date_tag(out_dir, cfg.name, day)
    plans: list[R.Plan] = []
    timings: list[float] = []
    loud: list[dict] = []
    outs = R.render_variants(
        cfg,
        paths,
        out_dir,
        variants=variants,
        preview=preview,
        analysis=analysis,
        progress=progress,
        on_variant=on_variant,
        on_stage=on_stage,
        date=tag,
        scores=HK.library_scores(lib, pool_ids, cfg.opener_rules) if cfg.hook.best_first else None,
        plans=plans,
        timings=timings,
        loudness=loud,
    )
    cap: Path | None = None
    if cfg.captions:  # off by default (user directive)
        cap = out_dir / cfg.name / f"{tag}_caption.txt"
        cap.write_text(caption_text(cfg) + "\n", encoding="utf-8")
    if record:
        opts = HK.options_label(cfg)
        for i, o in enumerate(outs, 1):  # one row per variant so results compare by hook option
            append_log(
                out_dir / "log.csv",
                {
                    "date": day,
                    "track": cfg.title,
                    "theme": theme,
                    "variant_files": str(o),
                    "image_ids": ";".join(pool_ids),
                    "seed": cfg.seed + i,
                    "variant_id": f"{cfg.name}-{tag}-v{i}",
                    "hook_opts": opts,
                },
            )
        lib.record_clip(cfg.name, theme, pool_ids, cfg.seed, day)
        lib.save()
    return {
        "theme": theme,
        "variants": outs,
        "caption": cap,
        "images": pool_ids,
        "fresh_left": fresh_left,
        "timing": timing,
        "plans": [
            {"file": str(o), "render_seconds": sec, "loudness": ld, **HK.plan_summary(pl), "bpm": pl.bpm}
            for o, pl, sec, ld in zip(outs, plans, timings, loud, strict=True)
        ],
    }

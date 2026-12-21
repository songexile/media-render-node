"""render-ab: one video per named OPENER (not N copies of the same plan).

Every opener shares the song `start`/`length` (loop snap included), hook text + style, the seed, the image
pool and the loudness settings; only the first seconds differ:

- `flash`       `--flash-intro`: hero, quarter-beat burst, hero, then the beat. Song audio from t=0.
- `clip_motion` `--clip-opener`: shot 1 is the auto-picked, already-moving clip window (clip library index;
                in-point 0 without a scan). Song audio from t=0, clip muted.
- `ambient`     `--ambient-intro`: SEC (default 3) of a clip with its own audio, then the song on `start`.

After the opener prefix the body is the same: `render.build_plan(align_body=True)` makes the flash render take
the image + framing seed of the plain plan at the same beat cuts, and clip_motion / ambient already are the
plain plan (ambient shifted by the intro).
"""

from __future__ import annotations

import datetime as _dt
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from . import hook as HK
from . import make as MK
from . import render as R
from .audio import beats as B
from .config import ConfigError, ProjectConfig

OPENERS = ("flash", "clip_motion", "ambient")
AMBIENT_DEFAULT = 3.0
NEEDS_CLIPS = ("clip_motion", "ambient")


def parse_openers(text: str) -> list[str]:
    """`flash,clip_motion` -> ['flash', 'clip_motion'] (order kept, no duplicates); unknown name = error."""
    names = [t.strip() for t in str(text).split(",") if t.strip()]
    if not names:
        raise ConfigError(f"--openers needs at least one of {', '.join(OPENERS)}")
    bad = [n for n in names if n not in OPENERS]
    if bad:
        raise ConfigError(f"unknown opener(s) {', '.join(bad)}; choose from {', '.join(OPENERS)}")
    return list(dict.fromkeys(names))


def opener_config(cfg: ProjectConfig, opener: str) -> ProjectConfig:
    """`cfg` with exactly this opener switched on (the other two forced off)."""
    ambient = (
        (cfg.ambient_intro if cfg.ambient_intro > 0 else AMBIENT_DEFAULT) if opener == "ambient" else 0.0
    )
    return replace(
        cfg,
        hook=replace(cfg.hook, flash_intro=opener == "flash"),
        clip_opener=opener == "clip_motion",
        ambient_intro=ambient,
    )


def free_tag(out_dir: Path, name: str, date: str, openers: Sequence[str]) -> str:
    tag, n = date, 1
    while any(
        (Path(out_dir) / name / f"{tag}_{o}{sfx}.mp4").exists() for o in openers for sfx in ("", "_preview")
    ):
        n += 1
        tag = f"{date}-{n}"
    return tag


@dataclass
class AbResult:
    opener: str
    file: Path
    duration: float
    start: float
    ambient_intro: float
    hook_text: str
    render_seconds: float
    loudness: dict
    plan: R.Plan
    variant_id: str
    hook_opts: str
    seed: int

    def as_dict(self) -> dict:
        song = self.loudness.get("song") or {}
        intro = self.loudness.get("intro") or {}
        return {
            "opener": self.opener,
            "file": str(self.file),
            "duration": round(self.duration, 3),
            "start": self.start,
            "ambient_intro": self.ambient_intro,
            "hook_text": self.hook_text,
            "render_seconds": self.render_seconds,
            "song_lufs": song.get("lufs"),
            "intro_lufs": intro.get("lufs"),
            "loudness": self.loudness,
            "variant_id": self.variant_id,
            "hook_opts": self.hook_opts,
            **{k: v for k, v in HK.plan_summary(self.plan).items() if k in ("cuts", "images", "clips")},
        }


def run_ab(
    cfg: ProjectConfig,
    images: Sequence[Path],
    out_dir: Path,
    openers: Sequence[str],
    preview: bool = False,
    analysis: B.Analysis | None = None,
    scores: Mapping[Path, float] | None = None,
    progress: Callable[[int, int], None] | None = None,
    date: str | None = None,
    record: bool = True,
) -> list[AbResult]:
    """Render one video per opener and (record) append one log.csv row each. Errors before any render."""
    from . import clips as CL

    out_dir = Path(out_dir)
    analysis = analysis or B.analyse(cfg.track, cfg.bpm, out_dir / ".cache", cfg.bpm_range, cfg.expected_bpm)
    cfg, _ = HK.resolve_timing(cfg, analysis)  # one concrete start/length (loop snap) for every opener
    clips = CL.load_clips(cfg.clips) if any(o in NEEDS_CLIPS for o in openers) or cfg.clips_ratio > 0 else []
    for o in openers:
        if o in NEEDS_CLIPS and not clips:
            raise ConfigError(
                f"opener {o!r} needs a video clip but none was found: add clips to media/clips/ or --clips"
            )
    day = date or _dt.date.today().isoformat()
    tag = free_tag(out_dir, cfg.name, day, openers)
    seed = cfg.seed + 1
    results: list[AbResult] = []
    for o in openers:
        ocfg = opener_config(cfg, o)
        t0 = time.monotonic()
        plan = R.build_plan(ocfg, analysis, images, seed, None, scores, clips, align_body=True)
        path = out_dir / cfg.name / f"{tag}_{o}{'_preview' if preview else ''}.mp4"
        rep: dict = {}
        R.render_plan(plan, ocfg, path, "preview" if preview else None, progress, rep)
        results.append(
            AbResult(
                opener=o,
                file=path,
                duration=plan.length,
                start=plan.start,
                ambient_intro=plan.intro,
                hook_text=cfg.hook.text,
                render_seconds=round(time.monotonic() - t0, 2),
                loudness=rep,
                plan=plan,
                variant_id=f"{cfg.name}-{tag}-{o}",
                hook_opts=HK.options_label(ocfg),
                seed=seed,
            )
        )
    if record:
        for r in results:  # posted / views / ... stay empty for the user to fill in
            MK.append_log(
                out_dir / "log.csv",
                {
                    "date": day,
                    "track": cfg.title,
                    "theme": "",
                    "variant_files": str(r.file),
                    "image_ids": ";".join(dict.fromkeys(s.image.name for s in r.plan.shots)),
                    "seed": r.seed,
                    "variant_id": r.variant_id,
                    "hook_opts": r.hook_opts,
                    "opener": r.opener,
                },
            )
    return results

"""Always-ready queue (MC-27 part 5): a buffer of rendered, unposted reels so there is always one to post.

`queue fill` keeps `target` (config/queue.yaml, default 4; between `min` 3 and `max` 5) fresh items: rendered,
not posted / skipped, of an UNPAUSED niche. Missing slots are chosen by the bandit (bandit.py: niche x format,
mixed formats, look) for the current song (config/queue.yaml `song`, default audio/demo_song.mp3; song_id
recorded) and rendered one at a time (formats.render_format, video-first) into out/queue/<id>/<id>.mp4 with
out/queue/<id>/manifest.json (song_id, niche, format, look, layout, hook_opts, clip_share, bandit reason ...).

`tg remind` (18:00 NZ) offers the oldest fresh queue item first ("post this one", caption with format +
niche); `posted` marks the item posted (manifest status) and it leaves the buffer; `skip` marks it skipped.
The nightly cron (03:00 NZ, `nice -n 15`, scripts/install_queue_cron.sh) refills: it is a no-op when
the buffer is full,
skips when another heavy job (a render / CLIP job of this repo) runs, and only one fill runs at a time
(fcntl lock out/queue/.lock).
"""

from __future__ import annotations

import datetime as _dt
import json
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import yaml

from . import flock as FLOCK

QUEUE_DIR = "queue"
CONFIG_NAME = "queue.yaml"
DEFAULTS: dict[str, Any] = {
    "target": 4,
    "min": 3,
    "max": 5,
    "song": "audio/demo_song.mp3",
    "preview": False,
    "songs": [],  # songs1 (optional): several songs; fill renders for the one posted least recently
    "song_recency_days": 3,  # songs1: soft dedupe window per song (reminder + fill), 0 = off
}
HEAVY_WORDS = (
    " render",
    " render-ab",
    " make",
    " make-song",
    " variants",
    " themes",
    " discover",
    " review-sheet",
    " review-reply",
    " rank-exemplars",
    " taste ",
    " shots tag",
    " overlay-scan",
    " formats render",
    " queue fill",
    " library ",
)


class QueueError(Exception):
    def __init__(self, message: str, exit_code: int = 2):
        super().__init__(message)
        self.message, self.exit_code = message, exit_code


class Busy(Exception):
    pass


def load_config(config_dir: Path) -> dict[str, Any]:
    cfg = dict(DEFAULTS)
    p = Path(config_dir) / CONFIG_NAME
    if p.is_file():
        cfg.update(yaml.safe_load(p.read_text()) or {})
    cfg["target"] = max(int(cfg["min"]), min(int(cfg["max"]), int(cfg["target"])))
    return cfg


def queue_dir(out_dir: Path) -> Path:
    return Path(out_dir) / QUEUE_DIR


def now_utc() -> _dt.datetime:
    return _dt.datetime.now(_dt.UTC)


def iso(t: _dt.datetime) -> str:
    return t.astimezone(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def items(out_dir: Path) -> list[dict]:
    """Every queue manifest (oldest first), with `_dir`."""
    out = []
    for man in sorted(queue_dir(out_dir).glob("*/manifest.json")):
        try:
            m = json.loads(man.read_text())
        except (OSError, ValueError):
            continue
        m["_dir"] = str(man.parent)
        out.append(m)
    return sorted(out, key=lambda m: (str(m.get("queued_at")), str(m.get("id"))))


def save_item(m: dict) -> None:
    d = Path(m["_dir"])
    tmp = d / "manifest.json.tmp"
    tmp.write_text(json.dumps({k: v for k, v in m.items() if k != "_dir"}, indent=1, default=str))
    os.replace(tmp, d / "manifest.json")


def _posting_done(out_dir: Path) -> set[str]:
    try:
        st = json.loads((Path(out_dir) / "posting" / "state.json").read_text())
    except (OSError, ValueError):
        return set()
    return {e.get("file", "") for e in (st.get("posted") or []) + (st.get("skipped") or [])}


def rel(root: Path, p: str | Path) -> str:
    q = Path(p)
    q = q if q.is_absolute() else Path(root) / q
    try:
        return str(q.resolve().relative_to(Path(root).resolve()))
    except ValueError:
        return str(q.resolve())


def fresh(root: Path, out_dir: Path, paused=None) -> list[dict]:
    """Queued items whose file exists, not posted / skipped (manifest or posting state), not of a paused
    niche."""
    done = _posting_done(out_dir)
    out = []
    for m in items(out_dir):
        if m.get("status", "queued") != "queued":
            continue
        if rel(root, m["file"]) in done or not (Path(root) / rel(root, m["file"])).is_file():
            continue
        if paused is not None and paused.any_part(str(m.get("niche", ""))):
            continue
        out.append(m)
    return out


def pick_song(
    root: Path, out_dir: Path, cfg: dict[str, Any], now: _dt.datetime | None = None
) -> tuple[Path, str]:
    """songs1: the song to fill for. `songs:` list in config/queue.yaml -> the first one NOT posted within
    `song_recency_days`, else the one posted longest ago (soft: never blocks). No list -> `song:`. Returns
    (path, why)."""
    songs = [str(x) for x in (cfg.get("songs") or []) if x]
    if not songs:
        return Path(str(cfg["song"])), "config song"
    from .optional import load

    SG = load("songs")
    if SG is None:
        return Path(str(songs[0])), "config song"
    now = now or now_utc()
    last = SG.song_last_posted(root, out_dir)
    days = float(cfg.get("song_recency_days") or 0)

    def age(p: str) -> float:
        t = last.get(SG.song_id(p))
        return float("inf") if t is None else (now - t).total_seconds() / 86400

    for p in songs:
        if age(p) >= days:
            return Path(p), f"not posted within {days:g} d" if age(p) != float("inf") else "never posted"
    best = max(songs, key=age)
    return Path(best), f"every song posted within {days:g} d; {best} longest ago ({age(best):.1f} d)"


def set_status(root: Path, out_dir: Path, file: str, status: str, now: _dt.datetime | None = None) -> bool:
    """posted / skipped: the item leaves the buffer (called by tg posted / skip). True if a queue item."""
    want = rel(root, file)
    for m in items(out_dir):
        if rel(root, m["file"]) == want:
            m["status"] = status
            m[f"{status}_at"] = iso(now or now_utc())
            save_item(m)
            return True
    return False


@contextmanager
def fill_lock(out_dir: Path) -> Iterator[None]:
    d = queue_dir(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    f = open(d / ".lock", "a+")
    try:
        try:
            FLOCK.flock(f.fileno(), FLOCK.LOCK_EX | FLOCK.LOCK_NB)
        except BlockingIOError:
            raise Busy("another queue fill is running") from None
        yield
    finally:
        try:
            FLOCK.flock(f.fileno(), FLOCK.LOCK_UN)
        finally:
            f.close()


def heavy_jobs(self_pid: int | None = None, proc: Path = Path("/proc")) -> list[str]:
    """Other running heavy commands of this repo (`python -m music_slideshow render|themes|...`)."""
    me = self_pid or os.getpid()
    found = []
    for d in proc.glob("[0-9]*"):
        if int(d.name) in (me, os.getppid()):
            continue
        try:
            cmd = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
        except OSError:
            continue
        if "music_slideshow" not in cmd or " picker" in cmd:
            continue
        tail = cmd.split("music_slideshow", 1)[1] + " "
        if any(w in tail for w in HEAVY_WORDS):
            found.append(f"pid {d.name}: {cmd.strip()[:120]}")
    return found


def new_id(song_id: str, fmt: str, niche: str, t: _dt.datetime, out_dir: Path) -> str:
    base = f"q{t.strftime('%m%d-%H%M%S')}-{fmt}-{niche}"
    rid, k = base, 2
    while (queue_dir(out_dir) / rid).exists():
        rid, k = f"{base}-{k}", k + 1
    return rid


def fill(
    root: Path,
    out_dir: Path,
    *,
    song: Path,
    analysis,
    fo,
    lib,
    config_dir: Path,
    target: int,
    dry_run: bool = False,
    preview: bool = False,
    max_new: int | None = None,
    seed: int | None = None,
    render: Callable[..., Any] | None = None,
    now: _dt.datetime | None = None,
    log: Callable[[str], None] = print,
    settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Render missing items (bandit-chosen) until `target` fresh items wait. Returns what happened.
    MC-34: `settings` (formats.resolve_settings; None = config/formats.yaml) = cut grid, extra segments and
    the clip floor. Each bandit pick is planned first (formats.plan_with_floor); when the floor makes it
    fall back (format / niche / stills-padded) the item records `bandit_pick`, `bandit_overridden` and
    `clip_floor`, and its id names the format / niche actually rendered. Bounded: one floor search per
    pick, never a loop; a pick that cannot be planned at all is skipped (listed in `skipped`)."""
    from . import bandit as BD
    from . import formats as F
    from . import make as MK
    from . import niches as NI
    from .clipled import song_id as _sid

    paused = NI.load(Path(config_dir))
    have = fresh(root, out_dir, paused)
    need = max(0, target - len(have))
    if max_new is not None:
        need = min(need, max_new)
    res: dict[str, Any] = {"target": target, "fresh_before": len(have), "rendered": [], "dry_run": dry_run}
    if need == 0:
        res["action"] = "none"
        res["reason"] = f"buffer full ({len(have)}/{target})"
        return res
    bcfg = BD.load_config(Path(config_dir))
    arms, niches, notes = BD.available_arms(fo, analysis, Path(config_dir), bcfg)
    tried: dict[tuple[str, str], int] = {}
    for m in items(out_dir):
        arm = (str(m.get("niche")), str(m.get("format")))
        tried[arm] = tried.get(arm, 0) + 1
    bd = BD.Bandit(arms, bcfg, BD.observations(Path(out_dir), bcfg), now or now_utc(), tried)
    picks = bd.pick(need, seed=seed, avoid_formats=[str(m.get("format")) for m in have])
    res.update(arms=len(arms), niches=niches, notes=notes, picks=[c.to_dict() for c in picks])
    t = now or now_utc()
    pv = sorted(paused.vibes)
    sid = _sid(song)
    st = settings if settings is not None else F.load_settings(Path(config_dir))
    kw = {
        "cut_beats": st["cut_beats"],
        "build_drop_cut_beats": st["build_drop_cut_beats"],
        "min_moment_gap_s": st["min_moment_gap_s"],
        "fallback_formats": st["floor_fallback_formats"],
        "max_niches": st["floor_max_niches"],
    }
    res["skipped"] = []
    for k, c in enumerate(picks):
        if paused.any_part(c.niche):  # never: available_arms already left paused niches out
            raise QueueError(f"refusing paused niche {c.niche}")
        try:
            planned, floor = F.plan_with_floor(
                song, analysis, fo, c.niche, c.format, min_clip_share=st["min_clip_share"], lib=lib,
                seed=int(bcfg["seed"]) + k, exclude_vibes=pv, config_dir=Path(config_dir), log=log, **kw,
            )  # fmt: skip
        except F.FormatError as err:
            log(f"queue: {c.format} {c.niche} cannot be planned ({err}); skipped")
            res["skipped"].append({"niche": c.niche, "format": c.format, "error": str(err)})
            continue
        if paused.any_part(planned.niche):  # never: plan_with_floor leaves paused niches out
            raise QueueError(f"refusing paused niche {planned.niche}")
        rid = new_id(sid, planned.fmt, planned.niche, t + _dt.timedelta(seconds=k), out_dir)
        d = queue_dir(out_dir) / rid
        out = d / f"{rid}{'_preview' if preview else ''}.mp4"
        e = F.render_format(
            song,
            analysis,
            fo,
            planned.niche,
            planned.fmt,
            out,
            lib=lib,
            look=c.look,
            seed=int(bcfg["seed"]) + k,
            preview=preview,
            dry_run=dry_run,
            render=render,
            render_id=rid,
            exclude_vibes=pv,
            now=t,
            log=log,
            planned=planned,
            clip_floor=floor,
            **kw,
        )
        overridden = (planned.niche, planned.fmt) != (c.niche, c.format)
        e.update(
            status="queued",
            queued_at=iso(t + _dt.timedelta(seconds=k)),
            bandit_why=c.why,
            bandit_pick={"niche": c.niche, "format": c.format},
            bandit_overridden=overridden,
            file=rel(root, out),
            source="queue",
        )
        if overridden:
            log(
                f"queue: clip floor overrode the bandit pick {c.format} {c.niche} -> "
                f"{planned.fmt} {planned.niche}"
            )
        if not dry_run:
            d.mkdir(parents=True, exist_ok=True)
            e["_dir"] = str(d)
            save_item(e)
            e.pop("_dir")
            MK.append_log(Path(out_dir) / "log.csv", log_row(e))
        res["rendered"].append(e)
    res["action"] = "filled" if not dry_run else "planned"
    res["fresh_after"] = len(fresh(root, out_dir, paused)) if not dry_run else len(have) + len(picks)
    return res


def log_row(e: dict) -> dict:
    return {
        "date": e["created_at"][:10],
        "track": e["song_id"],
        "theme": e["niche"],
        "variant_files": e["file"],
        "image_ids": ";".join(e.get("image_ids") or []),
        "seed": e["seed"],
        "notes": f"queue {e['format']} {e['niche']} look={e['look']}",
        "variant_id": e["id"],
        "hook_opts": e["hook_opts"],
        "opener": "",
        "style": "clip_led",
    }


def status(root: Path, out_dir: Path, config_dir: Path) -> dict[str, Any]:
    from . import niches as NI

    paused = NI.load(Path(config_dir))
    cfg = load_config(Path(config_dir))
    fr = {m["id"] for m in fresh(root, out_dir, paused)}
    rows = []
    for m in items(out_dir):
        st = m.get("status", "queued")
        if st == "queued" and m["id"] not in fr:
            st = "held (paused niche)" if paused.any_part(str(m.get("niche", ""))) else "gone/posted"
        rows.append(
            {
                k: m.get(k)
                for k in (
                    "id",
                    "format",
                    "niche",
                    "look",
                    "duration",
                    "clip_share",
                    "song_id",
                    "file",
                    "queued_at",
                )
            }
            | {"state": st}
        )
    return {"target": cfg["target"], "fresh": len(fr), "items": rows, "song": cfg["song"]}

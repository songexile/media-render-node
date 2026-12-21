"""Post-performance stats: `stats add` stores numbers YOU typed in `out/stats.csv`; `stats report` ranks
openers, styles and lengths. Rows are keyed by the render's `variant_id` and joined to `out/log.csv`
(style, opener, hook_opts, length, file path) at report time, so nothing is copied or invented.
A reel can be named by variant_id, exact file path or file basename.
"""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from . import make as MK

STATS_NAME = "stats.csv"
METRICS = ("views", "watch", "skip", "likes", "saves", "shares")  # watch = mean seconds, skip = percent
COLUMNS = ["variant_id", *METRICS, "updated"]
DIMENSIONS = ("opener", "style", "length")
NONE_LABEL = "(none)"


class StatsError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


@dataclass
class Reel:
    variant_id: str
    path: str
    style: str
    opener: str
    length: str
    hook_opts: str
    theme: str = ""
    track: str = ""


def stats_path(out_dir: Path) -> Path:
    return Path(out_dir) / STATS_NAME


def _length(hook_opts: str) -> str:
    m = re.search(r"(?:^|\+)len=([\d.]+)", hook_opts or "")
    return f"{float(m.group(1)):g}s" if m else NONE_LABEL


def _style(row: dict) -> str:
    if row.get("style"):
        return row["style"]
    m = re.search(r"(?:^|\+)style=([^+]+)", row.get("hook_opts") or "")
    return m.group(1) if m else NONE_LABEL


def reels(out_dir: Path) -> list[Reel]:
    """Every reel in log.csv that has a variant_id (older logs migrate in place on the next append, but
    the missing columns simply read as empty here, so any layout works)."""
    out = []
    for r in MK.read_log(Path(out_dir) / "log.csv"):
        vid = (r.get("variant_id") or "").strip()
        if not vid:
            continue
        opts = r.get("hook_opts") or ""
        out.append(
            Reel(
                vid,
                r.get("variant_files") or "",
                _style(r),
                r.get("opener") or NONE_LABEL,
                _length(opts),
                opts,
                r.get("theme") or "",
                r.get("track") or "",
            )
        )
    return out


def _norm(p: str) -> str:
    return str(Path(p).expanduser().resolve()) if p else ""


def resolve(ref: str, out_dir: Path) -> Reel:
    """variant_id, else exact path (as logged or resolved), else unique basename; else an error."""
    known = reels(out_dir)
    ref = ref.strip()
    for r in known:
        if r.variant_id == ref:
            return r
    for r in known:
        if r.path and (r.path == ref or _norm(r.path) == _norm(ref)):
            return r
    by_name = [r for r in known if r.path and Path(r.path).name == Path(ref).name]
    if len(by_name) == 1:
        return by_name[0]
    if len(by_name) > 1:
        raise StatsError(
            "ambiguous_reel",
            f"{ref!r} matches {len(by_name)} reels by file name; use the variant_id: "
            + ", ".join(r.variant_id for r in by_name),
        )
    sample = ", ".join(r.variant_id for r in known[-5:]) or "(log.csv has no reels yet)"
    raise StatsError(
        "unknown_reel",
        f"no reel {ref!r} in {Path(out_dir) / 'log.csv'} (match by variant_id, path or file name; "
        f"previews are not logged). latest: {sample}",
    )


def read_stats(out_dir: Path) -> dict[str, dict[str, str]]:
    p = stats_path(out_dir)
    if not p.exists():
        return {}
    with open(p, newline="", encoding="utf-8") as f:
        return {r["variant_id"]: r for r in csv.DictReader(f) if r.get("variant_id")}


def _write(out_dir: Path, rows: dict[str, dict[str, str]]) -> None:
    p = stats_path(out_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows({c: r.get(c, "") for c in COLUMNS} for r in rows.values())


def check_values(values: dict[str, float | None]) -> dict[str, float]:
    given = {k: v for k, v in values.items() if v is not None}
    if not given:
        raise StatsError("no_metrics", f"give at least one of {', '.join('--' + m for m in METRICS)}")
    for k, v in given.items():
        if v < 0:
            raise StatsError("bad_value", f"--{k} must be >= 0 (got {v:g})")
    if "skip" in given and given["skip"] > 100:
        raise StatsError("bad_value", f"--skip is a percentage 0-100 (got {given['skip']:g})")
    return given


def add(out_dir: Path, ref: str, values: dict[str, float | None], today: str = "") -> tuple[Reel, dict]:
    """Store/merge the numbers for one reel (an existing row keeps the metrics you do not pass)."""
    reel = resolve(ref, out_dir)
    given = check_values(values)
    rows = read_stats(out_dir)
    row = rows.get(reel.variant_id, {"variant_id": reel.variant_id})
    for k, v in given.items():
        row[k] = f"{v:g}"
    row["updated"] = today
    rows[reel.variant_id] = row
    _write(out_dir, rows)
    return reel, row


def _num(row: dict, k: str) -> float | None:
    try:
        return float(row[k]) if row.get(k) not in (None, "") else None
    except ValueError:
        return None


def _mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def joined(out_dir: Path) -> list[dict]:
    """stats rows joined with their log.csv reel (a reel gone from the log keeps `(none)` labels)."""
    by_id = {r.variant_id: r for r in reels(out_dir)}
    out = []
    for vid, row in read_stats(out_dir).items():
        r = by_id.get(vid)
        out.append(
            {
                "variant_id": vid,
                "path": r.path if r else "",
                "style": r.style if r else NONE_LABEL,
                "opener": r.opener if r else NONE_LABEL,
                "length": r.length if r else NONE_LABEL,
                "hook_opts": r.hook_opts if r else "",
                **{m: _num(row, m) for m in METRICS},
            }
        )
    return out


def _group(rows: list[dict], dim: str) -> list[dict]:
    buckets: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        buckets[r[dim]].append(r)
    res = []
    for label, rs in buckets.items():
        likes = [r for r in rs if r["likes"] is not None and r["views"]]
        saves = [r for r in rs if r["saves"] is not None and r["views"]]
        res.append(
            {
                "label": label,
                "n": len(rs),
                "mean_views": _mean([r["views"] for r in rs if r["views"] is not None]),
                "mean_watch": _mean([r["watch"] for r in rs if r["watch"] is not None]),
                "mean_skip": _mean([r["skip"] for r in rs if r["skip"] is not None]),
                "like_rate": (sum(r["likes"] for r in likes) / sum(r["views"] for r in likes))
                if likes
                else None,
                "save_rate": (sum(r["saves"] for r in saves) / sum(r["views"] for r in saves))
                if saves
                else None,
            }
        )
    inf = float("inf")

    def rank(g: dict) -> tuple[float, float, float, str]:
        watch, skip, like = g["mean_watch"], g["mean_skip"], g["like_rate"]
        return (
            -watch if watch is not None else inf,
            skip if skip is not None else inf,
            -(like or 0.0),
            g["label"],
        )

    res.sort(key=rank)
    return res


def report(out_dir: Path) -> dict:
    """{n, rankings: {opener|style|length: [group...]}}, best first (watch, then lower skip, then likes)."""
    rows = [r for r in joined(out_dir) if any(r[m] is not None for m in METRICS)]
    return {"n": len(rows), "rankings": {d: _group(rows, d) for d in DIMENSIONS} if rows else {}}


def _f(v: float | None, fmt: str) -> str:
    return "-" if v is None else format(v, fmt)


def format_report(rep: dict) -> str:
    if not rep["n"]:
        return "no stats yet: add some with `stats add <reel> --views N --watch SEC --skip PCT ...`"
    lines = [f"{rep['n']} reel(s) with stats; best first (mean watch s, then lower skip %, then like rate)"]
    for dim, groups in rep["rankings"].items():
        lines += ["", f"by {dim}:"]
        head = ["#", dim, "n", "views", "watch s", "skip %", "like rate", "save rate"]
        body = [
            [
                str(i),
                g["label"],
                str(g["n"]),
                _f(g["mean_views"], ".0f"),
                _f(g["mean_watch"], ".1f"),
                _f(g["mean_skip"], ".1f"),
                _f(g["like_rate"], ".1%"),
                _f(g["save_rate"], ".1%"),
            ]
            for i, g in enumerate(groups, 1)
        ]
        widths = [max(len(x[c]) for x in [head, *body]) for c in range(len(head))]
        fmt = "  ".join(f"{{:<{w}}}" for w in widths)
        lines += ["  " + fmt.format(*x).rstrip() for x in [head, *body]]
    return "\n".join(lines)


# ------------------------------------------------------------------ MC-27: one joinable record per POST
#
# out/posting/posts.json {"version": 1, "posts": {post_key: record}}. post_key = the render file
# (repo-relative,
# as in out/posting/state.json `posted[].file`). A record joins everything the bandit / reports need:
# post id / link / shortcode, posted_at, song_id (required), niche, format, hook_opts, look (grade / style),
# layout, clip_share, variant_id, render path, duration, and EVERY metrics snapshot with its source
# (api | manual) and timestamp. Snapshots are only ever appended; numbers are never invented.

POSTS_NAME = "posts.json"
SNAPSHOT_METRICS = (
    "views", "reach", "likes", "comments", "shares", "saved", "total_interactions", "avg_watch_s",
    "total_watch_s", "skip",
)  # fmt: skip
FORMATS = ("cuts", "loop", "longshot", "build", "split")


def posts_path(out_dir: Path) -> Path:
    return Path(out_dir) / "posting" / POSTS_NAME


def load_posts(out_dir: Path) -> dict:
    import json

    try:
        doc = json.loads(posts_path(out_dir).read_text())
    except (OSError, ValueError):
        doc = {}
    doc.setdefault("version", 1)
    doc.setdefault("posts", {})
    return doc


def save_posts(out_dir: Path, doc: dict) -> None:
    import json
    import os

    p = posts_path(out_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=1, default=str))
    os.replace(tmp, p)


def _rel(root: Path, p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(Path(root).resolve()))
    except ValueError:
        return str(Path(p).resolve())


def _song_from(text: str) -> str:
    from .clipled import song_id

    return song_id(Path(text)) if text else ""


def render_meta(root: Path, out_dir: Path, file: str, variant_id: str = "") -> dict:
    """Everything known about one render, from (first hit wins) its queue manifest, out/posting/renders.json,
    an out/<song>/variants/manifest.json entry, then its out/log.csv row. Unknown fields stay empty."""
    import json

    root, out_dir = Path(root), Path(out_dir)
    want = _rel(root, root / file if not Path(file).is_absolute() else Path(file)) if file else ""
    meta: dict = {"file": want, "variant_id": variant_id, "song_id": "", "niche": "", "format": "",
                  "hook_opts": "", "look": "", "layout": "", "clip_share": None, "duration": None,
                  "clip_floor": None, "meta_source": ""}  # fmt: skip

    def same(f: str | None) -> bool:
        if not f or not want:
            return False
        return _rel(root, root / f if not Path(f).is_absolute() else Path(f)) == want

    for man in sorted((out_dir / "queue").glob("*/manifest.json")):
        try:
            m = json.loads(man.read_text())
        except (OSError, ValueError):
            continue
        if same(m.get("file")) or (variant_id and m.get("id") == variant_id):
            meta.update(
                variant_id=m.get("id") or variant_id, song_id=m.get("song_id", ""), niche=m.get("niche", ""),
                format=m.get("format", ""), hook_opts=m.get("hook_opts", ""), look=m.get("look", ""),
                layout=m.get("layout", ""), clip_share=m.get("clip_share"), duration=m.get("duration"),
                clip_floor=m.get("clip_floor"), meta_source=_rel(root, man),
            )  # fmt: skip
            return meta
    try:
        reg = json.loads((out_dir / "posting" / "renders.json").read_text())
    except (OSError, ValueError):
        reg = {}
    for e in reg.get("renders") or []:
        if same(e.get("file")) or (variant_id and e.get("render_id") == variant_id):
            meta.update(
                variant_id=e.get("render_id") or variant_id, song_id=e.get("song_id", ""),
                niche=e.get("niche") or e.get("theme", ""), format=e.get("format") or "cuts",
                hook_opts=f"mode={e.get('style', '')}+cut={e.get('cut_mode', '')}",
                look=e.get("look") or "none",
                layout=e.get("layout") or "full", clip_share=e.get("clips_ratio"), duration=e.get("duration"),
                clip_floor=e.get("clip_floor"), meta_source="posting/renders.json",
            )  # fmt: skip
            return meta
    for man in sorted(out_dir.glob("*/variants/manifest.json")):
        try:
            m = json.loads(man.read_text())
        except (OSError, ValueError):
            continue
        for v in m.get("variants") or []:
            if same(v.get("file")):
                meta.update(
                    variant_id=variant_id or f"{m.get('stem', man.parent.parent.name)}-{v.get('id')}",
                    song_id=_song_from(m.get("song") or m.get("stem") or ""),
                    niche=v.get("theme_key") or "+".join(v.get("themes") or []),
                    format=v.get("format") or "cuts",
                    hook_opts=f"start={v.get('section_id')}+cut={v.get('cut_mode')}+len={v.get('duration')}",
                    look=v.get("grade") or v.get("style") or "", layout=v.get("layout") or "full",
                    clip_share=v.get("clips_ratio"), duration=v.get("duration"), meta_source=_rel(root, man),
                )  # fmt: skip
                return meta
    for r in MK.read_log(out_dir / "log.csv"):
        files = [x.strip() for x in (r.get("variant_files") or "").split(";")]
        if any(same(f) for f in files if f) or (variant_id and r.get("variant_id") == variant_id):
            opts = r.get("hook_opts") or ""
            m2 = re.search(r"(?:^|\+)clips_ratio=([\d.]+)", opts)
            meta.update(
                variant_id=r.get("variant_id") or variant_id, song_id=_song_from(r.get("track") or ""),
                niche=r.get("theme") or "", format="cuts", hook_opts=opts, look=r.get("style") or "",
                layout="full", clip_share=float(m2.group(1)) if m2 else None, meta_source="log.csv",
            )  # fmt: skip
            return meta
    return meta


def upsert_post(out_dir: Path, key: str, fields: dict, doc: dict | None = None) -> dict:
    """Create / update the post record `key` (fields given win, except snapshots, which are kept)."""
    own = doc is None
    if doc is None:
        doc = load_posts(out_dir)
    rec = doc["posts"].get(key) or {"post_key": key, "snapshots": []}
    for k, v in fields.items():
        if k == "snapshots" or v in (None, ""):
            continue
        rec[k] = v
    doc["posts"][key] = rec
    if own:
        save_posts(out_dir, doc)
    return rec


def add_snapshot(out_dir: Path, key: str, snap: dict, doc: dict | None = None) -> dict:
    """Append one metrics snapshot {at, source api|manual, age_h, slot, metrics{...}} to post `key`."""
    if snap.get("source") not in ("api", "manual"):
        raise StatsError("bad_source", "snapshot source must be api or manual")
    own = doc is None
    if doc is None:
        doc = load_posts(out_dir)
    rec = doc["posts"].setdefault(key, {"post_key": key, "snapshots": []})
    rec.setdefault("snapshots", []).append(snap)
    if own:
        save_posts(out_dir, doc)
    return rec


def latest_metrics(rec: dict) -> dict:
    """Newest value of every metric over the record's snapshots (api and manual alike, newest wins)."""
    out: dict = {}
    for s in sorted(rec.get("snapshots") or [], key=lambda s: str(s.get("at"))):
        out.update({k: v for k, v in (s.get("metrics") or {}).items() if v is not None})
    return out


def mirror_to_stats_csv(out_dir: Path, variant_id: str, metrics: dict, today: str) -> bool:
    """Keep the old stats.csv in step (only reels that have an out/log.csv row; others live in posts.json)."""
    vals = {
        "views": metrics.get("views"), "watch": metrics.get("avg_watch_s"), "skip": metrics.get("skip"),
        "likes": metrics.get("likes"), "saves": metrics.get("saved"), "shares": metrics.get("shares"),
    }  # fmt: skip
    if not any(v is not None for v in vals.values()):
        return False
    try:
        add(out_dir, variant_id, {k: (float(v) if v is not None else None) for k, v in vals.items()}, today)
    except StatsError:
        return False
    return True

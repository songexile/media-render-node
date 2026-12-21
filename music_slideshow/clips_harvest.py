"""clips harvest: cut a folder of found videos into short 1-3 s MOMENTS for the user to pick from sheets.

NO quality scoring of any kind: no aesthetic / CLIP / taste score, no blur, darkness, watermark, shake or
resolution filter. Grainy, low-res, blown-out old-YouTube footage is exactly what the user wants, so it is
always kept. The ONLY automatic drops are:
  * black windows: most frames are essentially black (frame mean luma < BLACK_MEAN and 99th percentile
    < BLACK_P99 on 0-255, i.e. nothing in the frame is lit). A dark night street with any light passes.
  * static windows: no frame-to-frame change at all: EVERY frame difference in the window (mean abs
    difference of 64x64 gray frames) is < STATIC_MOTION of full scale, under half a grey level. One changing
    frame (a dialog opening in a screen recording) keeps the window; film grain is far above it.

Per source video (one ffmpeg decode, CPU):
  1. scenes: ffmpeg `select=gt(scene,THRESHOLD)` (default 0.3) on a 160x90 copy gives the hard cuts.
     Fragments shorter than MIN_SCENE (0.5 s) are merged into the previous scene (the first one into the
     next). A video without cuts is one scene.
  2. the same decode gives 10 fps 64x64 gray frames: per-frame mean luma and frame-difference motion.
  3. one moment per scene: window length = min(max_sec, scene length); every 0.1 s start inside the scene
     is tried and the window with the highest mean frame difference (raw motion, not a quality score) that
     is neither black nor static wins. Scenes of 0.5-1 s (shorter than --min-sec) are kept whole as a
     short moment (`short: true`). A scene with no usable window is dropped and counted as black or static.
  4. the moment is re-encoded (libx264 CRF 18, source resolution, audio kept) to <out>/moments/.
Then numbered contact sheets (35 per page, the review-sheet look: big yellow number) and moments.json.
Numbers run across pages (sheet_02 starts at 36). `clips harvest-keep` copies the user's picks into
media/clips/ and registers them in the clip index (no reject step there either).
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import re
import shutil
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import clips as CL

KIND = "clips_harvest"
SIDE_NAME = "moments.json"
PER_PAGE = 35
SHEET_COLS = 5
SCENE_THRESHOLD = 0.3
MIN_SCENE = 0.5  # seconds: shorter scene fragments are merged into a neighbour
FPS = 10  # analysis frame rate
SIDE = 64  # analysis frame size (SIDE x SIDE gray)
BLACK_MEAN = 10.0  # 0-255: frame mean luma under this ...
BLACK_P99 = 28.0  # ... and 99th percentile under this = a black frame (nothing lit)
STATIC_MOTION = 0.0015  # 0-1 mean abs frame difference under this = no change at all
SRC_EXTS = (*CL.CLIP_EXTS, ".flv", ".wmv", ".mpg", ".mpeg", ".3gp", ".ts")
CACHE_VERSION = 2


class HarvestError(Exception):
    """exit_code 2 = bad input, 1 = could not run."""

    def __init__(self, code: str, message: str, exit_code: int = 2):
        super().__init__(message)
        self.code, self.message, self.exit_code = code, message, exit_code


@dataclass
class Analysis:
    duration: float
    cuts: list[float]  # scene-change times (s) from ffmpeg
    luma: np.ndarray  # (n,) frame mean luma 0-255, frame k at t = k / FPS
    p99: np.ndarray  # (n,) 99th percentile luma
    diff: np.ndarray  # (n,) diff[k] = mean |f[k] - f[k-1]| / 255, diff[0] = 0


# ------------------------------------------------------------------ sources


def find_sources(src: Path) -> list[Path]:
    """Video files in `src` (non-recursive), sorted by name; AppleDouble `._*` and hidden files skipped."""
    if not src.is_dir():
        raise HarvestError("no_src", f"source folder not found: {src}")
    return [
        p
        for p in sorted(src.iterdir(), key=lambda p: p.name)
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in SRC_EXTS
    ]


def slug(name: str) -> str:
    """Stable, filesystem-safe short stem: ascii words + 6 hex chars of the full name (unique per source)."""
    stem = Path(name).stem
    s = re.sub(r"[^A-Za-z0-9]+", "_", stem).strip("_")[:32].strip("_") or "video"
    return f"{s}_{hashlib.sha1(name.encode()).hexdigest()[:6]}"


# ------------------------------------------------------------------ analysis


def analyse(path: Path, duration: float, threshold: float = SCENE_THRESHOLD) -> Analysis:
    """One decode: scene cuts (ffmpeg scene score) + 10 fps 64x64 gray frames -> luma / motion arrays."""
    import tempfile

    with tempfile.TemporaryDirectory(prefix="harvest-") as tmp:
        meta = Path(tmp) / "scenes.txt"
        graph = (
            f"[0:v:0]setpts=PTS-STARTPTS,split[a][b];[a]fps={FPS},scale={SIDE}:{SIDE},format=gray[g];"
            f"[b]scale=160:90,select='gt(scene\\,{threshold})',metadata=print:file="
            + _filter_path(meta)
            + ",nullsink"
        )
        cmd = [CL._ffmpeg(), "-v", "error", "-nostdin", "-threads", "2", "-i", str(path)]
        cmd += ["-filter_complex", graph, "-map", "[g]", "-f", "rawvideo", "-"]
        errf = (Path(tmp) / "err.txt").open("wb")
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errf)
        assert p.stdout is not None
        fsz = SIDE * SIDE
        luma: list[np.ndarray] = []
        p99: list[np.ndarray] = []
        diff: list[np.ndarray] = []
        prev: np.ndarray | None = None
        buf = b""
        while True:
            chunk = p.stdout.read(fsz * 256)
            if not chunk:
                break
            buf += chunk
            n = len(buf) // fsz
            if not n:
                continue
            f = np.frombuffer(buf[: n * fsz], np.uint8).reshape(n, fsz).astype(np.float32)
            buf = buf[n * fsz :]
            luma.append(f.mean(axis=1))
            p99.append(np.percentile(f, 99, axis=1))
            full = f if prev is None else np.vstack([prev[None], f])
            d = np.abs(np.diff(full, axis=0)).mean(axis=1) / 255.0
            diff.append(d if prev is not None else np.concatenate([[0.0], d]).astype(np.float32))
            prev = f[-1]
        rc = p.wait()
        errf.close()
        err = (Path(tmp) / "err.txt").read_text(errors="replace")
        cuts: list[float] = []
        if meta.exists():
            for m in re.finditer(r"pts_time:([\d.]+)", meta.read_text(errors="replace")):
                cuts.append(float(m.group(1)))
    if rc != 0 and not luma:
        raise HarvestError("decode_failed", f"ffmpeg could not decode {path.name}: {err.strip()[:200]}", 1)

    def cat(xs: list[np.ndarray]) -> np.ndarray:
        return np.concatenate(xs).astype(np.float32) if xs else np.zeros(0, np.float32)

    return Analysis(duration, sorted(set(cuts)), cat(luma), cat(p99), cat(diff))


def _filter_path(p: Path) -> str:
    """A path inside a filtergraph option: escape the characters the graph parser treats specially."""
    return re.sub(r"([\\:',;\[\]=])", r"\\\1", str(p).replace("\\", "/"))


def scenes_from_cuts(
    cuts: Sequence[float], duration: float, min_scene: float = MIN_SCENE
) -> list[tuple[float, float]]:
    """[(start, end)] from cut times; fragments < min_scene are merged into the previous scene (the first
    fragment into the next one). No cuts = one scene."""
    bounds = [0.0] + [c for c in sorted(cuts) if 0.0 < c < duration] + [duration]
    raw = [(a, b) for a, b in zip(bounds, bounds[1:], strict=False) if b > a]
    out: list[list[float]] = []
    for a, b in raw:
        if out and (b - a < min_scene or out[-1][1] - out[-1][0] < min_scene):
            out[-1][1] = b  # merge the short piece (or grow a short first scene)
        else:
            out.append([a, b])
    if len(out) > 1 and out[-1][1] - out[-1][0] < min_scene:
        out[-2][1] = out[-1][1]
        out.pop()
    return [(round(a, 3), round(b, 3)) for a, b in out]


def pick_window(an: Analysis, start: float, end: float, min_sec: float, max_sec: float) -> dict:
    """The highest-motion window of one scene that is neither black nor static.

    Returns {"start", "end", "motion", "short"} or {"drop": "black"|"static"}."""
    n = len(an.luma)
    a = max(0, int(round(start * FPS)))
    b = min(n, int(round(end * FPS)))
    if b - a < 2:
        return {"drop": "static"}  # nothing decoded in this scene: no change seen
    black = (an.luma[a:b] < BLACK_MEAN) & (an.p99[a:b] < BLACK_P99)
    length = min(max_sec, (b - a) / FPS)
    w = max(2, int(round(length * FPS)))
    w = min(w, b - a)
    # motion of window [i, i+w): mean of diff[i+1 .. i+w-1] (inside the window, never across the cut)
    d = an.diff[a:b].astype(np.float64)
    d[0] = 0.0
    cd = np.concatenate([[0.0], np.cumsum(d)])
    cb = np.concatenate([[0], np.cumsum(black.astype(np.int64))])
    starts = np.arange(0, b - a - w + 1)
    motion = (cd[starts + w] - cd[starts + 1]) / (w - 1)
    black_share = (cb[starts + w] - cb[starts]) / w
    ok_black = black_share <= 0.5
    # static = no single frame inside the window changes (max, not mean: one short change keeps it);
    # window i covers d[i+1 .. i+w-1] = row i of the (w-1)-wide sliding view of d[1:]
    peak = np.lib.stride_tricks.sliding_window_view(d[1:], w - 1).max(axis=1)
    ok = ok_black & (peak >= STATIC_MOTION)
    if not ok.any():
        return {"drop": "black" if not ok_black.any() else "static"}
    i = int(starts[ok][np.argmax(motion[ok])])
    t0 = (a + i) / FPS
    t1 = min(end, t0 + w / FPS)
    return {
        "start": round(t0, 2),
        "end": round(t1, 2),
        "motion": round(float(motion[i]), 5),
        "short": (t1 - t0) < min_sec - 1e-6,
    }


# ------------------------------------------------------------------ ffmpeg outputs


def cut_moment(src: Path, start: float, end: float, out: Path) -> bool:
    """Re-encode [start, end] at the source resolution (even dims), audio kept if present."""
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".part.mp4")
    cmd = [CL._ffmpeg(), "-v", "error", "-nostdin", "-y", "-ss", f"{start:.3f}", "-i", str(src)]
    cmd += ["-t", f"{end - start:.3f}", "-map", "0:v:0", "-map", "0:a:0?", "-threads", "2"]
    cmd += ["-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2,setsar=1", "-c:v", "libx264", "-preset", "veryfast"]
    cmd += ["-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart"]
    cmd += [str(tmp)]
    r = subprocess.run(cmd, capture_output=True, timeout=600)
    if r.returncode != 0 or not tmp.exists() or tmp.stat().st_size == 0:
        tmp.unlink(missing_ok=True)
        return False
    tmp.replace(out)
    return True


def thumb(moment: Path, t: float, out: Path) -> bool:
    out.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(
        [CL._ffmpeg(), "-v", "error", "-nostdin", "-y", "-ss", f"{max(0.0, t):.3f}", "-i", str(moment)]
        + ["-frames:v", "1", "-vf", "scale=384:384:force_original_aspect_ratio=decrease", str(out)],
        capture_output=True,
        timeout=120,
    )
    return r.returncode == 0 and out.exists()


# ------------------------------------------------------------------ the run


def _mmss(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:04.1f}"


def _cache_key(src: Path, threshold: float, min_sec: float, max_sec: float) -> str:
    st = src.stat()
    raw = f"{CACHE_VERSION}|{src.name}|{st.st_size}|{int(st.st_mtime)}|{threshold}|{min_sec}|{max_sec}"
    raw += f"|{BLACK_MEAN}|{BLACK_P99}|{STATIC_MOTION}|{MIN_SCENE}"
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def plan_source(
    src: Path, info: CL.ClipInfo, threshold: float, min_sec: float, max_sec: float
) -> dict[str, Any]:
    """Scenes + one chosen window (or drop reason) per scene for one source video."""
    an = analyse(src, info.duration, threshold)
    dur = min(info.duration, len(an.luma) / FPS) if len(an.luma) else info.duration
    scenes = scenes_from_cuts(an.cuts, dur)
    picks = []
    for k, (a, b) in enumerate(scenes, 1):
        picks.append(
            {"scene": k, "scene_start": a, "scene_end": b, **pick_window(an, a, b, min_sec, max_sec)}
        )
    return {"duration": round(dur, 3), "cuts": len(an.cuts), "scenes": picks}


def _harvest_one(
    f: Path,
    i: int,
    total: int,
    mdir: Path,
    tdir: Path,
    cdir: Path,
    threshold: float,
    min_sec: float,
    max_sec: float,
    counts: dict[str, int],
    failures: list[dict[str, str]],
    say: Callable[[str], None],
) -> list[dict[str, Any]]:
    """Scenes -> one moment per scene for ONE source video (cached plan, existing moment files reused)."""
    moments: list[dict[str, Any]] = []
    info = CL.probe_clip(f)
    if info is None:
        failures.append({"source": f.name, "reason": "unreadable or no video stream"})
        say(f"[{i}/{total}] SKIP {f.name}: unreadable or no video stream")
        return moments
    key = _cache_key(f, threshold, min_sec, max_sec)
    cache = cdir / f"{key}.json"
    try:
        plan = json.loads(cache.read_text()) if cache.exists() else None
    except (OSError, ValueError):
        plan = None
    if plan is None:
        try:
            plan = plan_source(f, info, threshold, min_sec, max_sec)
        except HarvestError as e:
            failures.append({"source": f.name, "reason": e.message})
            say(f"[{i}/{total}] FAIL {f.name}: {e.message}")
            return moments
        cdir.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(plan))
    counts["videos"] += 1
    base = slug(f.name)
    for sc in plan["scenes"]:
        counts["scenes"] += 1
        if "drop" in sc:
            counts["dropped_" + sc["drop"]] += 1
            continue
        name = f"{base}_s{sc['scene']:03d}_t{int(round(sc['start'] * 1000)):08d}.mp4"
        mf = mdir / name
        if not (mf.exists() and mf.stat().st_size > 0) and not cut_moment(f, sc["start"], sc["end"], mf):
            failures.append({"source": f.name, "reason": f"could not cut {sc['start']}-{sc['end']}"})
            continue
        mi = CL.probe_clip(mf)
        tf = tdir / (mf.stem + ".jpg")
        if not tf.exists():
            thumb(mf, (sc["end"] - sc["start"]) / 2, tf)
        moments.append(
            {
                "source": f.name,
                "scene": sc["scene"],
                "scene_start": sc["scene_start"],
                "scene_end": sc["scene_end"],
                "start": sc["start"],
                "end": sc["end"],
                "duration": round(sc["end"] - sc["start"], 2),
                "width": mi.width if mi else info.width,
                "height": mi.height if mi else info.height,
                "source_width": info.width,
                "source_height": info.height,
                "moment_file": str(mf),
                "thumb": str(tf),
                "motion": sc["motion"],
                "short": sc["short"],
            }
        )
        counts["short"] += int(sc["short"])
    got = len(moments)
    counts["moments"] += got
    say(
        f"[{i}/{total}] {f.name}: {info.width}x{info.height} {plan['duration']:.1f}s, "
        f"{len(plan['scenes'])} scenes -> {got} moments"
    )
    return moments


def harvested_sources(doc: dict) -> set[str]:
    """Source videos a sidecar already covers: those with moments, failures and earlier appends."""
    out = {str(m["source"]) for m in doc.get("moments") or []}
    out |= {str(f["source"]) for f in doc.get("failures") or [] if isinstance(f, dict) and f.get("source")}
    for a in doc.get("appends") or []:
        out |= {str(x) for x in a.get("sources") or []}
    return out


def harvest_append(
    src: Path,
    out: Path,
    min_sec: float | None = None,
    max_sec: float | None = None,
    threshold: float | None = None,
    log: Callable[[str], None] = print,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Harvest ONLY the source videos the sidecar does not cover yet and APPEND their moments after the last
    number (existing numbers, moment entries, picks.json and keeps.json are never changed). Settings
    default to
    the original run's. Before writing, moments.json is copied to moments.json.bak-<UTC stamp>; the write
    is atomic and verified (the old moments must be byte-identical JSON values in the new file)."""
    side = out / SIDE_NAME
    if not side.is_file():
        raise HarvestError("no_sidecar", f"nothing to append to: {side} does not exist (run clips harvest)")
    doc = json.loads(side.read_text())
    if doc.get("kind") != KIND:
        raise HarvestError("bad_sidecar", f"{side} is not a clips harvest sidecar")
    st = doc.get("settings") or {}
    min_sec = float(min_sec if min_sec is not None else st.get("min_sec", 1.0))
    max_sec = float(max_sec if max_sec is not None else st.get("max_sec", 3.0))
    threshold = float(threshold if threshold is not None else st.get("scene_threshold", SCENE_THRESHOLD))
    done = harvested_sources(doc)
    files = [f for f in find_sources(src) if f.name not in done]
    old = list(doc.get("moments") or [])
    top = max([int(m["n"]) for m in old] or [0])
    res: dict[str, Any] = {
        "src": str(src),
        "out": str(out),
        "sidecar": str(side),
        "new_sources": [f.name for f in files],
        "first_new": top + 1,
        "dry_run": dry_run,
    }
    if dry_run or not files:
        log(f"append: {len(files)} new source video(s) not in {side}" + (" (dry run)" if dry_run else ""))
        return {**res, "added": 0, "moments_before": len(old), "moments_after": len(old)}
    mdir, tdir, cdir = out / "moments", out / "thumbs", out / ".cache"
    counts = {"videos": 0, "scenes": 0, "moments": 0, "dropped_black": 0, "dropped_static": 0, "short": 0}
    failures: list[dict[str, str]] = []
    new: list[dict[str, Any]] = []
    with (out / "harvest.log").open("a", encoding="utf-8") as logf:

        def say(msg: str) -> None:
            logf.write(f"{_dt.datetime.now().strftime('%H:%M:%S')} append {msg}\n")
            logf.flush()
            log(msg)

        for i, f in enumerate(files, 1):
            new += _harvest_one(
                f, i, len(files), mdir, tdir, cdir, threshold, min_sec, max_sec, counts, failures, say
            )
    for k, m in enumerate(new, top + 1):
        m["n"] = k
        m["page"] = (k - 1) // PER_PAGE + 1
        m["appended"] = True
    stamp = _dt.datetime.now(_dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    backup = side.with_name(f"{SIDE_NAME}.bak-{stamp}")
    shutil.copy2(side, backup)
    before = json.dumps(old, sort_keys=True)
    doc["moments"] = old + new
    pages = {int(p["page"]): p for p in doc.get("pages") or []}
    touched = sorted({int(m["page"]) for m in new})
    total_n = len(doc["moments"])
    by_page: dict[int, list[dict]] = {}
    for m in doc["moments"]:
        by_page.setdefault(int(m["page"]), []).append(m)
    sheets = []
    for pg in touched:
        chunk = by_page[pg]
        sp = out / f"sheet_{pg:02d}.jpg"
        _sheet_page(sp, chunk, src.name, pg, max(by_page), total_n)
        sheets.append(str(sp))
        pages[pg] = {"page": pg, "sheet": str(sp), "first": chunk[0]["n"], "last": chunk[-1]["n"]}
    doc["pages"] = [pages[k] for k in sorted(pages)]
    doc.setdefault("appends", []).append(
        {
            "at": _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "sources": [f.name for f in files],
            "first": top + 1,
            "last": top + len(new),
            "counts": counts,
            "failures": failures,
            "backup": str(backup),
        }
    )
    tmp = side.with_name(f".{SIDE_NAME}.tmp")
    tmp.write_text(json.dumps(doc, indent=1))
    check = json.loads(tmp.read_text())["moments"][: len(old)]
    if json.dumps(check, sort_keys=True) != before:
        tmp.unlink()
        raise HarvestError("append_mismatch", "append would change existing moments; nothing written", 1)
    tmp.replace(side)
    log(f"appended {len(new)} moments #{top + 1}-#{top + len(new)} from {len(files)} new video(s) -> {side}")
    return {
        **res,
        **counts,
        "added": len(new),
        "last_new": top + len(new),
        "moments_before": len(old),
        "moments_after": len(doc["moments"]),
        "failures": failures,
        "sheets": sheets,
        "backup": str(backup),
    }


def _sheet_page(sp: Path, chunk: list[dict], name: str, page: int, pages: int, total: int) -> None:
    from .library.review_flow import build_sheet

    cells = [(Path(m["thumb"]), f"{_mmss(m['start'])} {Path(m['source']).stem[:18]}") for m in chunk]
    title = f"{name[:24]} p{page}/{pages}  #{chunk[0]['n']}-{chunk[-1]['n']} of {total}"
    build_sheet(cells, sp, title, cols=SHEET_COLS, first=chunk[0]["n"])


def harvest(
    src: Path,
    out: Path,
    min_sec: float = 1.0,
    max_sec: float = 3.0,
    limit: int | None = None,
    threshold: float = SCENE_THRESHOLD,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    if not (0 < min_sec <= max_sec):
        raise HarvestError("bad_args", "--min-sec must be > 0 and <= --max-sec")
    if not (0.0 < threshold < 1.0):
        raise HarvestError("bad_args", "--scene-threshold must be between 0 and 1")
    if limit is not None and limit < 1:
        raise HarvestError("bad_args", "--limit must be >= 1")
    files = find_sources(src)
    side_old = out / SIDE_NAME
    if side_old.is_file() and limit is None:
        try:
            prev = json.loads(side_old.read_text())
        except (OSError, ValueError):
            prev = {}
        if prev.get("kind") == KIND and {f.name for f in files} - harvested_sources(prev):
            raise HarvestError(
                "would_renumber",
                f"{side_old} exists and {src} has new videos: a full re-harvest could renumber moments the "
                "user picks by number. Use `clips harvest --append` (new moments get the next numbers).",
            )
    skipped_apple = sorted(p.name for p in src.iterdir() if p.name.startswith("._"))
    if limit is not None:
        files = files[:limit]
    out.mkdir(parents=True, exist_ok=True)
    mdir, tdir, cdir = out / "moments", out / "thumbs", out / ".cache"
    logf = (out / "harvest.log").open("a", encoding="utf-8")

    def say(msg: str) -> None:
        stamp = _dt.datetime.now().strftime("%H:%M:%S")
        logf.write(f"{stamp} {msg}\n")
        logf.flush()
        log(msg)

    say(
        f"harvest {src} -> {out}: {len(files)} videos, min {min_sec}s max {max_sec}s, scene > {threshold} "
        "(no quality scoring; only black / static windows are dropped)"
    )
    moments: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    counts = {"videos": 0, "scenes": 0, "moments": 0, "dropped_black": 0, "dropped_static": 0, "short": 0}
    try:
        for i, f in enumerate(files, 1):
            moments += _harvest_one(
                f, i, len(files), mdir, tdir, cdir, threshold, min_sec, max_sec, counts, failures, say
            )
        for n, m in enumerate(moments, 1):
            m["n"] = n
            m["page"] = (n - 1) // PER_PAGE + 1
        sheets = build_sheets(out, moments, src.name)
        side = out / SIDE_NAME
        doc = {
            "kind": KIND,
            "created": _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "src": str(src),
            "out": str(out),
            "settings": {
                "min_sec": min_sec,
                "max_sec": max_sec,
                "scene_threshold": threshold,
                "min_scene": MIN_SCENE,
                "fps": FPS,
                "black_mean": BLACK_MEAN,
                "black_p99": BLACK_P99,
                "static_motion": STATIC_MOTION,
                "limit": limit,
                "quality_scoring": "none",
            },
            "counts": counts,
            "failures": failures,
            "skipped_appledouble": len(skipped_apple),
            "pages": [
                {
                    "page": p + 1,
                    "sheet": str(s),
                    "first": p * PER_PAGE + 1,
                    "last": min(len(moments), (p + 1) * PER_PAGE),
                }
                for p, s in enumerate(sheets)
            ],
            "moments": moments,
        }
        side.write_text(json.dumps(doc, indent=1))
        say(
            f"done: {counts['videos']} videos, {counts['scenes']} scenes, {counts['moments']} moments "
            f"({counts['short']} short), dropped black {counts['dropped_black']}, static "
            f"{counts['dropped_static']}, {len(failures)} failures, {len(sheets)} sheets -> {side}"
        )
    finally:
        logf.close()
    return {
        "src": str(src),
        "out": str(out),
        **counts,
        "failures": failures,
        "skipped_appledouble": len(skipped_apple),
        "sheets": [str(s) for s in sheets],
        "sidecar": str(side),
        "log": str(out / "harvest.log"),
    }


def build_sheets(out: Path, moments: list[dict[str, Any]], name: str) -> list[Path]:
    """sheet_01.jpg, sheet_02.jpg, ... 35 per page; numbers run across pages. Old extra pages are removed."""
    from .library.review_flow import build_sheet

    for old in out.glob("sheet_*.jpg"):
        old.unlink()
    pages = [moments[i : i + PER_PAGE] for i in range(0, len(moments), PER_PAGE)]
    paths: list[Path] = []
    for p, chunk in enumerate(pages, 1):
        cells = [(Path(m["thumb"]), f"{_mmss(m['start'])} {Path(m['source']).stem[:18]}") for m in chunk]
        sp = out / f"sheet_{p:02d}.jpg"
        title = f"{name[:24]} p{p}/{len(pages)}  #{chunk[0]['n']}-{chunk[-1]['n']} of {len(moments)}"
        build_sheet(cells, sp, title, cols=SHEET_COLS, first=chunk[0]["n"])
        paths.append(sp)
    return paths


# ------------------------------------------------------------------ harvest-keep


def find_sidecar(out_root: Path, sheet: str | None, sidecar: str | None) -> Path:
    """--sidecar FILE, or --sheet latest (newest out/*/moments.json of a harvest) / a harvest dir / a name."""
    if sidecar:
        p = Path(sidecar)
        if not p.is_file():
            raise HarvestError("no_sidecar", f"sidecar not found: {p}")
        return p
    s = sheet or "latest"
    if s != "latest":
        for p in (Path(s), Path(s) / SIDE_NAME, out_root / s / SIDE_NAME):
            if p.is_file():
                return p
        raise HarvestError("no_sidecar", f"no harvest {SIDE_NAME} for --sheet {s}")
    found = []
    for p in out_root.glob(f"*/{SIDE_NAME}"):
        try:
            if json.loads(p.read_text()).get("kind") == KIND:
                found.append(p)
        except (OSError, ValueError):
            continue
    if not found:
        raise HarvestError("no_sidecar", f"no harvest found under {out_root} (run `clips harvest` first)")
    return max(found, key=lambda p: p.stat().st_mtime)


def choose(doc: dict, keep: str | None, drop: str | None, page: int | None = None) -> list[int]:
    """The numbers to keep. Same grammar as review-reply; unknown numbers raise (exit 2), nothing applied."""
    from .library.review_flow import FlowError, parse_list

    if (keep is None) == (drop is None):
        raise HarvestError("bad_args", "give exactly one of --keep or --drop")
    nums = [m["n"] for m in doc["moments"]]
    if page is not None:
        nums = [m["n"] for m in doc["moments"] if m.get("page") == page]
        if not nums:
            raise HarvestError("bad_args", f"page {page} does not exist")
    scope = set(nums)
    try:
        listed = parse_list(keep if keep is not None else str(drop))
    except FlowError as e:
        raise HarvestError(e.code, e.message, 2) from None
    listed = listed or []
    bad = sorted(set(listed) - scope)
    if bad:
        where = f"page {page}" if page is not None else "this harvest"
        raise HarvestError(
            "bad_numbers", f"unknown number(s) {bad} ({where} has {min(nums)}-{max(nums)}); nothing applied"
        )
    if keep is not None:
        return sorted(listed)
    return sorted(scope - set(listed))


def resolve_moment(m: dict, side: Path) -> Path:
    p = Path(m["moment_file"])
    if p.is_file():
        return p
    alt = side.parent / "moments" / p.name
    return alt if alt.is_file() else p


def keep_moments(
    side: Path,
    clips_dir: Path,
    keep: str | None,
    drop: str | None,
    page: int | None = None,
    dry_run: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Copy the chosen moments into `clips_dir`. Indexing is the caller's job (needs CLIP)."""
    doc = json.loads(side.read_text())
    if doc.get("kind") != KIND:
        raise HarvestError("bad_sidecar", f"{side} is not a clips harvest sidecar")
    picks = choose(doc, keep, drop, page)
    by_n = {m["n"]: m for m in doc["moments"]}
    missing = [n for n in picks if not resolve_moment(by_n[n], side).is_file()]
    if missing:
        raise HarvestError("missing_moment", f"moment files missing for {missing}; nothing applied", 1)
    copied: list[str] = []
    already: list[str] = []
    files: list[Path] = []
    for n in picks:
        srcf = resolve_moment(by_n[n], side)
        dest = clips_dir / srcf.name
        files.append(dest)
        if dest.exists() and dest.stat().st_size == srcf.stat().st_size:
            already.append(dest.name)
            continue
        copied.append(dest.name)
        if not dry_run:
            clips_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(srcf, dest)
    log(
        f"{'DRY RUN: would copy' if dry_run else 'copied'} {len(copied)} moment(s) to {clips_dir}"
        f" ({len(already)} already there); kept numbers {picks}"
    )
    res: dict[str, Any] = {
        "sidecar": str(side),
        "clips_dir": str(clips_dir),
        "kept_numbers": picks,
        "kept": len(picks),
        "total": len(doc["moments"]),
        "page": page,
        "copied": copied,
        "already": already,
        "files": [str(f) for f in files],
        "dry_run": dry_run,
    }
    if not dry_run:
        hist = side.parent / "keeps.json"
        try:
            rows = json.loads(hist.read_text()) if hist.exists() else []
        except (OSError, ValueError):
            rows = []
        rows.append(
            {
                "at": _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "keep": keep,
                "drop": drop,
                "page": page,
                "kept_numbers": picks,
                "files": [f.name for f in files],
            }
        )
        hist.write_text(json.dumps(rows, indent=1))
        res["history"] = str(hist)
    return res


def picks_entry(res: dict, doc_sources: dict[int, dict], how: str) -> str:
    """A docs/picks_log.md entry for one harvest-keep answer."""
    day = _dt.date.today().isoformat()
    lines = [
        f"\n## Clips harvest keep, {day}",
        f"- Sidecar: `{res['sidecar']}`" + (f" (page {res['page']})" if res.get("page") else ""),
        f"- Reply (the user): `{how}`.",
        f"- Kept {res['kept']} of {res['total']} moments -> `{res['clips_dir']}` (no quality scoring; themes "
        "not set, tag later by hand):",
    ]
    for n in res["kept_numbers"]:
        m = doc_sources[n]
        lines.append(f"  - #{n} {m['source']} {m['start']}-{m['end']} s -> `{Path(m['moment_file']).name}`")
    return "\n".join(lines) + "\n"

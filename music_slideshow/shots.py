"""shots: the footage CATALOGUE (MC-32): every harvest moment + every approved library clip, with thumbs +
vibe tags.

THE GATE: the clips picker (`clips picker`, http://<render-node>:8765) is the ONLY way footage gets
approved. An
approved clip = a file listed in `media/clips/index.json` that exists in `media/clips/` (the picker's "Save to
library" = `clips harvest-keep` copy, then `library clips scan`). This catalogue NEVER approves anything: it
only describes moments (thumbs, hash, brightness, motion) so they can be tagged by vibe, filtered and
browsed in
the picker. Renders (`themes`, `variants --clip-led`) draw ONLY approved clips (`approved_names` +
`clipled.Footage`), checked live at plan time, never from this index's own flags.

`python -m music_slideshow shots build` indexes into `media/shots/index.json` (gitignored, like all of
media/):
  * moment   every harvest moment of `out/inbox/moments.json`; the shot number n IS the picker / sheet
             moment number (#12 means the same in the picker, the sheets, `shots tags 12` and `tg msg tag
             12`).
             Moments are never dropped from the catalogue (they must stay taggable in the picker); black /
             static
             / near-duplicate / unreadable become a `flag` (+ `dup_of`), shown as info only.
  * library  approved clips in media/clips that are NOT harvest moments (earlier `clips grab` sections),
  numbered
             from LIBRARY_BASE (9001) up so they never collide with moment numbers (new footage appends
             moments
             844, 845, ...). Clips longer than LIBRARY_SPLIT s are split into WINDOW s windows.
No extra "window" shots inside long scenes any more (MC-32 revision: unreviewed windows would only add to the
picker backlog; the revision-1 windows are removed by the v2 migration).

Design (cheapest): NO new video files. A shot references the file the renderer opens (`file`, `file_in`,
`file_out`) and is cut at render time: the renderer already decodes every clip shot through its own ffmpeg
pipe with `-ss` before `-i` (fast seek), so pre-cut copies would cost encode time and disk for no render gain.
Only a file where fast seeking returns nothing gets a small accurate cut in `media/shots/cuts/`.

Per shot: source video, start / end / duration in the source, file + in/out, width, height, 3 thumbnails (1/6,
1/2, 5/6; the middle one is `thumb`), a 64-bit DCT perceptual hash + 48-bin HSV histogram of the middle frame,
mean brightness and motion (heuristics for the vibe tags). No quality score: grainy / blown-out / low-res
is the
look. Re-running is idempotent: a shot is keyed by (file, in, out); known keys are never re-decoded and
numbers
never change.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import re
import subprocess
import tempfile
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import clips as CL
from . import clips_harvest as HV
from . import flock as FLOCK

KIND = "shot_pool"
VERSION = 2  # v2 (MC-32 revision): moments never dropped, no scene windows, library numbers from LIBRARY_BASE
INDEX_NAME = "index.json"
LIBRARY_BASE = 9001  # first number of a library (non-harvest) clip; moment numbers stay below it
WINDOW = 2.5  # s: windows of long library clips
LIBRARY_SPLIT = 4.5  # s: library clips longer than this are split into windows
LIBRARY_STRIDE = 3.0
EDGE = 0.3  # s: keep windows this far from scene edges (cuts) and from the scene's moment
FPS = HV.FPS  # 10 fps analysis frames
THUMB_H = 224
PHASH_DUP = 6  # hamming distance (of 64 bits) at or under this ...
HIST_DUP = 0.90  # ... AND histogram correlation at or over this = near-duplicate of an earlier shot
SMB_VIDEO_EXTS = tuple(sorted(set(HV.SRC_EXTS)))
AUDIO_ONLY_RX = re.compile(r"\.f234\.mp4$", re.I)  # yt-dlp audio-only streams in the dump (no video)


class ShotsError(Exception):
    """exit_code 2 = bad input, 1 = could not run."""

    def __init__(self, code: str, message: str, exit_code: int = 2):
        super().__init__(message)
        self.code, self.message, self.exit_code = code, message, exit_code


def _now() -> str:
    return _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


class file_lock:
    """Blocking flock on `<path>.lock` for a read-modify-write of a small JSON file (picker + CLI)."""

    def __init__(self, path: Path):
        self.p = Path(str(path) + ".lock")

    def __enter__(self) -> file_lock:
        self.p.parent.mkdir(parents=True, exist_ok=True)
        self.fh = open(self.p, "a+")  # noqa: SIM115 - held for the block
        FLOCK.flock(self.fh.fileno(), FLOCK.LOCK_EX)
        return self

    def __exit__(self, *exc: object) -> None:
        FLOCK.flock(self.fh.fileno(), FLOCK.LOCK_UN)
        self.fh.close()


# ------------------------------------------------------------------ inventory (share vs local)


@dataclass(frozen=True)
class SmbEntry:
    name: str
    size: int
    is_dir: bool


SMB_LINE = re.compile(r"^\s*(.+?)\s+([A-Z]*)\s+(\d+)\s+\w{3}\s+\w{3}\s+\d+\s+[\d:]+\s+\d{4}\s*$")


def parse_smb_listing(text: str) -> list[SmbEntry]:
    """`smbclient -c 'ls'` output -> entries ('.', '..' and the free-blocks footer are skipped)."""
    out: list[SmbEntry] = []
    for line in text.splitlines():
        m = SMB_LINE.match(line)
        if not m:
            continue
        name, attr, size = m.group(1).strip(), m.group(2), int(m.group(3))
        if name in (".", ".."):
            continue
        out.append(SmbEntry(name, size, "D" in attr))
    return out


def inventory(
    share: Sequence[SmbEntry],
    local_dir: Path,
    harvest_doc: dict | None,
    clips_dir: Path,
    pool: dict | None = None,
    picks: dict | None = None,
) -> dict[str, Any]:
    """Counts share -> copied -> harvested -> kept -> catalogue, and the share files not copied yet (`new`).
    `._*` AppleDouble files are ignored; audio-only `*.f234.mp4` are counted but never harvested.
    `picks` = the picker's picks.json. The picker stores KEEPS only (no drop / skip / seen state), so
    "reviewed" = kept (in picks.json, or already copied to media/clips) and "unreviewed waiting" = every other
    moment: an upper bound, the picker cannot tell a moment looked at and passed over from one never seen."""
    files = [e for e in share if not e.is_dir]
    apple = [e for e in files if e.name.startswith("._")]
    videos = [e for e in files if not e.name.startswith("._") and e.name.lower().endswith(SMB_VIDEO_EXTS)]
    local = (
        {p.name: p.stat().st_size for p in Path(local_dir).iterdir() if p.is_file()}
        if Path(local_dir).is_dir()
        else {}
    )
    new = [e for e in videos if e.name not in local]
    changed = [e for e in videos if e.name in local and local[e.name] != e.size]
    moments = list((harvest_doc or {}).get("moments") or [])
    harvested = sorted({m["source"] for m in moments})
    clip_files = [p.name for p in CL.find_clip_files([Path(clips_dir)])] if Path(clips_dir).is_dir() else []
    moment_names = {Path(m["moment_file"]).name for m in moments}
    kept = [c for c in clip_files if c in moment_names]
    by_name = {Path(m["moment_file"]).name: int(m["n"]) for m in moments}
    reviewed = {by_name[c] for c in kept} | {
        int(n) for n in (picks or {}).get("kept") or [] if isinstance(n, int)
    }
    reviewed &= {int(m["n"]) for m in moments}
    shots = (pool or {}).get("shots") or {}
    return {
        "share_videos": len(videos),
        "share_bytes": sum(e.size for e in videos),
        "share_appledouble": len(apple),
        "share_audio_only": sum(1 for e in videos if AUDIO_ONLY_RX.search(e.name)),
        "local_videos": len([n for n in local if n.lower().endswith(SMB_VIDEO_EXTS)]),
        "copied": len(videos) - len(new) - len(changed),
        "new": [e.name for e in new],
        "size_differs": [e.name for e in changed],
        "harvested_videos": len(harvested),
        "harvest_moments": len(moments),
        "library_clips": len(clip_files),
        "library_from_harvest": len(kept),
        "library_other": len(clip_files) - len(kept),
        "picker_kept": len(reviewed),
        "unreviewed_moments": len(moments) - len(reviewed),
        "pool_shots": len(shots),
        "pool_moments": sum(1 for s in shots.values() if s.get("origin") == "moment"),
        "pool_library": sum(1 for s in shots.values() if s.get("origin") == "library"),
    }


Runner = Callable[[list[str]], subprocess.CompletedProcess]


def _run(argv: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(argv, capture_output=True, text=True, timeout=3600)


def smb_list(share: str, remote_dir: str, auth_file: Path, runner: Runner = _run) -> str:
    """Read-only `ls` of the share folder with the existing smbclient auth file (never read or printed)."""
    if not Path(auth_file).is_file():
        raise ShotsError("no_auth", "smbclient auth file not found (it stays outside the repo)", 1)
    r = runner(["smbclient", share, "-A", str(auth_file), "-c", f'cd "{remote_dir}"; ls'])
    if r.returncode != 0:
        err = (r.stderr or r.stdout or "").replace(str(auth_file), "<auth file>").strip()[:200]
        raise ShotsError("smb_failed", f"smbclient ls failed (exit {r.returncode}): {err}", 1)
    return str(r.stdout)


def smb_copy_new(
    share: str,
    remote_dir: str,
    auth_file: Path,
    names: Iterable[str],
    dest: Path,
    runner: Runner = _run,
) -> dict[str, list[str]]:
    """`get` each NEW file into dest (never overwrites, never deletes, skips `._*`)."""
    res: dict[str, list[str]] = {"copied": [], "skipped": [], "failed": []}
    dest.mkdir(parents=True, exist_ok=True)
    for name in names:
        target = dest / name
        if name.startswith("._") or target.exists():
            res["skipped"].append(name)
            continue
        remote = name.replace("\\", "\\\\").replace('"', '\\"')
        part = dest / f".{name}.part"
        r = runner(
            ["smbclient", share, "-A", str(auth_file), "-c", f'cd "{remote_dir}"; get "{remote}" "{part}"']
        )
        if r.returncode == 0 and part.exists() and not target.exists():
            part.replace(target)
            res["copied"].append(name)
        else:
            part.unlink(missing_ok=True)
            res["failed"].append(name)
    return res


# ------------------------------------------------------------------ candidates


@dataclass
class Candidate:
    key: str
    origin: str  # moment | window | library
    source: str  # original video file name (or the library clip name)
    start: float  # in the source video
    end: float
    file: str  # what the renderer opens
    file_in: float
    file_out: float
    width: int = 0
    height: int = 0
    user_kept: bool = False
    moment_n: int | None = None
    scene: int | None = None
    library_file: str | None = None
    extra: dict = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return round(self.end - self.start, 3)


def shot_key(file: str, a: float, b: float) -> str:
    return f"{Path(file).name}|{a:.2f}|{b:.2f}"


def harvest_candidates(doc: dict, src_dir: Path, clips_dir: Path, approved: set[str]) -> list[Candidate]:
    """Every harvest moment, in number order. An approved moment (its file name is an approved clip) points at
    its media/clips copy; the others at the harvest moment file (catalogue only, never rendered)."""
    moments = sorted(doc.get("moments") or [], key=lambda m: int(m["n"]))
    out: list[Candidate] = []
    for m in moments:
        name = Path(m["moment_file"]).name
        kept = name in approved
        src_path = Path(src_dir) / m["source"]
        file = str(Path(clips_dir) / name) if kept else str(m["moment_file"])
        dur = round(float(m["end"]) - float(m["start"]), 3)
        extra: dict = {"source_path": str(src_path)} if src_path.is_file() else {}
        if m.get("thumb"):
            extra["harvest_thumb"] = str(m["thumb"])
        out.append(
            Candidate(
                shot_key(name, 0.0, dur),
                "moment",
                m["source"],
                float(m["start"]),
                float(m["end"]),
                file,
                0.0,
                dur,
                int(m.get("width") or 0),
                int(m.get("height") or 0),
                kept,
                int(m["n"]),
                int(m["scene"]) if m.get("scene") is not None else None,
                name if kept else None,
                extra,
            )
        )
    return out


def library_candidates(
    clips_dir: Path, moment_names: set[str], infos: dict[str, CL.ClipInfo]
) -> list[Candidate]:
    """media/clips files that are not harvest moments (grabs): whole, or split into windows when long."""
    out: list[Candidate] = []
    for name in sorted(infos):
        if name in moment_names:
            continue
        info = infos[name]
        d = info.duration
        spans = (
            [(0.0, round(d, 3))]
            if d <= LIBRARY_SPLIT
            else [(t, round(t + WINDOW, 2)) for t in _frange(0.0, d - WINDOW, LIBRARY_STRIDE)]
        )
        for a, b in spans:
            out.append(
                Candidate(
                    shot_key(name, a, b),
                    "library",
                    name,
                    a,
                    b,
                    str(info.path),
                    a,
                    b,
                    info.width,
                    info.height,
                    True,
                    library_file=name,
                )
            )
    return out


def _frange(a: float, b: float, step: float) -> list[float]:
    out, t = [], a
    while t <= b + 1e-9:
        out.append(round(t, 2))
        t += step
    return out


# ------------------------------------------------------------------ per-shot analysis


def decode_frames(
    file: Path, t0: float, dur: float, w: int, h: int, fps: int = FPS, seek: str = "input"
) -> np.ndarray:
    """(n, h, w, 3) uint8 frames of [t0, t0 + dur] at `fps` (one small ffmpeg decode, 1 thread).
    seek "input" = fast `-ss` before `-i` (what the renderer does); "output" = decode from the start and drop
    frames up to t0 (slow, but works on MPEG-TS streams saved as .mp4 where input seeking returns nothing)."""
    ss = ["-ss", f"{max(0.0, t0):.3f}"]
    cmd = [CL._ffmpeg(), "-v", "error", "-nostdin", "-threads", "1"]
    cmd += [*ss, "-i", str(file)] if seek == "input" else ["-i", str(file), *ss]
    cmd += ["-t", f"{dur:.3f}", "-an", "-vf", f"fps={fps},scale={w}:{h},setsar=1"]
    cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    r = subprocess.run(cmd, capture_output=True, timeout=300)
    n = len(r.stdout) // (w * h * 3)
    if n == 0:
        return np.zeros((0, h, w, 3), np.uint8)
    return np.frombuffer(r.stdout[: n * w * h * 3], np.uint8).reshape(n, h, w, 3)


def thumb_size(width: int, height: int) -> tuple[int, int]:
    if width <= 0 or height <= 0:
        return 2 * round(THUMB_H * 16 / 9 / 2), THUMB_H
    return max(2, 2 * round(THUMB_H * width / height / 2)), THUMB_H


def gray64(frames: np.ndarray) -> np.ndarray:
    import cv2

    return np.stack(
        [
            cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), (64, 64), interpolation=cv2.INTER_AREA)
            for f in frames
        ]
    ).astype(np.float32)


def black_static(frames: np.ndarray) -> str | None:
    """'black' / 'static' with the MC-24 harvest rules, else None (keep)."""
    if len(frames) < 2:
        return "static"
    g = gray64(frames).reshape(len(frames), -1)
    luma = g.mean(axis=1)
    p99 = np.percentile(g, 99, axis=1)
    if float(((luma < HV.BLACK_MEAN) & (p99 < HV.BLACK_P99)).mean()) > 0.5:
        return "black"
    diff = np.abs(np.diff(g, axis=0)).mean(axis=1) / 255.0
    if float(diff.max()) < HV.STATIC_MOTION:
        return "static"
    return None


def phash(img: np.ndarray) -> str:
    """64-bit DCT perceptual hash (hex) of an RGB frame."""
    import cv2

    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), (32, 32), interpolation=cv2.INTER_AREA)
    d = cv2.dct(g.astype(np.float32))[:8, :8].flatten()
    bits = d > np.median(d[1:])
    return f"{int(''.join('1' if b else '0' for b in bits), 2):016x}"


def hamming(a: str, b: str) -> int:
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def hsv_hist(img: np.ndarray) -> list[float]:
    """48-bin HSV histogram (16 per channel), L1-normalised per channel."""
    import cv2

    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    out: list[float] = []
    for c, top in ((0, 180), (1, 256), (2, 256)):
        h = cv2.calcHist([hsv], [c], None, [16], [0, top]).flatten()
        tot = max(1.0, float(h.sum()))
        out += [round(float(x) / tot, 4) for x in h]
    return out


def hist_corr(a: Sequence[float], b: Sequence[float]) -> float:
    x, y = np.asarray(a, np.float64), np.asarray(b, np.float64)
    x, y = x - x.mean(), y - y.mean()
    den = float(np.sqrt((x * x).sum() * (y * y).sum()))
    return float((x * y).sum() / den) if den > 0 else 1.0


def is_near_dup(ph: str, hist: Sequence[float], other: dict) -> bool:
    return hamming(ph, other["phash"]) <= PHASH_DUP and hist_corr(hist, other["hist"]) >= HIST_DUP


@dataclass
class Analysed:
    drop: str | None
    thumbs: list[np.ndarray]
    brightness: float = 0.0
    motion: float = 0.0
    file: str | None = None  # what decoded (a broken moment file falls back to its source video)
    file_in: float = 0.0
    seek: str = "input"  # "output" = fast seeking fails on this file: the shot is pre-cut (precut_shot)


def analyse_candidate(c: Candidate) -> Analysed:
    """Decode the shot once at 10 fps (thumb size): black / static check, 3 thumbs, brightness, motion.
    Tries the shot's file with fast seeking, then accurate seeking, then (moments) the source video."""
    w, h = thumb_size(c.width, c.height)
    dur = max(0.2, c.file_out - c.file_in)
    tries = [(c.file, c.file_in, "input"), (c.file, c.file_in, "output")]
    if c.extra.get("source_path"):
        tries += [
            (str(c.extra["source_path"]), c.start, "input"),
            (str(c.extra["source_path"]), c.start, "output"),
        ]
    frames = np.zeros((0, h, w, 3), np.uint8)
    used = tries[0]
    for used in tries:
        if not Path(used[0]).is_file():
            continue
        frames = decode_frames(Path(used[0]), used[1], dur, w, h, seek=used[2])
        if len(frames):
            break
    if len(frames) == 0:
        return Analysed("unreadable", [])
    drop = black_static(frames)
    n = len(frames)
    picks = [frames[min(n - 1, int(n * f))] for f in (1 / 6, 1 / 2, 5 / 6)]
    g = gray64(frames).reshape(n, -1)
    motion = float(np.abs(np.diff(g, axis=0)).mean() / 255.0) if n > 1 else 0.0
    return Analysed(drop, picks, round(float(g.mean()), 2), round(motion, 5), used[0], used[1], used[2])


def precut_shot(src: Path, t0: float, dur: float, out: Path) -> bool:
    """Re-encode one shot with ACCURATE seeking (only for files where fast seeking returns no frames), video
    only, source resolution, CRF 18, so the renderer's fast `-ss` works on the small copy."""
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".part.mp4")
    cmd = [
        CL._ffmpeg(),
        "-v",
        "error",
        "-nostdin",
        "-y",
        "-i",
        str(src),
        "-ss",
        f"{t0:.3f}",
        "-t",
        f"{dur:.3f}",
    ]
    cmd += ["-map", "0:v:0", "-an", "-threads", "1", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2,setsar=1"]
    cmd += [
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
    ]
    r = subprocess.run([*cmd, str(tmp)], capture_output=True, timeout=600)
    if r.returncode != 0 or not tmp.exists() or tmp.stat().st_size < 1000:
        tmp.unlink(missing_ok=True)
        return False
    tmp.replace(out)
    return True


# ------------------------------------------------------------------ the pool


def pool_dir(root: Path) -> Path:
    return Path(root) / "media" / "shots"


def approved_names(clips_dir: Path) -> set[str]:
    """THE approval gate: clip file names listed in `<clips_dir>/index.json` (written by `library clips scan`
    after the picker's Save / harvest-keep) whose file exists in clips_dir. Nothing else is ever approved."""
    idx = Path(clips_dir) / "index.json"
    try:
        doc = json.loads(idx.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    clips = doc.get("clips") if isinstance(doc, dict) else None
    names = (
        list(clips)
        if isinstance(clips, dict)
        else [c.get("file") for c in clips or [] if isinstance(c, dict)]
    )
    return {str(n) for n in names if n and (Path(clips_dir) / str(n)).is_file()}


def reviewed_numbers(harvest_side: Path, clips_dir: Path) -> set[int]:
    """Moment numbers the user already approved: in the picker's picks.json (next to moments.json) or copied
    to media/clips (approved). The picker records keeps only, so everything else counts as unreviewed."""
    try:
        doc = json.loads(Path(harvest_side).read_text())
    except (OSError, ValueError):
        return set()
    by_name = {Path(m["moment_file"]).name: int(m["n"]) for m in doc.get("moments") or []}
    out = {n for name, n in by_name.items() if name in approved_names(clips_dir)}
    try:
        picks = json.loads((Path(harvest_side).parent / "picks.json").read_text())
    except (OSError, ValueError):
        picks = {}
    valid = set(by_name.values())
    out |= {int(n) for n in picks.get("kept") or [] if isinstance(n, int) and n in valid}
    return out


def load_pool(pdir: Path) -> dict:
    p = Path(pdir) / INDEX_NAME
    if not p.is_file():
        return {"kind": KIND, "version": VERSION, "shots": {}, "dropped": {}}
    doc = json.loads(p.read_text(encoding="utf-8"))
    if doc.get("kind") != KIND:
        raise ShotsError("bad_index", f"{p} is not a shot pool index")
    doc.setdefault("shots", {})
    doc.setdefault("dropped", {})
    return doc


def save_pool(pdir: Path, doc: dict) -> Path:
    p = Path(pdir) / INDEX_NAME
    doc["updated"] = _now()
    atomic_write_json(p, doc)
    return p


def shots_list(doc: dict) -> list[dict]:
    return [doc["shots"][k] for k in sorted(doc.get("shots") or {}, key=int)]


def migrate(pdir: Path, doc: dict, log: Callable[[str], None] = print) -> dict[str, int]:
    """v1 -> v2 (MC-32 revision): remove the scene `window` shots and the library shots (rebuilt from
    LIBRARY_BASE), forget every drop (moments are re-analysed and kept as flagged catalogue entries), delete
    their thumbnails and unused cuts. Moment shots (n = picker number) and their CLIP data stay as they are.
    User tags of removed numbers are reported, never silently re-pointed."""
    if int(doc.get("version") or 1) >= VERSION:
        return {}
    shots: dict[str, dict] = doc["shots"]
    gone = [k for k, s in shots.items() if s.get("origin") in ("window", "library")]
    res = {"removed_windows": 0, "removed_library": 0, "forgot_drops": len(doc.get("dropped") or {})}
    for k in gone:
        s = shots.pop(k)
        res["removed_" + ("windows" if s["origin"] == "window" else "library")] += 1
        for t in s.get("thumbs") or []:
            if Path(t).resolve().is_relative_to(Path(pdir).resolve()):
                Path(t).unlink(missing_ok=True)
    doc["dropped"] = {}
    used = {str(s.get("file")) for s in shots.values()}
    cdir = Path(pdir) / "cuts"
    if cdir.is_dir():
        for f in cdir.glob("*.mp4"):
            if str(f) not in used and str(f.resolve()) not in used:
                f.unlink()
    doc["version"] = VERSION
    log(f"migrated the shot index to v{VERSION}: {res}")
    return res


def build_pool(
    pdir: Path,
    harvest_doc: dict | None,
    src_dir: Path,
    clips_dir: Path,
    *,
    workers: int = 2,
    limit: int | None = None,
    analyse: Callable[[Candidate], Analysed] = analyse_candidate,
    probe: Callable[[Path], CL.ClipInfo | None] = CL.probe_clip,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Add every new moment / approved library clip to the catalogue (idempotent). Moments are never dropped:
    black / static / near-duplicate / unreadable become a `flag`. Returns counts; the index is saved every 50
    shots and at the end, so an interrupted run resumes where it stopped."""
    pdir = Path(pdir)
    tdir = pdir / "thumbs"
    doc = load_pool(pdir)
    mig = migrate(pdir, doc, log)
    doc["settings"] = {
        "window": WINDOW,
        "library_split": LIBRARY_SPLIT,
        "library_base": LIBRARY_BASE,
        "phash_dup": PHASH_DUP,
        "hist_dup": HIST_DUP,
        "black_mean": HV.BLACK_MEAN,
        "black_p99": HV.BLACK_P99,
        "static_motion": HV.STATIC_MOTION,
        "quality_scoring": "none",
        "drops": "none (catalogue: flags only; the picker approves)",
    }
    shots: dict[str, dict] = doc["shots"]
    approved = approved_names(clips_dir)
    for s in shots.values():  # approval can change after a build: refresh the informative flag + file
        if s.get("origin") == "moment":
            name = Path(str(s.get("key", "")).split("|")[0]).name
            now_kept = name in approved
            if now_kept != bool(s.get("user_kept")):
                s["user_kept"] = now_kept
                s["library_file"] = name if now_kept else None
    known = {s["key"] for s in shots.values() if s.get("flag") != "unreadable"}  # unreadable: retried
    infos: dict[str, CL.ClipInfo] = {}
    for f in CL.find_clip_files([Path(clips_dir)]) if Path(clips_dir).is_dir() else []:
        if f.name not in approved:
            continue
        info = probe(f)
        if info is not None:
            infos[f.name] = info
    hdoc = harvest_doc or {"moments": []}
    moment_names = {Path(m["moment_file"]).name for m in hdoc.get("moments") or []}
    if any(int(m["n"]) >= LIBRARY_BASE for m in hdoc.get("moments") or []):
        raise ShotsError("too_many_moments", f"moment numbers reach {LIBRARY_BASE} (the library range)", 1)
    cands = harvest_candidates(hdoc, src_dir, clips_dir, approved)
    cands += library_candidates(clips_dir, moment_names, infos)
    new = [c for c in cands if c.key not in known]
    already = len(cands) - len(new)
    if limit is not None:
        new = new[:limit]
    lib_ns = [int(k) for k in shots if int(k) >= LIBRARY_BASE]
    top_lib = max(lib_ns) if lib_ns else LIBRARY_BASE - 1
    counts = {"candidates": len(cands), "already": already, "added": 0}
    counts |= {"flag_black": 0, "flag_static": 0, "flag_near_dup": 0, "flag_unreadable": 0}
    log(f"shot catalogue {pdir}: {len(cands)} candidates, {len(new)} new, {len(shots)} shots already indexed")
    file_len: dict[str, float] = {}

    def length_of(file: str) -> float:
        if file not in file_len:
            info = probe(Path(file))
            file_len[file] = round(info.duration, 3) if info else 0.0
        return file_len[file]

    kept_list = [s for s in shots.values() if s.get("phash")]
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        results = ex.map(lambda c: (c, analyse(c)), new)
        for k, (c, an) in enumerate(results, 1):
            if c.moment_n is not None:
                n = c.moment_n  # a moment keeps its sheet / picker number
            else:
                n = top_lib = top_lib + 1  # library clips: LIBRARY_BASE and up
            rec: dict[str, Any] = {
                "n": n,
                "id": f"sh{n:04d}",
                "key": c.key,
                "origin": c.origin,
                "source": c.source,
                "start": c.start,
                "end": c.end,
                "duration": c.duration,
                "file": c.file,
                "file_in": c.file_in,
                "file_out": c.file_out,
                "precut": False,
                "width": c.width,
                "height": c.height,
                "user_kept": c.user_kept,
                "moment_n": c.moment_n,
                "scene": c.scene,
                "library_file": c.library_file,
                "flag": None,
                "added": _now(),
            }
            if an.drop == "unreadable" or not an.thumbs:
                ht = c.extra.get("harvest_thumb")
                ht_ok = bool(ht) and Path(str(ht)).is_file()
                rec.update(
                    flag="unreadable",
                    thumbs=[str(ht)] if ht_ok else [],
                    thumb=str(ht) if ht_ok else None,
                    file_duration=0.0,
                )
                counts["flag_unreadable"] += 1
                shots[str(n)] = rec
                continue
            mid = an.thumbs[1]
            ph, hist = phash(mid), hsv_hist(mid)
            if an.drop in ("black", "static"):
                rec["flag"] = an.drop
                counts[f"flag_{an.drop}"] += 1
            else:
                twin = next((s for s in kept_list if is_near_dup(ph, hist, s)), None)
                if twin is not None:
                    rec.update(flag="near_dup", dup_of=twin["n"])
                    counts["flag_near_dup"] += 1
            file, f_in, f_out = c.file, c.file_in, c.file_out
            if an.file and (an.file != c.file or an.seek != "input"):
                f_in = an.file_in
                f_out = round(f_in + (c.file_out - c.file_in), 3)
                file = an.file
                if an.seek == "output":  # fast seeking fails on this file: render from a small accurate cut
                    cut = pdir / "cuts" / f"sh{n:04d}.mp4"
                    if (cut.exists() and cut.stat().st_size > 1000) or precut_shot(
                        Path(an.file), an.file_in, f_out - f_in, cut
                    ):
                        file, f_in, f_out = str(cut), 0.0, round(f_out - f_in, 3)
                        rec["precut"] = True
            thumbs = []
            for j, im in enumerate(an.thumbs):
                tp = tdir / f"sh{n:04d}_{j}.jpg"
                _save_jpg(im, tp)
                thumbs.append(str(tp))
            rec.update(
                file=file,
                file_in=f_in,
                file_out=f_out,
                file_duration=length_of(file),
                thumb=thumbs[1],
                thumbs=thumbs,
                phash=ph,
                hist=hist,
                brightness=an.brightness,
                motion=an.motion,
            )
            shots[str(n)] = rec
            if rec["flag"] is None:
                kept_list.append(rec)
            counts["added"] += 1
            if k % 50 == 0:
                save_pool(pdir, doc)
                log(f"  {k}/{len(new)} analysed ({counts['added']} added)")
    doc["counts"] = totals(doc)
    path = save_pool(pdir, doc)
    log(
        f"done: +{counts['added']} shots ({len(shots)} total); flagged this run black "
        f"{counts['flag_black']}, "
        f"static {counts['flag_static']}, near-dup {counts['flag_near_dup']}, unreadable "
        f"{counts['flag_unreadable']} (flags are info only; the picker approves) -> {path}"
    )
    return {**counts, "migration": mig, "index": str(path), "totals": doc["counts"]}


def totals(doc: dict) -> dict[str, Any]:
    shots = list((doc.get("shots") or {}).values())
    return {
        "shots": len(shots),
        "moments": sum(1 for s in shots if s.get("origin") == "moment"),
        "library": sum(1 for s in shots if s.get("origin") == "library"),
        "approved_at_build": sum(1 for s in shots if s.get("user_kept")),
        "by_origin": _count(s["origin"] for s in shots),
        "sources": len({s["source"] for s in shots}),
        "flags": _count(str(s["flag"]) for s in shots if s.get("flag")),
    }


def _count(xs: Iterable[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for x in xs:
        out[x] = out.get(x, 0) + 1
    return dict(sorted(out.items()))


def _save_jpg(img: np.ndarray, path: Path) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(path, quality=85)

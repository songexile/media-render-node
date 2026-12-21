"""Clip library: `library clips scan` builds `<clips dir>/index.json`, `pick_opener` ranks opener windows.

Per clip (CPU only): sampled-frame CLIP zero-shot tags (person, neon, empty skyline, setting),
frame-difference motion (first 0.5 s and whole clip), and a list of candidate OPENER WINDOWS (start t, motion
in the first 0.5 s after t, person / neon / empty-skyline of the frame at t + 0.25). Manual overrides live in
`tags.yaml` (keyed by file name) or `<clip>.tags.yaml` next to the file and always win over the auto tags
(applied at read time, so editing a tag needs no rescan). Videos are never copied or modified.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image

from . import clips as CL
from .config import ConfigError, OpenerRules
from .discover.score import zero_shot_prob

INDEX_NAME = "index.json"
TAGS_NAME = "tags.yaml"
INDEX_VERSION = 1
SETTINGS = (
    "alley",
    "chungking_mansions",
    "pattaya_nightlife",
    "hong_kong_back_street",
    "gym",
    "nomad_travel",
    "traffic_street",
)
TAG_KEYS = ("has_person", "neon", "setting", "motion_first_0_5s", "energy", "opener_in", "avoid")
MOTION_REF = 0.04  # mean abs frame diff (0-1, 10 fps) that counts as "clearly moving" for ranking
NO_MOTION = 0.15  # normalised motion under this = static opener (penalised)
MAX_SCAN_SECONDS = 600.0  # analyse at most this much of one clip
MOTION_FPS = 10
WINDOW_LEN = 0.5
MAX_WINDOWS = 40
CLIP_FRAMES = 4  # sampled frames for the whole-clip tags (one inside the first 0.5 s)


def index_path(clips_dir: Path) -> Path:
    return Path(clips_dir) / INDEX_NAME


def load_index(clips_dir: Path) -> dict[str, dict]:
    """file name -> record. Missing / unreadable index = {} (callers fall back to the old behaviour)."""
    try:
        d = json.loads(index_path(clips_dir).read_text(encoding="utf-8"))
        return dict(d.get("clips") or {})
    except (OSError, ValueError, AttributeError):
        return {}


def save_index(clips_dir: Path, recs: dict[str, dict]) -> Path:
    p = index_path(clips_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps({"version": INDEX_VERSION, "clips": dict(sorted(recs.items()))}, indent=1) + "\n",
        encoding="utf-8",
    )
    return p


# ------------------------------------------------------------------ manual tags


def _clean_tags(name: str, raw: Any, src: str) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{src}: tags for {name} must be a mapping")
    out: dict[str, Any] = {}
    for k, v in raw.items():
        if k not in TAG_KEYS:
            print(
                f"WARNING: {src}: unknown tag {k!r} for {name} ignored (known: {', '.join(TAG_KEYS)})",
                file=sys.stderr,
            )
            continue
        try:
            if k in ("has_person", "avoid"):
                out[k] = bool(v)
            elif k in ("neon",):
                out[k] = float(v)  # true/false -> 1.0/0.0
            elif k == "setting":
                out[k] = str(v)
            else:
                out[k] = float(v)
        except (TypeError, ValueError):
            raise ConfigError(f"{src}: bad value for {k} on {name}: {v!r}") from None
    if "neon" in out:
        out["neon"] = min(1.0, max(0.0, out["neon"]))
    return out


def _read_yaml(p: Path) -> Any:
    try:
        return yaml.safe_load(p.read_text(encoding="utf-8"))
    except OSError:
        return None
    except yaml.YAMLError as e:
        raise ConfigError(f"cannot parse {p}: {e}") from None


def load_tags(clips_dir: Path) -> dict[str, dict[str, Any]]:
    """file name -> manual overrides from `tags.yaml`, then `<clip>.tags.yaml` sidecars (these win)."""
    d = Path(clips_dir)
    tags: dict[str, dict[str, Any]] = {}
    central = _read_yaml(d / TAGS_NAME) if (d / TAGS_NAME).is_file() else None
    if central is not None:
        if not isinstance(central, dict):
            raise ConfigError(f"{d / TAGS_NAME} must map clip file names to tags")
        for name, raw in central.items():
            tags[str(name)] = _clean_tags(str(name), raw, str(d / TAGS_NAME))
    if d.is_dir():
        for side in sorted(d.glob("*.tags.yaml")):
            name = side.name[: -len(".tags.yaml")]
            tags.setdefault(name, {}).update(_clean_tags(name, _read_yaml(side), str(side)))
    return tags


def effective(rec: dict, tags: dict[str, Any] | None) -> dict:
    """Index record with the manual overrides applied on top (`_tagged` lists the overridden keys)."""
    out = dict(rec)
    t = tags or {}
    for k in ("has_person", "neon", "setting", "motion_first_0_5s", "energy"):
        if k in t:
            out[k] = t[k]
    for k in ("opener_in", "avoid"):
        if k in t:
            out[k] = t[k]
    out["_tagged"] = sorted(t)
    return out


# ------------------------------------------------------------------ analysis


def motion_curve(path: Path, duration: float) -> np.ndarray:
    """Mean abs difference (0-1) of consecutive 10 fps 64x64 gray frames; d[k] is at t = (k+1)/10."""
    n = min(duration, MAX_SCAN_SECONDS)
    r = subprocess.run(
        [CL._ffmpeg(), "-v", "error", "-t", f"{n:.3f}", "-i", str(path)]
        + ["-vf", f"fps={MOTION_FPS},scale=64:64,format=gray", "-f", "rawvideo", "-"],
        capture_output=True,
        timeout=900,
    )
    raw = np.frombuffer(r.stdout, np.uint8)
    f = raw[: len(raw) // 4096 * 4096].reshape(-1, 64, 64).astype(np.float32)
    if len(f) < 2:
        return np.zeros(0, np.float32)
    return (np.abs(np.diff(f, axis=0)).mean(axis=(1, 2)) / 255.0).astype(np.float32)


def window_motion(curve: np.ndarray, t: float, length: float = WINDOW_LEN) -> float:
    """Mean frame difference over [t, t + length]."""
    if len(curve) == 0:
        return 0.0
    a = int(round(t * MOTION_FPS))
    b = max(a + 1, int(round((t + length) * MOTION_FPS)))
    seg = curve[a:b]
    return float(seg.mean()) if len(seg) else 0.0


def neon_heuristic(img: Image.Image) -> float:
    """0-1: share of bright saturated pixels, weighted up when the frame is mostly dark (night neon)."""
    hsv = np.asarray(img.convert("RGB").resize((64, 64)).convert("HSV"), np.float32) / 255.0
    s, v = hsv[..., 1], hsv[..., 2]
    glow = float(((s > 0.55) & (v > 0.55)).mean())
    dark = float((v < 0.35).mean())
    return round(min(1.0, glow * 6.0) * (0.5 + 0.5 * min(1.0, dark * 2.0)), 4)


def extract_frame(path: Path, t: float, out: Path) -> bool:
    r = subprocess.run(
        [CL._ffmpeg(), "-v", "error", "-y", "-ss", f"{max(0.0, t):.3f}", "-i", str(path)]
        + ["-frames:v", "1", "-vf", "scale=-2:224", str(out)],
        capture_output=True,
        timeout=120,
    )
    return r.returncode == 0 and out.exists()


def window_starts(duration: float) -> list[float]:
    """Candidate opener in-points: 0, then every >= 2 s (at most MAX_WINDOWS), leaving >= 1 s of footage."""
    d = min(duration, MAX_SCAN_SECONDS)
    last = max(0.0, d - 1.0)
    step = max(2.0, last / MAX_WINDOWS)
    ts = [0.0]
    t = step
    while t <= last and len(ts) < MAX_WINDOWS:
        ts.append(round(t, 2))
        t += step
    return ts


class Prompts:
    """CLIP text embeddings for the clip tags (computed once per scan)."""

    def __init__(self, embedder, scoring: dict):
        zs = scoring.get("zero_shot", {})
        self.groups: dict[str, tuple[np.ndarray, int]] = {}
        for g in ("people", "neon", "empty_skyline"):
            if g in zs:
                pos, neg = list(zs[g]["positive"]), list(zs[g]["negative"])
                self.groups[g] = (embedder.embed_texts(pos + neg), len(pos))
        sets = (scoring.get("clips") or {}).get("settings") or {}
        self.setting_names = [s for s in sets if sets[s]]
        texts: list[str] = []
        self.setting_slices: list[tuple[int, int]] = []
        for s in self.setting_names:
            self.setting_slices.append((len(texts), len(texts) + len(sets[s])))
            texts += list(sets[s])
        self.setting_emb = embedder.embed_texts(texts) if texts else None

    def group(self, emb: np.ndarray, g: str) -> np.ndarray:
        if g not in self.groups:
            return np.zeros(len(emb))
        t, n = self.groups[g]
        return zero_shot_prob(emb, t, n)

    def settings(self, emb: np.ndarray, temp: float = 100.0) -> np.ndarray:
        """(frames, settings) probabilities: softmax over every setting prompt, summed per setting."""
        if self.setting_emb is None:
            return np.zeros((len(emb), 0))
        lg = emb @ self.setting_emb.T * temp
        lg -= lg.max(axis=1, keepdims=True)
        e = np.exp(lg)
        e /= e.sum(axis=1, keepdims=True)
        return np.stack([e[:, a:b].sum(axis=1) for a, b in self.setting_slices], axis=1)


def analyse_clip(info: CL.ClipInfo, embedder, prompts: Prompts) -> dict:
    """The index record of one clip."""
    path = info.path
    curve = motion_curve(path, info.duration)
    starts = [t for t in window_starts(info.duration)]
    clip_ts = sorted({0.25, *(round(info.duration * f, 2) for f in (0.3, 0.6, 0.9))})[:CLIP_FRAMES]
    clip_ts = [min(t, max(0.0, info.duration - 0.1)) for t in clip_ts]
    win_ts = [min(t + 0.25, max(0.0, info.duration - 0.1)) for t in starts]
    with tempfile.TemporaryDirectory(prefix="clipscan-") as tmp:
        files: list[Path] = []
        for k, t in enumerate(clip_ts + win_ts):
            f = Path(tmp) / f"f{k}.jpg"
            extract_frame(path, t, f)
            files.append(f)
        ok = [f.exists() for f in files]
        imgs = [Image.open(f).convert("RGB") if f.exists() else None for f in files]
        existing = [f for f, o in zip(files, ok, strict=True) if o]
        emb = embedder.embed_images(existing) if existing else np.zeros((0, 1), np.float32)
    rows = iter(range(len(existing)))
    idx = [next(rows) if o else -1 for o in ok]
    n_clip = len(clip_ts)

    def pick(group: str, ks: list[int]) -> np.ndarray:
        sel = [idx[k] for k in ks if idx[k] >= 0]
        return prompts.group(emb[sel], group) if sel else np.zeros(0)

    clip_ks = list(range(n_clip))
    person = pick("people", clip_ks)
    sky = pick("empty_skyline", clip_ks)
    neon_p = pick("neon", clip_ks)
    heur = [neon_heuristic(im) for k in clip_ks if (im := imgs[k]) is not None]
    sel = [idx[k] for k in clip_ks if idx[k] >= 0]
    sett = prompts.settings(emb[sel]).mean(axis=0) if sel else np.zeros(0)
    person_prob = float(person.mean()) if len(person) else 0.0
    neon_prob = float(neon_p.mean()) if len(neon_p) else 0.0
    neon_h = float(np.mean(heur)) if heur else 0.0
    neon_level = 0.5 * (neon_prob + neon_h) if prompts.groups.get("neon") else neon_h
    wins = []
    for j, t in enumerate(starts):
        k = n_clip + j
        if idx[k] >= 0:
            e = emb[[idx[k]]]
            wp, ws, wn = (float(prompts.group(e, g)[0]) for g in ("people", "empty_skyline", "neon"))
        else:
            wp = ws = wn = 0.0
        img_k = imgs[k]
        wh = neon_heuristic(img_k) if img_k is not None else 0.0
        wl = 0.5 * (wn + wh) if prompts.groups.get("neon") else wh
        wins.append(
            {
                "t": t,
                "motion": round(window_motion(curve, t), 5),
                "person": round(wp, 4),
                "neon": round(wl, 4),
                "empty_skyline": round(ws, 4),
            }
        )
    st = path.stat()
    setting = prompts.setting_names[int(np.argmax(sett))] if len(sett) else ""
    return {
        "file": path.name,
        "duration": round(info.duration, 3),
        "width": info.width,
        "height": info.height,
        "size": st.st_size,
        "mtime": int(st.st_mtime),
        "frames_sampled": int(sum(o for o in ok)),
        "has_person": person_prob >= 0.5,
        "person_prob": round(person_prob, 4),
        "motion_first_0_5s": round(window_motion(curve, 0.0), 5),
        "energy": round(float(curve.mean()) if len(curve) else 0.0, 5),
        "neon": round(neon_level, 4),
        "neon_prob": round(neon_prob, 4),
        "neon_heuristic": round(neon_h, 4),
        "empty_skyline": round(float(sky.mean()) if len(sky) else 0.0, 4),
        "setting": setting,
        "setting_probs": {n: round(float(p), 4) for n, p in zip(prompts.setting_names, sett, strict=False)},
        "windows": wins,
    }


def unchanged(rec: dict | None, path: Path) -> bool:
    if not rec:
        return False
    st = path.stat()
    return rec.get("size") == st.st_size and rec.get("mtime") == int(st.st_mtime)


def scan(
    clips_dir: Path,
    embedder,
    scoring: dict,
    force: bool = False,
    log: Callable[[str], None] = print,
) -> dict:
    """Index every clip in `clips_dir` (non-recursive). Unchanged files (size + mtime) are skipped unless
    `force`; records of files that no longer exist are dropped. Returns counts + the index path."""
    d = Path(clips_dir)
    files = CL.find_clip_files([d])
    res: dict[str, Any] = {
        "dir": str(d),
        "found": len(files),
        "scanned": 0,
        "skipped": 0,
        "unreadable": [],
        "removed": [],
        "index": None,
    }
    if not files:
        return res
    old = load_index(d)
    recs: dict[str, dict] = {}
    prompts: Prompts | None = None
    for f in files:
        if not force and unchanged(old.get(f.name), f):
            recs[f.name] = old[f.name]
            res["skipped"] += 1
            continue
        info = CL.probe_clip(f)
        if info is None:
            log(f"WARNING: skipping unreadable clip {f}")
            res["unreadable"].append(f.name)
            continue
        if prompts is None:
            prompts = Prompts(embedder, scoring)
        log(f"scanning {f.name} ({info.duration:.1f}s)")
        recs[f.name] = analyse_clip(info, embedder, prompts)
        res["scanned"] += 1
    res["removed"] = sorted(set(old) - set(recs) - set(res["unreadable"]))
    res["index"] = str(save_index(d, recs))
    return res


def scan_files(
    clips_dir: Path,
    files: Sequence[Path],
    embedder,
    scoring: dict,
    force: bool = False,
    log: Callable[[str], None] = print,
) -> dict:
    """Index only `files` (already in `clips_dir`), keeping every other record of the index untouched
    (nothing is removed or rescanned). Used by `clips grab` so one new clip never triggers a folder scan."""
    d = Path(clips_dir)
    recs = load_index(d)
    res: dict[str, Any] = {"dir": str(d), "scanned": 0, "skipped": 0, "unreadable": [], "index": None}
    prompts: Prompts | None = None
    for f in files:
        if not force and unchanged(recs.get(f.name), f):
            res["skipped"] += 1
            continue
        info = CL.probe_clip(f)
        if info is None:
            log(f"WARNING: unreadable clip {f}")
            res["unreadable"].append(f.name)
            continue
        if prompts is None:
            prompts = Prompts(embedder, scoring)
        log(f"scanning {f.name} ({info.duration:.1f}s)")
        recs[f.name] = analyse_clip(info, embedder, prompts)
        res["scanned"] += 1
    res["index"] = str(save_index(d, recs))
    return res


# ------------------------------------------------------------------ opener ranking


def window_score(w: dict, rec: dict, rules: OpenerRules | None = None) -> float:
    """Higher = a better first frame under the style's opener rules (rank - penalise weights over the signals
    people, neon, motion, static, empty_skyline, `setting:<name>`; unknown signals count 0). No rules = 0 for
    every window (no taste opinion). Manual tags (`rec` is an `effective` record) replace the auto values."""
    if not rules:
        return 0.0
    tagged = set(rec.get("_tagged", ()))
    person = float(rec["has_person"]) if "has_person" in tagged else float(w.get("person", 0.0))
    neon = float(rec["neon"]) if "neon" in tagged else float(w.get("neon", 0.0))
    motion = float(w.get("motion", 0.0))
    if "motion_first_0_5s" in tagged and float(w.get("t", 0.0)) == 0.0:
        motion = float(rec["motion_first_0_5s"])
    m = min(1.0, motion / MOTION_REF)
    signals = {
        "people": person,
        "neon": neon,
        "motion": m,
        "empty_skyline": float(w.get("empty_skyline", 0.0)),
        "static": 1.0 if m < NO_MOTION else 0.0,
    }
    probs = rec.get("setting_probs") or {}
    score = 0.0
    for name, wt in rules.weights().items():
        if name.startswith("setting:"):
            want = name.split(":", 1)[1]
            p = (
                (1.0 if rec.get("setting") == want else 0.0)
                if "setting" in tagged
                else float(probs.get(want, 0))
            )
            score += wt * p
        else:
            score += wt * signals.get(name, 0.0)
    return round(score, 5)


def rank_windows(
    clips: Sequence[CL.ClipInfo],
    need: float,
    indexes: dict[Path, dict[str, dict]] | None = None,
    rules: OpenerRules | None = None,
) -> list[tuple[float, Path, float]]:
    """(score, clip path, in-point) best first, over indexed windows that leave `need` s of footage.
    A tag `opener_in: SEC` pins that clip + in-point to the top (explicit pick); `avoid: true` drops it."""
    out: list[tuple[float, Path, float]] = []
    cache: dict[Path, tuple[dict[str, dict], dict[str, dict]]] = {}
    for c in clips:
        d = c.path.parent
        if d not in cache:
            idx = (indexes or {}).get(d)
            cache[d] = (idx if idx is not None else load_index(d), load_tags(d))
        idx, tags = cache[d]
        raw = idx.get(c.path.name)
        t = tags.get(c.path.name, {})
        if t.get("avoid"):
            continue
        if "opener_in" in t:
            out.append((1e9, c.path, round(max(0.0, min(float(t["opener_in"]), c.duration - 0.05)), 3)))
            continue
        if not raw:
            continue
        rec = effective(raw, t)
        for w in raw.get("windows", []):
            if float(w["t"]) + need <= c.duration + 0.05 or float(w["t"]) == 0.0:
                out.append((window_score(w, rec, rules), c.path, float(w["t"])))
    out.sort(key=lambda r: (-r[0], r[1].name, r[2]))
    return out


def pick_opener(
    clips: Sequence[CL.ClipInfo], need: float, rules: OpenerRules | None = None
) -> tuple[Path, float] | None:
    """Top-ranked opener window (clip path, in-point) from the index, or None when there is no index data
    for these clips (the caller then keeps the old behaviour: in-point 0)."""
    ranked = rank_windows(clips, need, rules=rules)
    return (ranked[0][1], ranked[0][2]) if ranked else None

"""vibes: the closed tag vocabulary of the shot pool, CPU CLIP auto-tagging, and the user's corrections.

Vocabulary: `vibes:` in config/themes.yaml (13 on 2026-12-03: night_drive, jdm, street_racing, boy_racer, gym,
travel, club, city_lonely, nature, nostalgia_2012, night_city, hustler_tech, cold_east). Old theme keys still
work as aliases where they mean the same thing (gym_aesthetic -> gym, nomad_travel -> travel). Anything not in
the vocabulary is refused (nothing applied).

Auto tags (`shots tag`, CPU, one process, CLIP batch 2):
  clip      the 3 thumbnails of a shot are embedded once (cached in the index as `clip_probs`); per frame a
            softmax (temperature 100) over EVERY vibe prompt plus the `vibe_other_prompts` sink, summed per
            vibe, averaged over the 3 frames. Mass on "other" (title cards, talking heads, black) is not a
            vibe.
  hint      + HINT_BONUS when a vibe's `hints` word appears in the SOURCE file name ("Touge" -> jdm, "Nana
            Plaza" -> club). A hint only adds; it never tags a shot on its own unless CLIP agrees a little
            (conf = clip + hint must still pass the threshold).
  light     vibes marked `night: true` get +NIGHT_BONUS on dark footage (mean luma < DARK) and -NIGHT_BONUS on
            bright daylight (> BRIGHT).
  conf = clip + hint + light, clipped to 0-1. The top MAX_AUTO vibes with conf >= THRESHOLD are the shot's
  auto
  tags; a shot with none is `untagged`. Re-runs reuse `clip_probs` (no CLIP) unless --force; the threshold
  can be
  changed without re-embedding.
User tags (`media/shots/tags.json`, written by the picker Tags view and `tg msg tag ...`): per shot and vibe
{"op": "add" | "remove", "source": "user", "at": ...}. They ALWAYS win: an added vibe is on the shot (conf
1.0, source user), a removed one is off, whatever CLIP says. Auto tagging never writes tags.json, so a re-run
can never overwrite a user tag.
"""

from __future__ import annotations

import datetime as _dt
import json
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import shots as SH

TAGS_NAME = "tags.json"
UNTAGGED = "untagged"
MAX_AUTO = 3
THRESHOLD = 0.22
HINT_BONUS = 0.2
NIGHT_BONUS = 0.05
DARK, BRIGHT = 60.0, 115.0  # mean luma 0-255 of the shot's 10 fps frames
TEMP = 100.0
OTHER = "_other"


class TagError(Exception):
    """Bad tag command: unknown vibe / shot number. Nothing was applied. exit_code 2."""

    def __init__(self, message: str, exit_code: int = 2):
        super().__init__(message)
        self.message, self.exit_code = message, exit_code


@dataclass(frozen=True)
class Vibe:
    name: str
    prompts: tuple[str, ...]
    hints: tuple[str, ...] = ()
    images: tuple[str, ...] = ()  # library image themes used as still filler
    night: bool = False
    aliases: tuple[str, ...] = ()


def load_vocab(config_dir: Path) -> dict[str, Vibe]:
    from .paths import load_yaml

    doc = load_yaml(Path(config_dir) / "themes.yaml")
    raw = doc.get("vibes") or {}
    out: dict[str, Vibe] = {}
    for name, v in raw.items():
        v = v or {}
        out[str(name)] = Vibe(
            str(name),
            tuple(str(p) for p in v.get("prompts") or ()),
            tuple(str(h).lower() for h in v.get("hints") or ()),
            tuple(str(t) for t in v.get("images") or ()),
            bool(v.get("night")),
            tuple(str(a).lower() for a in v.get("aliases") or ()),
        )
    return out


def other_prompts(config_dir: Path) -> list[str]:
    from .paths import load_yaml

    return [str(p) for p in load_yaml(Path(config_dir) / "themes.yaml").get("vibe_other_prompts") or ()]


def norm_word(word: str) -> str:
    return re.sub(r"[\s\-]+", "_", word.strip().lower().lstrip("#")).strip("_.,;:!")


def resolve(word: str, vocab: Mapping[str, Vibe]) -> str | None:
    """A typed vibe (any case, '#', '-' or ' ' for '_', or an alias) -> its vocabulary name, else None."""
    w = norm_word(word)
    if w in vocab:
        return w
    for v in vocab.values():
        if w in {norm_word(a) for a in v.aliases}:
            return v.name
    return None


def hint_vibes(source: str, vocab: Mapping[str, Vibe]) -> set[str]:
    """Vibes whose hint words occur in the source file name (word boundaries; CJK hints by substring)."""
    name = re.sub(r"\[[^\]]*\]", " ", Path(source).stem.lower())  # drop the [youtube id]
    name = re.sub(r"[_.\-]+", " ", name)
    out: set[str] = set()
    for v in vocab.values():
        for h in v.hints:
            if not h.isascii():
                hit = h in name
            else:
                hit = re.search(rf"(?<![a-z0-9]){re.escape(h)}(?![a-z0-9])", name) is not None
            if hit:
                out.add(v.name)
                break
    return out


# ------------------------------------------------------------------ CLIP


class TextBank:
    """Every vibe prompt + the other-sink prompts embedded once."""

    def __init__(self, embedder, vocab: Mapping[str, Vibe], others: Sequence[str]):
        texts: list[str] = []
        self.slices: dict[str, tuple[int, int]] = {}
        for name, v in vocab.items():
            if v.prompts:
                self.slices[name] = (len(texts), len(texts) + len(v.prompts))
                texts += list(v.prompts)
        if others:
            self.slices[OTHER] = (len(texts), len(texts) + len(others))
            texts += list(others)
        self.emb = embedder.embed_texts(texts) if texts else np.zeros((0, 512), np.float32)

    def probs(self, img_emb: np.ndarray) -> dict[str, float]:
        """Mean over the frames of the per-vibe softmax mass (other-sink included, then left out)."""
        if len(img_emb) == 0 or len(self.emb) == 0:
            return {}
        lg = img_emb @ self.emb.T * TEMP
        lg -= lg.max(axis=1, keepdims=True)
        e = np.exp(lg)
        e /= e.sum(axis=1, keepdims=True)
        m = e.mean(axis=0)
        return {k: round(float(m[a:b].sum()), 4) for k, (a, b) in self.slices.items()}


def score(shot: Mapping[str, Any], probs: Mapping[str, float], vocab: Mapping[str, Vibe]) -> dict[str, float]:
    """conf per vibe = CLIP mass + source-name hint bonus + light bonus (see module doc), 0-1."""
    hints = hint_vibes(str(shot.get("source", "")), vocab)
    lum = float(shot.get("brightness", 100.0))
    out: dict[str, float] = {}
    for name, v in vocab.items():
        c = float(probs.get(name, 0.0))
        if name in hints:
            c += HINT_BONUS
        if v.night:
            c += NIGHT_BONUS if lum < DARK else (-NIGHT_BONUS if lum > BRIGHT else 0.0)
        out[name] = round(min(1.0, max(0.0, c)), 4)
    return out


def pick_auto(scores: Mapping[str, float], threshold: float = THRESHOLD, k: int = MAX_AUTO) -> list[dict]:
    top = sorted(((c, v) for v, c in scores.items() if c >= threshold), key=lambda x: (-x[0], x[1]))[:k]
    return [{"vibe": v, "conf": c, "source": "auto"} for c, v in top]


def auto_tag(
    pdir: Path,
    embedder_factory: Callable[[], Any],
    vocab: Mapping[str, Vibe],
    others: Sequence[str],
    *,
    force: bool = False,
    threshold: float = THRESHOLD,
    limit: int | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Tag every shot (only shots without cached `clip_probs` load CLIP; `force` re-embeds all). Writes only
    the index (`clip_probs`, `scores`, `auto_tags`); the user's tags.json is never touched."""
    doc = SH.load_pool(pdir)
    shots = SH.shots_list(doc)
    todo = [s for s in shots if force or "clip_probs" not in s]
    if limit is not None:
        todo = todo[:limit]
    bank: TextBank | None = None
    emb_calls = 0
    for k, s in enumerate(todo, 1):
        if bank is None:
            emb = embedder_factory()
            bank = TextBank(emb, vocab, others)
        thumbs = [t for t in s.get("thumbs") or [] if Path(t).is_file()]
        if not thumbs:
            s["clip_probs"] = {}
            continue
        e, _ok = emb.embed_paths(thumbs)
        emb_calls += 1
        s["clip_probs"] = bank.probs(e)
        if k % 50 == 0:
            _retag(shots, vocab, threshold)
            SH.save_pool(pdir, doc)
            log(f"  tagged {k}/{len(todo)}")
    _retag(shots, vocab, threshold)
    doc["tagging"] = {
        "threshold": threshold,
        "max_auto": MAX_AUTO,
        "hint_bonus": HINT_BONUS,
        "night_bonus": NIGHT_BONUS,
        "vocab": sorted(vocab),
        "at": _now(),
    }
    path = SH.save_pool(pdir, doc)
    counts = auto_counts(shots)
    log(f"tagged: {len(todo)} embedded, {len(shots)} shots re-scored -> {path}")
    return {"embedded": len(todo), "shots": len(shots), "auto_counts": counts, "index": str(path)}


def _retag(shots: Iterable[dict], vocab: Mapping[str, Vibe], threshold: float) -> None:
    for s in shots:
        if "clip_probs" not in s:
            continue
        sc = score(s, s["clip_probs"], vocab)
        s["scores"] = sc
        s["auto_tags"] = pick_auto(sc, threshold)


def auto_counts(shots: Iterable[dict]) -> dict[str, int]:
    out: dict[str, int] = {}
    for s in shots:
        tags = s.get("auto_tags") or []
        for t in tags:
            out[t["vibe"]] = out.get(t["vibe"], 0) + 1
        if not tags:
            out[UNTAGGED] = out.get(UNTAGGED, 0) + 1
    return dict(sorted(out.items(), key=lambda x: (-x[1], x[0])))


def _now() -> str:
    return _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


# ------------------------------------------------------------------ user tags (always win)


def tags_path(pdir: Path) -> Path:
    return Path(pdir) / TAGS_NAME


def load_user(pdir: Path) -> dict[str, dict[str, dict]]:
    p = tags_path(pdir)
    if not p.is_file():
        return {}
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {str(k): dict(v) for k, v in (doc.get("shots") or {}).items()}


def effective(shot: Mapping[str, Any], user: Mapping[str, dict] | None) -> list[dict]:
    """The shot's tags: auto tags, minus the vibes the user removed, plus the ones they added (conf 1.0,
    source user). User tags first, then auto by confidence. [] = untagged."""
    user = user or {}
    out = {
        t["vibe"]: dict(t)
        for t in shot.get("auto_tags") or []
        if user.get(t["vibe"], {}).get("op") != "remove"
    }
    for vibe, u in user.items():
        if u.get("op") == "add":
            out[vibe] = {"vibe": vibe, "conf": 1.0, "source": "user"}
    return sorted(out.values(), key=lambda t: (t["source"] != "user", -float(t["conf"]), t["vibe"]))


def all_effective(doc: dict, user: Mapping[str, dict] | None = None) -> dict[str, list[dict]]:
    user = user or {}
    return {k: effective(s, user.get(k)) for k, s in (doc.get("shots") or {}).items()}


def counts(doc: dict, user: Mapping[str, dict] | None = None) -> dict[str, int]:
    out: dict[str, int] = {}
    for tags in all_effective(doc, user).values():
        for t in tags:
            out[t["vibe"]] = out.get(t["vibe"], 0) + 1
        if not tags:
            out[UNTAGGED] = out.get(UNTAGGED, 0) + 1
    return dict(sorted(out.items(), key=lambda x: (-x[1], x[0])))


def review_counts(doc: dict, user: Mapping[str, dict] | None, reviewed: set[int]) -> dict[str, Any]:
    """Per vibe: moments not yet approved in the picker (`unreviewed`) and approved ones. Library clips
    (9001+)
    are approved by definition and only count under `approved`."""
    un: dict[str, int] = {}
    ap: dict[str, int] = {}
    n_m = n_ap = 0
    for k, tags in all_effective(doc, user).items():
        s = doc["shots"][k]
        is_moment = s.get("origin") == "moment"
        done = (not is_moment) or int(s["n"]) in reviewed
        n_m += int(is_moment)
        n_ap += int(is_moment and done)
        tgt = ap if done else un
        for v in [t["vibe"] for t in tags] or [UNTAGGED]:
            tgt[v] = tgt.get(v, 0) + 1
    order = sorted(set(un) | set(ap), key=lambda v: (-(un.get(v, 0) + ap.get(v, 0)), v))
    return {
        "moments": n_m,
        "approved_moments": n_ap,
        "unreviewed_moments": n_m - n_ap,
        "unreviewed": {v: un.get(v, 0) for v in order},
        "approved": {v: ap.get(v, 0) for v in order},
    }


def check(doc: dict, numbers: Sequence[int], words: Sequence[str], vocab: Mapping[str, Vibe]) -> list[str]:
    """Validate a user tag command; returns the resolved vibes or raises TagError (nothing applied)."""
    if not numbers:
        raise TagError("no shot numbers given. Nothing applied.")
    if not words:
        raise TagError(f"no vibe given; known vibes: {', '.join(vocab)}. Nothing applied.")
    vibes: list[str] = []
    bad = []
    for w in words:
        r = resolve(w, vocab)
        if r is None:
            bad.append(w)
        elif r not in vibes:
            vibes.append(r)
    if bad:
        raise TagError(
            f"unknown vibe {', '.join(repr(b) for b in bad)}; known vibes: {', '.join(vocab)}. Nothing "
            "applied."
        )
    shots = doc.get("shots") or {}
    missing = [n for n in numbers if str(n) not in shots]
    if missing:
        ms = [int(k) for k, s in shots.items() if s.get("origin") == "moment"]
        lib = sorted(int(k) for k, s in shots.items() if s.get("origin") == "library")
        rng = f"picker moments {min(ms)}-{max(ms)}" if ms else "no moments"
        if lib:
            rng += f", library clips {lib[0]}-{lib[-1]}"
        raise TagError(
            f"no moment {', '.join(f'#{n}' for n in missing)} in the catalogue ({rng}). Nothing applied."
        )
    return vibes


def apply_user(
    pdir: Path,
    numbers: Sequence[int],
    words: Sequence[str],
    op: str,
    vocab: Mapping[str, Vibe],
    *,
    dry_run: bool = False,
    doc: dict | None = None,
) -> dict[str, Any]:
    """add / remove vibes on shots as the USER (source user). All-or-nothing: any unknown vibe or number
    raises TagError before anything is written. tags.json is rewritten atomically under a file lock."""
    if op not in ("add", "remove"):
        raise TagError(f"bad op {op!r}")
    doc = doc if doc is not None else SH.load_pool(pdir)
    vibes = check(doc, numbers, words, vocab)
    nums = sorted(dict.fromkeys(int(n) for n in numbers))
    if dry_run:
        return {"dry_run": True, "op": op, "numbers": nums, "vibes": vibes, "applied": False}
    p = tags_path(pdir)
    with SH.file_lock(p):
        user = load_user(pdir)
        at = _now()
        for n in nums:
            ent = user.setdefault(str(n), {})
            for v in vibes:
                ent[v] = {"op": op, "source": "user", "at": at}
        SH.atomic_write_json(p, {"version": 1, "updated": at, "shots": user})
    eff = {n: effective(doc["shots"][str(n)], user.get(str(n))) for n in nums}
    return {"op": op, "numbers": nums, "vibes": vibes, "applied": True, "effective": eff}


def label(tags: Sequence[Mapping[str, Any]]) -> str:
    if not tags:
        return UNTAGGED
    return ", ".join(
        f"{t['vibe']} ({'you' if t['source'] == 'user' else f'{float(t["conf"]):.2f}'})" for t in tags
    )


def describe(shot: Mapping[str, Any], tags: Sequence[Mapping[str, Any]]) -> str:
    """One line for Telegram: '#12 Bangkok Night Impressions 0:12.9-0:15.9 (your keep): night_city (0.41)'."""
    src = re.sub(r"\s*\[[^\]]*\]", "", Path(str(shot.get("source", ""))).stem)[:40]
    a, b = float(shot.get("start", 0)), float(shot.get("end", 0))
    kept = " (approved)" if shot.get("user_kept") else ""
    return f"#{shot['n']} {src} {_mmss(a)}-{_mmss(b)}{kept}: {label(tags)}"


def _mmss(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:04.1f}"


def shots_for(doc: dict, user: Mapping[str, dict], vibe: str) -> list[tuple[dict, float, str]]:
    """(shot, conf, source) of every shot whose effective tags include `vibe`."""
    out = []
    for k, s in (doc.get("shots") or {}).items():
        for t in effective(s, user.get(k)):
            if t["vibe"] == vibe:
                out.append((s, float(t["conf"]), str(t["source"])))
    return sorted(out, key=lambda x: int(x[0]["n"]))

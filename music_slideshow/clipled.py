"""clip-led renders (MC-32): the user's APPROVED footage is the PRIMARY material, stills are filler.

APPROVAL GATE (invariant, tested): a render only ever uses footage the user approved in the clips picker, i.e.
clips listed in media/clips/index.json that exist in media/clips (`shots.approved_names`). The tagged shot
catalogue (media/shots) also holds hundreds of UNREVIEWED harvest moments; `Footage` filters them out at load
time, and every planned shot renders from its media/clips copy. Nothing here can approve anything.

Planner (`plan_material` + `build_plan`), used by `themes` and by `variants --clip-led`:
* Material for a theme = approved clips whose EFFECTIVE vibe tags (auto + the user's corrections, user wins)
  include that vibe (`variants --clip-led`: any vibe that is the variant's theme or lists it under `images`).
* Draw: a seeded weighted draw WITHOUT replacement (no clip twice in one reel). Weight = tag confidence
  x USER_TAG_WEIGHT when the user tagged the vibe himself (USER_KEPT_WEIGHT is harmless now: every drawable
  clip is approved). Shot 1 is footage whenever there is any footage.
* FILLER RULE: stills are used only when the theme has FEWER distinct approved tagged clips than the reel has
  cuts. Then every matching clip is used once and the missing (cuts - clips) slots are approved library stills
  of the vibe's `images` themes, spread evenly through the reel (never shot 1). No approved footage at all
  = an
  all-stills reel. The record says how many clips vs stills each reel used (`clips_ratio` = footage cuts /
  cuts).
* BATCH REUSE (MC-33): in one `themes` batch a letter takes approved clips that no earlier letter used first;
  clips of earlier letters come back only when its fresh ones run out (then stills, as above), so A-D differ.
  The record lists them in `reused_from_earlier_letters`.
* Order: no two neighbouring cuts from the same source video when another order exists, and (loop) the last
  shot is not from the first shot's source, so the replay cut is a real cut.
* Look (enforced, not configurable here): cut on the beat grid (beat / half / double), FIRST shot exactly one
  grid unit (one beat on `beat`), stretch fit, motion none (no Ken Burns / zoom / shake / push-in), no
  captions, no hook text, no grade, loop on (whole bars). Footage is muted (the song is the only audio).
  In-point = the middle of the clip (harvest moments are already their scene's liveliest 1-3 s).
"""

from __future__ import annotations

import datetime as _dt
import functools
import hashlib
import json
import re
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import render as R
from . import shots as SH
from . import vibes as VB
from .audio import beats as B

USER_KEPT_WEIGHT = 3.0
USER_TAG_WEIGHT = 1.5
MIN_THEME_SHOTS = (
    12  # a vibe with fewer distinct tagged shots is "under-supplied" (auto never picks it first)
)
CUT_MODES = ("beat", "half", "double")
LETTERS = "ABCDEFGH"
STYLE = "clip_led"


class ClipLedError(ValueError):
    """Bad input (unknown vibe, nothing to render ...). exit 2."""


# ------------------------------------------------------------------ ids + records


def song_id(song: Path) -> str:
    """Stable song id = the audio file stem, lower-case, [a-z0-9_] (demo_song.mp3 -> demo_song). The same
    stem always gives the same id; `song_hash` (content) tells two edits of one song apart."""
    return re.sub(r"[^a-z0-9]+", "_", Path(song).stem.lower()).strip("_") or "song"


def song_hash(song: Path) -> str:
    h = hashlib.sha1()
    with open(song, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def _now() -> _dt.datetime:
    return _dt.datetime.now(_dt.UTC)


def _iso(t: _dt.datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


# ------------------------------------------------------------------ material


@dataclass
class Pick:
    kind: str  # shot | image
    shot: dict | None = None
    image_id: str | None = None
    image: Path | None = None
    conf: float = 0.0
    tag_source: str = ""
    seg_in: float | None = (
        None  # MC-34: in-point of an EXTRA segment of the shot's approved range (None = centre)
    )

    @property
    def group(self) -> str:
        """Source key for the no-neighbour rule."""
        if self.shot is not None:
            return "v:" + str(self.shot.get("source"))
        return "i:" + str(self.image_id)


@dataclass
class Footage:
    """The APPROVED part of the shot catalogue + the user's tags + the vocabulary (loaded once per command).
    `doc["shots"]` holds approved clips only (see the module doc); `skipped_unapproved` counts the rest."""

    doc: dict
    user: dict[str, dict]
    vocab: dict[str, VB.Vibe]
    approved: set[str] = field(default_factory=set)
    skipped_unapproved: int = 0
    taste_cache: dict[int, float] | None = None
    pool_dir: Path | None = None  # where taste_scores.json lives (set by load; None = no taste ranking)

    @classmethod
    def load(cls, pool_dir: Path, config_dir: Path, clips_dir: Path = Path("media/clips")) -> Footage:
        doc = SH.load_pool(pool_dir)
        names = SH.approved_names(clips_dir)
        keep, skipped = approved_only(doc, names, clips_dir)
        return cls(
            {**doc, "shots": keep},
            VB.load_user(pool_dir),
            VB.load_vocab(config_dir),
            names,
            skipped,
            pool_dir=Path(pool_dir),
        )

    def taste(self) -> dict[int, float]:
        """Shot number -> taste p_keep (<pool>/taste_scores.json `moments`); {} when absent / no pool dir."""
        if self.taste_cache is None:
            if self.pool_dir is None:
                return {}
            try:
                doc = json.loads((self.pool_dir / "taste_scores.json").read_text())
                m = doc.get("moments") or {}
                self.taste_cache = {int(k): float(v.get("p_keep", 0.5)) for k, v in m.items()}
            except (OSError, ValueError, AttributeError):
                self.taste_cache = {}
        return dict(self.taste_cache)

    def for_vibe(self, vibe: str) -> list[tuple[dict, float, str]]:
        return VB.shots_for(self.doc, self.user, vibe)

    def for_themes(self, themes: Sequence[str]) -> list[tuple[dict, float, str]]:
        """Approved clips for library image themes (`variants --clip-led`): vibes named like the theme or
        listing it under `images`. A clip matching several vibes counts once (its best confidence)."""
        want = [v for v, d in self.vocab.items() if v in themes or set(d.images) & set(themes)]
        best: dict[int, tuple[dict, float, str]] = {}
        for v in want:
            for s, c, src in self.for_vibe(v):
                n = int(s["n"])
                if n not in best or c > best[n][1]:
                    best[n] = (s, c, src)
        return [best[n] for n in sorted(best)]

    def supply(self) -> dict[str, int]:
        """Distinct APPROVED tagged clips per vibe (effective tags), most first."""
        out = {v: len(self.for_vibe(v)) for v in self.vocab}
        return dict(sorted(out.items(), key=lambda x: (-x[1], x[0])))


def approved_only(doc: dict, approved: set[str], clips_dir: Path) -> tuple[dict[str, dict], int]:
    """The catalogue shots that are approved clips, each pointed at its media/clips copy (a moment's harvest
    file or a raw source is never rendered). Returns (shots by number, how many were left out)."""
    out: dict[str, dict] = {}
    skipped = 0
    for k, s in (doc.get("shots") or {}).items():
        name = approved_name(s)
        if name is None or name not in approved:
            skipped += 1
            continue
        f = Path(clips_dir) / name
        rec = dict(s, user_kept=True, library_file=name)
        if s.get("origin") == "moment":  # whole moment = whole clip copy (precut / fallback files not used)
            dur = round(float(s.get("duration") or 0.0), 3)
            rec.update(file=str(f), file_in=0.0, file_out=dur, file_duration=dur)
        elif Path(str(s.get("file"))).name != name:
            skipped += 1
            continue
        out[k] = rec
    return out, skipped


def approved_name(shot: Mapping[str, Any]) -> str | None:
    """The media/clips file name a catalogue shot would render from (moment: its moment file name)."""
    if shot.get("origin") == "moment":
        return Path(str(shot.get("key", "")).split("|")[0]).name or None
    if shot.get("origin") == "library":
        return str(shot.get("library_file") or Path(str(shot.get("file"))).name)
    return None


def assert_approved(picks: Sequence[Pick], approved: set[str], clips_dir: Path) -> None:
    """The render-time invariant: every footage shot is an approved clip file inside clips_dir."""
    root = Path(clips_dir).resolve()
    for p in picks:
        if p.shot is None:
            continue
        f = Path(str(p.shot["file"]))
        if f.name not in approved or f.resolve().parent != root:
            raise ClipLedError(f"refusing to render shot #{p.shot.get('n')}: {f} is not an approved clip")


def weight(shot: Mapping[str, Any], conf: float, source: str) -> float:
    w = max(0.05, float(conf))
    if shot.get("user_kept"):
        w *= USER_KEPT_WEIGHT
    if source == "user":
        w *= USER_TAG_WEIGHT
    return w


def footage_tier(shot: Mapping[str, Any]) -> int:
    """MC-27 video-first order: 0 = a clip the user grabbed / kept into the library himself (origin library,
    numbers 9001+), 1 = a harvest moment he kept in the picker. Lower tier is drawn first."""
    return 0 if shot.get("origin") == "library" else 1


def draw_shots(
    cands: Sequence[tuple[dict, float, str]],
    n: int,
    rng: np.random.Generator,
    avoid: frozenset[int] | set[int] = frozenset(),
    taste: Mapping[int, float] | None = None,
) -> list[Pick]:
    """n distinct shots (all of them if fewer), weighted (Efraimidis-Spirakis keys), heaviest first.

    Video-first (MC-27): user-kept library clips come before picker keeps (`footage_tier`); with `taste`
    (shot number -> p_keep from media/shots/taste_scores.json) a clip's weight is scaled by (0.5 + p_keep),
    so picker keeps are drawn taste-ranked (still seeded / varied, never a fixed top list).
    `avoid` (MC-33): shot numbers already used by an earlier letter of the same batch. They come only after
    every fresh shot (still in key order), so a later theme reuses footage only once its unique clips run out.
    The random draw is the same with or without `avoid` (one key per candidate)."""
    if not cands or n <= 0:
        return []
    w = np.array([weight(s, c, src) for s, c, src in cands], np.float64)
    if taste:
        w *= np.array([0.5 + float(taste.get(int(s.get("n", -1)), 0.5)) for s, _c, _src in cands])
    keys = rng.random(len(cands)) ** (1.0 / w)
    used = np.array([int(s.get("n", -1)) in avoid for s, _c, _src in cands])
    tier = np.array([footage_tier(s) for s, _c, _src in cands])
    order = np.lexsort((-keys, tier, used))[: min(n, len(cands))]
    return [Pick("shot", shot=cands[i][0], conf=cands[i][1], tag_source=cands[i][2]) for i in order]


def clip_share(picks: Sequence[Pick], cuts: Sequence[float], length: float) -> float:
    """Fraction of the reel's TIME that is footage (clips_ratio counts cuts; this weighs them by duration)."""
    ends = [*cuts[1:], length]
    tot = sum(max(0.0, b - a) for a, b in zip(cuts, ends, strict=False))
    foot = sum(max(0.0, b - a) for a, b, p in zip(cuts, ends, picks, strict=False) if p.kind == "shot")
    return round(foot / tot, 4) if tot > 0 else 0.0


def filler_slots(n_cuts: int, n_fill: int) -> list[int]:
    """Positions (1..n_cuts-1) for n_fill stills, spread evenly; never position 0 (shot 1 = footage)."""
    if n_fill <= 0:
        return []
    if n_fill >= n_cuts - 1:
        return list(range(1, n_cuts))[:n_fill] if n_fill < n_cuts else list(range(n_cuts))
    step = (n_cuts - 1) / n_fill
    out: list[int] = []
    for k in range(n_fill):
        p = 1 + int(round(step * (k + 0.5) - 0.5))
        while p in out:
            p += 1
        out.append(min(p, n_cuts - 1))
    return sorted(set(out))


def no_neighbours(picks: list[Pick], loop: bool = True) -> list[Pick]:
    """Reorder (keeping shot 1) so no two neighbours share a source when another order exists; with loop the
    last shot also differs from shot 1's source."""
    out = list(picks)
    n = len(out)
    for i in range(1, n):
        clash = out[i].group == out[i - 1].group or (
            loop and i == n - 1 and n > 2 and out[i].group == out[0].group
        )
        if not clash:
            continue
        for j in range(i + 1, n):
            ok_here = out[j].group != out[i - 1].group and not (
                loop and i == n - 1 and out[j].group == out[0].group
            )
            ok_there = out[i].group != out[j - 1].group and (j + 1 >= n or out[i].group != out[j + 1].group)
            if ok_here and ok_there:
                out[i], out[j] = out[j], out[i]
                break
    return out


def approved_range(shot: Mapping[str, Any]) -> tuple[float, float]:
    """(file in, file out) the user approved for this catalogue shot (MC-34). A picker moment: its whole
    media/clips copy (= its window). A user library clip (origin library, 9001+): the whole kept file (the
    catalogue windows are only tiles of it; longshot already uses the whole file).
    No metadata = the window."""
    a, b = float(shot.get("file_in") or 0.0), float(shot.get("file_out") or 0.0)
    if shot.get("origin") == "library":
        dur = float(shot.get("file_duration") or 0.0)
        if dur > 0:
            return 0.0, dur
    return a, max(a, b)


def _centre_in(shot: Mapping[str, Any], seg_len: float) -> float:
    return in_point(shot, seg_len)


def extra_segments(
    shots: Sequence[Pick], n: int, seg_len: float, min_gap: float, step: float = 0.05
) -> list[Pick]:
    """MC-34: up to n EXTRA distinct, non-overlapping segments (length seg_len) cut from the approved ranges
    (`approved_range`) of the already drawn shots, at least `min_gap` s from every other segment of the same
    file (the drawn shots' own centred segments count). Different files first (round robin over the files in
    draw order), then a second / third segment of the same file. Deterministic (no randomness): each new
    segment goes where it is farthest from the file's used segments (ties: earliest)."""
    if n <= 0 or seg_len <= 0 or not shots:
        return []
    used: dict[str, list[tuple[float, float]]] = {}
    rng_of: dict[str, tuple[float, float]] = {}
    owner: dict[str, Pick] = {}
    order: list[str] = []
    for p in shots:
        if p.shot is None:
            continue
        f = str(p.shot["file"])
        a0 = p.seg_in if p.seg_in is not None else _centre_in(p.shot, seg_len)
        used.setdefault(f, []).append((a0, a0 + seg_len))
        lo, hi = approved_range(p.shot)
        old = rng_of.get(f)
        rng_of[f] = (min(lo, old[0]), max(hi, old[1])) if old else (lo, hi)
        if f not in owner:
            owner[f] = p
            order.append(f)

    def place(f: str) -> float | None:
        lo, hi = rng_of[f]
        best: tuple[float, float] | None = None
        k = 0
        while True:
            s0 = round(lo + k * step, 3)
            if s0 + seg_len > hi + 1e-6:
                break
            k += 1
            d = min(
                (max(u0 - (s0 + seg_len), s0 - u1) for u0, u1 in used[f]),
                default=float("inf"),
            )
            if d < min_gap - 1e-6:
                continue
            if best is None or d > best[0] + 1e-9:
                best = (d, s0)
        return None if best is None else best[1]

    out: list[Pick] = []
    live = list(order)
    while len(out) < n and live:
        nxt = []
        for f in live:
            if len(out) >= n:
                nxt.append(f)
                continue
            s0 = place(f)
            if s0 is None:
                continue
            used[f].append((s0, s0 + seg_len))
            o = owner[f]
            out.append(Pick("shot", shot=o.shot, conf=o.conf, tag_source=o.tag_source, seg_in=s0))
            nxt.append(f)
        live = nxt
    return out


def plan_material(
    n_cuts: int,
    shot_cands: Sequence[tuple[dict, float, str]],
    images: Sequence[tuple[str, Path]],
    rng: np.random.Generator,
    loop: bool = True,
    avoid: frozenset[int] | set[int] = frozenset(),
    taste: Mapping[int, float] | None = None,
    seg_len: float | None = None,
    min_gap: float | None = None,
) -> tuple[list[Pick], dict[str, Any]]:
    """The reel's material, one Pick per cut, and the filler facts (see the module doc FILLER RULE).
    `avoid` = shots used by earlier letters of the batch: drawn last (see draw_shots). `taste` = video-first
    taste ranking of picker keeps (draw_shots).
    MC-34 multi-moment reuse: with `seg_len` (the longest shot of the reel, s) and `min_gap` (s, not None),
    when there are fewer distinct clips than cuts the gap is filled FIRST with extra distinct non-overlapping
    segments of the drawn clips' approved ranges (`extra_segments`), and only then with stills.
    seg_len None = the old behaviour exactly."""
    shots = draw_shots(shot_cands, n_cuts, rng, avoid, taste)
    n_fill = n_cuts - len(shots)
    extra: list[Pick] = []
    if n_fill > 0 and seg_len and min_gap is not None:
        extra = extra_segments(shots, n_fill, float(seg_len), float(min_gap))
        n_fill -= len(extra)
    fill: list[Pick] = []
    if n_fill > 0 and images:
        order = [images[i] for i in rng.permutation(len(images))]
        fill = [
            Pick("image", image_id=order[k % len(order)][0], image=order[k % len(order)][1])
            for k in range(n_fill)
        ]
    elif n_fill > 0 and shots:  # no stills either: footage repeats (spread), flagged in the record
        fill = [shots[k % len(shots)] for k in range(n_fill)]
    slots = filler_slots(n_cuts, len(fill)) if shots else list(range(len(fill)))
    seq: list[Pick | None] = [None] * n_cuts
    for p, f in zip(slots, fill, strict=False):
        seq[p] = f
    it = iter(_interleave(shots, extra) if extra else shots)
    for k in range(n_cuts):
        if seq[k] is None:
            seq[k] = next(it, None)
    picks = [p for p in seq if p is not None]
    if extra:  # several segments of one clip: separate them with other clips / stills first
        picks = spread(picks)
    picks = no_neighbours(picks, loop)
    distinct = len({int(p.shot["n"]) for p in picks if p.shot is not None})
    n_foot = sum(1 for p in picks if p.kind == "shot")
    info = {
        "cuts": n_cuts,
        "matching_shots": len(shot_cands),
        "footage_cuts": n_foot,
        "distinct_shots": distinct,
        "filler_stills": sum(1 for p in picks if p.kind == "image"),
        "repeated_shots": n_foot - distinct,
        "filler_rule": "stills only when the theme has fewer distinct tagged shots than cuts",
        "clips_ratio": round(n_foot / n_cuts, 4) if n_cuts else 0.0,
        "reused_from_earlier_letters": sorted(
            {int(p.shot["n"]) for p in picks if p.shot is not None and int(p.shot["n"]) in avoid}
        ),
    }
    if seg_len and min_gap is not None:
        info["extra_segments"] = sum(1 for p in picks if p.seg_in is not None)
        info["min_moment_gap_s"] = float(min_gap)
    return picks, info


def spread(picks: Sequence[Pick]) -> list[Pick]:
    """MC-34: keep shot 1, then each next pick comes from the source with the MOST picks left that differs
    from the previous one (ties: first seen), so repeated segments of one clip are kept apart by other clips
    and stills wherever the counts allow. Order inside a source is kept. Deterministic."""
    if len(picks) < 3:
        return list(picks)
    from collections import deque

    queues: dict[str, deque[Pick]] = {}
    for p in picks[1:]:
        queues.setdefault(p.group, deque()).append(p)
    rank = {g: k for k, g in enumerate(queues)}
    out = [picks[0]]
    while any(queues.values()):
        live = [g for g, q in queues.items() if q]
        ok = [g for g in live if g != out[-1].group] or live
        g = min(ok, key=lambda x: (-len(queues[x]), rank[x]))
        out.append(queues[g].popleft())
    return out


def _interleave(shots: Sequence[Pick], extra: Sequence[Pick]) -> list[Pick]:
    """Drawn shots first in draw order (shot 1 stays the top draw), the extra segments spread evenly between
    them, so a second segment of a clip does not sit next to its first one (no_neighbours finishes it)."""
    out = list(shots)
    n = len(extra)
    for k, p in enumerate(extra):
        pos = 1 + int(round((k + 0.5) * len(out) / max(1, n))) if out else 0
        out.insert(min(max(1, pos), len(out)), p)
    return out


def segment_of(p: Pick, length: float) -> tuple[str, float, float] | None:
    """(file, in, out) a footage pick plays for a cut of `length` s (None for a still)."""
    if p.shot is None:
        return None
    a = p.seg_in if p.seg_in is not None else in_point(p.shot, length)
    return str(p.shot["file"]), a, a + length


def in_point(shot: Mapping[str, Any], need: float) -> float:
    """Middle of the shot's window (start of it if the cut is longer than the window)."""
    a, b = float(shot["file_in"]), float(shot["file_out"])
    return round(a + max(0.0, (b - a - need) / 2.0), 3)


def build_plan(cfg, analysis: B.Analysis, cuts: Sequence[float], picks: Sequence[Pick], seed: int) -> R.Plan:
    """A render.Plan from the cut list + one Pick per cut (stretch, no motion, loop with a cut seam)."""
    ends = [*cuts[1:], cfg.length]
    rng = np.random.default_rng([seed, 31])
    out: list[R.Shot] = []
    for i, (a, b, p) in enumerate(zip(cuts, ends, picks, strict=True)):
        s = int(rng.integers(0, 2**31 - 1))
        if p.shot is not None:
            f = Path(p.shot["file"])
            dur = float(p.shot.get("file_duration") or 0.0) or float(p.shot["file_out"])
            out.append(
                R.Shot(
                    a,
                    b,
                    f,
                    "stretch",
                    s,
                    False,
                    first=i == 0,
                    clip=f,
                    clip_in=p.seg_in if p.seg_in is not None else in_point(p.shot, b - a),
                    clip_len=dur,
                )
            )
        else:
            assert p.image is not None
            out.append(R.Shot(a, b, Path(p.image), "stretch", s, False, first=i == 0))
    title, beats = R.title_timing(cfg, analysis)
    return R.Plan(
        str(cfg.track),
        analysis.bpm,
        analysis.bpm_source,
        seed,
        cfg.start,
        cfg.length,
        "stretch",
        out,
        loop=bool(cfg.loop),
        seam="cut",
        title=title,
        title_beats=beats,
    )


def plan_ids(picks: Sequence[Pick]) -> dict[str, Any]:
    shots = [p.shot for p in picks if p.shot is not None]
    return {
        "shot_ids": list(dict.fromkeys(str(s["id"]) for s in shots)),
        "shot_numbers": list(dict.fromkeys(int(s["n"]) for s in shots)),
        "clip_ids": list(dict.fromkeys(str(s["library_file"]) for s in shots if s.get("library_file"))),
        "image_ids": list(dict.fromkeys(str(p.image_id) for p in picks if p.kind == "image")),
        "user_kept_shots": len({int(s["n"]) for s in shots if s.get("user_kept")}),
        "sources": len({str(s["source"]) for s in shots}),
    }


# ------------------------------------------------------------------ the themes command


@dataclass
class ThemeRender:
    letter: str
    vibe: str
    render_id: str
    file: Path
    picks: list[Pick]
    info: dict
    entry: dict = field(default_factory=dict)
    alt: Any = None  # MC-34: formats.Planned the clip floor switched this letter to (None = the themes plan)


def choose_vibes(
    fo: Footage,
    wanted: str | None,
    n: int,
    min_shots: int = MIN_THEME_SHOTS,
    paused: Collection[str] = (),
) -> tuple[list[str], list[str]]:
    """(vibes, warnings). `auto` / None = the n vibes with the most tagged shots, skipping under-supplied
    ones (< min_shots) unless nothing else is left. `paused` vibes (niches.py) are never auto-picked and a
    named one is refused (ClipLedError, "unpause first")."""
    from . import niches as NI

    warns: list[str] = []
    stopped = set(paused)
    supply = {v: c for v, c in fo.supply().items() if v not in stopped}
    if wanted and wanted.strip().lower() != "auto":
        out: list[str] = []
        for w in [x for x in wanted.split(",") if x.strip()]:
            v = VB.resolve(w, fo.vocab)
            if v is None:
                raise ClipLedError(f"--themes: unknown vibe {w.strip()!r}; known: {', '.join(fo.vocab)}")
            if v in stopped:
                raise ClipLedError(NI.refusal(v, "vibe"))
            if v not in out:
                out.append(v)
        for v in out:
            if supply.get(v, 0) < min_shots:
                warns.append(
                    f"{v}: only {supply.get(v, 0)} approved clips (< {min_shots}); stills fill the gaps"
                )
        return out, warns
    ok = [v for v, c in supply.items() if c >= min_shots]
    if len(ok) < n:
        rest = [v for v, c in supply.items() if c and v not in ok][: n - len(ok)]
        for v in rest:
            warns.append(
                f"{v}: only {supply[v]} approved clips (< {min_shots}); used because fewer than {n} "
                "themes have "
                f"{min_shots}+; stills fill the gaps"
            )
        ok += rest
    if not ok:
        raise ClipLedError(
            "no approved clip carries a vibe tag: approve moments in the clips picker, run `shots build` "
            "and `shots tag`"
        )
    return ok[:n], warns


def render_themes(
    song: Path,
    analysis: B.Analysis,
    fo: Footage,
    vibes: Sequence[str],
    lib,
    dest: Path,
    *,
    start_spec: str = "drop1",
    duration: float = 15.0,
    cut_mode: str = "beat",
    seed: int = 1,
    preview: bool = False,
    dry_run: bool = False,
    clips_dir: Path = Path("media/clips"),
    now: _dt.datetime | None = None,
    render: Callable[..., None] | None = None,
    log: Callable[[str], None] = print,
    cut_beats: int = 2,
    min_moment_gap_s: float | None = 2.0,
    min_clip_share: float | None = None,
    config_dir: Path | None = None,
    paused_vibes: Sequence[str] = (),
    fallback_formats: Sequence[str] = ("longshot", "loop"),
    max_niches: int = 6,
) -> dict[str, Any]:
    """Render the song once per vibe with the SAME start / length / cut grid / seed (comparable), each into
    its own dir `<dest>/<song_id>/<vibe>/<render_id>.mp4` (nothing is cleared or overwritten). Returns the
    batch dict (also the manifest). `render` is injectable for tests (default render.render_plan).
    MC-34: on the `beat` grid `cut_beats` N (default 2) = shot 1 one beat, then a cut every N beats
    (formats.every_n; 1 = the old every-beat grid); `min_moment_gap_s` = extra segments of long clips before
    stills; `min_clip_share` (None = no floor; the command passes config/formats.yaml 0.8): a letter below
    it falls back (formats.plan_with_floor: format longshot / loop, then another unpaused niche not in the
    batch, else stills-padded, logged) and that letter renders through formats.render_format."""
    from . import formats as F
    from . import variants as VA
    from .song import style_pool

    if cut_mode not in CUT_MODES:
        raise ClipLedError(
            f"--cut-mode must be one of {', '.join(CUT_MODES)} (clip-led cuts on the beat grid)"
        )
    if not vibes:
        raise ClipLedError("no themes to render")
    if len(vibes) > len(LETTERS):
        raise ClipLedError(f"at most {len(LETTERS)} themes per batch")
    trusted, reason = VA.grid_trust(analysis)
    if analysis.grid is None:
        raise ClipLedError(f"{song.name}: no beat grid ({reason}); clip-led cuts need one")
    start = VA.resolve_start(analysis, start_spec, song)
    length = VA.snap_length(analysis, duration, True)
    if start + length > analysis.duration - 0.05:
        raise ClipLedError(
            f"start {start:.2f}s + {length:.2f}s runs past the song end ({analysis.duration:.1f}s)"
        )
    cuts = VA.cuts_for_mode(analysis, start, length, cut_mode)
    if cut_mode == "beat":
        cuts = F.every_n(cuts, F.check_cut_beats(cut_beats))
    seg_len = F.seg_len_of(cuts, length) if min_moment_gap_s is not None else None
    t = now or _now()
    sid = song_id(song)
    stamp = t.strftime("%m%d-%H%M")
    batch_id = f"{sid}-{stamp}"
    sec_id = start_spec if not re.fullmatch(r"[\d.]+", start_spec) else f"t={start:.2f}"
    renders: list[ThemeRender] = []
    used: set[int] = set()  # MC-33: shots of earlier letters; a later letter takes fresh clips first
    for k, vibe in enumerate(vibes):
        letter = LETTERS[k]
        rid = f"{sid}-{vibe}-{stamp}"
        out = Path(dest) / sid / vibe / f"{rid}{'_preview' if preview else ''}.mp4"
        j = 2
        while out.exists():  # never overwrite an earlier render
            out = out.with_name(f"{rid}-{j}{'_preview' if preview else ''}.mp4")
            j += 1
        rng = np.random.default_rng([seed, int(hashlib.sha1(vibe.encode()).hexdigest()[:8], 16)])
        img_themes = list(fo.vocab[vibe].images)
        ids = style_pool(lib, img_themes) if img_themes else []
        images = [(i, Path(lib.path_of(i))) for i in ids]
        picks, info = plan_material(
            len(cuts), fo.for_vibe(vibe), images, rng, avoid=frozenset(used), taste=fo.taste(),
            seg_len=seg_len, min_gap=min_moment_gap_s,
        )  # fmt: skip
        info["clip_share"] = clip_share(picks, cuts, length)
        r = ThemeRender(letter, vibe, out.stem.removesuffix("_preview"), out, picks, info)
        if min_clip_share:
            own = F.Planned(
                vibe, "cuts", F.Timing("cuts", start, length, list(cuts), sec_id), picks, [], info, {},
                info["clip_share"], fo.for_vibe(vibe),
            )  # fmt: skip
            got, meta = F.plan_with_floor(
                song, analysis, fo, vibe, "cuts", min_clip_share=min_clip_share, lib=lib, seed=seed,
                cut_beats=cut_beats, min_moment_gap_s=min_moment_gap_s, exclude_vibes=paused_vibes,
                config_dir=config_dir, fallback_formats=fallback_formats, max_niches=max_niches,
                skip_niches=set(vibes), log=log, requested=own,
            )  # fmt: skip
            r.info["clip_floor"] = meta
            if got is not own:
                r.alt = got
                r.picks = list(got.picks) + list(got.bottom_picks)
        used |= {int(p.shot["n"]) for p in r.picks if p.shot is not None}
        assert_approved(r.picks, fo.approved, clips_dir)
        renders.append(r)
    spec_common = {"start": start, "duration": length, "cut_mode": cut_mode}
    entries: list[dict] = []
    for r in renders:
        if r.alt is not None:  # MC-34 clip floor fallback: this letter renders as a formats reel
            e = F.render_format(
                song, analysis, fo, r.alt.niche, r.alt.fmt, r.file, lib=lib, seed=seed, preview=preview,
                dry_run=dry_run, clips_dir=clips_dir, render=render, render_id=r.render_id, now=t, log=log,
                cut_beats=cut_beats, min_moment_gap_s=min_moment_gap_s, planned=r.alt,
                clip_floor=r.info.get("clip_floor"),
            )  # fmt: skip
            e.update(
                render_id=r.render_id, batch_id=batch_id, letter=r.letter, section_id=e["section"],
                cut_mode="beat", distinct_shots=len(e["shot_numbers"]), plan_thumbs=[], mode="clip_led",
                cut_times=e["cuts"], cuts=e["n_cuts"], grid_trusted=trusted,
                reused_from_earlier_letters=[], repeated_shots=0,
            )  # fmt: skip
            r.entry = e
            entries.append(e)
            continue
        spec = VA.VariantSpec(
            id=r.letter, index=1, section_id=sec_id, start_source=start_spec, start=start, duration=length,
            cut_mode=cut_mode, theme_key=r.vibe, themes=[r.vibe], seed=seed,
        )  # fmt: skip
        cfg = VA.variant_config(song, spec, None, clips_dir)
        cfg.clips_ratio = 0.0  # material comes from the plan below, never from render's own clip mixing
        cfg.grade = None
        plan = build_plan(cfg, analysis, cuts, r.picks, seed)
        secs = 0.0
        rep: dict = {}
        if not dry_run:
            r.file.parent.mkdir(parents=True, exist_ok=True)
            t0 = time.monotonic()
            (render or R.render_plan)(plan, cfg, r.file, "preview" if preview else None, None, rep)
            secs = round(time.monotonic() - t0, 2)
            log(
                f"{r.letter} {r.vibe}: {r.file} ({secs:.1f}s, footage "
                f"{r.info['footage_cuts']}/{r.info['cuts']})"
            )
        r.entry = {
            "render_id": r.render_id,
            "batch_id": batch_id,
            "letter": r.letter,
            "song_id": sid,
            "song_hash": song_hash(song) if Path(song).is_file() else "",
            "song": str(song),
            "theme": r.vibe,
            "niche": r.vibe,
            "section_id": sec_id,
            **spec_common,
            "duration": round(plan.total, 4),
            "bpm": round(analysis.bpm, 3),
            "grid_trusted": trusted,
            "first_shot_seconds": round(cuts[1] - cuts[0], 4) if len(cuts) > 1 else round(length, 4),
            "seed": seed,
            "style": STYLE,
            "mode": "clip_led",
            **plan_ids(r.picks),
            **r.info,
            "fit": "stretch",
            "motion": "none",
            "captions": False,
            "hook_text": "",
            "loop": plan.loop,
            "preview": preview,
            "file": str(r.file),
            "created_at": _iso(t),
            "render_seconds": secs,
            "loudness": rep,
            "dry_run": dry_run,
            "plan_thumbs": [str(x) for x in plan_thumbs(r)],
            "format": "cuts",
            "cut_beats": int(cut_beats) if cut_mode == "beat" else None,
            "cut_times": list(cuts),
            "extra_segments": sum(1 for p in r.picks if p.seg_in is not None),
            "clip_floor": r.info.get("clip_floor"),
        }
        entries.append(r.entry)
    return {
        "batch_id": batch_id,
        "song_id": sid,
        "song": str(song),
        "created_at": _iso(t),
        "start": start,
        "section_id": sec_id,
        "duration": round(length, 4),
        "cut_mode": cut_mode,
        "cut_beats": int(cut_beats) if cut_mode == "beat" else None,
        "cuts": len(cuts),
        "seed": seed,
        "grid": {"trusted": trusted, "reason": reason, "bpm": round(analysis.bpm, 3)},
        "renders": entries,
        "dry_run": dry_run,
        "preview": preview,
    }


# ------------------------------------------------------------ contact sheet (A-D grid, no text on reels)


SHEET_THUMB = (160, 284)
SHEET_LABEL_W = 300
SHEET_PER_ROW = 4


def reel_frames(file: Path, times: Sequence[float], tmp: Path) -> list[Path]:
    """JPEG frames of a rendered reel at `times` (s); missing ones are left out."""
    import subprocess

    from . import clips as CL

    out = []
    for k, t in enumerate(times):
        f = tmp / f"{file.stem}_{k}.jpg"
        r = subprocess.run(
            [
                CL._ffmpeg(),
                "-v",
                "error",
                "-nostdin",
                "-y",
                "-ss",
                f"{t:.3f}",
                "-i",
                str(file),
                "-frames:v",
                "1",
            ]
            + ["-vf", f"scale={SHEET_THUMB[0]}:{SHEET_THUMB[1]}", str(f)],
            capture_output=True,
            timeout=120,
        )
        if r.returncode == 0 and f.exists():
            out.append(f)
    return out


def contact_sheet(batch: dict, renders_thumbs: Sequence[Sequence[Path]], out: Path) -> Path:
    """One labelled grid: a row per render (big letter, theme / niche, render id, duration) + a few frames.
    No hook text anywhere."""
    from PIL import Image, ImageDraw, ImageFont

    def font(size: int):
        try:
            return ImageFont.truetype(
                str(Path(__file__).with_name("fonts") / "LiberationSans-Regular.ttf"), size
            )
        except OSError:
            try:
                return ImageFont.load_default(size=size)
            except TypeError:
                return ImageFont.load_default()

    rows = batch["renders"]
    tw, th = SHEET_THUMB
    pad = 10
    W = SHEET_LABEL_W + SHEET_PER_ROW * (tw + pad) + pad
    head = 56
    H = head + len(rows) * (th + pad) + pad
    im = Image.new("RGB", (W, H), (16, 16, 16))
    d = ImageDraw.Draw(im)
    d.text(
        (pad, 12),
        f"{batch['batch_id']}  {batch['section_id']} {batch['duration']:.1f}s {batch['cut_mode']}",
        fill=(235, 235, 235),
        font=font(26),
    )
    for k, (e, thumbs) in enumerate(zip(rows, renders_thumbs, strict=True)):
        y = head + k * (th + pad)
        d.text((pad, y + 4), e["letter"], fill=(255, 212, 0), font=font(96))
        d.text((pad + 80, y + 18), e["theme"], fill=(255, 255, 255), font=font(28))
        d.text((pad, y + 120), e["render_id"], fill=(200, 200, 200), font=font(16))
        foot = f"{e['duration']:.1f}s  {mix_text(e)}"
        d.text((pad, y + 146), foot, fill=(170, 170, 170), font=font(16))
        for j, p in enumerate(list(thumbs)[:SHEET_PER_ROW]):
            try:
                with Image.open(p) as t:
                    t = t.convert("RGB").resize((tw, th))
                    im.paste(t, (SHEET_LABEL_W + j * (tw + pad), y))
            except OSError:
                continue
    out.parent.mkdir(parents=True, exist_ok=True)
    im.save(out, quality=88)
    return out


def mix_text(e: Mapping[str, Any]) -> str:
    """'9 clips / 27 images' (distinct approved clips / still cuts), the plain-text material line."""
    return f"{e['distinct_shots']} clips / {e['filler_stills']} images"


def sheet_times(e: dict, n: int = SHEET_PER_ROW) -> list[float]:
    d = float(e["duration"])
    return [round(d * (k + 0.5) / n, 3) for k in range(n)]


def plan_thumbs(r: ThemeRender, n: int = SHEET_PER_ROW) -> list[Path]:
    """Fallback sheet frames (dry run / unreadable reel): the planned shots' thumbs / stills."""
    out: list[Path] = []
    for p in r.picks[:: max(1, len(r.picks) // n)][:n]:
        if p.shot is not None and p.shot.get("thumb"):
            out.append(Path(p.shot["thumb"]))
        elif p.image is not None:
            out.append(Path(p.image))
    return out


def log_row(e: dict) -> dict:
    """out/log.csv row (make.LOG_COLUMNS) so `stats add <render_id>` and `stats report` see the render."""
    return {
        "date": e["created_at"][:10],
        "track": e["song_id"],
        "theme": e["theme"],
        "variant_files": e["file"],
        "image_ids": ";".join(e["image_ids"]),
        "seed": e["seed"],
        "notes": f"clip_led batch {e['batch_id']} {e['letter']}; "
        f"shots {' '.join(map(str, e['shot_numbers']))}",
        "variant_id": e["render_id"],
        "hook_opts": (
            f"mode=clip_led+niche={e['theme']}+song_id={e['song_id']}+start={e['section_id']}"
            f"+len={e['duration']:g}+cut={e['cut_mode']}+clips_ratio={e['clips_ratio']:g}"
        ),
        "opener": "",
        "style": STYLE,
    }


def write_manifest(batch: dict, dest: Path) -> Path:
    p = Path(dest) / batch["song_id"] / "batches" / f"{batch['batch_id']}.json"
    SH.atomic_write_json(p, batch)
    return p


def plan_summary(batch: dict) -> list[str]:
    return [
        f"{e['letter']} {e['theme']}: {mix_text(e)} ({e['footage_cuts']}/{e['cuts']} cuts footage, "
        "clips_ratio "
        f"{e['clips_ratio']:.2f}, {e['sources']} videos) -> {e['file']}"
        for e in batch["renders"]
    ]


def dumps(x: Any) -> str:
    return json.dumps(x, indent=1, default=str)


# ------------------------------------------------------------------ Telegram (sheet first, then the reels)


def batch_caption(batch: dict) -> str:
    """Sheet caption: batch id, letters -> theme / niche, how to answer. No hook text, nothing invented."""
    rows = "\n".join(
        f"{e['letter']} {e['theme']}: {mix_text(e)} ({e['duration']:.1f} s)" for e in batch["renders"]
    )
    return (
        f"{batch['batch_id']}: {batch['song_id']} {batch['section_id']}, one reel per theme\n{rows}\n"
        "Reply: keep B (the one to post), then posted <link>"
    )


def video_caption(e: dict) -> str:
    return f"{e['letter']} {e['render_id']} | {e['theme']} | {e['duration']:.1f} s"


def _send_reel(sender, e: dict) -> dict:
    return sender.send_video(Path(e["file"]), video_caption(e))


def send_batch(
    batch: dict, sheet: Path, sender, attempts: int = 2, log: Callable[[str], None] = print
) -> dict:
    """Sheet image first, then each reel (over 49 MB: a text with the path; Sender.send_video does that).
    At most `attempts` tries per message; if one still fails, nothing more is sent (Telegram unreachable)."""
    from .optional import load

    TG = load("telegram_io")
    if TG is None:
        return {"sent": False, "message_ids": {}, "errors": ["telegram_io is not installed"]}

    ids: dict[str, Any] = {}
    errors: list[str] = []

    def once(fn: Callable[[], dict]) -> dict | None:
        for _ in range(max(1, attempts)):
            try:
                return fn()
            except TG.TgError as e:
                errors.append(e.message)
                log(f"telegram: {e.message}")
        return None

    res = once(lambda: sender.send_photo(Path(sheet), batch_caption(batch)))
    if res is None:
        return {"sent": False, "message_ids": ids, "errors": errors}
    ids["sheet"] = res.get("message_id")
    complete = True
    for e in batch["renders"]:
        r = once(functools.partial(_send_reel, sender, e))
        if r is None:
            complete = False
            break
        ids[e["letter"]] = r.get("message_id")
        if r.get("fallback"):
            ids[e["letter"] + "_note"] = r["fallback"]
    return {
        "sent": complete,
        "partial": not complete,
        "message_ids": ids,
        "errors": errors,
        "sent_at": _iso(_now()),
    }

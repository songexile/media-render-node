"""variants: one song -> N different reels (a seeded, recorded combinatorial explorer).

Not `make-song --variants` (that is N seed copies of the SAME start + style). Here every reel differs in a
recorded way: song section / start, length, cut style, theme (image pool), shot-order seed and optionally
a modest share of on-theme video clips. Nothing here searches, downloads or writes text on a picture.

Planner rules (`plan_variants`):
* Starts come from the beat/energy analysis (`Analysis.sections` / drops / ranked `loopN` windows) and are
  resolved by `hook.resolve_timing` (drops and loops are exact grid downbeats, section starts are snapped).
  A start never lies past (song duration - length). No grid at all = the auto start plus 25/50/75% points.
* Lengths: `--duration S` pins every variant (whole bars on a trusted grid); otherwise the batch mixes
  LENGTH_TARGETS 7 / 15 / 30 s, each snapped to whole bars, and the 7 s slot prefers a ranked loop window
  (its exact 2/4/8-bar length, so the loop seams cleanly).
* Cut styles (`CUT_STYLES`): beat (every beat), half (every half beat), double (every 2 beats), drop-switch
  (every 2 beats up to the drop, then half beats for one bar and every beat after it), onset (detected
  onsets, min gap ONSET_MIN_GAP) and phrase (see `phrase_cuts`: no beat grid involved). On beat/half/double
  the first still lasts exactly one grid unit like every other shot; on onset/phrase it lasts until the
  first chosen boundary (the planner prefers windows with >= 1 boundary per MAX_BOUNDARY_GAP s, so a
  silent breakdown is not one long still). A trusted grid mixes all styles with `beat` the most common; an
  untrusted grid (`grid_trust`) makes the planner use onset/phrase only (a pinned `--cut-mode beat` still
  wins, with a warning).
* Themes: approved, non-synthetic library images per theme tag (`song.style_pool`); a theme with fewer than
  `min_shots` images is skipped, never padded. With two or more usable themes one mix (union of the first
  two, insta_2012 excluded) joins the palette. The insta_2012 grade/style is applied only to variants whose
  theme is insta_2012.
* Uniqueness: the key (section_id, theme_key, seed, length, cut_mode) is unique per batch (the seed is
  project seed + variant index). The planner also avoids repeating (section, theme, length, mode) while an
  alternative exists; a seed-only difference is flagged in the variant's notes.
* Images: per variant the least-used ids of its pool are preferred (ties broken by a seeded, taste-weighted
  draw), so the batch spreads over the library; any id also shown in an earlier variant is listed in
  `reused_ids` / `reuse_count`.
* Clips: only clips whose `setting` (clip index + manual tags) maps to the variant's theme
  (CLIP_SETTING_THEMES) are mixed in, on every other eligible variant (ratio `--clips-ratio`, default
  DEFAULT_CLIPS_RATIO). No on-theme clips = `clip_ids: []`, never an error.
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import clips as CL
from . import hook as HK
from . import render as R
from . import title_card as TC
from .audio import beats as B
from .config import ProjectConfig, TitleCardConfig, parse_start_spec

CUT_STYLES = ("beat", "half", "double", "drop-switch", "onset", "phrase")
GRID_STYLES = ("beat", "half", "double", "drop-switch")  # need a beat grid
LENGTH_TARGETS = (7.0, 15.0, 30.0)
LOOP_WINDOW = (5.0, 9.5)  # a ranked loop window of this length can fill the "7 s loop" slot
# planner mix on a trusted grid (beat most common); untrusted grid: onset / phrase only
TRUSTED_MIX = ("beat", "half", "double", "beat", "drop-switch", "onset", "beat", "phrase", "double", "half")
UNTRUSTED_MIX = ("onset", "phrase")
# grid trust: median kick-to-grid error, share of kicks on the grid, librosa cross-check
GRID_TRUST_ERROR_MS = 20.0
GRID_TRUST_MATCH = 0.15
ONSET_MIN_GAP = 0.25  # s: onset cuts closer than this are merged (no strobe)
PHRASE_GAP_MIN = 0.6  # s: a pause of at least max(this, PHRASE_GAP_FACTOR x median onset gap) = new phrase
PHRASE_GAP_FACTOR = 2.5
PHRASE_MIN, PHRASE_MAX = 1.2, 4.0  # s: phrase shots shorter are merged, longer are split on an onset
MAX_BOUNDARY_GAP = 4.0  # s: the planner wants >= 1 onset/phrase boundary per this many seconds
DEFAULT_CLIPS_RATIO = 0.25
MAX_POOL = 40
START_SLOTS_LOOPS = 3  # ranked loop windows offered as starts
# clip `setting` (cliplib.SETTINGS) -> library themes it is on-theme for
CLIP_SETTING_THEMES: dict[str, frozenset[str]] = {
    "gym": frozenset({"gym_aesthetic"}),
    "pattaya_nightlife": frozenset({"night_city", "nomad_travel"}),
    "traffic_street": frozenset({"night_city", "nomad_travel"}),
    "alley": frozenset({"night_city", "nomad_travel"}),
    "chungking_mansions": frozenset({"night_city", "nomad_travel"}),
    "hong_kong_back_street": frozenset({"night_city", "nomad_travel"}),
    "nomad_travel": frozenset({"nomad_travel"}),
}
PREFERRED_MIXES = (("night_city", "nomad_travel"),)  # the nomad_night pairing; else the first two
GRADED_THEME = "insta_2012"  # its style carries the Valencia / X-Pro grade
GRADE_UNSET = object()  # --grade omitted: keep the style's grade (insta_2012 on, others off)
IG_NOTE = (
    "Silent export: add the official song from Instagram's music library and set its start to {mmss} "
    "({start:.3f} s into the song); this reel is {dur:.3f} s long."
)


class VariantsError(ValueError):
    """Bad input for the variants command (unknown cut style, song too short, no usable theme...)."""


# ----------------------------------------------------------------------------------------- planning


@dataclass(frozen=True)
class StartSlot:
    section_id: str  # stable label: drop1, loop2, intro, build, pre-drop1, t=183.2
    start_source: str
    start: float  # resolved, snapped (s)
    natural: float = 0.0  # loop window length (loopN), 0 = none
    switch_at: float | None = None  # drop-switch: segment time of the drop


@dataclass
class VariantSpec:
    id: str
    index: int
    section_id: str
    start_source: str
    start: float
    duration: float
    cut_mode: str
    theme_key: str
    themes: list[str]
    seed: int
    clips_ratio: float = 0.0
    style: str | None = None
    switch_at: float | None = None
    notes: list[str] = field(default_factory=list)

    def key(self) -> tuple[str, str, int, float, str]:
        return (self.section_id, self.theme_key, self.seed, round(self.duration, 3), self.cut_mode)


@dataclass
class Batch:
    specs: list[VariantSpec]
    trusted: bool
    trust_reason: str
    themes: list[str]  # theme keys in the palette
    skipped_themes: dict[str, int]  # theme -> images found (too few)
    modes: list[str]
    lengths: list[float]
    warnings: list[str] = field(default_factory=list)
    pools: dict[str, list[str]] = field(default_factory=dict)  # theme key -> approved ids


def grid_trust(a: B.Analysis) -> tuple[bool, str]:
    """Is the fitted beat grid good enough to cut on? (trusted, reason). Uses the grid's own fit signals:
    median kick error <= GRID_TRUST_ERROR_MS, kick match >= GRID_TRUST_MATCH, and the librosa tempogram
    cross-check not disagreeing. No grid (no steady pulse) = untrusted."""
    g = a.grid
    if g is None:
        return False, "no steady pulse: no beat grid"
    why = []
    if g.grid_error_ms > GRID_TRUST_ERROR_MS:
        why.append(f"grid error {g.grid_error_ms:.1f} ms > {GRID_TRUST_ERROR_MS:g}")
    if g.matched_fraction < GRID_TRUST_MATCH:
        why.append(f"kick match {g.matched_fraction:.2f} < {GRID_TRUST_MATCH:g}")
    if g.xcheck_agrees is False:
        why.append(f"tempogram cross-check {g.xcheck_bpm:.1f} bpm disagrees with {g.bpm:.1f}")
    if why:
        return False, "; ".join(why)
    return True, f"{g.bpm:.1f} bpm, grid error {g.grid_error_ms:.1f} ms, kick match {g.matched_fraction:.2f}"


def parse_cut_modes(raw: str | None) -> list[str] | None:
    """`beat,half` -> ['beat', 'half']; None/'' = planner mix. Unknown names = VariantsError."""
    if not raw:
        return None
    out = [m.strip().lower() for m in raw.split(",") if m.strip()]
    bad = [m for m in out if m not in CUT_STYLES]
    if bad or not out:
        raise VariantsError(f"--cut-mode: unknown {', '.join(bad) or raw!r}; use {', '.join(CUT_STYLES)}")
    return list(dict.fromkeys(out))


def resolve_start(a: B.Analysis, spec: str, track: Path = Path("song")) -> float:
    """A start spec (`drop1`, `loop2`, seconds) -> the snapped start, exactly as render/make-song do."""
    sec, auto, token = parse_start_spec(spec)
    cfg = ProjectConfig(track=track, start=sec, start_auto=auto, start_token=token, length=7.0)
    _, info = HK.resolve_timing(cfg, a)
    return float(info["start"])


def snap_length(a: B.Analysis, target: float, trusted: bool) -> float:
    """Whole bars nearest `target` (at least one bar) on a trusted grid, else the plain seconds."""
    if a.grid is not None and trusted:
        bar = a.grid.bar_period
        return round(max(1, round(target / bar)) * bar, 4)
    return round(target, 3)


def start_slots(a: B.Analysis, track: Path = Path("song")) -> list[StartSlot]:
    """Song positions to start a variant on, in spread order: drop1, loop1, build, drop2, intro, loop2,
    breakdown, ... Outros (quiet tails) are left out. Every start goes through `hook.resolve_timing`."""
    if a.grid is None:
        cands = [("auto", "auto", "auto")]
        for frac in (0.25, 0.5, 0.75):
            t = round(frac * a.duration, 1)
            cands.append((f"t={t:g}", "time", f"{t}"))
        out: list[StartSlot] = []
        for sid, src, spec in cands:
            t0 = resolve_start(a, spec, track)
            if not any(abs(o.start - t0) < 0.05 for o in out):
                out.append(StartSlot(sid, src, round(t0, 4)))
        return out
    drops = [StartSlot(d.name, d.name, resolve_start(a, d.name, track)) for d in a.structure().drops()]
    loops = [
        StartSlot(f"loop{lp.rank}", f"loop{lp.rank}", resolve_start(a, f"loop{lp.rank}", track), lp.duration)
        for lp in a.loops[:START_SLOTS_LOOPS]
    ]
    seen: Counter[str] = Counter()
    others: list[StartSlot] = []
    for s in a.sections:
        if s.label in ("drop", "outro"):
            continue
        seen[s.label] += 1
        sid = s.label if seen[s.label] == 1 else f"{s.label}{seen[s.label]}"
        others.append(StartSlot(sid, s.label, resolve_start(a, f"{s.start:.4f}", track)))
    pref = {"build": 0, "intro": 1, "breakdown": 2, "verse": 3}
    others.sort(key=lambda x: (pref.get(re.sub(r"\d+$", "", x.section_id), 9), x.start))
    order: list[StartSlot] = []
    lanes = [drops, loops, others]
    while any(lanes):
        for lane in lanes:
            if lane:
                order.append(lane.pop(0))
    if not order:
        order.append(StartSlot("auto", "auto", resolve_start(a, "auto", track)))
    return order


def drop_switch_slot(a: B.Analysis, drop_name: str, length: float, track: Path) -> StartSlot | None:
    """Start a few bars before `drop_name` so the drop falls inside the reel (rate switches there)."""
    g = a.grid
    if g is None:
        return None
    d = next((x for x in a.structure().drops() if x.name == drop_name), None)
    if d is None:
        return None
    bars = round(length / g.bar_period)
    if bars < 2:
        return None
    pre = max(1, min(4, bars // 2))
    if d.start_bar - pre < 0:
        return None
    start = resolve_start(a, f"{g.downbeat_time(d.start_bar - pre):.4f}", track)
    if start + length > a.duration - 0.05:
        return None
    return StartSlot(f"pre-{d.name}", f"{d.name}-{pre}bars", start, switch_at=round(d.start - start, 4))


def theme_palette(
    pools: Mapping[str, Sequence[str]], min_shots: int, limit: Sequence[str] | None = None
) -> tuple[dict[str, list[str]], dict[str, int]]:
    """({theme_key: ids}, {skipped theme: found}). Keys are single themes (enough images) plus one mix
    `a+b` = the union of two usable themes (PREFERRED_MIXES first, else the first two; insta_2012 is
    never mixed)."""
    names = list(limit) if limit else sorted(pools)
    usable: dict[str, list[str]] = {}
    skipped: dict[str, int] = {}
    for t in names:
        ids = list(pools.get(t, ()))
        if len(ids) >= min_shots:
            usable[t] = ids
        else:
            skipped[t] = len(ids)
    mixable = [t for t in usable if t != GRADED_THEME]
    if len(mixable) >= 2:
        a, b = next((m for m in PREFERRED_MIXES if set(m) <= set(mixable)), tuple(mixable[:2]))
        usable[f"{a}+{b}"] = sorted(set(usable[a]) | set(usable[b]))
    return usable, skipped


def _fits(slot: StartSlot, length: float, a: B.Analysis) -> bool:
    return slot.start >= 0 and slot.start + length <= a.duration - 0.05


def _lively(a: B.Analysis, slot: StartSlot, length: float, mode: str) -> bool:
    """onset / phrase need material to cut on: at least one boundary per MAX_BOUNDARY_GAP s in the window
    (a quiet breakdown with no onsets would be one long still). Grid styles always qualify."""
    if mode not in ("onset", "phrase"):
        return True
    cuts = cuts_for_mode(a, slot.start, length, mode)
    return len(cuts) >= max(2, math.floor(length / MAX_BOUNDARY_GAP))


def plan_variants(
    a: B.Analysis,
    pools: Mapping[str, Sequence[str]],
    count: int = 10,
    *,
    seed: int = 1,
    duration: float | None = None,
    cut_modes: Sequence[str] | None = None,
    min_shots: int = 12,
    themes: Sequence[str] | None = None,
    clip_themes: frozenset[str] | set[str] = frozenset(),
    clips_ratio: float | None = None,
    track: Path = Path("song"),
) -> Batch:
    """Seeded plan of `count` variants (no rendering). `pools` = theme tag -> approved library ids."""
    if count < 1:
        raise VariantsError("--count must be >= 1")
    trusted, reason = grid_trust(a)
    warnings: list[str] = []
    palette, skipped = theme_palette(pools, min_shots, themes)
    for t, n in skipped.items():
        warnings.append(
            f"theme {t}: only {n} approved library images, need {min_shots}; skipped (not padded)"
        )
    if not palette:
        return Batch([], trusted, reason, [], skipped, [], [], warnings, {})
    drops = [d.name for d in a.structure().drops()] if a.grid is not None else []
    if cut_modes:
        modes = list(cut_modes)
        if not trusted and any(m in GRID_STYLES for m in modes):
            warnings.append(f"beat grid not trusted ({reason}); cutting on it anyway because --cut-mode asks")
    elif trusted:
        modes = [m for m in TRUSTED_MIX if m != "drop-switch" or drops]
    else:
        modes = list(UNTRUSTED_MIX)
        warnings.append(f"beat grid not trusted ({reason}): planner uses onset / phrase cuts")
    if duration is not None:
        if duration <= 0:
            raise VariantsError("--duration must be > 0")
        lengths = [snap_length(a, duration, trusted)]
    else:
        lengths = [snap_length(a, t, trusted) for t in LENGTH_TARGETS]
    every = start_slots(a, track)
    loop_slots = [s for s in every if LOOP_WINDOW[0] <= s.natural <= LOOP_WINDOW[1]]
    slots: list[StartSlot] = []  # general starts: one per song position (a loop on a drop = the drop)
    for s in every:
        if not any(abs(s.start - o.start) < 0.05 for o in slots):
            slots.append(s)
    keys = list(palette)
    specs: list[VariantSpec] = []
    combos: set[tuple[str, str, float, str]] = set()
    ptr = 0
    clip_turn = 0
    sec_use: Counter[str] = Counter()
    for i in range(1, count + 1):
        mode = modes[(i - 1) % len(modes)]
        want = lengths[(i - 1) % len(lengths)]
        theme_order = keys[(i - 1) % len(keys) :] + keys[: (i - 1) % len(keys)]
        chosen: tuple[StartSlot, float, str] | None = None
        fallback: tuple[StartSlot, float, str] | None = None
        cands: list[tuple[StartSlot, float]] = []
        if mode == "drop-switch":
            for dn in drops:
                sl = drop_switch_slot(a, dn, want, track)
                if sl is not None:
                    cands.append((sl, want))
        if duration is None and want == lengths[0] and loop_slots and mode not in ("drop-switch",):
            rot = (i - 1) % len(loop_slots)
            cands += [(s, round(s.natural, 4)) for s in loop_slots[rot:] + loop_slots[:rot]]
        # drop-switch windows / loop windows lead (least used first); general starts follow, least used first
        rot = ptr % len(slots)
        general = sorted(slots[rot:] + slots[:rot], key=lambda x: sec_use[x.section_id])  # spread
        cands = sorted(cands, key=lambda c: sec_use[c[0].section_id]) + [(s, want) for s in general]
        if not any(_fits(s, ln, a) for s, ln in cands):  # song too short for this length: longest that fits
            for ln in sorted(lengths, reverse=True):
                if any(_fits(s, ln, a) for s in slots):
                    warnings.append(f"v{i:02d}: {want:g}s does not fit the song; using {ln:g}s")
                    cands = [(s, ln) for s in slots[rot:] + slots[:rot]]
                    break
        for th in theme_order:
            for s, ln in cands:
                if not _fits(s, ln, a):
                    continue
                if fallback is None:
                    fallback = (s, ln, th)
                if not _lively(a, s, ln, mode):
                    continue
                if (s.section_id, th, round(ln, 3), mode) not in combos:
                    chosen = (s, ln, th)
                    break
            if chosen:
                break
        notes: list[str] = []
        if chosen is None:
            if fallback is None:
                raise VariantsError(
                    f"no start fits a {want:g}s reel in this {a.duration:.1f}s song; "
                    "pass a shorter --duration"
                )
            chosen = fallback
            notes.append("same section/theme/length/cut style as an earlier variant: differs by seed only")
        slot, ln, th = chosen
        if slot in slots:
            ptr = slots.index(slot) + 1
        combos.add((slot.section_id, th, round(ln, 3), mode))
        sec_use[slot.section_id] += 1
        switch_at = slot.switch_at
        if mode == "drop-switch" and switch_at is None:
            if a.grid is not None:
                bars = max(1, round(ln / a.grid.bar_period))
                switch_at = round(max(1, bars // 2) * a.grid.bar_period, 4)
            else:
                switch_at = round(ln / 2, 3)
            notes.append("no drop inside this window: the cut rate switches at the middle bar")
        members = th.split("+")
        ratio = 0.0
        if clip_themes and set(members) & set(clip_themes) and (clips_ratio is None or clips_ratio > 0):
            clip_turn += 1
            if clip_turn % 2 == 0:  # some, not all, on-theme variants mix clips in
                ratio = DEFAULT_CLIPS_RATIO if clips_ratio is None else float(clips_ratio)
        specs.append(
            VariantSpec(
                id=f"v{i:02d}",
                index=i,
                section_id=slot.section_id,
                start_source=slot.start_source,
                start=round(slot.start, 4),
                duration=round(ln, 4),
                cut_mode=mode,
                theme_key=th,
                themes=members,
                seed=seed + i,
                clips_ratio=ratio,
                style=GRADED_THEME if th == GRADED_THEME else None,
                switch_at=switch_at,
                notes=notes,
            )
        )
    assert len({s.key() for s in specs}) == len(specs)  # seeds differ, so this always holds
    return Batch(specs, trusted, reason, keys, skipped, modes, lengths, warnings, palette)


# ------------------------------------------------------------------------------------------- cuts


def onset_cuts(a: B.Analysis, start: float, length: float, min_gap: float = ONSET_MIN_GAP) -> list[float]:
    """Cuts on detected onsets inside the window (no beat grid). Starts at 0.0; the first shot lasts until
    the first onset at least `min_gap` in; a tail shorter than `min_gap` is merged."""
    cuts = [0.0]
    for t in sorted(a.onsets):
        r = t - start
        if min_gap <= r < length and r - cuts[-1] >= min_gap:
            cuts.append(round(r, 4))
    if len(cuts) > 1 and length - cuts[-1] < min_gap:
        cuts.pop()
    return cuts


def phrase_cuts(a: B.Analysis, start: float, length: float) -> list[float]:
    """CPU phrase fallback (no vocal model, no beat grid): a boundary is
    (1) an onset after a pause of at least max(PHRASE_GAP_MIN, PHRASE_GAP_FACTOR x the median onset gap)
        = a new phrase / vocal line, or
    (2) a peak of the energy novelty curve (|loudness change| over ~1 s, above mean + 1 std).
    Boundaries closer than PHRASE_MIN to the previous one are dropped; a shot longer than PHRASE_MAX is
    split on the onset nearest its middle (when both halves stay >= PHRASE_MIN). Starts at 0.0."""
    ons = np.array(sorted(t - start for t in a.onsets if 0 <= t - start < length))
    bounds: list[float] = []
    if len(ons) > 1:
        gaps = np.diff(ons)
        thr = max(PHRASE_GAP_MIN, PHRASE_GAP_FACTOR * float(np.median(gaps)))
        bounds += [float(ons[k + 1]) for k in np.nonzero(gaps >= thr)[0]]
    e = B._energy_curve(a)
    hop = a.energy_hop
    i0, i1 = int(start / hop), int((start + length) / hop) + 1
    seg = e[max(0, i0) : min(len(e), i1)]
    w = max(1, round(1.0 / hop))
    if len(seg) > 2 * w + 2:
        sm = np.convolve(seg, np.ones(w) / w, mode="same")
        nov = np.abs(sm[w:] - sm[:-w])
        thr_n = nov.mean() + nov.std()
        for k in range(1, len(nov) - 1):
            if nov[k] > thr_n and nov[k] >= nov[k - 1] and nov[k] >= nov[k + 1]:
                bounds.append((max(0, i0) + k + w / 2) * hop - start)
    cuts = [0.0]
    for b in sorted(bounds):
        if PHRASE_MIN <= b <= length - PHRASE_MIN and b - cuts[-1] >= PHRASE_MIN:
            cuts.append(round(b, 4))

    def split(lo: float, hi: float) -> list[float]:  # long phrase: split on the onset nearest the middle
        ok = [float(o) for o in ons if o - lo >= PHRASE_MIN and hi - o >= PHRASE_MIN]
        if hi - lo <= PHRASE_MAX or not ok:
            return []
        mid = (lo + hi) / 2
        best = min(ok, key=lambda o: abs(o - mid))
        m = round(best, 4)
        return [*split(lo, m), m, *split(m, hi)]

    out = [0.0]
    for lo, hi in zip(cuts, [*cuts[1:], length], strict=True):
        out += split(lo, hi)
        if hi < length:
            out.append(hi)
    return out


def grid_cuts(a: B.Analysis, start: float, length: float, mode: str, switch_at: float | None = None):
    """beat / half / double / drop-switch on the beat grid (Analysis.beats), from beat 1 of the start."""
    if mode == "beat":
        return B.cut_times(a, start, length, "beats", min_gap_beats=0.5)
    if mode == "half":
        return B.cut_times(a, start, length, "beats", min_gap_beats=0.25, fast_intro=length)
    if mode == "double":
        return B.cut_times(a, start, length, "every_n_beats", every_n=2, min_gap_beats=1.0)
    if mode == "drop-switch":
        sw = switch_at if switch_at is not None and 0 < switch_at < length else length / 2
        pre = B.cut_times(a, start, sw, "every_n_beats", every_n=2, min_gap_beats=1.0)
        post = B.cut_times(
            a, start + sw, length - sw, "beats", min_gap_beats=0.5, fast_intro=B.bar_seconds(a.bpm)
        )
        return pre + [round(sw + c, 4) for c in post]
    raise VariantsError(f"not a grid cut style: {mode}")


def cuts_for_mode(a: B.Analysis, start: float, length: float, mode: str, switch_at: float | None = None):
    if mode == "onset":
        return onset_cuts(a, start, length)
    if mode == "phrase":
        return phrase_cuts(a, start, length)
    return grid_cuts(a, start, length, mode, switch_at)


# ---------------------------------------------------------------------------------------- images


def pick_variant_ids(
    ids: Sequence[str],
    n: int,
    used: Mapping[str, int],
    rng: np.random.Generator,
    scores: Mapping[str, float] | None = None,
) -> list[str]:
    """n ids (at most len(ids)), least used in this batch first; ties go to a seeded draw that leans
    towards a higher taste score (Gumbel noise on the score)."""
    sc = scores or {}
    noise = rng.gumbel(size=len(ids))
    order = sorted(
        range(len(ids)), key=lambda k: (used.get(ids[k], 0), -(4.0 * sc.get(ids[k], 0.0) + noise[k]))
    )
    return [ids[k] for k in order[: max(1, min(n, len(ids)))]]


# ------------------------------------------------------------------------------------------ clips


def clip_themes_of(clips_dir: Path) -> dict[str, frozenset[str]]:
    """clip file name -> themes it is on-theme for (index `setting` + manual tags; `CLIP_SETTING_THEMES`).
    Clips with no index record or an unknown setting are on no theme (never mixed in)."""
    from . import cliplib as CLB

    idx = CLB.load_index(clips_dir)
    if not idx:
        return {}
    tags = CLB.load_tags(clips_dir)
    out: dict[str, frozenset[str]] = {}
    for name, rec in idx.items():
        eff = CLB.effective(rec, tags.get(name))
        th = CLIP_SETTING_THEMES.get(str(eff.get("setting") or ""), frozenset())
        if th and (Path(clips_dir) / name).is_file():
            out[name] = th
    return out


# ----------------------------------------------------------------------------------------- render


def mmss(t: float) -> str:
    m, s = divmod(t, 60.0)
    return f"{int(m)}:{s:04.1f}"


def variant_config(
    song: Path, spec: VariantSpec, fit: str | None, clips_dir: Path, root: Path | None = None
) -> ProjectConfig:
    """Config of one variant: stretch (or --fit), motion none, no captions, no hook text, loop on; the
    insta_2012 style (grade) only when that is the variant's theme."""
    from . import styles as ST

    cfg = ProjectConfig(track=song, name=song.stem, title=song.stem)
    if spec.style:
        ST.apply_style(cfg, ST.resolve_style(spec.style, root or Path.cwd()))
    else:
        cfg.style = ""
    cfg.fit = fit or "stretch"
    cfg.motion = "none"
    cfg.captions = False
    cfg.cut_mode = "beats"
    cfg.cut_every = ""
    cfg.drop_cuts = "off"
    cfg.hook = dataclasses.replace(cfg.hook, text="", flash_intro=False, fast_intro=0.0, push_in_first=False)
    cfg.look = dataclasses.replace(cfg.look, era_look=False, camcorder=False, push_in=False)
    cfg.start, cfg.length, cfg.loop, cfg.seed = spec.start, spec.duration, True, spec.seed
    cfg.themes = list(spec.themes)
    cfg.clips = [clips_dir]
    cfg.clips_ratio = spec.clips_ratio
    return cfg


def variant_title(spec: VariantSpec, card: TitleCardConfig | None) -> TitleCardConfig | None:
    """The user's title card for one variant. Auto beat snap only on the grid cut styles (beat / half /
    double / drop-switch); onset and phrase reels keep the asked seconds. An explicit flag wins."""
    if card is None:
        return None
    if card.snap is None and spec.cut_mode not in GRID_STYLES:
        return dataclasses.replace(card, snap=False)
    return card


def title_plan(spec: VariantSpec, card: TitleCardConfig | None, a: B.Analysis) -> dict:
    """Dry-run / manifest fields of the card for one variant ({} = no card)."""
    vc = variant_title(spec, card)
    if vc is None:
        return {}
    sec, beats = TC.resolve_duration(vc, a.bpm, a.grid is not None)
    return TC.describe(card or vc, sec, beats)


def _clear_old(out: Path) -> None:
    for p in out.glob("v[0-9][0-9]*.mp4"):
        if re.fullmatch(r"v\d{2,}\.mp4", p.name):
            p.unlink()


def label_sheet(sheet: Path, labels: Sequence[str]) -> None:
    """Big `v01` badges on the contact sheet (readable on a phone). No hook text, ever."""
    from PIL import Image, ImageDraw, ImageFont

    from . import preview as PV

    im = Image.open(sheet).convert("RGB")
    draw = ImageDraw.Draw(im)
    cols, *_ = PV.sheet_layout(len(labels))
    try:
        font = ImageFont.load_default(size=40)
    except TypeError:  # Pillow < 10.1
        font = ImageFont.load_default()
    for i, lab in enumerate(labels):
        x, y = PV.thumb_origin(i, cols)
        box = draw.textbbox((x + 8, y + 6), lab, font=font)
        draw.rectangle((box[0] - 6, box[1] - 4, box[2] + 6, box[3] + 4), fill=(0, 0, 0))
        draw.text((x + 8, y + 6), lab, fill=(255, 230, 0), font=font)
    im.save(sheet, quality=90)


def run_variants(
    song: Path,
    batch: Batch,
    lib,
    out_dir: Path,
    analysis: B.Analysis,
    *,
    preview: bool = False,
    silent: bool = False,
    fit: str | None = None,
    clips_dir: Path = Path("media/clips"),
    clip_map: Mapping[str, frozenset[str]] | None = None,
    progress: Callable[[int, int], None] | None = None,
    log: Callable[[str], None] = print,
    sheet: bool = True,
    on_variant: Callable[[str, int, Path], None] | None = None,
    on_stage: Callable[[str], None] | None = None,
    title_card: TitleCardConfig | None = None,
    grade=GRADE_UNSET,
    footage=None,
) -> dict:
    """Render every planned variant into `<out_dir>/<stem>/variants/vNN.mp4`, write manifest.json and the
    first-frame contact sheet. Returns the manifest dict (also written to disk). `on_variant("start" |
    "done", i, path)` (i = 1-based spec index) is called around each encode (live progress).
    `grade` (a Grade, or None) overrides the style's grade when `--grade` was given; omitted = GRADE_UNSET.
    `footage` (a clipled.Footage, `--clip-led`): every reel's body is drawn from the shot pool (shots
    tagged with
    a vibe of the reel's theme), the theme's stills only fill in when it has fewer matching shots than
    cuts."""
    stem = Path(song).stem
    vdir = Path(out_dir) / stem / "variants"
    vdir.mkdir(parents=True, exist_ok=True)
    _clear_old(vdir)
    used: Counter[str] = Counter()
    clip_map = clip_map or {}
    all_clips = CL.load_clips([clips_dir]) if any(s.clips_ratio > 0 for s in batch.specs) else []
    entries: list[dict] = []
    t_batch = time.monotonic()
    for k, spec in enumerate(batch.specs, 1):
        ids = list(batch.pools.get(spec.theme_key, []))
        cfg = variant_config(song, spec, fit, clips_dir)
        cfg.title_card = variant_title(spec, title_card)  # off unless the user gave --title-card
        if grade is not GRADE_UNSET:
            cfg.grade = grade  # --grade overrides the style (none = off, even on insta_2012)
        cuts = cuts_for_mode(analysis, spec.start, spec.duration, spec.cut_mode, spec.switch_at)
        rng = np.random.default_rng([spec.seed, 7])
        scores = {i: float(lib.images[i].get("score", 0.0)) for i in ids}
        pool = pick_variant_ids(ids, min(len(cuts), MAX_POOL), used, rng, scores)
        by_path = {lib.path_of(i): i for i in pool}
        clips = [c for c in all_clips if set(clip_map.get(c.path.name, ())) & set(spec.themes)]
        if spec.clips_ratio > 0 and not clips:
            spec.notes.append("clips_ratio set but no on-theme clips found: stills only")
        t0 = time.monotonic()
        led: dict | None = None
        if footage is not None:  # --clip-led: footage first, this reel's stills only as filler
            from . import clipled as CLD

            picks, led = CLD.plan_material(
                len(cuts), footage.for_themes(spec.themes), [(by_path[p], p) for p in by_path], rng
            )
            CLD.assert_approved(picks, footage.approved, clips_dir)  # renders use approved clips only
            cfg.clips_ratio = 0.0
            plan = CLD.build_plan(cfg, analysis, cuts, picks, spec.seed)
            led.update(CLD.plan_ids(picks), mode="clip_led")
        else:
            plan = R.build_plan(cfg, analysis, list(by_path), spec.seed, None, None, clips or None, cuts=cuts)
        path = vdir / f"{spec.id}.mp4"
        rep: dict = {}
        if on_variant:
            on_variant("start", k, path)
        R.render_plan(
            plan, cfg, path, "preview" if preview else None, progress, rep, silent=silent, on_stage=on_stage
        )
        if on_variant:
            on_variant("done", k, path)
        secs = round(time.monotonic() - t0, 2)
        shown = list(dict.fromkeys(by_path[s.image] for s in plan.shots if s.clip is None))
        reused = [i for i in shown if used[i] > 0]
        used.update(shown)
        clip_ids = list(dict.fromkeys(s.clip.name for s in plan.shots if s.clip is not None))
        e = {
            "id": spec.id,
            "file": str(path),
            "start": spec.start,
            "start_mmss": mmss(spec.start),
            "start_source": spec.start_source,
            "section_id": spec.section_id,
            "duration": round(plan.total, 4),  # output seconds (title card + body)
            "body_duration": round(plan.length, 4),
            "cut_mode": spec.cut_mode,
            "cuts": len(cuts),
            "first_shot_seconds": round(cuts[1] if len(cuts) > 1 else spec.duration, 4),
            "switch_at": spec.switch_at if spec.cut_mode == "drop-switch" else None,
            "theme_key": spec.theme_key,
            "themes": spec.themes,
            "seed": spec.seed,
            "image_ids": shown,
            "reused_ids": reused,
            "reuse_count": len(reused),
            "clip_ids": clip_ids,
            "clips_ratio": spec.clips_ratio if clip_ids else 0.0,
            "clips_ratio_requested": spec.clips_ratio,
            "grade": cfg.grade.preset if cfg.grade else None,
            "style": spec.style,
            "fit": cfg.fit,
            "motion": cfg.motion,
            "captions": cfg.captions,
            "hook_text": "",
            "loop": plan.loop,
            "silent": silent,
            "preview": preview,
            "bpm": round(plan.bpm, 3),
            "loudness": rep,
            "render_seconds": secs,
            "notes": list(spec.notes),
            **(TC.describe(title_card, plan.title, plan.title_beats) if title_card is not None else {}),
        }
        if led is not None:
            e.update({k: v for k, v in led.items() if k != "image_ids"}, clip_ids=led["clip_ids"])
            e["clips_ratio_requested"] = None
        if silent:
            e["ig_music_note"] = IG_NOTE.format(mmss=mmss(spec.start), start=spec.start, dur=plan.total)
        entries.append(e)
        log(
            f"{spec.id}: {spec.section_id} @ {spec.start:.2f}s {plan.length:.2f}s {spec.cut_mode} "
            f"[{spec.theme_key}] seed {spec.seed} clips {len(clip_ids)} -> {path} ({secs:.1f}s)"
        )
    total = round(time.monotonic() - t_batch, 2)
    warnings = list(batch.warnings)
    max_use = max(used.values(), default=0)
    if max_use > 1:
        warnings.append(f"image reuse: {sum(1 for v in used.values() if v > 1)} ids shown in 2+ variants")
    manifest = {
        "song": str(song),
        "stem": stem,
        "count_requested": None,
        "count": len(entries),
        "grid": {
            "trusted": batch.trusted,
            "reason": batch.trust_reason,
            "bpm": round(analysis.bpm, 3),
            "grid_error_ms": analysis.grid.grid_error_ms if analysis.grid else None,
        },
        "palette": {
            "themes": batch.themes,
            "skipped_themes": batch.skipped_themes,
            "cut_modes": batch.modes,
            "lengths": batch.lengths,
        },
        "silent": silent,
        "preview": preview,
        "resolution": "540x960" if preview else "1080x1920",
        "image_use": {"distinct": len(used), "max_per_id": max_use},
        "total_render_seconds": total,
        "warnings": warnings,
        "sheet": None,
        "variants": entries,
    }
    if sheet and entries:
        from . import preview as PV

        reels = [
            PV.Reel(
                Path(e["file"]),
                f"{e['section_id']} {e['cut_mode']} {e['duration']:.1f}s {e['theme_key']}"[:34],
                skip=float(e.get("title_duration") or 0.0),
            )
            for e in entries
        ]
        try:
            sp = PV.contact_sheet(reels, vdir / "variants_sheet.jpg")
            if sp:
                label_sheet(sp, [e["id"] for e in entries])
                manifest["sheet"] = str(sp)
        except Exception as ex:  # a failing sheet only warns
            warnings.append(f"contact sheet failed: {type(ex).__name__}: {ex}")
    (vdir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    if not manifest.get("preview"):  # songs1: tie the reels to their song (registry; never fails a render)
        from .optional import load

        SG = load("songs")
        if SG is not None:
            man: dict = dict(manifest)
            stem = str(man.get("stem") or vdir.parent.name)
            SG.note_files(
                [
                    {**v, "variant_id": f"{stem}-{v.get('id')}", "niche": v.get("theme_key")}
                    for v in man.get("variants") or []
                    if isinstance(v, dict)
                ],
                str(man.get("song") or "") or None,
                source="variants",
            )
    return manifest


def spec_dicts(batch: Batch) -> list[dict]:
    return [asdict(s) for s in batch.specs]

"""Beat / onset detection, ported from b4c8783 (BPM bug fixed).

The resolved BPM (user-given or detected) is returned in `Analysis` and used
everywhere downstream (delta tuning, min-gap, 8-bar sections).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import librosa
import numpy as np

from . import grid as G

HOP = 512
CACHE_VERSION = "g2"  # bump when the grid / structure analysis changes (invalidates cached analyses)


@dataclass
class Analysis:
    bpm: float
    bpm_source: str  # "input" or "detected"
    duration: float
    beats: list[float]  # absolute seconds in the full track
    onsets: list[float]  # absolute seconds in the full track
    energy: list[float] = field(default_factory=list)  # RMS loudness per `energy_hop` seconds (auto start)
    energy_hop: float = 0.25
    grid: G.Grid | None = None  # fixed-tempo grid (None = legacy tracker beats only)
    sections: list[G.Section] = field(default_factory=list)
    loops: list[G.Loop] = field(default_factory=list)

    def structure(self) -> G.Structure:
        return G.Structure(self.sections, self.loops)

    def to_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k not in ("grid", "sections", "loops")}
        d["grid"] = self.grid.to_dict() if self.grid else None
        d["sections"] = [s.__dict__ for s in self.sections]
        d["loops"] = [lp.__dict__ for lp in self.loops]
        return d

    @staticmethod
    def from_dict(d: dict) -> Analysis:
        d = dict(d)
        grid = G.Grid.from_dict(d.pop("grid")) if d.get("grid") else None
        d.pop("grid", None)
        sections = [G.Section(**x) for x in d.pop("sections", [])]
        loops = [G.Loop(**x) for x in d.pop("loops", [])]
        return Analysis(grid=grid, sections=sections, loops=loops, **d)


_BPM_IN_NAME = re.compile(r"(?<![\d.])(\d{2,3}(?:\.\d+)?)\s*[-_ ]?bpm", re.IGNORECASE)


def bpm_hint_from_name(path: Path | str) -> float | None:
    """Known tempo written in a file name (`track_a_71bpm.mp3`, `track 128 BPM.wav`), else None (40-250)."""
    m = _BPM_IN_NAME.search(Path(path).stem)
    if not m:
        return None
    v = float(m.group(1))
    return v if 40.0 <= v <= 250.0 else None


def fold_bpm(bpm: float, lo: float = 60.0, hi: float = 140.0) -> float:
    """Octave correction: halve/double until bpm is inside [lo, hi] (needs hi >= 2*lo)."""
    if bpm <= 0 or hi < 2 * lo:
        return bpm
    while bpm > hi:
        bpm /= 2.0
    while bpm < lo:
        bpm *= 2.0
    return bpm


def estimate_bpm(y: np.ndarray, sr: int) -> float:
    """Tempo from librosa, refined from the median beat interval (librosa's tempo is
    quantised to coarse bins, ~2-3 BPM off on clean material)."""
    tempo, frames = librosa.beat.beat_track(y=y, sr=sr)
    tempo = float(np.atleast_1d(tempo)[0])
    if len(frames) >= 8:
        bt = librosa.frames_to_time(frames, sr=sr)
        # least-squares slope of beat time vs index averages out frame quantisation
        slope = float(np.polyfit(np.arange(len(bt)), bt, 1)[0])
        refined = 60.0 / slope
        if abs(refined - tempo) / tempo < 0.05:
            return refined
    return tempo


def expected_beat_count(bpm: float, duration: float) -> float:
    return bpm / 60.0 * duration


def tune_delta_by_bpm(detected: int, expected: float) -> float:
    tolerance = 0.25
    if detected > expected * (1 + tolerance):
        return 0.3  # too many onsets: raise delta
    if detected < expected * (1 - tolerance):
        return 0.15  # too few: lower delta
    return 0.22


def _onsets(onset_env: np.ndarray, sr: int, delta: float) -> np.ndarray:
    frames = librosa.onset.onset_detect(
        onset_envelope=onset_env, sr=sr, hop_length=HOP, backtrack=False, units="frames", delta=delta, wait=0
    )
    return librosa.frames_to_time(frames, sr=sr, hop_length=HOP)


def analyse_signal(
    y: np.ndarray,
    sr: int,
    input_bpm: float | None = None,
    bpm_range: tuple[float, float] = (60.0, 140.0),
    hint_bpm: float | None = None,
) -> Analysis:
    """Grid analysis first (constant tempo, octave from the kicks); the legacy tracker only when the track
    has no usable pulse. With a grid, `Analysis.beats` IS the fitted grid (no tracker jitter).
    `hint_bpm` (a known tempo, e.g. from the file name) picks the octave; `input_bpm` forces the tempo.
    The grid tempo is cross-checked against librosa's tempogram estimate (`Grid.xcheck_bpm/_agrees`)."""
    duration = float(len(y) / sr)
    fitted = G.analyse_grid(y, sr, input_bpm, bpm_range, hint_bpm)
    legacy_bpm = None
    if fitted is None:
        legacy_bpm = fold_bpm(estimate_bpm(y, sr), *bpm_range)
    bpm = float(input_bpm) if input_bpm else (fitted[0].bpm if fitted else float(legacy_bpm or 120.0))
    source = "input" if input_bpm else "detected"

    _, y_perc = librosa.effects.hpss(y)
    env = librosa.onset.onset_strength(y=y_perc, sr=sr, hop_length=HOP)
    first = _onsets(env, sr, 0.22)
    delta = tune_delta_by_bpm(len(first), expected_beat_count(bpm, duration))
    onsets = _onsets(env, sr, delta)

    if fitted is not None:
        grid, structure = fitted
        beats: list[float] | np.ndarray = grid.beats()
        xc = float(np.atleast_1d(librosa.feature.tempo(onset_envelope=env, sr=sr, hop_length=HOP))[0])
        grid.xcheck_bpm = round(xc, 2)
        grid.xcheck_agrees = G.octave_agrees(xc, grid.bpm, 0.04)
    else:
        grid, structure = None, G.Structure()
        _, beat_frames = librosa.beat.beat_track(
            onset_envelope=env, sr=sr, hop_length=HOP, bpm=bpm, units="frames"
        )
        beats = librosa.frames_to_time(beat_frames, sr=sr, hop_length=HOP)
    hop = 0.25
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=max(1, int(sr * hop)))[0]
    return Analysis(
        bpm=bpm,
        bpm_source=source,
        duration=duration,
        beats=[float(b) for b in beats],
        onsets=[float(o) for o in onsets],
        energy=[round(float(x), 5) for x in rms],
        energy_hop=hop,
        grid=grid,
        sections=structure.sections,
        loops=structure.loops,
    )


def analyse(
    track: Path,
    input_bpm: float | None = None,
    cache_dir: Path | None = None,
    bpm_range: tuple[float, float] = (60.0, 140.0),
    hint_bpm: float | None = None,
) -> Analysis:
    """Analyse a full track (cached on file content + bpm input + hint + analyser version).
    No `hint_bpm` = the tempo in the file name, if any (`track_a_71bpm.mp3` -> 71)."""
    track = Path(track)
    hint = hint_bpm if hint_bpm else bpm_hint_from_name(track)
    cache_file = None
    if cache_dir is not None:
        h = hashlib.sha1(track.read_bytes()).hexdigest()[:16]
        ht = f"_h{hint:g}" if hint and not input_bpm else ""
        cache_file = (
            Path(cache_dir)
            / f"{track.stem}_{h}_{input_bpm}{ht}_{bpm_range[0]:g}-{bpm_range[1]:g}_{CACHE_VERSION}.json"
        )
        if cache_file.exists():
            try:
                cached = Analysis.from_dict(json.loads(cache_file.read_text()))
            except (ValueError, TypeError, KeyError):
                cached = None
            if cached is not None and cached.energy:
                return cached
    y, sr = librosa.load(str(track), sr=None, mono=True)
    result = analyse_signal(y, int(sr), input_bpm, bpm_range, hint)
    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(result.to_dict()))
    return result


def cut_times(
    a: Analysis,
    start: float,
    length: float,
    mode: str = "onsets",
    every_n: int = 2,
    min_gap_beats: float = 0.5,
    fast_intro: float = 0.0,
) -> list[float]:
    """Cut points relative to the segment (always begins with 0.0, all < length).

    Beats are detected on the full track and offset to the segment. `fast_intro` > 0 cuts on every
    half-beat for the first `fast_intro` seconds, then the normal `mode` takes over.
    """
    if mode == "onsets":
        src = a.onsets
    elif mode == "beats":
        src = a.beats
    elif mode == "every_n_beats":
        # Take every Nth beat counted from the first beat inside the segment.
        inside = [b for b in a.beats if start - 1e-3 <= b < start + length]  # start is a grid beat
        src = inside[:: max(1, every_n)]
    else:
        raise ValueError(f"unknown cut mode {mode}")
    min_gap = min_gap_beats * 60.0 / a.bpm
    cuts = [0.0]
    intro = min(max(fast_intro, 0.0), length)
    if intro > 0:
        cuts += _half_beat_cuts(a, start, intro)
    for t in src:
        r = t - start
        if r <= 0 or r >= length or r < intro - 1e-9:
            continue
        if r - cuts[-1] >= min_gap - (1e-3 if intro > 0 else 0.0):
            cuts.append(round(r, 4))
    # Drop a tiny trailing shot so the last shot isn't a strobe frame.
    if len(cuts) > 1 and length - cuts[-1] < min_gap:
        cuts.pop()
    return cuts


def _half_beat_cuts(a: Analysis, start: float, until: float) -> list[float]:
    """Half-beat grid (each beat plus the midpoint to the next) as segment times in (0, until)."""
    grid: list[float] = []
    for b0, b1 in zip(a.beats, a.beats[1:], strict=False):
        grid += [b0, (b0 + b1) / 2.0]
    if a.beats:
        grid.append(a.beats[-1])
    half = 30.0 / a.bpm
    out: list[float] = []
    last = 0.0
    for t in grid:
        r = t - start
        if 0 < r < until - 1e-9 and r - last >= 0.8 * half:
            out.append(round(r, 4))
            last = r
    return out


def bar_seconds(bpm: float, beats_per_bar: int = 4) -> float:
    return beats_per_bar * 60.0 / bpm


def _energy_curve(a: Analysis) -> np.ndarray:
    """Loudness per hop, scaled 0-1. Falls back to onset density when the analysis has no RMS curve."""
    if a.energy:
        e = np.asarray(a.energy, dtype=float)
    else:
        n = max(1, int(a.duration / a.energy_hop) + 1)
        e = np.zeros(n)
        for o in a.onsets:
            e[min(n - 1, int(o / a.energy_hop))] += 1.0
        e = np.convolve(e, np.ones(8) / 8, mode="same")  # ~2 s smoothing
    return e / (e.max() + 1e-9)


def _mean_energy(e: np.ndarray, hop: float, t0: float, t1: float) -> float:
    i0, i1 = max(0, int(t0 / hop)), min(len(e), max(int(t1 / hop), int(t0 / hop) + 1))
    return float(e[i0:i1].mean()) if i1 > i0 else 0.0


def auto_start(a: Analysis, length: float) -> float:
    """Start of the loudest drop / vocal-heavy section that fits `length`, snapped to an estimated downbeat.

    Heuristic (no new dependencies): the bar phase (which beat of 4 is the downbeat) is the one whose beats
    follow the biggest energy jumps; candidates are those downbeats; each is scored by the mean loudness over
    the clip window plus half the jump in loudness versus the 4 s before it (a drop).
    """
    if a.grid is not None:
        drops = [d for d in a.structure().drops() if d.start + length <= a.duration + 1e-9]
        if drops:
            # best drop: loudest window after it plus its jump; ties go to the earlier one
            e = _energy_curve(a)
            hop = a.energy_hop
            best_drop = max(
                drops,
                key=lambda d: (
                    round(
                        _mean_energy(e, hop, d.start, d.start + length)
                        + 0.5
                        * max(
                            0.0,
                            _mean_energy(e, hop, d.start, d.start + 4.0)
                            - _mean_energy(e, hop, d.start - 4.0, d.start),
                        ),
                        3,
                    ),
                    -d.start,
                ),
            )
            return float(best_drop.start)
    hop, e = a.energy_hop, _energy_curve(a)
    beats = [b for b in a.beats if b + length <= a.duration + 1e-9]
    if len(beats) < 4:
        return 0.0
    beat_len = 60.0 / a.bpm

    def rise(b: float) -> float:
        return _mean_energy(e, hop, b, b + 2 * beat_len) - _mean_energy(e, hop, b - 2 * beat_len, b)

    if a.grid is not None:  # the fitted grid knows its downbeats: no phase guess
        bars = [d for d in a.grid.downbeats() if d + length <= a.duration + 1e-9]
        phase, cands = 0, bars or beats[:1]
    else:
        phase = max(range(4), key=lambda p: sum(rise(b) for b in beats[p::4]))
        cands = beats[phase::4]
    best, best_score = cands[0], -1.0
    for b in cands:
        here = _mean_energy(e, hop, b, b + length)
        score = here + 0.5 * max(0.0, _mean_energy(e, hop, b, b + 4.0) - _mean_energy(e, hop, b - 4.0, b))
        if score > best_score + 1e-9:
            best, best_score = b, score
    return float(best)


def loop_length(a: Analysis, start: float, length: float, lo: float = 7.0, hi: float = 20.0) -> float:
    """Clip length whose END lands on a bar boundary (4 beats per bar, counted from the first beat at/after
    `start`; with `start: auto` that beat is the estimated downbeat), within [lo, hi] s.

    Picks the bar end closest to start+length. Only when no bar end fits the window (very slow tempo) does it
    fall back to the nearest beat.
    """
    if a.grid is not None:
        bar = a.grid.bar_period
        if lo - 1e-6 > length:  # asked for a short window: only a grid-exact 2/4/8 bar one is allowed
            n = round(length / bar)
            if n in G.LOOP_BARS and abs(n * bar - length) <= 0.02:
                return round(n * bar, 4)
        d0 = a.grid.snap_downbeat(start, "nearest")
        cands = [
            (n, n * bar)
            for n in range(1, int(hi / bar) + 2)
            if lo - 1e-6 <= n * bar <= hi + 1e-6 and d0 + n * bar <= a.duration + 1e-6
        ]
        if not cands:
            return length
        _, best_len = min(cands, key=lambda c: abs(c[1] - length))
        return round(best_len, 4)
    first = next((i for i, b in enumerate(a.beats) if b >= start - 0.05), None)
    if first is None:
        return length
    ends = [(i - first, b) for i, b in enumerate(a.beats) if lo - 1e-6 <= b - start <= hi + 1e-6]
    if not ends:
        return length
    target = start + length
    bars = [nb for nb in ends if nb[0] % 4 == 0]
    _, best = min(bars or ends, key=lambda nb: abs(nb[1] - target))
    return round(best - start, 4)


FLASH_BURST_MIN, FLASH_BURST_MAX, FLASH_BURST_DEFAULT = 3, 6, 4


def flash_cuts(
    a: Analysis,
    start: float,
    length: float,
    mode: str = "beats",
    every_n: int = 2,
    min_gap_beats: float = 0.5,
    n_burst: int = FLASH_BURST_DEFAULT,
) -> tuple[list[float], int] | None:
    """Cut list for the flash opener (segment-relative) and the burst size actually used, or None.

    Layout (beat = 60/bpm, t = 0 is beat 1 of the segment, normally the drop downbeat): hero [0, 1 beat) =
    one ordinary beat-long shot | burst: `n_burst` QUARTER-beat shots from beat 2, the last one running to
    the next whole beat (n=4 fills beat 2 exactly) | normal cuts from there. The hero is never held longer
    than one beat and never comes back after the burst (user decision 29 Nov: the first still lasts
    exactly as long as every other still). None when the clip is too short.
    """
    n_burst = max(FLASH_BURST_MIN, min(FLASH_BURST_MAX, int(n_burst)))
    first = next((i for i, b in enumerate(a.beats) if b >= start - 0.05), None)
    if first is None:
        return None
    beat = 60.0 / a.bpm
    burst_end = 1.0 + n_burst / 4.0  # in beats
    back = math.ceil(
        burst_end - 1e-9
    )  # whole beat where the normal cuts take over (last burst shot <= 1 beat)
    if first + back >= len(a.beats):
        return None
    d = a.beats[first + back] - start
    if d > length * 0.6:
        return None
    hero_in = a.beats[first + 1] - start
    cuts = [0.0] + [round(hero_in + j * beat / 4, 4) for j in range(n_burst)]
    rest = cut_times(a, start + d, length - d, mode, every_n, min_gap_beats)
    cuts += [round(d + c, 4) for c in rest]
    return cuts, n_burst


def cap_first_cut(
    cuts: list[float], a: Analysis, start: float, length: float, max_beats: float
) -> list[float]:
    """Make sure the first cut comes within ~`max_beats` beats (a quarter beat of slack, e.g. an onset just
    after the beat): otherwise insert the last grid beat at most `max_beats` after the segment start
    (every_n_beats 4, sparse onsets...). Planned cuts closer than half a beat to the inserted one are
    dropped, so the fix never creates a strobe."""
    if a.bpm <= 0 or max_beats <= 0:
        return cuts
    beat = 60.0 / a.bpm
    limit = max_beats * beat
    nxt = cuts[1] if len(cuts) > 1 else length
    if nxt <= limit + 0.25 * beat + 1e-3:
        return cuts
    cand = [b - start for b in a.beats if 0.5 * beat - 1e-3 <= b - start <= limit + 1e-3]
    t = round(cand[-1] if cand else limit, 4)
    if t >= length - 0.5 * beat:
        return cuts
    return [0.0, t, *(c for c in cuts[1:] if c - t >= 0.5 * beat - 1e-3)]

"""Fixed-tempo beat grid, downbeats, phrases, sections and loop candidates (electronic music, 4/4).

Pipeline (CPU only, numpy/scipy/librosa):
1. Kick-emphasised onset envelope: zero-phase low-pass (< LOW_HZ), short-window RMS, positive derivative.
   Tracks with no low end (clicks, hats only) fall back to the full-band envelope (`env_source = "full"`).
2. Tempo seeds from the envelope autocorrelation; each seed and its octaves (x2, /2) become a candidate.
   Every candidate is refined as a CONTINUOUS bpm: comb search on the envelope, then a robust least-squares
   line through the kick onsets (t_n = offset + n * period).
3. Octave choice = the candidate whose grid best fits the kick onsets (F1 of precision: kicks on the grid,
   and recall: grid beats that carry a kick). A slow grid cannot explain kicks between its beats; a fast
   grid has empty beats. A weak prior for the project's bpm range only breaks near ties.
4. Bar phase (which grid beat is beat 1) from kick strength, snare/clap backbeat and low-end novelty.
5. Phrases (8 / 16 bars), sections (intro, build, drop, breakdown, verse, outro) and loop candidates
   (2 / 4 / 8 bar windows, `seam_score` 0-1, 1 = perfect) all sit exactly on grid downbeats.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import librosa
import numpy as np
import scipy.signal as sps

SR = 22050  # analysis sample rate
ENV_HOP = 64  # samples per envelope frame (2.9 ms)
LOW_HZ = 150.0
MID_BAND = (250.0, 4000.0)
BEATS_PER_BAR = 4
PHRASE_BARS = 8
LOOP_BARS = (2, 4, 8)
LOOP_TOP = 24  # loop candidates kept on the Analysis
SEAM_MIN = 0.6  # a section is a "loop candidate" when a window starting on it scores at least this
BPM_LO, BPM_HI = 55.0, 220.0
FEEL_RANGE = (120.0, 175.0)  # EDM cutting feel: near-tied octaves (F1 within FEEL_PRIOR) go to this range
FEEL_PRIOR = 0.05
HINT_BONUS = 0.5  # a known bpm (file name / expected_bpm) decides the octave; the tempo is still fitted
HINT_TOL = 0.04  # a candidate within 4% of the hint matches it
ONSET_LAG = (
    0.0078  # s: the RMS-derivative onset peaks this much BEFORE the attack (measured on synthetic kicks)
)


# --------------------------------------------------------------------------------------------- data


@dataclass
class Section:
    label: str  # intro | build | drop | breakdown | verse | outro
    start: float  # EXACT grid downbeat (s)
    bars: int
    duration: float
    energy: float  # 0-1, mean loudness relative to the track's loud parts
    start_bar: int  # 0-based bar index from the first downbeat
    name: str = ""  # drop1, drop2... (drops only)
    loop_candidate: bool = False
    loop_rank: int = 0  # best-ranked loop window starting here (0 = none)


@dataclass
class Loop:
    rank: int
    start: float  # EXACT grid downbeat
    bars: int  # 2 / 4 / 8
    duration: float  # bars * bar_period
    seam_score: float  # 0-1, 1 = perfect seam match (last beat vs first beat spectrum, loudness, low end)
    score: float  # ranking score = seam + bonuses (drop start, phrase aligned, 4/8 bars, energy)
    start_bar: int
    drop_start: bool
    phrase_aligned: bool
    energy: float


@dataclass
class Grid:
    bpm: float
    offset: float  # time of grid beat 0 (the first beat at/after 0), in [0, beat_period)
    beat_period: float
    downbeat_phase: int  # grid beat index n (mod 4) that is beat 1 of the bar
    grid_error_ms: float  # median |kick onset - nearest grid beat| (matched kicks)
    grid_error_mean_ms: float = 0.0
    matched_fraction: float = 0.0  # share of kick onsets within tolerance of the grid
    duration: float = 0.0
    n_kicks: int = 0
    env_source: str = "low"  # low (kick band) | full
    octave_reason: str = ""
    bpm_candidates: list[dict[str, Any]] = field(default_factory=list)
    phrase_phase: int = 0  # bar index (mod 8, from the first downbeat) that starts an 8-bar phrase
    phrase16_phase: int = 0  # bar index (mod 16) that starts a 16-bar phrase
    bpm_hint: float | None = None  # known bpm (file name `_71bpm`, expected_bpm) used for the octave
    hint_agrees: bool | None = None  # the fitted tempo is within HINT_TOL of the hint (None = no hint)
    xcheck_bpm: float = 0.0  # independent librosa tempogram estimate (0 = not run)
    xcheck_agrees: bool | None = None  # xcheck matches the grid tempo up to an octave (x0.5, x1, x2)

    # ---- grid beats
    @property
    def bar_period(self) -> float:
        return BEATS_PER_BAR * self.beat_period

    @property
    def n_beats(self) -> int:
        return max(0, int(math.floor((self.duration - self.offset) / self.beat_period + 1e-9)) + 1)

    def beat_time(self, n: int) -> float:
        return self.offset + n * self.beat_period

    def beats(self) -> list[float]:
        return [self.beat_time(n) for n in range(self.n_beats)]

    @property
    def first_downbeat_index(self) -> int:
        return self.downbeat_phase % BEATS_PER_BAR

    def downbeat_time(self, bar: int) -> float:
        """Start of 0-based bar `bar` (bar 0 = first downbeat at/after 0)."""
        return self.beat_time(self.first_downbeat_index + BEATS_PER_BAR * bar)

    @property
    def n_bars(self) -> int:
        k = self.first_downbeat_index
        return max(0, (self.n_beats - k) // BEATS_PER_BAR)

    def downbeats(self) -> list[float]:
        return [self.downbeat_time(b) for b in range(self.n_bars)]

    # ---- snapping
    def beat_index(self, t: float) -> float:
        return (t - self.offset) / self.beat_period

    def snap_beat(self, t: float, mode: str = "nearest") -> float:
        """Grid beat time nearest to / at-or-before (`prev`) / at-or-after (`next`) t."""
        x = self.beat_index(t)
        n = {"nearest": round(x), "prev": math.floor(x + 1e-6), "next": math.ceil(x - 1e-6)}[mode]
        return self.beat_time(max(0, int(n)))

    def snap_downbeat(self, t: float, mode: str = "nearest") -> float:
        """Downbeat (beat 1 of a bar) nearest to / before / after t."""
        k, bp = self.first_downbeat_index, BEATS_PER_BAR
        x = (self.beat_index(t) - k) / bp
        b = {"nearest": round(x), "prev": math.floor(x + 1e-6), "next": math.ceil(x - 1e-6)}[mode]
        return self.downbeat_time(max(0, int(b)))

    def position(self, t: float) -> dict[str, Any]:
        """Where t sits on the grid: 1-based `bar` (0 = before the first downbeat), `beat` 1-4, and the
        signed distance in ms from that beat (positive = after it)."""
        n = int(math.floor(self.beat_index(t) + 1e-6))
        n = max(n, 0)
        rel = n - self.first_downbeat_index
        bar = rel // BEATS_PER_BAR + 1 if rel >= 0 else 0
        beat = rel % BEATS_PER_BAR + 1
        return {"bar": bar, "beat": beat, "after_ms": (t - self.beat_time(n)) * 1000.0, "beat_index": n}

    def bar_of(self, t: float) -> int:
        """0-based index of the bar whose downbeat is nearest to t."""
        return round((self.snap_downbeat(t) - self.downbeat_time(0)) / self.bar_period)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Grid:
        return Grid(**d)


@dataclass
class Structure:
    sections: list[Section] = field(default_factory=list)
    loops: list[Loop] = field(default_factory=list)

    def drops(self) -> list[Section]:
        return [s for s in self.sections if s.label == "drop" and s.name]


# ---------------------------------------------------------------------------------- envelopes


def _bandpass(y: np.ndarray, sr: int, lo: float | None, hi: float | None) -> np.ndarray:
    nyq = sr / 2.0
    if lo is None and hi is not None:
        sos = sps.butter(4, hi / nyq, "lowpass", output="sos")
    elif lo is not None and hi is None:
        sos = sps.butter(4, lo / nyq, "highpass", output="sos")
    else:
        sos = sps.butter(4, [lo / nyq, hi / nyq], "bandpass", output="sos")  # type: ignore[operator]
    return np.asarray(sps.sosfiltfilt(sos, y), dtype=np.float32)


def _rms_frames(x: np.ndarray, frame: int = 512, hop: int = ENV_HOP) -> np.ndarray:
    r = librosa.feature.rms(y=x, frame_length=frame, hop_length=hop, center=True)[0]
    return np.asarray(r, dtype=np.float64)


def _onset_from_rms(rms: np.ndarray, lag: int = 2) -> np.ndarray:
    c = np.sqrt(rms)
    d = np.zeros_like(c)
    d[lag:] = c[lag:] - c[:-lag]
    return np.maximum(d, 0.0)


@dataclass
class Features:
    """Everything the grid / structure stages derive from the audio once."""

    sr: int
    duration: float
    low_onset: np.ndarray  # kick-band onset strength per ENV_HOP frame
    mid_onset: np.ndarray  # snare / clap band onset strength
    low_rms: np.ndarray
    full_rms: np.ndarray
    env_source: str
    mel: np.ndarray  # (n_mels, frames) log-mel, hop MEL_HOP
    mel_rms: np.ndarray = field(default_factory=lambda: np.zeros(0))

    @property
    def frame_s(self) -> float:
        return ENV_HOP / self.sr


MEL_HOP = 512


def extract_features(y: np.ndarray, sr: int = SR) -> Features:
    y = np.asarray(y, dtype=np.float32)
    low = _bandpass(y, sr, None, LOW_HZ)
    mid = _bandpass(y, sr, *MID_BAND)
    low_rms, mid_rms, full_rms = _rms_frames(low), _rms_frames(mid), _rms_frames(y)
    ratio = float(np.sqrt(np.mean(low**2)) / (np.sqrt(np.mean(y**2)) + 1e-12))
    src = "low" if ratio >= 0.05 else "full"
    kick_onset = _onset_from_rms(low_rms if src == "low" else full_rms)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=2048, hop_length=MEL_HOP, n_mels=48, fmax=8000)
    logmel = np.log1p(mel * 10.0)
    return Features(
        sr=sr,
        duration=float(len(y) / sr),
        low_onset=kick_onset,
        mid_onset=_onset_from_rms(mid_rms),
        low_rms=low_rms,
        full_rms=full_rms,
        env_source=src,
        mel=np.asarray(logmel, dtype=np.float32),
    )


# ------------------------------------------------------------------------------- tempo / grid


def _peaks(env: np.ndarray, frame_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Kick onsets: (times s with sub-frame refinement, strengths). Threshold relative to the loud kicks."""
    if len(env) < 8 or env.max() <= 0:
        return np.zeros(0), np.zeros(0)
    sm = np.convolve(env, np.hanning(5) / np.hanning(5).sum(), mode="same")
    ref = float(np.percentile(sm, 99.0))
    if ref <= 0:
        return np.zeros(0), np.zeros(0)
    idx, _ = sps.find_peaks(sm, height=0.2 * ref, distance=max(1, int(0.08 / frame_s)))
    if len(idx) == 0:
        return np.zeros(0), np.zeros(0)
    # parabolic refinement
    a, b, c = sm[idx - 1], sm[idx], sm[np.minimum(idx + 1, len(sm) - 1)]
    den = a - 2 * b + c
    shift = np.where(np.abs(den) > 1e-12, 0.5 * (a - c) / den, 0.0)
    shift = np.clip(shift, -0.5, 0.5)
    return (idx + shift) * frame_s + ONSET_LAG, sm[idx] / ref


def _seeds(env: np.ndarray, frame_s: float) -> list[float]:
    """Coarse tempo seeds (bpm) from the envelope autocorrelation, comb-summed over harmonics."""
    x = env - env.mean()
    n = len(x)
    if n < 64 or not np.any(x):
        return []
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    ac = ac / (ac[0] + 1e-12)
    bpms = np.arange(BPM_LO, BPM_HI, 0.25)
    lags = 60.0 / bpms / frame_s

    def at(lag: np.ndarray) -> np.ndarray:
        ok = lag < n - 2
        out = np.zeros_like(lag)
        out[ok] = np.interp(lag[ok], np.arange(n), ac)
        return out

    score = at(lags) + 0.5 * at(2 * lags) + 0.25 * at(4 * lags)
    pk, _ = sps.find_peaks(score, distance=int(2.0 / 0.25))
    pk = pk[np.argsort(score[pk])[::-1]][:4]
    return [float(bpms[i]) for i in pk]


def _comb_fit(
    env: np.ndarray, frame_s: float, bpm0: float, span: float, duration: float
) -> tuple[float, float, float]:
    """Best (bpm, offset, score): maximise the mean smoothed envelope on the grid, bpm within +-span."""
    k = max(1, int(round(0.012 / frame_s)))
    ker = np.exp(-0.5 * (np.arange(-3 * k, 3 * k + 1) / k) ** 2)
    sm = np.convolve(env, ker / ker.sum(), mode="same")
    times = np.arange(len(sm)) * frame_s
    best = (bpm0, 0.0, -1.0)
    step = 0.02 if bpm0 < 100 else 0.03
    for bpm in np.arange(bpm0 * (1 - span), bpm0 * (1 + span) + 1e-9, step):
        period = 60.0 / bpm
        offs = np.arange(0.0, period, 0.008)
        n = np.arange(int(duration / period))
        t = offs[:, None] + period * n[None, :]
        vals = np.interp(t.ravel(), times, sm).reshape(t.shape).mean(axis=1)
        j = int(np.argmax(vals))
        if vals[j] > best[2]:
            best = (float(bpm), float(offs[j]), float(vals[j]))
    return best


def _lsq_refine(
    kt: np.ndarray, ks: np.ndarray, bpm: float, offset: float, fixed_bpm: bool, iters: int = 5
) -> tuple[float, float]:
    """Robust weighted line fit t = offset + n * period through kicks assigned to grid beats."""
    period = 60.0 / bpm
    for i in range(iters):
        tol = max(0.02, min(0.06, 0.15 * period) * (0.6 ** min(i, 3)))
        n = np.round((kt - offset) / period)
        res = kt - (offset + n * period)
        m = np.abs(res) < tol
        if m.sum() < (4 if not fixed_bpm else 2):
            break
        w = ks[m]
        if fixed_bpm:
            offset += float(np.average(res[m], weights=w))
            continue
        nn, tt = n[m], kt[m]
        if len(np.unique(nn)) < 4:
            offset += float(np.average(res[m], weights=w))
            continue
        slope, icpt = np.polyfit(nn, tt, 1, w=np.sqrt(w))
        period, offset = float(slope), float(icpt)
    return 60.0 / period, offset


def _fit_quality(kt: np.ndarray, bpm: float, offset: float, duration: float) -> dict[str, float]:
    period = 60.0 / bpm
    tol = min(0.04, 0.12 * period)
    if len(kt) == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "error_ms": 0.0, "error_mean_ms": 0.0}
    n = np.round((kt - offset) / period)
    res = np.abs(kt - (offset + n * period))
    hit = res < tol
    precision = float(hit.mean())
    grid_n = int((duration - offset) / period) + 1
    covered = len(np.unique(n[hit])) if hit.any() else 0
    recall = min(1.0, covered / max(1, grid_n))
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    err = res[hit] * 1000.0 if hit.any() else np.array([0.0])
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "error_ms": float(np.median(err)),
        "error_mean_ms": float(np.mean(err)),
    }


def fit_tempo(
    feat: Features,
    input_bpm: float | None = None,
    bpm_range: tuple[float, float] = (60.0, 140.0),
    hint_bpm: float | None = None,
) -> Grid | None:
    """Continuous bpm + phase for a constant-tempo track, octave chosen by kick fit. None if no pulse.

    Octave score = kick F1 + 0.02 inside `bpm_range` + FEEL_PRIOR inside FEEL_RANGE (only without a hint)
    + HINT_BONUS for the candidate matching `hint_bpm` (a known tempo, e.g. from the file name)."""
    env, fs, dur = feat.low_onset, feat.frame_s, feat.duration
    kt, ks = _peaks(env, fs)
    if len(kt) < 4:
        return None
    if input_bpm:
        seeds = [float(input_bpm)]
    else:
        seeds = _seeds(env, fs)
        if hint_bpm:
            seeds = [float(hint_bpm), *seeds]
        if not seeds:
            return None
    cands: list[float] = []
    for s in seeds:
        for f in (0.5, 1.0, 2.0):
            b = s * f
            if BPM_LO <= b <= BPM_HI and all(abs(b - c) / c > 0.03 for c in cands):
                cands.append(b)
    results: list[dict[str, Any]] = []
    lo, hi = bpm_range
    for b0 in cands:
        if input_bpm:
            bpm, off = float(input_bpm), _comb_fit(env, fs, float(input_bpm), 0.0005, dur)[1]
            bpm, off = _lsq_refine(kt, ks, bpm, off, True)
            bpm = float(input_bpm)
        else:
            bpm, off, _ = _comb_fit(env, fs, b0, 0.025, dur)
            bpm, off = _lsq_refine(kt, ks, bpm, off, False)
        q = _fit_quality(kt, bpm, off, dur)
        prior = 0.02 if lo <= bpm <= hi else 0.0
        if hint_bpm and not input_bpm:
            prior += HINT_BONUS if abs(bpm - hint_bpm) / hint_bpm <= HINT_TOL else 0.0
        elif FEEL_RANGE[0] <= bpm <= FEEL_RANGE[1]:
            prior += FEEL_PRIOR
        results.append({"bpm": bpm, "offset": off, **q, "score": q["f1"] + prior})
    # merge near-duplicates (two seeds converging on the same tempo)
    uniq: list[dict[str, Any]] = []
    for r in sorted(results, key=lambda r: -r["score"]):
        if all(abs(r["bpm"] - u["bpm"]) / u["bpm"] > 0.02 for u in uniq):
            uniq.append(r)
    best = uniq[0]
    period = 60.0 / best["bpm"]
    off = best["offset"] % period
    others = uniq[1:]
    if input_bpm:
        reason = f"bpm given by the user ({input_bpm:g}); only the phase was fitted"
    elif others:
        o = others[0]
        lead = (
            f"{best['bpm']:.2f} bpm chosen by the known tempo "
            if hint_bpm and o["f1"] > best["f1"]
            else f"{best['bpm']:.2f} bpm fits the {feat.env_source}-band kicks best "
        )
        reason = (
            lead + f"(F1 {best['f1']:.2f}: {best['precision'] * 100:.0f}% of kicks on the grid, "
            f"{best['recall'] * 100:.0f}% of grid beats carry a kick) vs {o['bpm']:.2f} bpm "
            f"(F1 {o['f1']:.2f}: {o['precision'] * 100:.0f}% / {o['recall'] * 100:.0f}%)"
        )
    else:
        reason = f"only one candidate tempo ({best['bpm']:.2f} bpm)"
    agrees = None
    if hint_bpm and not input_bpm:
        agrees = abs(best["bpm"] - hint_bpm) / hint_bpm <= HINT_TOL
        reason += (
            f"; matches the known {hint_bpm:g} bpm"
            if agrees
            else f"; WARNING: known bpm {hint_bpm:g} does not fit the kicks (set bpm: to force it)"
        )
    cand_out = [
        {
            "bpm": round(r["bpm"], 3),
            "chosen": r is best,
            "f1": round(r["f1"], 3),
            "precision": round(r["precision"], 3),
            "recall": round(r["recall"], 3),
            "error_ms": round(r["error_ms"], 2),
        }
        for r in uniq
    ]
    return Grid(
        bpm=float(best["bpm"]),
        offset=float(off),
        beat_period=60.0 / float(best["bpm"]),
        downbeat_phase=0,
        grid_error_ms=round(float(best["error_ms"]), 2),
        grid_error_mean_ms=round(float(best["error_mean_ms"]), 2),
        matched_fraction=round(float(best["precision"]), 3),
        duration=dur,
        n_kicks=len(kt),
        env_source=feat.env_source,
        octave_reason=reason,
        bpm_candidates=cand_out,
        bpm_hint=float(hint_bpm) if hint_bpm and not input_bpm else None,
        hint_agrees=agrees,
    )


# --------------------------------------------------------------------------------- downbeats


def _z(v: np.ndarray) -> np.ndarray:
    """Relative deviation from the mean (not a z-score: a flat pattern must stay flat, not amplify noise)."""
    m = float(np.mean(v))
    return (v - m) / m if m > 1e-9 else np.zeros_like(v)


def _env_at(env: np.ndarray, frame_s: float, t: np.ndarray, tol: float) -> np.ndarray:
    """Max of env within +-tol of each time."""
    w = max(1, int(round(tol / frame_s)))
    pad = np.pad(env, (w, w))
    from numpy.lib.stride_tricks import sliding_window_view

    mx = sliding_window_view(pad, 2 * w + 1).max(axis=1)
    i = np.clip(np.round(t / frame_s).astype(int), 0, len(env) - 1)
    return mx[i]


def detect_downbeat_phase(feat: Features, g: Grid) -> int:
    """Which grid beat (mod 4) is beat 1: kick accent + snare/clap backbeat + low-end novelty at bar lines."""
    fs = feat.frame_s
    bt = np.array(g.beats())
    if len(bt) < 8:
        return 0
    tol = min(0.05, 0.2 * g.beat_period)
    low = _env_at(feat.low_onset, fs, bt, tol)
    mid = _env_at(feat.mid_onset, fs, bt, tol)
    cls = np.arange(len(bt)) % BEATS_PER_BAR
    lc = np.array([low[cls == c].mean() if (cls == c).any() else 0.0 for c in range(4)])
    mc = np.array([mid[cls == c].mean() if (cls == c).any() else 0.0 for c in range(4)])
    zl, zm = _z(lc), _z(mc)
    # loudness per beat (low + full) for novelty across bar lines
    idx = np.clip(np.round(bt / fs).astype(int), 0, len(feat.full_rms) - 1)
    e = feat.low_rms[idx] / (feat.low_rms.max() + 1e-12) + feat.full_rms[idx] / (feat.full_rms.max() + 1e-12)
    nov = np.zeros(len(bt))
    for n in range(4, len(bt) - 4):
        nov[n] = abs(e[n : n + 4].mean() - e[n - 4 : n].mean())
    nc = np.array([nov[cls == c].sum() for c in range(4)])
    zn = _z(nc)
    score = np.zeros(4)
    for p in range(4):
        back = zm[(p + 1) % 4] + zm[(p + 3) % 4] - zm[p] - zm[(p + 2) % 4]
        score[p] = 1.0 * zl[p] + 0.5 * back + 1.0 * zn[p]
    return int(np.argmax(score))


# --------------------------------------------------------------------- bars, phrases, sections


@dataclass
class BarFeatures:
    rms: np.ndarray  # per bar, 0-1 relative to the loud bars
    low: np.ndarray
    energy: np.ndarray  # 0.5 rms + 0.5 low


def bar_features(feat: Features, g: Grid) -> BarFeatures:
    fs = feat.frame_s
    nb = g.n_bars
    rms, low = np.zeros(nb), np.zeros(nb)
    for b in range(nb):
        i0 = int(g.downbeat_time(b) / fs)
        i1 = max(i0 + 1, int(min(g.downbeat_time(b) + g.bar_period, feat.duration) / fs))
        rms[b] = float(feat.full_rms[i0:i1].mean()) if i1 <= len(feat.full_rms) else 0.0
        low[b] = float(feat.low_rms[i0:i1].mean()) if i1 <= len(feat.low_rms) else 0.0
    if nb:
        rms = rms / (np.percentile(rms, 95) + 1e-12)
        low = low / (np.percentile(low, 95) + 1e-12)
    rms, low = np.clip(rms, 0, 1.5), np.clip(low, 0, 1.5)
    return BarFeatures(rms, low, 0.5 * rms + 0.5 * low)


def _novelty(x: np.ndarray, b: int, w: int = 4) -> float:
    if b <= 0 or b >= len(x):
        return 0.0
    before = x[max(0, b - w) : b]
    after = x[b : b + w]
    return float(after.mean() - before.mean()) if len(before) and len(after) else 0.0


def find_phrase_phase(bf: BarFeatures, size: int) -> int:
    nb = len(bf.energy)
    if nb < size + 1:
        return 0
    sc = [sum(abs(_novelty(bf.energy, b)) for b in range(q, nb, size) if b > 0) for q in range(size)]
    return int(np.argmax(sc))


DROP_JUMP = 0.2  # energy / low-end jump (0-1 scale) across the phrase line


def detect_sections(feat: Features, g: Grid) -> list[Section]:
    bf = bar_features(feat, g)
    nb = len(bf.energy)
    if nb < 2:
        return []
    q = g.phrase_phase
    starts = [b for b in range(nb) if b % PHRASE_BARS == q]
    if not starts or starts[0] != 0:
        starts = [0] + starts  # the (partial) lead-in before the first phrase line is its own phrase
    ends = starts[1:] + [nb]
    ph: list[dict[str, Any]] = []
    for s, e in zip(starts, ends, strict=True):
        seg = slice(s, e)
        k = max(1, (e - s) // 2)
        ph.append(
            {
                "s": s,
                "e": e,
                "energy": float(bf.energy[seg].mean()),
                "low": float(bf.low[seg].mean()),
                "slope": float(bf.energy[e - k : e].mean() - bf.energy[s : s + k].mean()),
                "head": float(bf.energy[s : s + min(4, e - s)].mean()),
                "head_low": float(bf.low[s : s + min(4, e - s)].mean()),
            }
        )
    mx = max(p["energy"] for p in ph) or 1.0
    for p in ph:
        p["rel"] = p["energy"] / mx
    labels: list[str] = []
    drop_start = [False] * len(ph)
    for i, p in enumerate(ph):
        if i == 0:
            continue
        before_e = float(bf.energy[max(0, p["s"] - 4) : p["s"]].mean())
        before_l = float(bf.low[max(0, p["s"] - 4) : p["s"]].mean())
        jump = p["head"] - before_e
        ljump = p["head_low"] - before_l
        if jump >= DROP_JUMP and ljump >= DROP_JUMP and p["head"] >= 0.55 * 1.0 and p["rel"] >= 0.6:
            drop_start[i] = True
    # a drop phrase run continues while the energy stays high
    cur_drop_e = 0.0
    for i, p in enumerate(ph):
        if drop_start[i]:
            labels.append("drop")
            cur_drop_e = p["energy"]
            continue
        prev = labels[-1] if labels else ""
        nxt_drop = i + 1 < len(ph) and drop_start[i + 1]
        if prev == "drop" and p["energy"] >= 0.8 * cur_drop_e and p["low"] >= 0.5:
            labels.append("drop")
        elif nxt_drop and i > 0:
            labels.append("build")
        elif i == 0:
            labels.append("intro")
        elif prev == "drop" or prev == "breakdown":
            labels.append("breakdown")
        elif prev in ("intro", ""):
            labels.append(
                "intro"
                if not any(drop_start) or i < next(j for j, d in enumerate(drop_start) if d)
                else "verse"
            )
        else:
            labels.append("verse")
    # tail: low-energy phrases after the last drop become the outro
    last = len(ph) - 1
    if len(ph) > 2 and labels[last] in ("breakdown", "verse") and ph[last]["rel"] < 0.5 and any(drop_start):
        labels[last] = "outro"
    secs: list[Section] = []
    drops = 0
    for i, (p, lab) in enumerate(zip(ph, labels, strict=True)):
        if secs and secs[-1].label == lab and not drop_start[i]:
            secs[-1].bars += p["e"] - p["s"]
            continue
        sec = Section(lab, g.downbeat_time(p["s"]), p["e"] - p["s"], 0.0, 0.0, p["s"])
        if lab == "drop":
            drops += 1
            sec.name = f"drop{drops}"
        secs.append(sec)
    for sec in secs:
        sec.duration = round(sec.bars * g.bar_period, 4)
        sec.energy = round(
            float(bf.energy[sec.start_bar : sec.start_bar + sec.bars].mean() / max(bf.energy.max(), 1e-9)), 3
        )
    return secs


# ----------------------------------------------------------------------------------------- loops


def _beat_vec(feat: Features, t0: float, t1: float) -> np.ndarray:
    hop_s = MEL_HOP / feat.sr
    i0 = max(0, int(t0 / hop_s))
    i1 = min(feat.mel.shape[1], max(i0 + 1, int(t1 / hop_s)))
    return np.asarray(feat.mel[:, i0:i1].mean(axis=1))


def _cos_dist(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return 0.0 if na < 1e-9 and nb < 1e-9 else 1.0
    return float(max(0.0, 1.0 - np.dot(a, b) / (na * nb)))


def _mean_rms(arr: np.ndarray, fs: float, t0: float, t1: float) -> float:
    i0 = max(0, int(t0 / fs))
    i1 = min(len(arr), max(i0 + 1, int(t1 / fs)))
    return float(arr[i0:i1].mean()) if i1 > i0 else 0.0


def seam_score(feat: Features, g: Grid, start_bar: int, bars: int) -> float:
    """0-1 seam match of the window [start, start + bars): 1 = perfect, 0 = nothing alike.

    Compares the end of the window with its start at the SAME bar position (so a kick-on-1 vs snare-on-4
    difference does not count against a perfectly periodic loop): the last beat vs beat 4 of the first bar,
    and beat 1 of the first bar vs beat 1 of the last bar (log-mel cosine distance), plus the relative
    loudness and low-end difference of the last beat vs beat 4 of the first bar. A window whose end sounds
    like its start, with a similar level, flows back into itself. Windows that run off the end score 0.
    """
    if start_bar < 0 or start_bar + bars > g.n_bars:
        return 0.0
    p = g.beat_period
    t0 = g.downbeat_time(start_bar)
    t1 = t0 + bars * g.bar_period
    last = _beat_vec(feat, t1 - p, t1)  # last beat (beat 4 of the last bar)
    same_pos = _beat_vec(feat, t0 + 3 * p, t0 + 4 * p)  # beat 4 of the first bar
    first = _beat_vec(feat, t0, t0 + p)  # first beat (beat 1 of the first bar)
    last_bar_head = _beat_vec(feat, t1 - 4 * p, t1 - 3 * p)  # beat 1 of the last bar
    spec = 0.5 * _cos_dist(last, same_pos) + 0.5 * _cos_dist(first, last_bar_head)
    fs = feat.frame_s
    rl = _mean_rms(feat.full_rms, fs, t1 - p, t1)
    rf = _mean_rms(feat.full_rms, fs, t0 + 3 * p, t0 + 4 * p)
    ll = _mean_rms(feat.low_rms, fs, t1 - p, t1)
    lf = _mean_rms(feat.low_rms, fs, t0 + 3 * p, t0 + 4 * p)
    rel = abs(rl - rf) / (max(rl, rf) + 1e-9)
    lrel = abs(ll - lf) / (max(ll, lf) + 1e-9)
    # spectral distance is small for similar material: stretch it so ordinary differences matter
    dist = 0.5 * min(1.0, spec * 4.0) + 0.25 * rel + 0.25 * lrel
    return float(max(0.0, min(1.0, 1.0 - dist)))


def rank_loops(feat: Features, g: Grid, sections: list[Section], top: int = LOOP_TOP) -> list[Loop]:
    bf = bar_features(feat, g)
    drops = {s.start_bar for s in sections if s.label == "drop" and s.name}
    out: list[Loop] = []
    for bars in LOOP_BARS:
        for b in range(0, g.n_bars - bars + 1):
            seam = seam_score(feat, g, b, bars)
            if seam <= 0:
                continue
            en = float(bf.energy[b : b + bars].mean() / max(bf.energy.max(), 1e-9))
            is_drop = b in drops
            aligned = (b - g.phrase_phase) % PHRASE_BARS == 0 and bars in (4, 8)
            bonus = 0.12 * is_drop + 0.06 * aligned + (0.03 if bars in (4, 8) else 0.0) + 0.1 * en
            out.append(
                Loop(
                    rank=0,
                    start=g.downbeat_time(b),
                    bars=bars,
                    duration=round(bars * g.bar_period, 4),
                    seam_score=round(seam, 3),
                    score=round(0.75 * seam + bonus, 4),
                    start_bar=b,
                    drop_start=is_drop,
                    phrase_aligned=aligned,
                    energy=round(en, 3),
                )
            )
    out.sort(key=lambda lp: (-lp.score, lp.start_bar, lp.bars))
    # one window per start bar: keep the best, so the list is not 3 copies of the same start
    seen: set[int] = set()
    keep: list[Loop] = []
    for lp in out:
        if lp.start_bar in seen:
            continue
        seen.add(lp.start_bar)
        keep.append(lp)
    keep = keep[:top]
    for i, lp in enumerate(keep, 1):
        lp.rank = i
    return keep


def analyse_structure(feat: Features, g: Grid) -> Structure:
    secs = detect_sections(feat, g)
    loops = rank_loops(feat, g, secs)
    for s in secs:
        best = next((lp for lp in loops if lp.start_bar == s.start_bar and lp.seam_score >= SEAM_MIN), None)
        if best is not None:
            s.loop_candidate, s.loop_rank = True, best.rank
    return Structure(secs, loops)


def analyse_grid(
    y: np.ndarray,
    sr: int,
    input_bpm: float | None = None,
    bpm_range: tuple[float, float] = (60.0, 140.0),
    hint_bpm: float | None = None,
) -> tuple[Grid, Structure] | None:
    """Full pass: tempo + octave + phase + downbeats + phrases + sections + loops. None = no usable pulse."""
    if sr != SR:
        y = librosa.resample(np.asarray(y, dtype=np.float32), orig_sr=sr, target_sr=SR)
    feat = extract_features(y, SR)
    g = fit_tempo(feat, input_bpm, bpm_range, hint_bpm)
    if g is None or g.n_beats < 8:
        return None
    g.downbeat_phase = detect_downbeat_phase(feat, g)
    bf = bar_features(feat, g)
    g.phrase_phase = find_phrase_phase(bf, PHRASE_BARS)
    g.phrase16_phase = find_phrase_phase(bf, 2 * PHRASE_BARS)
    return g, analyse_structure(feat, g)


def octave_agrees(a: float, b: float, tol: float = 0.03) -> bool:
    """a and b are the same tempo up to an octave (x0.5, x1, x2) within `tol`."""
    if a <= 0 or b <= 0:
        return False
    return any(abs(a * f - b) / b <= tol for f in (0.5, 1.0, 2.0))


def section_at(structure: Structure, t: float) -> Section | None:
    cur = None
    for s in structure.sections:
        if s.start <= t + 1e-6:
            cur = s
    return cur

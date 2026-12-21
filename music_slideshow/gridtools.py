"""Reports and no-video checks for the beat grid: sections table, click-track wav, onset-envelope png."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .audio import beats as B
from .audio import grid as G

CLICK_BEAT_HZ, CLICK_DOWN_HZ = 1000.0, 1800.0


def grid_summary(a: B.Analysis) -> dict[str, Any]:
    g = a.grid
    assert g is not None
    rejected = [
        c
        for c in g.bpm_candidates
        if not c["chosen"] and any(abs(c["bpm"] / g.bpm - r) < 0.03 for r in (0.5, 2.0))
    ]
    return {
        "bpm": round(g.bpm, 3),
        "bpm_source": a.bpm_source,
        "beat_period": round(g.beat_period, 5),
        "bar_period": round(g.bar_period, 4),
        "offset": round(g.offset, 4),
        "downbeat_phase": g.downbeat_phase,
        "first_downbeat": round(g.downbeat_time(0), 4),
        "phrase_phase_bars": g.phrase_phase,
        "grid_error_ms": g.grid_error_ms,
        "grid_error_mean_ms": g.grid_error_mean_ms,
        "kick_match": g.matched_fraction,
        "env_source": g.env_source,
        "octave_candidates": g.bpm_candidates,
        "octave_rejected": [c["bpm"] for c in rejected],  # the x2 / x0.5 alternatives
        "other_candidates": [c["bpm"] for c in g.bpm_candidates if not c["chosen"] and c not in rejected],
        "octave_reason": g.octave_reason,
        "duration": round(a.duration, 3),
        "bars": g.n_bars,
    }


def sections_json(a: B.Analysis) -> dict[str, Any]:
    g = a.grid
    assert g is not None
    return {
        "grid": grid_summary(a),
        "sections": [
            {
                "label": s.label,
                "name": s.name or s.label,
                "start": round(s.start, 4),
                "bar": s.start_bar + 1,
                "bars": s.bars,
                "duration": s.duration,
                "energy": s.energy,
                "loop_candidate": s.loop_candidate,
                "loop_rank": s.loop_rank,
            }
            for s in a.sections
        ],
        "loops": [
            {
                "rank": lp.rank,
                "token": f"loop{lp.rank}",
                "start": round(lp.start, 4),
                "bar": lp.start_bar + 1,
                "bars": lp.bars,
                "duration": lp.duration,
                "seam_score": lp.seam_score,
                "score": lp.score,
                "drop_start": lp.drop_start,
                "phrase_aligned": lp.phrase_aligned,
                "energy": lp.energy,
            }
            for lp in a.loops
        ],
    }


def format_report(a: B.Analysis, top: int = 10) -> str:
    g = a.grid
    assert g is not None
    s = grid_summary(a)
    rej = ", ".join(f"{b:g}" for b in s["octave_rejected"]) or "none"
    lines = [
        f"BPM {g.bpm:.3f} ({a.bpm_source}); rejected octave(s): {rej}",
        f"  {g.octave_reason}",
        f"grid offset {g.offset:.4f}s  beat {g.beat_period * 1000:.2f} ms  bar {g.bar_period:.3f}s  "
        f"downbeat = grid beat {g.downbeat_phase} (mod 4), first downbeat {g.downbeat_time(0):.3f}s",
        f"grid-fit error: median {g.grid_error_ms:.1f} ms, mean {g.grid_error_mean_ms:.1f} ms "
        f"({g.matched_fraction * 100:.0f}% of {g.n_kicks} {g.env_source}-band onsets on the grid)",
        "",
        f"{'section':<10} {'start':>9} {'bar':>4} {'bars':>4} {'dur':>7} {'energy':>6}  loop candidate",
    ]
    for sec in a.sections:
        name = sec.name or sec.label
        loop = f"yes (loop{sec.loop_rank})" if sec.loop_candidate else "no"
        lines.append(
            f"{name:<10} {sec.start:>8.3f}s {sec.start_bar + 1:>4} {sec.bars:>4} {sec.duration:>6.2f}s "
            f"{sec.energy:>6.2f}  {loop}"
        )
    lines += [
        "",
        "loop candidates (seam: 0-1, 1 = perfect; rank score adds drop-start / phrase / energy bonuses):",
        f"{'rank':<6} {'start':>9} {'bar':>4} {'bars':>4} {'dur':>7} {'seam':>5} {'score':>6}  notes",
    ]
    for lp in a.loops[:top]:
        notes = [n for n, on in (("drop start", lp.drop_start), ("phrase-aligned", lp.phrase_aligned)) if on]
        lines.append(
            f"loop{lp.rank:<2} {lp.start:>8.3f}s {lp.start_bar + 1:>4} {lp.bars:>4} {lp.duration:>6.3f}s "
            f"{lp.seam_score:>5.2f} {lp.score:>6.2f}  {', '.join(notes)}"
        )
    return "\n".join(lines)


# ------------------------------------------------------------------------------- check-grid


def _click(sr: int, hz: float, dur: float, amp: float) -> np.ndarray:
    n = int(dur * sr)
    t = np.arange(n) / sr
    return (amp * np.sin(2 * np.pi * hz * t) * np.exp(-t * (6.0 / dur))).astype(np.float32)


def click_mix(y: np.ndarray, sr: int, g: G.Grid, t0: float, length: float, gain: float = 0.5) -> np.ndarray:
    """Excerpt y[t0 : t0 + length] with an audible click on every grid beat (a longer, higher, louder double
    click on downbeats). Click times come straight from the grid, so any offset in the grid is audible."""
    i0 = int(round(t0 * sr))
    n = int(round(length * sr))
    out = np.array(y[i0 : i0 + n], dtype=np.float32, copy=True)
    beat, down = _click(sr, CLICK_BEAT_HZ, 0.03, gain), _click(sr, CLICK_DOWN_HZ, 0.07, min(1.0, gain * 1.6))
    downs = {round(t, 4) for t in g.downbeats()}
    for t in g.beats():
        if t < t0 - 0.1 or t >= t0 + length:
            continue
        c = down if round(t, 4) in downs else beat
        j = int(round((t - t0) * sr))
        lo, hi = max(0, j), min(len(out), j + len(c))
        if hi > lo:
            out[lo:hi] += c[lo - j : hi - j]
    peak = float(np.abs(out).max())
    return out / peak * 0.95 if peak > 0.95 else out


def plot_envelope(
    y: np.ndarray,
    sr: int,
    g: G.Grid,
    t0: float,
    length: float,
    path: Path,
    size: tuple[int, int] = (1600, 520),
) -> Path:
    """PNG: low-band onset envelope of the excerpt with grid beat (grey) and downbeat (red) lines and the
    detected kick onsets (dots). Drawn with PIL (no matplotlib dependency)."""
    from PIL import Image, ImageDraw

    i0 = int(round(t0 * sr))
    seg = np.asarray(y[i0 : i0 + int(round(length * sr))], dtype=np.float32)
    if sr != G.SR:
        import librosa

        seg = librosa.resample(seg, orig_sr=sr, target_sr=G.SR)
    feat = G.extract_features(seg, G.SR)
    env = feat.low_onset
    fs = feat.frame_s
    kt, ks = G._peaks(env, fs)
    w, h = size
    left, right, top, bottom = 50, 20, 30, 40
    img = Image.new("RGB", size, (18, 18, 22))
    d = ImageDraw.Draw(img)
    pw, ph = w - left - right, h - top - bottom
    span = max(length, 1e-6)

    def x_of(t: float) -> float:
        return left + (t / span) * pw

    ref = float(np.percentile(env, 99.5)) if env.size and env.max() > 0 else 1.0
    pts = [
        (x_of(i * fs), top + ph - min(1.0, float(v) / ref) * ph * 0.95)
        for i, v in enumerate(env)
        if i * fs <= span
    ]
    if len(pts) > 1:
        d.line(pts, fill=(90, 200, 255), width=1)
    downs = {round(t, 4) for t in g.downbeats()}
    for t in g.beats():
        r = t - t0
        if 0 <= r <= span:
            x = x_of(r)
            is_down = round(t, 4) in downs
            d.line(
                [(x, top), (x, top + ph)],
                fill=(255, 80, 80) if is_down else (120, 120, 130),
                width=2 if is_down else 1,
            )
            if is_down:
                d.text((x + 3, top + 2), f"bar {g.bar_of(t) + 1}", fill=(255, 140, 140))
    for t in kt:
        if 0 <= t <= span:
            d.ellipse([x_of(t) - 3, top + ph - 6, x_of(t) + 3, top + ph], fill=(255, 220, 80))
    d.rectangle([left, top, left + pw, top + ph], outline=(70, 70, 80))
    step = 1 if span <= 12 else 2
    for sec in range(0, int(span) + 1, step):
        x = x_of(sec)
        d.line([(x, top + ph), (x, top + ph + 4)], fill=(150, 150, 160))
        d.text((x - 10, top + ph + 6), f"{t0 + sec:.1f}s", fill=(170, 170, 180))
    d.text(
        (left, 8),
        f"low-band onset env | {g.bpm:.3f} bpm  offset {g.offset:.4f}s  median error {g.grid_error_ms:.1f} ms"
        "  |  grey = beat, red = downbeat, dots = kick onsets",
        fill=(230, 230, 235),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path


def check_grid(
    a: B.Analysis, song: Path, start: float, length: float, out_dir: Path
) -> dict[str, str | float]:
    """Write `<out_dir>/check_grid_<start>.wav|png`. No video."""
    import librosa
    import soundfile as sf

    g = a.grid
    assert g is not None
    y, sr = librosa.load(str(song), sr=None, mono=True)
    sr = int(sr)
    length = max(0.5, min(length, a.duration - start))
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{start:.3f}".replace(".", "_")
    wav = out_dir / f"check_grid_{tag}.wav"
    png = out_dir / f"check_grid_{tag}.png"
    sf.write(str(wav), click_mix(y, sr, g, start, length), sr)
    plot_envelope(y, sr, g, start, length, png)
    return {"wav": str(wav), "png": str(png), "start": round(start, 4), "length": round(length, 3)}

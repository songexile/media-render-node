"""Beat-sync metrics of a rendered reel (or of audio + cut times): `measure-beats`.

Independent of the render pipeline's own grid: beats are detected again from the REEL's audio with librosa
(percussive onset strength, tempogram tempo, dynamic-programming beat tracker, each beat refined to the
local onset peak, then a constant-tempo line fit). When the source song + start are given, the pipeline grid
of the song (bars / downbeats) is reported next to it.

Reported: BPM, beat times, every cut vs the nearest beat (ms), mean / max |offset|, first-cut time, last cut
and audio end vs a bar line, and the loop seam (end -> start): sample jump vs normal sample steps, loudness
step, spectral distance vs typical neighbouring windows, and the picture difference last frame -> frame 0.
"""

from __future__ import annotations

import json
import math
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import librosa
import numpy as np

from .render import ffmpeg_exe

SR = 22050
HOP = 128  # 5.8 ms onset frames
SEAM_SR = 44100
REFINE_S = 0.035  # a beat moves to the onset peak within +-35 ms
FEEL_RANGE = (90.0, 180.0)  # octave used for cut checks (double a slow tempo, halve a very fast one)


def decode_audio(path: Path, sr: int = SR, channels: int = 1, length: float | None = None) -> np.ndarray:
    """float32 PCM of a file's first audio stream ((n,) mono or (n, channels)); empty when it has none."""
    cmd = [ffmpeg_exe(), "-v", "error", "-i", str(path), "-vn", "-f", "f32le", "-ac", str(channels)]
    cmd += ["-ar", str(sr)] + (["-t", f"{length:.4f}"] if length else []) + ["-"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    y = np.frombuffer(raw, np.float32)
    return y if channels == 1 else y.reshape(-1, channels)


def video_info(path: Path) -> dict[str, float]:
    """fps, video duration (frames / fps) and frame count, read by decoding (no ffprobe needed)."""
    from .check import _probe_fps

    fps = _probe_fps(path)
    raw = subprocess.run(
        [ffmpeg_exe(), "-v", "error", "-i", str(path), "-an", "-vf", "scale=16:16", "-pix_fmt", "gray"]
        + ["-f", "rawvideo", "-"],
        capture_output=True,
    ).stdout
    n = len(raw) // 256
    return {"fps": float(fps), "frames": float(n), "duration": n / fps}


def _feel(bpm: float) -> float:
    lo, hi = FEEL_RANGE
    while bpm < lo:
        bpm *= 2
    while bpm > hi:
        bpm /= 2
    return bpm


def detect_beats(y: np.ndarray, sr: int = SR) -> dict[str, Any]:
    """Independent beat estimate of a (short) mono signal: {bpm, beats, beats_fit, method}."""
    if len(y) < sr:  # under a second: nothing to track
        return {"bpm": 0.0, "beats": [], "beats_fit": [], "method": "none"}
    y = np.asarray(y, dtype=np.float32)
    _, perc = librosa.effects.hpss(y)
    env = librosa.onset.onset_strength(y=perc, sr=sr, hop_length=HOP)
    tempo = float(np.atleast_1d(librosa.feature.tempo(onset_envelope=env, sr=sr, hop_length=HOP))[0])
    tempo = _feel(tempo) if tempo > 0 else 120.0
    _, frames = librosa.beat.beat_track(
        onset_envelope=env, sr=sr, hop_length=HOP, bpm=tempo, tightness=400, trim=False
    )
    ft = librosa.frames_to_time(np.arange(len(env)), sr=sr, hop_length=HOP)
    w = max(1, round(REFINE_S * sr / HOP))
    beats = []
    for f in frames:
        a, b = max(0, int(f) - w), min(len(env), int(f) + w + 1)
        beats.append(float(ft[a + int(np.argmax(env[a:b]))]))
    beats = sorted(set(round(b, 4) for b in beats))
    if len(beats) >= 4:
        # constant-tempo line through the refined beats (median-robust: drop the worst 20% and refit)
        n = np.round((np.asarray(beats) - beats[0]) / (60.0 / tempo))
        t = np.asarray(beats)
        p = np.polyfit(n, t, 1)
        res = np.abs(t - np.polyval(p, n))
        keep = res <= np.quantile(res, 0.8) + 1e-9
        if keep.sum() >= 3:
            p = np.polyfit(n[keep], t[keep], 1)
        period, off = float(p[0]), float(p[1])
        bpm = 60.0 / period
        k0 = math.ceil((0 - off) / period - 1e-9)
        k1 = math.floor((len(y) / sr - off) / period + 1e-9)
        fit = [round(off + k * period, 4) for k in range(k0, k1 + 1)]
    else:
        bpm, fit = tempo, beats
    return {"bpm": round(bpm, 3), "beats": beats, "beats_fit": fit, "method": "librosa hpss+tempogram+dp"}


def offsets_ms(cuts: Sequence[float], beats: Sequence[float]) -> list[float]:
    """Signed ms from each cut to the nearest beat (cut - beat)."""
    b = np.asarray(beats, dtype=float)
    if not len(b):
        return [math.inf for _ in cuts]
    return [round(float((c - b[np.argmin(np.abs(b - c))]) * 1000.0), 2) for c in cuts]


def _stats(off: Sequence[float]) -> dict[str, float | None]:
    a = np.abs(np.asarray([o for o in off if math.isfinite(o)], dtype=float))
    if not len(a):
        return {"mean_abs_ms": None, "max_abs_ms": None, "n": 0}
    return {"mean_abs_ms": round(float(a.mean()), 2), "max_abs_ms": round(float(a.max()), 2), "n": len(a)}


def bar_offset_ms(t: float, bar: float, origin: float = 0.0) -> float:
    """Signed ms from t to the nearest bar line origin + k * bar."""
    k = round((t - origin) / bar)
    return round((t - origin - k * bar) * 1000.0, 2)


def seam_metrics(path: Path, duration: float) -> dict[str, float]:
    """Audio end -> start continuity when the file is played in a loop (trimmed to the video duration, like
    a player looping the picture). jump_ratio = |x[0] - x[-1]| / 99th percentile of |x[i+1] - x[i]| (<= ~1 =
    no click); loud_step_db = level of the first 20 ms vs the last 20 ms; spectral_ratio = log-spectrum
    distance across the seam / median distance between neighbouring windows inside the clip (~1 = seam
    sounds like any other moment)."""
    y = decode_audio(path, SEAM_SR, 2, duration)
    n = min(len(y), round(duration * SEAM_SR))
    y = y[:n]
    if n < SEAM_SR // 2:
        return {}
    d = np.abs(np.diff(y, axis=0))
    p99 = float(np.quantile(d, 0.99)) + 1e-9
    jump = float(np.max(np.abs(y[0] - y[-1])))
    w20 = round(0.02 * SEAM_SR)
    rms = lambda x: float(np.sqrt(np.mean(x**2)) + 1e-9)  # noqa: E731
    step_db = 20 * math.log10(rms(y[:w20]) / rms(y[-w20:]))
    mono = y.mean(axis=1)
    win = 2048

    def spec(x: np.ndarray) -> np.ndarray:
        return np.log1p(np.abs(np.fft.rfft(x * np.hanning(len(x)))))

    def dist(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.linalg.norm(a - b) / (np.linalg.norm(a) + np.linalg.norm(b) + 1e-9))

    seam = dist(spec(mono[-win:]), spec(mono[:win]))
    inner = [
        dist(spec(mono[i - win : i]), spec(mono[i : i + win])) for i in range(win, n - win, max(win, n // 60))
    ]
    med = float(np.median(inner)) if inner else seam
    return {
        "jump_ratio": round(jump / p99, 3),
        "jump_abs": round(jump, 5),
        "loud_step_db": round(step_db, 2),
        "spectral_ratio": round(seam / (med + 1e-9), 3),
    }


def frame_seam(path: Path, fps: float, n_frames: int) -> float:
    """Mean abs grey difference (0-255) between the last frame and frame 0 (a hard cut is ~30-90)."""
    raw = subprocess.run(
        [ffmpeg_exe(), "-v", "error", "-i", str(path), "-an", "-vf", "scale=72:128", "-pix_fmt", "gray"]
        + ["-f", "rawvideo", "-"],
        capture_output=True,
    ).stdout
    fr = np.frombuffer(raw, np.uint8).reshape(-1, 128, 72).astype(np.float32)
    if len(fr) < 2:
        return 0.0
    return round(float(np.abs(fr[-1] - fr[0]).mean()), 2)


def measure(
    cuts: Sequence[float],
    length: float,
    beats: Sequence[float],
    bpm: float,
    bar: float | None = None,
    bar_origin: float = 0.0,
    fps: float | None = None,
    frame_rule: str = "nearest",
) -> dict[str, Any]:
    """Core numbers from cut times (segment-relative, first = 0.0) and beat times (same clock).
    `fps` quantises each cut to the frame it appears on (render.cut_frame), as a viewer sees it."""
    shown = [c for c in cuts if c > 1e-6]
    if fps:
        from .render import cut_frame

        if frame_rule == "ceil":  # renders made before BEAT_V2 switched on the next frame
            shown = [math.ceil(c * fps - 1e-6) / fps for c in shown]
        else:
            shown = [cut_frame(c, int(round(fps))) / fps for c in shown]
    bar = bar or (4 * 60.0 / bpm if bpm > 0 else None)
    off = offsets_ms(shown, beats)
    b = np.asarray(sorted(beats), dtype=float)
    quarter = (
        np.sort(((b[:-1, None] * (1 - np.arange(4) / 4)) + b[1:, None] * (np.arange(4) / 4)).ravel())
        if len(b) > 1
        else b
    )
    off_q = offsets_ms(shown, list(quarter))
    first = shown[0] if shown else None
    beat = 60.0 / bpm if bpm > 0 else None
    res: dict[str, Any] = {
        "n_cuts": len(shown),
        "cuts": [round(c, 4) for c in shown],
        "offsets_ms": off,
        **_stats(off),
        "quarter_beat": {"offsets_ms": off_q, **_stats(off_q)},
        "on_beat_fraction": round(sum(abs(o) <= 1000.0 / (fps or 30) for o in off) / max(1, len(off)), 3),
        "first_cut_s": round(first, 4) if first is not None else None,
        "first_cut_beats": round(first / beat, 2) if (first is not None and beat) else None,
        "last_cut_s": round(shown[-1], 4) if shown else None,
        "length_s": round(length, 4),
        "tail_after_last_cut_s": round(length - shown[-1], 4) if shown else None,
    }
    if bar:
        res["bar_s"] = round(bar, 4)
        res["last_cut_vs_bar_ms"] = bar_offset_ms(shown[-1], bar, bar_origin) if shown else None
        res["end_vs_bar_ms"] = bar_offset_ms(length, bar, bar_origin)
        res["length_bars"] = round((length - bar_origin) / bar, 3)
    return res


def measure_video(
    video: Path,
    cuts: Sequence[float] | None = None,
    song: Path | None = None,
    start: float | None = None,
    cache_dir: Path | None = None,
    frame_rule: str = "nearest",
) -> dict[str, Any]:
    """Everything for one reel. `cuts` (planned, segment-relative) win over the frame-difference cuts;
    with `song` + `start` the song's pipeline grid gives the bar lines and a second set of offsets."""
    from . import check as C

    video = Path(video)
    info = video_info(video)
    fps, dur = info["fps"], info["duration"]
    _, found = C.detect_video_cuts(video)
    y = decode_audio(video, SR, 1, dur)
    det = detect_beats(y, SR)
    res: dict[str, Any] = {
        "video": str(video),
        "fps": fps,
        "video_duration_s": round(dur, 4),
        "audio_duration_s": round(len(decode_audio(video, SEAM_SR, 1)) / SEAM_SR, 4),
        "detected": {"bpm": det["bpm"], "method": det["method"], "beats": det["beats"]},
        "cut_source": "plan" if cuts else "video frame difference",
        "video_cuts": [round(c, 4) for c in found],
    }
    use = list(cuts) if cuts else [0.0, *found]
    beats_ref = det["beats_fit"] or det["beats"]
    grid_bar, origin = None, 0.0
    if song is not None and start is not None:
        from .audio import beats as B

        a = B.analyse(Path(song), None, cache_dir, (60.0, 140.0))
        if a.grid is not None:
            g = a.grid
            grid_bar = g.bar_period
            origin = g.snap_downbeat(start) - start
            rel = [b - start for b in a.beats if start - 1 <= b <= start + dur + 1]
            res["song_grid"] = {
                "bpm": round(g.bpm, 3),
                "start": start,
                "start_offset_from_downbeat_ms": round(-origin * 1000, 2),
                **{
                    k: v
                    for k, v in measure(use, dur, rel, g.bpm, g.bar_period, origin, fps, frame_rule).items()
                    if k
                    in ("offsets_ms", "mean_abs_ms", "max_abs_ms", "n", "quarter_beat", "on_beat_fraction")
                },
            }
    res.update(measure(use, dur, beats_ref, det["bpm"] or 120.0, grid_bar, origin, fps, frame_rule))
    res["frame_rule"] = frame_rule
    if cuts:
        vo = offsets_ms(found, beats_ref)
        res["video_cut_offsets"] = {"offsets_ms": vo, **_stats(vo)}
    if beats_ref:
        res["first_detected_beat_s"] = round(min(b for b in det["beats"]) if det["beats"] else 0.0, 4)
    res["seam_audio"] = seam_metrics(video, dur)
    res["seam_frame_diff"] = frame_seam(video, fps, int(info["frames"]))
    return res


def load_cuts(path: Path) -> tuple[list[float], float | None]:
    """Cut list (+ song start when present) from a cuts json: {"cuts": [...], "start": s}, a make-song /
    render --json result (first variant's `cuts`), or a bare list."""
    d = json.loads(Path(path).read_text())
    if isinstance(d, list):
        return [float(x) for x in d], None
    if "cuts" in d:
        return [float(x) for x in d["cuts"]], d.get("start")
    for key in ("results", "variants"):
        for r in d.get(key) or []:
            if r.get("cuts"):
                return [float(x) for x in r["cuts"]], r.get("start", r.get("song_start"))
    raise ValueError(f"no cut list in {path}")


def summary(m: dict[str, Any]) -> str:
    sa = m.get("seam_audio", {})
    lines = [
        f"{Path(m['video']).name}: {m['video_duration_s']:.3f}s video, {m['audio_duration_s']:.3f}s audio, "
        f"{m['fps']:g} fps",
        f"  detected BPM {m['detected']['bpm']} ({m['detected']['method']}); cuts from {m['cut_source']}",
        f"  {m['n_cuts']} cuts vs the reel's own beats: mean |offset| {m['mean_abs_ms']} ms, "
        f"max {m['max_abs_ms']} ms",
        f"  vs quarter-beat grid: mean {m['quarter_beat']['mean_abs_ms']} ms, max "
        f"{m['quarter_beat']['max_abs_ms']} ms; on the beat (<= 1 frame): {m['on_beat_fraction'] * 100:.0f}%",
        f"  first cut {m['first_cut_s']} s ({m['first_cut_beats']} beats); last cut {m['last_cut_s']} s, "
        f"tail {m['tail_after_last_cut_s']} s",
    ]
    if "song_grid" in m:
        sg = m["song_grid"]
        lines.append(
            f"  song grid {sg['bpm']} BPM: mean |offset| {sg['mean_abs_ms']} ms, max {sg['max_abs_ms']} ms; "
            f"quarter-beat grid mean {sg['quarter_beat']['mean_abs_ms']} ms, max "
            f"{sg['quarter_beat']['max_abs_ms']} ms; on the beat {sg['on_beat_fraction'] * 100:.0f}%"
        )
    if "bar_s" in m:
        lines.append(
            f"  bar {m['bar_s']} s: length {m['length_bars']} bars, end vs bar line {m['end_vs_bar_ms']} ms, "
            f"last cut vs bar line {m['last_cut_vs_bar_ms']} ms"
        )
    if sa:
        lines.append(
            f"  loop seam: jump {sa['jump_ratio']}x normal step, level step {sa['loud_step_db']} dB, "
            f"spectral {sa['spectral_ratio']}x typical; picture diff last->first {m['seam_frame_diff']}"
        )
    return "\n".join(lines)

"""Loudness: measure integrated LUFS / true peak and normalise PCM to a target (CPU, ffmpeg only).

The song section of a render is brought to `target_lufs` (default -14 integrated) with a limiter so the
true peak stays at or under `true_peak_db` (default -1 dBTP). Normalisation is a static gain (no dynamic
EQ/compression of the material) followed by `alimiter`, applied on the decoded soundtrack before it is
encoded; the video stream is never touched.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass

import numpy as np

SR = 44100
SILENCE_LUFS = -69.0  # ebur128 reports -70 for digital silence: nothing to normalise
MAX_GAIN_DB = 30.0
LIMITER_MARGIN_DB = 0.5  # limiter ceiling sits this far under the true-peak target (lookahead limiter is
# sample-peak, AAC adds a little overshoot)


@dataclass(frozen=True)
class Measure:
    lufs: float  # integrated loudness, -inf when silent
    true_peak: float  # dBTP, -inf when silent


def _ffmpeg() -> str:
    from .render import ffmpeg_exe

    return ffmpeg_exe()


def _f32(pcm: np.ndarray) -> bytes:
    return np.ascontiguousarray(pcm, dtype=np.float32).tobytes()


def measure(pcm: np.ndarray, sr: int = SR) -> Measure:
    """Integrated LUFS (BS.1770 / EBU R128, gated) and true peak of (samples, 2) float PCM."""
    if len(pcm) < sr // 2 or not np.any(pcm):
        return Measure(float("-inf"), float("-inf"))
    r = subprocess.run(
        [_ffmpeg(), "-hide_banner", "-nostats", "-f", "f32le", "-ar", str(sr), "-ac", "2", "-i", "-"]
        + ["-af", "ebur128=peak=true", "-f", "null", "-"],
        input=_f32(pcm),
        capture_output=True,
    )
    txt = r.stderr.decode(errors="replace")
    summary = txt[txt.rfind("Summary:") :] if "Summary:" in txt else txt
    li = re.search(r"\bI:\s*(-?[\d.]+|-inf)\s*LUFS", summary)
    tp = re.search(r"Peak:\s*(-?[\d.]+|-inf)\s*dBFS", summary)
    lufs = float(li[1]) if li else float("-inf")
    peak = float(tp[1]) if tp else float("-inf")
    if lufs <= SILENCE_LUFS:
        lufs = float("-inf")
    return Measure(lufs, peak)


def limit(pcm: np.ndarray, ceiling_db: float, sr: int = SR) -> np.ndarray:
    """Lookahead limiter (alimiter, no auto-level) so peaks stay at or under `ceiling_db` dBFS."""
    lim = float(10 ** (ceiling_db / 20))
    r = subprocess.run(
        [_ffmpeg(), "-v", "error", "-f", "f32le", "-ar", str(sr), "-ac", "2", "-i", "-"]
        + ["-af", f"alimiter=limit={lim:.5f}:attack=5:release=50:level=0", "-f", "f32le", "-ac", "2", "-"],
        input=_f32(pcm),
        capture_output=True,
        check=True,
    )
    out = np.frombuffer(r.stdout, np.float32).reshape(-1, 2)
    return (
        out[: len(pcm)]
        if len(out) >= len(pcm)
        else np.concatenate([out, np.zeros((len(pcm) - len(out), 2), np.float32)])
    )


def normalise(
    pcm: np.ndarray, target_lufs: float, true_peak_db: float = -1.0, sr: int = SR, measure_from: int = 0
) -> tuple[np.ndarray, dict[str, float | None]]:
    """Gain `pcm` to `target_lufs` integrated (measured from sample `measure_from`), then limit to
    `true_peak_db`. Returns (pcm, report).

    Report keys: in_lufs, gain_db, lufs, true_peak (after). Silent input is returned unchanged (all None).
    """
    m = measure(pcm[measure_from:], sr)  # loudness of the section that counts; the gain covers all of pcm
    if not np.isfinite(m.lufs):
        return pcm, {"in_lufs": None, "gain_db": 0.0, "lufs": None, "true_peak": None}
    gain = float(np.clip(target_lufs - m.lufs, -MAX_GAIN_DB, MAX_GAIN_DB))
    out = (pcm * np.float32(10 ** (gain / 20))).astype(np.float32)
    ceiling = true_peak_db - LIMITER_MARGIN_DB
    if m.true_peak + gain > ceiling:
        out = limit(out, ceiling, sr)
    after = measure(out[measure_from:], sr)
    return out, {
        "in_lufs": round(m.lufs, 2),
        "gain_db": round(gain, 2),
        "lufs": round(after.lufs, 2) if np.isfinite(after.lufs) else None,
        "true_peak": round(after.true_peak, 2) if np.isfinite(after.true_peak) else None,
    }


def parse_target(value: object) -> float | None:
    """CLI/YAML loudness value: a number in LUFS, or off / none / false / no = None (do not normalise)."""
    from .config import ConfigError

    if value is None or value is False:
        return None
    if isinstance(value, str) and value.strip().lower() in ("off", "none", "false", "no", ""):
        return None
    try:
        v = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise ConfigError(f"loudness must be a number in LUFS or 'off' (got {value!r})") from None
    return v

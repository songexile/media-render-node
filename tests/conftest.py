import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def make_click_track(bpm: float, seconds: float = 20.0, sr: int = 22050) -> np.ndarray:
    y = np.zeros(int(seconds * sr), dtype=np.float32)
    step = int(sr * 60 / bpm)
    click = (np.hanning(200) * np.sin(2 * np.pi * 1500 * np.arange(200) / sr)).astype(np.float32)
    for i in range(0, len(y) - 200, step):
        y[i : i + 200] += click
    return y


@pytest.fixture(scope="session")
def click_wav(tmp_path_factory):
    import soundfile as sf

    p = tmp_path_factory.mktemp("audio") / "click120.wav"
    sf.write(p, make_click_track(120, 25.0), 22050)
    return p


@pytest.fixture()
def image_dir(tmp_path):
    d = tmp_path / "imgs"
    d.mkdir()
    rng = np.random.default_rng(0)
    for i, (w, h) in enumerate([(400, 300), (250, 190), (300, 400), (640, 480), (200, 200)]):
        arr = (rng.random((h, w, 3)) * 255).astype(np.uint8)
        arr[:, : w // 2] //= 2
        Image.fromarray(arr).save(d / f"img{i}.jpg")
    return d


@pytest.fixture()
def has_ffprobe():
    if not shutil.which("ffprobe"):
        pytest.skip("ffprobe not available")


def _kick(sr: int, amp: float = 1.0) -> np.ndarray:
    t = np.arange(int(0.18 * sr)) / sr
    f = 50 + 90 * np.exp(-t * 40)
    ph = 2 * np.pi * np.cumsum(f) / sr
    return (amp * np.sin(ph) * np.exp(-t * 18)).astype(np.float32)


def _snare(sr: int, amp: float = 0.6, seed: int = 1) -> np.ndarray:
    n = int(0.14 * sr)
    t = np.arange(n) / sr
    noise = np.random.default_rng(seed).standard_normal(n)
    return (amp * noise * np.exp(-t * 30) * 0.5).astype(np.float32)


def _hat(sr: int, amp: float = 0.15, seed: int = 2) -> np.ndarray:
    n = int(0.03 * sr)
    t = np.arange(n) / sr
    noise = np.diff(np.random.default_rng(seed).standard_normal(n + 1))
    return (amp * noise * np.exp(-t * 150) * 0.5).astype(np.float32)


def make_kick_track(
    bpm: float,
    seconds: float = 40.0,
    offset: float = 0.137,
    bar_start_beat: int = 0,
    sr: int = 22050,
    kick_amps: tuple[float, float, float, float] = (1.0, 0.0, 0.7, 0.0),
    snare_beats: tuple[int, ...] = (1, 3),
    hats: bool = True,
    gain=None,
    alt_kick: float = 1.0,
) -> np.ndarray:
    """4/4 electronic metronome: kick pattern per beat of the bar, snare on `snare_beats`, off-beat hats.

    Grid beat n (time offset + n * 60 / bpm) is bar position (n - bar_start_beat) % 4, so
    `bar_start_beat` is the true downbeat phase. `gain(t_seconds)` scales the loudness over time.
    `alt_kick` < 1 attenuates every second beat's kick (a doubled-looking energy pattern)."""
    y = np.zeros(int(seconds * sr) + sr, dtype=np.float32)
    period = 60.0 / bpm
    kick, snare, hat = _kick(sr), _snare(sr), _hat(sr)
    n = 0
    while offset + n * period < seconds:
        t = offset + n * period
        pos = (n - bar_start_beat) % 4
        g = 1.0 if gain is None else float(gain(t))
        i = int(round(t * sr))
        amp = kick_amps[pos] * (alt_kick if n % 2 else 1.0)
        if amp > 0:
            y[i : i + len(kick)] += g * amp * kick
        if pos in snare_beats:
            y[i : i + len(snare)] += g * snare
        if hats:
            j = int(round((t + period / 2) * sr))
            y[j : j + len(hat)] += g * hat
        n += 1
    return y[: int(seconds * sr)]

import numpy as np
import pytest
from conftest import make_click_track

from music_slideshow.audio import beats as B


@pytest.mark.parametrize("bpm", [100, 120, 140])
def test_tempo_within_2bpm(bpm):
    y = make_click_track(bpm, 20)
    a = B.analyse_signal(y, 22050)
    assert abs(a.bpm - bpm) <= 2 or abs(a.bpm - bpm * 2) <= 2 or abs(a.bpm * 2 - bpm) <= 2
    assert a.bpm_source == "detected"


def test_tempo_exact_for_120():
    a = B.analyse_signal(make_click_track(120, 20), 22050)
    assert abs(a.bpm - 120) <= 2


def test_input_bpm_flows_through():
    a = B.analyse_signal(make_click_track(120, 20), 22050, input_bpm=60)
    assert a.bpm == 60 and a.bpm_source == "input"
    # bar length uses the resolved bpm (the old engine used INPUT_BPM even when None)
    assert B.bar_seconds(a.bpm) == pytest.approx(4.0)


def make_analysis(bpm=120.0):
    beats = [i * 60 / bpm for i in range(200)]
    onsets = [b + 0.01 for b in beats]
    return B.Analysis(bpm, "input", 100.0, beats, onsets)


def test_segment_offset_and_modes():
    a = make_analysis(120)  # beat every 0.5s
    c = B.cut_times(a, start=10, length=10, mode="beats", min_gap_beats=0)
    assert c[0] == 0.0 and all(0 <= x < 10 for x in c)
    assert c[1] == pytest.approx(0.5, abs=0.02) or c[1] == pytest.approx(0.51, abs=0.02)
    c2 = B.cut_times(a, 10, 10, "every_n_beats", every_n=4, min_gap_beats=0)
    assert np.diff(c2)[1:].min() == pytest.approx(2.0, abs=0.01)


def test_min_gap_prevents_strobe():
    a = make_analysis(120)
    a.onsets = [10 + i * 0.1 for i in range(100)]
    c = B.cut_times(a, 10, 10, "onsets", min_gap_beats=1)  # 1 beat = 0.5s
    assert np.diff(c).min() >= 0.5 - 1e-6


@pytest.mark.parametrize(
    "raw,expected",
    [(143.6, 71.8), (71.0, 71.0), (35.0, 70.0), (200.0, 100.0), (140.0, 140.0), (60.0, 60.0), (280.0, 140.0)],
)
def test_fold_bpm_default_range(raw, expected):
    assert B.fold_bpm(raw) == pytest.approx(expected)


def test_fold_bpm_configurable_range():
    assert B.fold_bpm(143.6, 80, 200) == pytest.approx(143.6)
    assert B.fold_bpm(60, 80, 200) == pytest.approx(120)
    assert B.fold_bpm(150, 100, 150) == pytest.approx(150)
    assert B.fold_bpm(150, 100, 120) == 150  # range narrower than an octave: untouched


def test_octave_follows_the_pulse_not_the_fold_range():
    # a click on every beat at 150 BPM: the grid fits 150, even though 60-140 would fold it to 75
    y = make_click_track(150, 20)
    assert abs(B.analyse_signal(y, 22050).bpm - 150) <= 0.3
    assert abs(B.analyse_signal(y, 22050, bpm_range=(80, 200)).bpm - 150) <= 0.3


def test_bpm_override_beats_detection():
    a = B.analyse_signal(make_click_track(150, 20), 22050, input_bpm=71)
    assert a.bpm == 71 and a.bpm_source == "input"
    assert abs(float(np.median(np.diff(a.beats))) - 60 / 71) < 0.1

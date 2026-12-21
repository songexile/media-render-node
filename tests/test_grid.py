"""Fixed-tempo grid, octave choice, downbeats, sections, loops, start tokens, check-grid (synthetic audio)."""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from conftest import make_kick_track

from music_slideshow import hook as HK
from music_slideshow.audio import beats as B
from music_slideshow.audio import grid as G
from music_slideshow.cli import main
from music_slideshow.config import ConfigError, ProjectConfig, parse_start_spec

SR = 22050
BPM, OFF = 128.0, 0.137
BAR = 240 / BPM


def _phase_err(grid: G.Grid, true_offset: float) -> float:
    """|grid beat 0 - true offset| modulo one beat, in seconds."""
    d = (grid.offset - true_offset) % grid.beat_period
    return min(d, grid.beat_period - d)


# ---------------------------------------------------------------- tempo, octave, phase


@pytest.mark.parametrize(("bpm", "offset", "phase"), [(128.0, 0.137, 2), (140.0, 0.05, 1), (90.0, 0.31, 3)])
def test_metronome_grid(bpm, offset, phase):
    y = make_kick_track(bpm, 40.0, offset, phase)
    out = G.analyse_grid(y, SR)
    assert out is not None
    g, _ = out
    assert abs(g.bpm - bpm) <= 0.2
    assert _phase_err(g, offset) <= 0.006
    assert g.downbeat_phase == phase
    assert g.grid_error_ms < 5 and g.matched_fraction > 0.95
    assert g.env_source == "low"
    # the grid beats are exactly offset + n * period
    b = g.beats()
    assert np.allclose(np.diff(b), g.beat_period)
    assert b[0] == pytest.approx(g.offset)


def test_octave_follows_kicks_when_energy_looks_half_speed():
    # kicks at 140, every second kick much softer: the envelope autocorrelation peaks at 70
    y = make_kick_track(140.0, 40.0, 0.3, 0, kick_amps=(1.0, 1.0, 1.0, 1.0), snare_beats=(), alt_kick=0.45)
    g, _ = G.analyse_grid(y, SR)  # type: ignore[misc]
    assert abs(g.bpm - 140.0) <= 0.2
    cands = {round(c["bpm"]): c for c in g.bpm_candidates}
    assert 70 in cands and not cands[70]["chosen"] and cands[140]["chosen"]
    assert "140" in g.octave_reason and "70" in g.octave_reason


def test_octave_follows_kicks_when_hats_look_double_speed():
    # kicks every beat at 70 BPM, hats on every 8th (140 per minute) in the high band only
    y = make_kick_track(70.0, 40.0, 0.2, 0, kick_amps=(1.0, 1.0, 1.0, 1.0), snare_beats=(), hats=True)
    g, _ = G.analyse_grid(y, SR)  # type: ignore[misc]
    assert abs(g.bpm - 70.0) <= 0.2
    assert any(abs(c["bpm"] - 140) < 1 and not c["chosen"] for c in g.bpm_candidates)


def test_no_forced_fold_into_60_140():
    y = make_kick_track(144.0, 40.0, 0.1, 0, kick_amps=(1.0, 1.0, 1.0, 1.0), snare_beats=())
    g, _ = G.analyse_grid(y, SR, bpm_range=(60.0, 140.0))  # type: ignore[misc]
    assert abs(g.bpm - 144.0) <= 0.3  # the kicks are at 144; 72 would leave half of them off the grid


def test_snapping_and_position():
    g = G.Grid(bpm=120.0, offset=0.1, beat_period=0.5, downbeat_phase=2, grid_error_ms=1.0, duration=60.0)
    assert g.downbeat_time(0) == pytest.approx(1.1)  # beat index 2
    assert g.downbeat_time(1) == pytest.approx(3.1)
    assert g.snap_beat(0.84) == pytest.approx(0.6) and g.snap_beat(0.86) == pytest.approx(1.1)
    assert g.snap_beat(0.74, "next") == pytest.approx(1.1) and g.snap_beat(1.14, "prev") == pytest.approx(1.1)
    assert g.snap_downbeat(2.0) == pytest.approx(1.1) and g.snap_downbeat(2.2) == pytest.approx(3.1)
    assert g.snap_downbeat(2.0, "next") == pytest.approx(3.1) and g.snap_downbeat(
        3.5, "prev"
    ) == pytest.approx(3.1)
    pos = g.position(3.142)  # 42 ms after the downbeat of bar 2
    assert (pos["bar"], pos["beat"]) == (2, 1) and pos["after_ms"] == pytest.approx(42, abs=0.5)
    assert g.position(0.3)["bar"] == 0  # before the first downbeat


# ------------------------------------------------------------------ sections + loops


def _structured() -> np.ndarray:
    """128 bpm, 48 bars: bars 0-7 quiet intro, 8-15 rising build, 16-31 drop, 32-39 quiet, 40-47 drop."""
    t_drop = lambda b: OFF + b * BAR  # noqa: E731

    def gain(t: float) -> float:
        if t < t_drop(8):
            return 0.15
        if t < t_drop(16):
            return 0.15 + 0.35 * (t - t_drop(8)) / (8 * BAR)
        if t < t_drop(32):
            return 1.0
        if t < t_drop(40):
            return 0.3
        return 1.0

    return make_kick_track(BPM, OFF + 48 * BAR, OFF, 0, gain=gain)


@pytest.fixture(scope="module")
def song(tmp_path_factory):
    y = _structured()
    p = tmp_path_factory.mktemp("grid") / "structured.wav"
    sf.write(p, y, SR)
    return p, y, B.analyse_signal(y, SR)


def test_analysis_beats_are_the_exact_grid(song):
    _, _, a = song
    assert a.grid is not None
    assert a.beats == pytest.approx(a.grid.beats())
    assert np.allclose(np.diff(a.beats), a.grid.beat_period, atol=1e-9)  # no tracker jitter
    assert abs(a.bpm - BPM) <= 0.2 and a.bpm == a.grid.bpm
    back = B.Analysis.from_dict(json.loads(json.dumps(a.to_dict())))  # cache round trip
    assert back.grid == a.grid and back.sections == a.sections and back.loops == a.loops


def test_drop_is_labelled_and_exactly_on_the_downbeat(song):
    _, _, a = song
    g = a.grid
    drops = a.structure().drops()
    assert [d.name for d in drops] == ["drop1", "drop2"]
    assert drops[0].start == g.downbeat_time(16) and drops[0].start_bar == 16 and drops[0].bars == 16
    assert drops[1].start == g.downbeat_time(40)
    assert g.snap_downbeat(drops[0].start) == drops[0].start
    labels = [s.label for s in a.sections]
    assert labels[0] == "intro" and "build" in labels
    assert all(s.start in g.downbeats() for s in a.sections)


def test_start_drop1_and_auto_snap_to_the_drop(song):
    _, _, a = song
    cfg = ProjectConfig(track=Path("x.wav"), start_token="drop1", length=10)
    r, info = HK.resolve_timing(cfg, a)
    assert r.start == pytest.approx(a.grid.downbeat_time(16), abs=1e-4) and info["start_source"] == "drop1"
    assert r.start_token == ""
    assert HK.resolve_timing(r, a)[0].start == r.start  # idempotent
    auto, info = HK.resolve_timing(ProjectConfig(track=Path("x.wav"), start_auto=True, length=10), a)
    assert info["start_source"] == "auto" and auto.start in (
        pytest.approx(a.grid.downbeat_time(16), abs=1e-3),
        pytest.approx(a.grid.downbeat_time(40), abs=1e-3),
    )
    with pytest.raises(ConfigError, match="2 drop"):
        HK.resolve_timing(dataclasses.replace(cfg, start_token="drop3"), a)


def test_loop_candidates_prefer_clean_seams(song):
    _, y, a = song
    feat = G.extract_features(y, SR)
    g = a.grid
    inside = G.seam_score(feat, g, 16, 4)  # steady drop material: end flows into start
    across = G.seam_score(feat, g, 14, 4)  # starts in the build (quiet), ends in the drop (loud)
    across8 = G.seam_score(feat, g, 12, 8)
    assert inside > 0.9 and across < inside - 0.2 and across8 < inside - 0.2
    top = a.loops[0]
    assert top.seam_score > 0.9 and top.drop_start and top.phrase_aligned and top.bars in (4, 8)
    assert top.start == g.downbeat_time(top.start_bar)
    assert all(lp.seam_score > across for lp in a.loops[:5])
    assert [lp.rank for lp in a.loops] == list(range(1, len(a.loops) + 1))
    assert any(s.loop_candidate for s in a.sections)


def test_start_loop1_is_exact_start_and_bar_length(song):
    _, _, a = song
    g = a.grid
    r, info = HK.resolve_timing(ProjectConfig(track=Path("x.wav"), start_token="loop1", length=15), a)
    lp = a.loops[0]
    assert r.start == pytest.approx(lp.start, abs=1e-4) and r.loop is True
    assert r.length == pytest.approx(lp.bars * g.bar_period, abs=1e-4)
    assert info["start_source"] == "loop1" and "seam" in " ".join(info["notes"])
    assert HK.resolve_timing(r, a)[0].length == r.length  # idempotent
    with pytest.raises(ConfigError, match="loop candidate"):
        HK.resolve_timing(ProjectConfig(track=Path("x.wav"), start_token="loop999"), a)


def test_two_bar_loop_under_seven_seconds_is_accepted(song):
    _, _, a = song
    two = G.Loop(
        1, a.grid.downbeat_time(16), 2, round(2 * a.grid.bar_period, 4), 0.99, 1.0, 16, True, True, 1.0
    )
    assert two.duration < 7.0
    a2 = dataclasses.replace(a, loops=[two])
    cfg = ProjectConfig(track=Path("x.wav"), start_token="loop1", length=15).validate()
    r, _ = HK.resolve_timing(cfg, a2)
    assert r.length == pytest.approx(2 * BAR, abs=1e-4) and r.length < 7.0
    # --loop with a grid-exact 2-bar length is kept; the config validates under 7 s only for loops
    loop_cfg = ProjectConfig(
        track=Path("x.wav"), start=a.grid.downbeat_time(16), loop=True, length=3.75
    ).validate()
    assert HK.resolve_timing(loop_cfg, a)[0].length == pytest.approx(2 * BAR, abs=1e-4)
    assert B.loop_length(a, a.grid.downbeat_time(16), 3.75) == pytest.approx(2 * BAR, abs=1e-4)
    # a plain length stays 7-20, and a loop length that is not a 2/4/8 bar window is moved into 7-20
    with pytest.raises(ConfigError, match="7-20"):
        ProjectConfig(track=Path("x.wav"), length=3.75).validate()
    odd = B.loop_length(a, a.grid.downbeat_time(16), 5.0)
    assert 7.0 <= odd <= 20.0 and odd / BAR == pytest.approx(round(odd / BAR), abs=1e-3)


def test_numeric_start_is_snapped_and_reported(song):
    _, _, a = song
    g = a.grid
    raw = g.downbeat_time(20) + 0.042  # 42 ms after a downbeat
    r, info = HK.resolve_timing(ProjectConfig(track=Path("x.wav"), start=raw, length=10), a)
    assert r.start == pytest.approx(g.downbeat_time(20), abs=1e-4) and info["start_source"] == "snapped"
    note = " ".join(info["notes"])
    assert "42 ms after beat 1 of bar 21" in note and "snapped to" in note
    assert "snapped" in HK.describe_timing(info)
    kept, info = HK.resolve_timing(
        ProjectConfig(track=Path("x.wav"), start=raw, length=10, start_snap="off"), a
    )
    assert kept.start == raw and info["notes"] == []
    beat, _ = HK.resolve_timing(
        ProjectConfig(track=Path("x.wav"), start=g.beat_time(7) + 0.01, length=10, start_snap="beat"), a
    )
    assert beat.start == pytest.approx(g.beat_time(7), abs=1e-4)


def test_start_tokens_parse():
    assert parse_start_spec("drop2") == (0.0, False, "drop2") and parse_start_spec("LOOP1")[2] == "loop1"
    assert parse_start_spec("auto") == (0.0, True, "") and parse_start_spec("12.5") == (12.5, False, "")
    with pytest.raises(ConfigError):
        parse_start_spec("drop0")
    with pytest.raises(ConfigError):
        parse_start_spec("chorus")


def test_token_without_grid_is_an_error():
    a = B.Analysis(120.0, "input", 100.0, [i * 0.5 for i in range(200)], [])
    with pytest.raises(ConfigError, match="beat grid"):
        HK.resolve_timing(ProjectConfig(track=Path("x.wav"), start_token="drop1"), a)
    r, info = HK.resolve_timing(ProjectConfig(track=Path("x.wav"), start=3.3), a)  # no grid: no snapping
    assert r.start == 3.3 and info["notes"] == []


# --------------------------------------------------------------------------------- CLI


def test_cli_start_flags_parse():
    from music_slideshow.cli import _apply_hook_args, build_parser

    p = build_parser()
    args = p.parse_args(["render", "p.yaml", "--loop-section", "2", "--snap", "off"])
    cfg = ProjectConfig(track=Path("x.wav"))
    _apply_hook_args(cfg, args)
    assert cfg.start_token == "loop2" and cfg.start_snap == "off"
    cfg.validate()
    args = p.parse_args(["render", "p.yaml", "--start", "drop1"])
    _apply_hook_args(cfg, args)
    assert cfg.start_token == "drop1"


def test_sections_and_check_grid_write_files_no_video(song, tmp_path, capsys):
    path, _, _ = song
    out = tmp_path / "o"
    assert main(["--out", str(out), "sections", str(path), "--json"]) == 0
    obj = json.loads(capsys.readouterr().out)
    assert obj["ok"] and abs(obj["grid"]["bpm"] - BPM) <= 0.2 and obj["grid"]["octave_rejected"]
    assert [s["name"] for s in obj["sections"] if s["label"] == "drop"] == ["drop1", "drop2"]
    assert obj["loops"][0]["token"] == "loop1" and obj["loops"][0]["seam_score"] > 0.9
    assert (out / "structured" / "sections.json").exists()
    assert main(["--out", str(out), "sections", str(path)]) == 0
    text = capsys.readouterr().out
    assert "drop1" in text and "rejected octave" in text and "loop candidates" in text and "loop1" in text

    assert main(["--out", str(out), "check-grid", str(path), "--length", "6", "--json"]) == 0
    obj = json.loads(capsys.readouterr().out)
    wav, png = Path(obj["wav"]), Path(obj["png"])
    assert wav.exists() and png.exists() and obj["start_source"] == "drop1"
    assert not list(out.rglob("*.mp4"))
    data, sr = sf.read(wav)
    assert sr == SR and len(data) == pytest.approx(6 * SR, abs=2) and np.abs(data).max() <= 1.0
    # the png is a real image
    from PIL import Image

    assert Image.open(png).size[0] > 800


def test_click_track_clicks_sit_on_the_grid(song):
    from music_slideshow import gridtools as GT

    _, y, a = song
    g = a.grid
    silent = np.zeros_like(y)
    t0 = g.downbeat_time(4)
    mix = GT.click_mix(silent, SR, g, t0, 4.0)
    env = np.abs(mix)
    first = int(np.argmax(env > 0.05))
    assert first / SR == pytest.approx(0.0, abs=0.002)  # a downbeat click starts at the excerpt start
    # downbeat clicks are louder than plain beat clicks
    beat_peak = env[int(g.beat_period * SR) : int(g.beat_period * SR) + 700].max()
    assert env[:700].max() > beat_peak


def test_check_grid_start_token_and_missing_song(song, tmp_path, capsys):
    path, _, _ = song
    assert main(["--out", str(tmp_path), "check-grid", str(path), "--start", "loop1", "--json"]) == 0
    obj = json.loads(capsys.readouterr().out)
    assert obj["length"] == pytest.approx(4 * BAR, abs=0.01) or obj["length"] == pytest.approx(
        8 * BAR, abs=0.01
    )
    assert main(["--out", str(tmp_path), "sections", str(tmp_path / "nope.wav"), "--json"]) == 2

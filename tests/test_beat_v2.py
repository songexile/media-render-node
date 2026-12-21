"""BEAT_V2: bpm hint + octave, librosa cross-check, cut grid (cut_every), first cut <= 1 beat, whole-bar
loops, clip reuse spacing, crop vs stretch fit, measure-beats. Synthetic audio only (click / kick tracks)."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from conftest import make_click_track, make_kick_track
from test_beats import make_analysis
from test_hook import cfg_for

from music_slideshow import beatmetrics as BM
from music_slideshow import clips as CL
from music_slideshow import hook as HK
from music_slideshow import render as R
from music_slideshow import styles as ST
from music_slideshow.audio import beats as B
from music_slideshow.audio import grid as G
from music_slideshow.cli import main
from music_slideshow.config import ConfigError, HookConfig, ProjectConfig, cut_every_beats, parse_cut_every
from music_slideshow.visuals import media as M
from music_slideshow.visuals.media import list_images

SR = 22050


@pytest.fixture(scope="module")
def kick145():
    """40 s of 4/4 kicks at 145 BPM, bar line on grid beat 2 (so the phase must be found)."""
    return make_kick_track(145.0, 40.0, 0.21, 2)


@pytest.fixture(scope="module")
def a145(kick145):
    return B.analyse_signal(kick145, SR)


# ------------------------------------------------------------------------------------------- bpm


@pytest.mark.parametrize(
    ("name", "bpm"),
    [
        ("track_a_71bpm.mp3", 71.0),
        ("track 128 BPM.wav", 128.0),
        ("song-140bpm-final.mp3", 140.0),
        ("drop_174.5bpm.flac", 174.5),
        ("user_song.mp3", None),
        ("mix_2024.mp3", None),
        ("x_999bpm.mp3", None),
    ],
)
def test_bpm_hint_from_file_name(name, bpm):
    assert B.bpm_hint_from_name(name) == bpm


def test_grid_bpm_phase_and_downbeat_at_145(a145):
    g = a145.grid
    assert g is not None and abs(g.bpm - 145.0) <= 0.2
    assert g.downbeat_phase == 2  # bar line on grid beat 2, as rendered
    assert g.grid_error_ms < 5
    assert g.xcheck_bpm > 0 and g.xcheck_agrees  # independent librosa tempogram agrees (up to an octave)


def test_hint_picks_the_octave_but_the_tempo_is_still_fitted():
    # kicks at 140 with every second kick soft: 70 vs 140 is an octave question the hint settles
    y = make_kick_track(140.0, 40.0, 0.3, 0, kick_amps=(1.0, 1.0, 1.0, 1.0), snare_beats=(), alt_kick=0.45)
    g0, _ = G.analyse_grid(y, SR)  # type: ignore[misc]
    g1, _ = G.analyse_grid(y, SR, hint_bpm=70.0)  # type: ignore[misc]
    assert abs(g0.bpm - 140) <= 0.2 and g0.bpm_hint is None and g0.hint_agrees is None
    assert abs(g1.bpm - 70) <= 0.2 and g1.bpm_hint == 70.0 and g1.hint_agrees
    assert "matches the known 70" in g1.octave_reason


def test_wrong_hint_is_reported_not_forced():
    y = make_kick_track(128.0, 30.0, 0.1, 0)
    g, _ = G.analyse_grid(y, SR, hint_bpm=100.0)  # type: ignore[misc]
    assert abs(g.bpm - 128) <= 0.3  # no octave of 100 fits: the kicks win
    assert g.hint_agrees is False and "WARNING" in g.octave_reason


def test_feel_prior_does_not_override_a_clear_slow_pulse():
    # 87 BPM kicks every beat, nothing at 174: stays 87 although 174 is inside the EDM feel range
    y = make_kick_track(87.0, 40.0, 0.2, 0, kick_amps=(1.0, 1.0, 1.0, 1.0), snare_beats=(), hats=False)
    g, _ = G.analyse_grid(y, SR)  # type: ignore[misc]
    assert abs(g.bpm - 87) <= 0.2


def test_feel_prior_breaks_a_tie_towards_120_175():
    feat = G.extract_features(make_click_track(150, 20), SR)
    g = G.fit_tempo(feat)
    assert g is not None and abs(g.bpm - 150) <= 0.3
    chosen = [c for c in g.bpm_candidates if c["chosen"]][0]
    assert G.FEEL_RANGE[0] <= chosen["bpm"] <= G.FEEL_RANGE[1]


def test_analyse_uses_the_file_name_hint_and_caches_it(tmp_path):
    y = make_kick_track(140.0, 30.0, 0.3, 0, kick_amps=(1.0, 1.0, 1.0, 1.0), snare_beats=(), alt_kick=0.45)
    p = tmp_path / "tune_70bpm.wav"
    sf.write(p, y, SR)
    a = B.analyse(p, None, tmp_path / "cache")
    assert abs(a.bpm - 70) <= 0.2 and a.grid is not None and a.grid.hint_agrees
    files = list((tmp_path / "cache").glob("*.json"))
    assert len(files) == 1 and "_h70_" in files[0].name and B.CACHE_VERSION in files[0].name


def test_octave_agrees():
    assert G.octave_agrees(72.5, 145.0) and G.octave_agrees(290, 145) and G.octave_agrees(144, 145)
    assert not G.octave_agrees(96.7, 145.0) and not G.octave_agrees(0, 145)


# ------------------------------------------------------------------------------------------- cut grid


def test_cut_every_parsing_and_auto_rule():
    assert parse_cut_every(4) == "4" and parse_cut_every("auto") == "auto"
    assert parse_cut_every("off") == parse_cut_every(None) == parse_cut_every(0) == ""
    with pytest.raises(ConfigError):
        parse_cut_every(3)
    assert cut_every_beats("auto", 128) == 1 and cut_every_beats("auto", 139.9) == 1
    assert cut_every_beats("auto", 140) == 2 and cut_every_beats("auto", 174) == 2
    assert cut_every_beats("2", 90) == 2 and cut_every_beats("", 145) == 0
    with pytest.raises(ConfigError):
        ProjectConfig(track=Path("x.mp3"), cut_every="3").validate()


@pytest.mark.parametrize(
    ("every", "bpm", "step_beats"),
    [("1", 120, 1), ("2", 120, 2), ("4", 120, 4), ("auto", 120, 1), ("auto", 150, 2)],
)
def test_cut_every_grid_from_beat_one(click_wav, image_dir, every, bpm, step_beats):
    a = make_analysis(bpm)
    beat = 60.0 / bpm
    start = 16 * beat  # a downbeat of the fake grid
    cfg = cfg_for(click_wav, image_dir, start=start, length=10, cut_every=every, min_gap_beats=0.5, bpm=bpm)
    cuts = HK.cuts_for(cfg, a)
    body = cuts[2:] if step_beats > 1 else cuts
    k = np.round(np.asarray(body) / beat, 6)
    assert np.allclose(k, np.round(k))  # every cut on a grid beat
    assert np.allclose(np.diff(body), step_beats * beat)  # every N beats, counted from beat 1 (t = 0)
    assert cuts[1] == pytest.approx(beat)  # first cut on beat 2
    if step_beats == 4:
        assert all(abs(c / (4 * beat) - round(c / (4 * beat))) < 1e-6 for c in cuts[2:])  # bar lines


def test_cut_every_yaml_style_and_cli(tmp_path):
    from test_config import write
    from test_hook import _args

    from music_slideshow.cli import _project

    p = write(tmp_path, "track: a.mp3\ncut_every: 4\n")
    assert _project(str(p)).cut_every == "4"
    assert _project(str(p), args=_args(["render", str(p), "--cut-every", "auto"])).cut_every == "auto"
    assert _project(str(p), args=_args(["render", str(p), "--cut-every", "off"])).cut_every == ""
    st = tmp_path / "g.yaml"
    st.write_text("cut_every: 2\n")
    assert ST.load_style(st).settings["cut_every"] == "2"
    st.write_text("cut_every: 5\n")
    with pytest.raises(ConfigError):
        ST.load_style(st)


def test_cut_every_bad_value_exits_2(tmp_path, monkeypatch, capsys):
    from test_config import write

    monkeypatch.chdir(tmp_path)
    p = write(tmp_path, "track: a.mp3\n")
    assert main(["--json", "beats", str(p), "--cut-every", "3"]) == 2
    assert "cut_every" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------- first cut


@pytest.mark.parametrize(
    "kw",
    [
        dict(cut_mode="beats"),
        dict(cut_mode="every_n_beats", every_n_beats=4),
        dict(cut_every="4"),
        dict(cut_every="auto"),
        dict(cut_mode="beats", hook=HookConfig(flash_intro=True)),
    ],
)
def test_first_cut_within_one_beat(click_wav, image_dir, kw):
    a = make_analysis(145)
    beat = 60 / 145
    cfg = cfg_for(click_wav, image_dir, start=16 * beat, length=9, min_gap_beats=0.5, bpm=145, **kw)
    cuts = HK.cuts_for(cfg, a)
    assert cuts[0] == 0.0 and cuts[1] <= beat + 1e-3  # cut lists are rounded to 0.1 ms
    assert min(np.diff(cuts)) >= beat / 4 - 1e-3  # no strobe created by the fix


def test_first_cut_cap_with_sparse_onsets_never_strobes():
    a = make_analysis(120)
    a.onsets = [10.51, 12.0, 14.0]  # sparse: the first onset cut would come 0.51 s... then 2 s
    cuts = B.cut_times(a, 10, 8, "onsets", min_gap_beats=0.5)
    assert cuts[1] == pytest.approx(0.51)
    assert B.cap_first_cut(cuts, a, 10, 8, 1.0) == cuts  # 0.51 s is "within about a beat": kept
    a.onsets = [12.0, 14.0]
    capped = B.cap_first_cut(B.cut_times(a, 10, 8, "onsets", min_gap_beats=0.5), a, 10, 8, 1.0)
    assert capped[:3] == [0.0, 0.5, 2.0]


def test_clip_opener_may_hold_the_first_shot(click_wav, image_dir):
    a = make_analysis(120)
    cfg = cfg_for(click_wav, image_dir, start=8, length=10, cut_every="4", clip_opener=True, bpm=120)
    assert HK.cuts_for(cfg, a)[1] == pytest.approx(2.0)  # a moving clip opener keeps its 4 beats


def test_min_gap_longer_than_a_beat_wins(click_wav, image_dir):
    a = make_analysis(120)
    cfg = cfg_for(click_wav, image_dir, start=8, length=10, cut_mode="beats", min_gap_beats=2, bpm=120)
    assert HK.cuts_for(cfg, a)[1] == pytest.approx(1.0)


def test_cuts_switch_on_the_nearest_frame():
    assert R.cut_frame(0.4138, 30) == 12  # 12.41 frames -> 12 (ceil would show it 17 ms late)
    assert R.cut_frame(0.4276, 30) == 13 and R.cut_frame(1.0, 30) == 30


# ------------------------------------------------------------------------------------------- loop


def test_loop_is_whole_bars_on_the_grid_and_starts_on_the_drop_downbeat(a145):
    cfg = ProjectConfig(track=Path("x.wav"), length=9.0, loop=True, start_auto=True).validate()
    r, info = HK.resolve_timing(cfg, a145)
    g = a145.grid
    bars = r.length / g.bar_period
    assert abs(bars - round(bars)) < 1e-3 and round(bars) == 5  # 9 s asked -> 5 bars = 8.276 s
    assert any(abs(r.start - d) < 1e-3 for d in g.downbeats())  # frame 0 = beat 1 of a bar


def test_make_song_loops_by_default_and_no_loop_turns_it_off(tmp_path, click_wav, monkeypatch, capsys):
    from PIL import Image

    from music_slideshow.library.index import Library

    monkeypatch.chdir(tmp_path)
    (tmp_path / "song.wav").write_bytes(Path(click_wav).read_bytes())
    lib = Library(tmp_path / "library")
    src = tmp_path / "src.jpg"
    Image.fromarray(np.full((90, 120, 3), 90, np.uint8)).save(src)
    for k in range(14):
        lib.add_image(src, f"n{k}", ["night_city"], 0.5, {"query": "q"})
    lib.save()
    base = ["--json", "make-song", "song.wav", "--styles", "nomad_night", "--length", "8.6", "--dry-run"]
    assert main(base) == 0
    looped = json.loads(capsys.readouterr().out)["results"][0]
    assert looped["duration"] == pytest.approx(8.0, abs=0.05)  # 120 BPM: 4 bars, whole-bar loop
    assert main([*base, "--no-loop"]) == 0
    plain = json.loads(capsys.readouterr().out)["results"][0]
    assert plain["duration"] == pytest.approx(8.6)
    assert main([*base, "--loop", "--no-loop"]) == 2
    capsys.readouterr()


# ------------------------------------------------------------------------------------------- clip spacing


def _paths(*names):
    return [Path(n) for n in names]


def test_spread_sources_never_back_to_back_with_two_clips():
    a, b = _paths("a.mp4", "b.mp4")
    got = CL.spread_sources(list(range(6)), [a, b], [0, 1])
    seq = [got[i] for i in range(6)]
    assert all(x != y for x, y in zip(seq, seq[1:], strict=False))


def test_spread_sources_keeps_the_last_n_picks_free():
    ps = _paths("a.mp4", "b.mp4", "c.mp4", "d.mp4")
    got = CL.spread_sources([1, 3, 4, 6, 7, 8, 10, 12], ps, [2, 0, 3, 1])
    seq = [got[i] for i in sorted(got)]
    for i in range(len(seq)):
        assert seq[i] not in seq[max(0, i - 3) : i]  # REUSE_GAP = 3 with 4 clips
    assert {p: seq.count(p) for p in ps} == {p: 2 for p in ps}  # spread evenly


def test_spread_sources_opener_fixed_and_loop_wrap():
    a, b, c = _paths("a.mp4", "b.mp4", "c.mp4")
    got = CL.spread_sources([0, 1, 2, 5], [a, b, c], [0, 1, 2], fixed={0: a}, wrap_last=5)
    assert got[0] == a and got[1] != a and got[5] != a  # the opener is not reused next to it (incl. the wrap)
    one = CL.spread_sources([0, 1, 2], [a], [0])
    assert set(one.values()) == {a}  # a single clip may repeat: never blocks


def test_render_clip_shots_spread_out(tmp_path, click_wav, image_dir):
    from test_clips import synth_clip

    d = tmp_path / "clips"
    d.mkdir()
    for n in ("a", "b"):
        synth_clip(d / f"{n}.mp4", 2.0, "160x120", audio=False)
    cfg = cfg_for(
        click_wav,
        image_dir,
        length=10,
        min_gap_beats=0,
        cut_mode="beats",
        clips=[d],
        clips_ratio=1.0,
        clip_opener=True,
    )
    p = R.build_plan(cfg, make_analysis(120), list_images(image_dir), 3, clips=CL.load_clips(cfg.clips))
    seq = [s.clip for s in p.shots]
    assert all(seq) and all(x != y for x, y in zip(seq, seq[1:], strict=False))


# ------------------------------------------------------------------------------------------- fit


def _landscape() -> np.ndarray:
    x = np.linspace(0, 255, 400).astype(np.uint8)
    return np.repeat(np.repeat(x[None, :, None], 100, axis=0), 3, axis=2)  # 4:1, horizontal ramp


def test_crop_fit_fills_without_squashing_and_stretch_squashes():
    img = _landscape()
    crop = M.layout(img, "full", 90, 160)
    stretch = M.layout(img, "stretch", 90, 160)
    assert crop.shape == stretch.shape == (160, 90, 3)
    span_crop = int(crop[80, -1, 0]) - int(crop[80, 0, 0])
    span_stretch = int(stretch[80, -1, 0]) - int(stretch[80, 0, 0])
    assert span_stretch > 240  # the whole ramp squeezed into the frame
    assert span_crop < 40  # 9:16 window of a 4:1 picture: about 1/7 of the width, not squashed


def test_fit_defaults(click_wav, image_dir):
    for style in ("nomad_night", "dark_gym"):
        assert ST.load_style(Path("styles") / f"{style}.yaml").settings["fit"] == "stretch"
    cfg = cfg_for(click_wav, image_dir, start=1, length=8, fit="crop")
    assert R.build_plan(cfg, make_analysis(120), list_images(image_dir), 3).layout == "full"
    cfg = cfg_for(click_wav, image_dir, start=1, length=8, fit="stretch")
    assert R.build_plan(cfg, make_analysis(120), list_images(image_dir), 3).layout == "stretch"


# ------------------------------------------------------------------------------------------- metrics


def test_measure_core_numbers():
    beats = [i * 0.5 for i in range(20)]  # 120 BPM
    m = BM.measure([0.0, 0.5, 1.0, 2.0, 3.51], 8.0, beats, 120.0)
    assert m["n_cuts"] == 4 and m["first_cut_s"] == pytest.approx(0.5) and m["first_cut_beats"] == 1.0
    assert m["max_abs_ms"] == pytest.approx(10.0, abs=0.1) and m["on_beat_fraction"] == 1.0
    assert m["end_vs_bar_ms"] == 0.0 and m["length_bars"] == 4.0
    shown = BM.measure([0.0, 0.5, 3.51], 8.0, beats, 120.0, fps=30)  # 3.51 s shows on frame 105 = 3.500
    assert shown["max_abs_ms"] == 0.0
    assert BM.measure([0.0, 0.5, 3.51], 8.0, beats, 120.0, fps=30, frame_rule="ceil")["max_abs_ms"] > 30
    assert BM.bar_offset_ms(7.99, 2.0) == pytest.approx(-10.0)


def test_detect_beats_on_a_click_track():
    d = BM.detect_beats(make_click_track(128, 10), SR)
    assert abs(d["bpm"] - 128) <= 1.0
    period = 60 / 128
    off = [(b / period) - round(b / period) for b in d["beats_fit"]]
    assert max(abs(o) for o in off) * period < 0.02  # clicks at n * period


def test_measure_beats_cli_on_a_tiny_mp4(tmp_path, capsys):
    wav = tmp_path / "c.wav"
    sf.write(wav, make_click_track(120, 6), SR)
    mp4 = tmp_path / "r.mp4"
    subprocess.run(
        [
            R.ffmpeg_exe(),
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=gray:size=90x160:rate=30:duration=6",
        ]
        + ["-i", str(wav), "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(mp4)],
        check=True,
    )
    cuts = tmp_path / "cuts.json"
    cuts.write_text(json.dumps({"cuts": [0.0, 0.5, 1.0, 1.5, 2.0]}))
    save = tmp_path / "m.json"
    code = main(
        [
            "--json",
            "--out",
            str(tmp_path),
            "measure-beats",
            str(mp4),
            "--cuts-json",
            str(cuts),
            "--save",
            str(save),
        ]
    )
    out = json.loads(capsys.readouterr().out)
    assert code == 0 and out["ok"] and json.loads(save.read_text())["n_cuts"] == 4
    assert abs(out["detected"]["bpm"] - 120) <= 1.5 and out["max_abs_ms"] < 40
    assert "jump_ratio" in out["seam_audio"] and out["cut_source"] == "plan"
    assert main(["--json", "measure-beats", str(tmp_path / "missing.mp4")]) == 2
    capsys.readouterr()

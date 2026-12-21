import shutil
import subprocess

import numpy as np
import pytest
import soundfile as sf
from test_beats import make_analysis
from test_render import cfg_for

from music_slideshow import loudness as LN
from music_slideshow import render as R
from music_slideshow.cli import main
from music_slideshow.config import ConfigError, load_project
from music_slideshow.visuals.media import list_images

FF = shutil.which("ffmpeg")
pytestmark = pytest.mark.skipif(FF is None, reason="ffmpeg not available")
SR = 44100


@pytest.fixture()
def hot_song(tmp_path):
    t = np.arange(int(30 * SR)) / SR
    p = tmp_path / "hot.wav"
    sf.write(p, (0.99 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), SR)
    return p


def clip_with_audio(path, volume_db, seconds=10.0):
    subprocess.run(
        [FF, "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc=size=160x120:rate=25:duration={seconds}"]
        + ["-f", "lavfi", "-i", f"sine=frequency=330:duration={seconds}", "-af", f"volume={volume_db}dB"]
        + ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)],
        check=True,
    )
    return path


def level(path, a, b):
    return LN.measure(R.decode_pcm(path, a, b - a))


def render(tmp_path, song, imgs, **kw):
    cfg = cfg_for(song, imgs, start=4.0, length=8, cut_mode="beats", min_gap_beats=1, fit="crop", **kw)
    rep: list[dict] = []
    outs = R.render_variants(
        cfg,
        list_images(imgs),
        tmp_path / "o",
        variants=1,
        preview=True,
        analysis=make_analysis(120),
        loudness=rep,
    )
    return outs[0], rep[0]


def test_hot_song_normalised_to_target(tmp_path, hot_song, image_dir):
    out, rep = render(tmp_path, hot_song, image_dir)
    m = level(out, 0.3, 7.5)
    assert m.lufs == pytest.approx(-14.0, abs=2.0)
    assert m.true_peak <= -1.0 + 0.3
    assert rep["song"]["lufs"] == pytest.approx(-14.0, abs=1.0) and rep["song"]["in_lufs"] > -8


def test_loudness_off_keeps_levels(tmp_path, hot_song, image_dir):
    out, rep = render(tmp_path, hot_song, image_dir, target_lufs=None)
    assert rep == {}
    m = level(out, 0.3, 7.5)
    assert m.lufs == pytest.approx(LN.measure(R.decode_pcm(hot_song, 4.3, 7.2)).lufs, abs=1.0)
    assert m.lufs > -8  # still hot


def test_ambient_intro_and_song_levels(tmp_path, hot_song, image_dir):
    for vol in (-6.0, -20.0):  # a loud and a very quiet clip both land near the intro target
        d = tmp_path / f"c{int(-vol)}"
        d.mkdir()
        clip_with_audio(d / "a.mp4", vol)
        out, rep = render(tmp_path, hot_song, image_dir, ambient_intro=3, clips=[d])
        intro = level(out, 0.2, 2.7)
        song = level(out, 3.4, 10.5)
        assert intro.lufs == pytest.approx(-17.0, abs=2.0)
        assert song.lufs == pytest.approx(-14.0, abs=2.0)
        assert 1.0 < song.lufs - intro.lufs < 6.0  # a few dB, not a ~17 dB drop
        assert rep["intro"]["lufs"] == pytest.approx(-17.0, abs=1.0)


def test_loop_path_normalised(tmp_path, hot_song, image_dir):
    out, rep = render(tmp_path, hot_song, image_dir, loop=True)
    assert level(out, 0.3, 6.0).lufs == pytest.approx(-14.0, abs=2.0)
    assert rep["song"]["true_peak"] <= -1.0


def test_limiter_caps_true_peak(tmp_path):
    rng = np.random.default_rng(0)  # spiky material: peaks far above its loudness
    y = (rng.normal(0, 0.02, (SR * 6, 2))).astype(np.float32)
    y[::4000] = 0.95
    out, rep = LN.normalise(y, -10.0, -1.0)
    assert LN.measure(out).true_peak <= -1.0 + 0.3
    assert rep["lufs"] is not None


def test_silence_untouched():
    y = np.zeros((SR * 2, 2), np.float32)
    out, rep = LN.normalise(y, -14.0)
    assert not out.any() and rep["lufs"] is None


def test_validation_and_yaml(tmp_path):
    with pytest.raises(ConfigError):
        cfg_for("x.wav", ".", target_lufs=-40.0)
    with pytest.raises(ConfigError):
        cfg_for("x.wav", ".", intro_lufs=3.0)
    with pytest.raises(ConfigError):
        cfg_for("x.wav", ".", true_peak_db=0.5)
    c = cfg_for("x.wav", ".")
    assert (c.target_lufs, c.intro_lufs, c.true_peak_db) == (-14.0, -17.0, -1.0)
    y = tmp_path / "p.yaml"
    y.write_text("track: s.wav\ntarget_lufs: off\nintro_lufs: -18\ntrue_peak_db: -1.5\n")
    c = load_project(y)
    assert (c.target_lufs, c.intro_lufs, c.true_peak_db) == (None, -18.0, -1.5)
    y.write_text("track: s.wav\ntarget_lufs: -99\n")
    with pytest.raises(ConfigError):
        load_project(y)


def test_cli_flags_and_json(tmp_path, hot_song, image_dir, monkeypatch, capsys):
    import json

    monkeypatch.chdir(tmp_path)
    p = tmp_path / "s.yaml"
    p.write_text(
        f"track: {hot_song}\nimages: {image_dir}\nstart: 4\nlength: 8\nbpm: 120\ncut_mode: beats\n"
        "min_gap_beats: 2\nvariants: 1\n"
    )
    assert main(["--out", "o", "render", str(p), "--preview", "--json"]) == 0
    obj = json.loads(capsys.readouterr().out)
    assert obj["variants"][0]["loudness"]["song"]["lufs"] == pytest.approx(-14.0, abs=1.0)
    assert obj["options"]["target_lufs"] == -14.0
    assert main(["--out", "o", "render", str(p), "--preview", "--json", "--no-loudness"]) == 0
    obj = json.loads(capsys.readouterr().out)
    assert obj["variants"][0]["loudness"] == {} and obj["options"]["target_lufs"] is None
    assert "loudness=off" in obj["options"]["label"]
    assert main(["--out", "o", "render", str(p), "--preview", "--json", "--target-lufs", "-40"]) == 2

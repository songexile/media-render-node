import json
import shutil
import subprocess

import numpy as np
import pytest
import soundfile as sf
from test_beats import make_analysis
from test_clips import synth_clip
from test_render import cfg_for, probe

from music_slideshow import clips as CL
from music_slideshow import render as R
from music_slideshow.cli import main
from music_slideshow.config import ConfigError
from music_slideshow.visuals.media import list_images

FF = shutil.which("ffmpeg")
pytestmark = pytest.mark.skipif(FF is None, reason="ffmpeg not available")
SR = 44100


@pytest.fixture()
def song_wav(tmp_path):
    t = np.arange(int(30 * SR)) / SR
    p = tmp_path / "song880.wav"
    sf.write(p, (0.5 * np.sin(2 * np.pi * 880 * t)).astype(np.float32), SR)
    return p


@pytest.fixture()
def clips440(tmp_path):
    d = tmp_path / "clips"
    d.mkdir()
    synth_clip(d / "a.mp4", 12.0, "160x120")  # sine 440 Hz audio
    return d


def pcm(path, a, b):
    raw = subprocess.run(
        [FF, "-v", "error", "-ss", str(a), "-t", str(b - a), "-i", str(path), "-f", "f32le", "-ac", "1"]
        + ["-ar", str(SR), "-"],
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(raw, np.float32)


def peak_hz(y):
    s = np.abs(np.fft.rfft(y * np.hanning(len(y))))
    return np.fft.rfftfreq(len(y), 1 / SR)[int(np.argmax(s))]


def cfg(song, imgs, clips, **kw):
    kw = {"start": 4.0, "length": 8, "cut_mode": "beats", "min_gap_beats": 1, "clips": [clips], **kw}
    return cfg_for(song, imgs, **kw)


def test_validation():
    with pytest.raises(ConfigError):
        cfg_for("x.wav", ".", ambient_intro=-1)
    with pytest.raises(ConfigError):
        cfg_for("x.wav", ".", ambient_intro=99)
    assert cfg_for("x.wav", ".").ambient_intro == 0.0


def test_off_is_unchanged(song_wav, image_dir, clips440):
    a = make_analysis(120)
    imgs = list_images(image_dir)
    base = R.build_plan(cfg(song_wav, image_dir, clips440), a, imgs, 3)
    zero = R.build_plan(cfg(song_wav, image_dir, clips440, ambient_intro=0), a, imgs, 3)
    assert base.intro == 0 and base.length == 8
    assert zero.cut_list() == base.cut_list() and zero.image_order() == base.image_order()
    assert not any(s.ambient for s in zero.shots)


def test_plan_offsets_and_windows(song_wav, image_dir, clips440):
    a = make_analysis(120)
    imgs = list_images(image_dir)
    c = cfg(song_wav, image_dir, clips440, ambient_intro=3, clips_ratio=1.0)
    infos = CL.load_clips([clips440])
    base = R.build_plan(cfg(song_wav, image_dir, clips440), a, imgs, 3)
    p = R.build_plan(c, a, imgs, 3, clips=infos)
    assert p.intro == 3 and p.length == pytest.approx(11) and p.start == 4.0
    s0 = p.shots[0]
    assert s0.ambient and (s0.start, s0.end, s0.clip_in) == (0.0, 3.0, 0.0)
    assert p.shots[1].start == pytest.approx(3.0)
    assert [s.start - 3 for s in p.shots[1:]] == pytest.approx(base.cut_list())  # song cuts only shifted
    assert p.shots[-1].end == pytest.approx(11)
    later = [s for s in p.shots[1:] if s.clip is not None]
    assert later and all(s.clip_in >= 3.0 - 1e-6 for s in later)  # never reuse the intro window


def test_shortened_to_clip_and_missing_clip_error(tmp_path, song_wav, image_dir):
    d = tmp_path / "short"
    d.mkdir()
    synth_clip(d / "s.mp4", 2.0, "160x120")
    p = R.build_plan(
        cfg(song_wav, image_dir, d, ambient_intro=5),
        make_analysis(120),
        list_images(image_dir),
        3,
        clips=CL.load_clips([d]),
    )
    assert 1.8 < p.intro <= 2.1 and p.length == pytest.approx(8 + p.intro)
    with pytest.raises(ConfigError, match="ambient_intro needs a video clip"):
        R.build_plan(
            cfg(song_wav, image_dir, d, ambient_intro=3), make_analysis(120), list_images(image_dir), 3
        )


def test_render_audio_and_video(tmp_path, song_wav, image_dir, clips440, has_ffprobe):
    c = cfg(song_wav, image_dir, clips440, ambient_intro=3, fit="crop")
    plans = []
    outs = R.render_variants(
        c,
        list_images(image_dir),
        tmp_path,
        variants=1,
        preview=True,
        analysis=make_analysis(120),
        plans=plans,
    )
    out = outs[0]
    assert float(probe(out)["format"]["duration"]) == pytest.approx(11, abs=0.15)
    a = pcm(out, 0.3, 2.5)
    assert np.abs(a).max() > 0.05 and peak_hz(a) == pytest.approx(440, abs=15)  # clip audio, not song
    b = pcm(out, 3.3, 7.0)
    assert peak_hz(b) == pytest.approx(880, abs=15)  # the song
    # first frames come from the clip (testsrc has a distinctive colour bar layout, not the noise stills)
    first = next(R.iter_frames(plans[0], c, 108, 192, 30))
    assert first.shape == (192, 108, 3) and plans[0].shots[0].clip is not None


def test_no_clips_is_a_clear_error(tmp_path, song_wav, image_dir):
    c = cfg(song_wav, image_dir, tmp_path / "nope", ambient_intro=3)
    with pytest.raises(ConfigError):
        R.render_variants(
            c, list_images(image_dir), tmp_path, variants=1, preview=True, analysis=make_analysis(120)
        )


def test_cli_exit_2_json(tmp_path, song_wav, image_dir, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    y = tmp_path / "s.yaml"
    y.write_text(f"track: {song_wav}\nimages: {image_dir}\nstart: 4\nlength: 8\nbpm: 120\nvariants: 1\n")
    code = main(
        ["--out", "o", "render", str(y), "--preview", "--ambient-intro", "3", "--clips", "nope", "--json"]
    )
    obj = json.loads(capsys.readouterr().out)
    assert code == 2 and obj["ok"] is False and "ambient_intro needs a video clip" in obj["error"]["message"]


def test_options_label():
    from music_slideshow import hook as HK

    assert "ambient_intro=3" in HK.options_label(cfg_for("x.wav", ".", ambient_intro=3))
    assert "ambient" not in HK.options_label(cfg_for("x.wav", "."))

"""Seamless loop: concatenate a looped render with itself (ffmpeg) and look at the seam."""

import subprocess

import numpy as np
import pytest
import soundfile as sf
from PIL import Image
from test_beats import make_analysis
from test_hook import cfg_for
from test_render import probe

from music_slideshow import render as R
from music_slideshow.visuals.media import list_images

SR = 44100


@pytest.fixture()
def tone_wav(tmp_path):
    """Continuous tone + 2nd harmonic, not periodic over the clip (a plain wrap would jump); no silence."""
    t = np.arange(int(25 * SR)) / SR
    y = 0.35 * np.sin(2 * np.pi * 223.7 * t) + 0.15 * np.sin(2 * np.pi * 447.1 * t + 1.0)
    y *= 0.8 + 0.2 * np.sin(2 * np.pi * 0.5 * t)
    p = tmp_path / "tone.wav"
    sf.write(p, y.astype(np.float32), SR)
    return p


def _concat_twice(ffmpeg, mp4, wav, png, t_seam, length):
    """Audio of the file played twice (decoded PCM) + the video frame at t_seam of the second copy."""
    run = [ffmpeg, "-v", "error", "-y", "-i", str(mp4), "-i", str(mp4)]
    # trim each copy to the video duration: the AAC encoder pads the last frame with ~10 ms of silence
    cut = f"atrim=0:{length:.4f},asetpts=PTS-STARTPTS"
    fa = f"[0:a]{cut}[x];[1:a]{cut}[y];[x][y]concat=n=2:v=0:a=1[a]"
    subprocess.check_call([*run, "-filter_complex", fa, "-map", "[a]", "-ar", str(SR), "-ac", "1", str(wav)])
    fv = "[0:v][1:v]concat=n=2:v=1:a=0[v]"
    subprocess.check_call(
        [*run, "-filter_complex", fv, "-map", "[v]", "-ss", f"{t_seam:.3f}", "-frames:v", "1", str(png)]
    )


def test_loop_concatenated_with_itself_has_no_audio_click_and_matching_first_frame(
    tmp_path, tone_wav, image_dir, has_ffprobe
):
    """Render a short looped clip, play it twice back to back (ffmpeg concat) and check the seam:
    (1) audio: the largest sample-to-sample step within +-5 ms of the join is not a sharp discontinuity
    compared with the largest step elsewhere in the audio;
    (2) picture: the first frame of the second copy equals the last frame of the first (closing hero)."""
    kw = dict(start=4.0, length=8, min_gap_beats=2, bpm=120)
    a = make_analysis(120)
    imgs = list_images(image_dir)
    ffmpeg = R.ffmpeg_exe()
    cfg = cfg_for(tone_wav, image_dir, loop=True, loop_seam="hero", **kw)
    out = R.render_variants(
        cfg, imgs, tmp_path / "loop", variants=1, preview=True, analysis=a, layout="full"
    )[0]
    length = float(probe(out)["format"]["duration"])
    wav, png = tmp_path / "loop.wav", tmp_path / "loop.png"
    _concat_twice(ffmpeg, out, wav, png, length + 0.02, length)
    y, sr = sf.read(wav)
    seam = round(length * sr)
    win = int(0.005 * sr)
    step = np.abs(np.diff(y))
    near = step[seam - win : seam + win].max()
    far = np.concatenate([step[int(1 * sr) : seam - int(0.5 * sr)], step[seam + int(0.5 * sr) : -sr]]).max()
    # AAC adds a little ringing where a file starts, hence the 3x allowance; a real click is ~50x
    assert near <= 3.0 * far, f"click at the loop seam: step {near:.4f} vs elsewhere {far:.4f}"
    src, _ = sf.read(tone_wav)
    hard = abs(src[int(12.0 * sr) - 1] - src[int(4.0 * sr)])  # plain wrap without the crossfade
    assert hard > 10 * far  # the check is sensitive: a hard wrap on this tone would click
    # picture: frame at the start of the second copy vs the very first frame of the clip
    first = np.asarray(Image.open(png).convert("RGB"), int)
    cfg = cfg_for(tone_wav, image_dir, loop=True, loop_seam="hero", **kw)
    plan = R.build_plan(cfg, a, imgs, cfg.seed + 1, "full")
    assert plan.image_order()[-1] == plan.image_order()[0]
    f0 = next(R.iter_frames(plan, cfg, 540, 960, 30)).astype(int)
    assert np.abs(first - f0).mean() < 6  # h264 noise only: same hero image


def test_cut_seam_loop_is_frame_exact_click_free_and_restarts_on_a_cut(
    tmp_path, tone_wav, image_dir, has_ffprobe
):
    """Default loop seam (cut) at 145 BPM: 5 bars = 8.2759 s = 248.28 frames, so the loop audio is fitted to
    the 248-frame picture; played twice there is no click at the join, and the picture jumps (a cut on
    the bar line), it does not repeat or dissolve into the first image."""
    a = make_analysis(145)
    start = round(10 * 60 / 145, 4)  # a beat of the fake grid
    cfg = cfg_for(tone_wav, image_dir, loop=True, start=start, length=8.3, min_gap_beats=1, bpm=145)
    plans: list = []
    out = R.render_variants(
        cfg, list_images(image_dir), tmp_path / "cut", variants=1, preview=True, analysis=a, plans=plans
    )[0]
    plan = plans[0]
    assert plan.seam == "cut" and plan.image_order()[-1] != plan.image_order()[0]
    assert plan.length == pytest.approx(20 * 60 / 145, abs=1e-3)  # 5 bars
    n_frames = round(plan.length * 30)
    length = n_frames / 30
    wav, png = tmp_path / "cut.wav", tmp_path / "cut.png"
    _concat_twice(R.ffmpeg_exe(), out, wav, png, length + 0.02, length)
    y, sr = sf.read(wav)
    seam = round(length * sr)
    win = int(0.005 * sr)
    step = np.abs(np.diff(y))
    near = step[seam - win : seam + win].max()
    far = np.concatenate([step[int(1 * sr) : seam - int(0.5 * sr)], step[seam + int(0.5 * sr) : -sr]]).max()
    assert near <= 3.0 * far, f"click at the loop seam: step {near:.4f} vs elsewhere {far:.4f}"
    last = next(iter(list(R.iter_frames(plan, cfg, 540, 960, 30))[-1:])).astype(int)
    second = np.asarray(Image.open(png).convert("RGB"), int)  # first frames of the replay
    assert np.abs(second - last).mean() > 6  # a real cut at the seam, not a frozen / dissolved hero


def test_fit_to_frames_stretches_only_small_mismatches():
    y = np.random.default_rng(0).standard_normal((44100, 2)).astype(np.float32)
    assert len(R.fit_to_frames(y, 30, 30)) == 44100  # already exact
    z = R.fit_to_frames(y, 29, 30)  # 0.9667 s: 3.3% off -> left alone
    assert len(z) == 44100
    w = R.fit_to_frames(y[:44130], 30, 30)  # 30 samples long: stretched to the frame-exact length
    assert len(w) == 44100 and w.dtype == np.float32

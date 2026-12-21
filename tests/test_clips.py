import shutil
import subprocess

import numpy as np
import pytest
from test_beats import make_analysis
from test_render import cfg_for, probe

from music_slideshow import clips as CL
from music_slideshow import render as R
from music_slideshow.visuals.media import list_images

FF = shutil.which("ffmpeg")
pytestmark = pytest.mark.skipif(FF is None, reason="ffmpeg not available")


def synth_clip(path, seconds=3.0, size="320x240", src="testsrc", audio=True):
    cmd = [FF, "-v", "error", "-y", "-f", "lavfi", "-i", f"{src}=size={size}:rate=25:duration={seconds}"]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", *(["-c:a", "aac"] if audio else []), str(path)]
    subprocess.run(cmd, check=True)
    return path


@pytest.fixture()
def clip_dir(tmp_path):
    d = tmp_path / "clips"
    d.mkdir()
    synth_clip(d / "a.mp4", 3.0)
    synth_clip(d / "b.mp4", 1.0, "640x360", "smptebars")
    (d / "broken.mp4").write_bytes(b"not a video")
    (d / "notes.txt").write_text("x")
    return d


def plan_for(click_wav, image_dir, clip_dir, seed=3, **kw):
    cfg = cfg_for(click_wav, image_dir, length=10, min_gap_beats=0, cut_mode="beats", clips=[clip_dir], **kw)
    infos = CL.load_clips(cfg.clips)
    return cfg, R.build_plan(cfg, make_analysis(120), list_images(image_dir), seed, clips=infos)


def test_probe_skips_unreadable(clip_dir, capsys):
    infos = CL.load_clips([clip_dir])
    assert [i.path.name for i in infos] == ["a.mp4", "b.mp4"]
    assert "broken.mp4" in capsys.readouterr().err
    a = infos[0]
    assert (a.width, a.height) == (320, 240) and abs(a.duration - 3.0) < 0.2 and round(a.fps) == 25


def test_missing_or_empty_folder_is_fine(tmp_path):
    assert CL.load_clips([tmp_path / "nope"]) == []
    (tmp_path / "empty").mkdir()
    assert CL.load_clips([tmp_path / "empty"]) == []


def test_no_clips_plan_unchanged(click_wav, image_dir, clip_dir):
    cfg = cfg_for(click_wav, image_dir, length=10, min_gap_beats=0, cut_mode="beats")
    imgs = list_images(image_dir)
    base = R.build_plan(cfg, make_analysis(120), imgs, 3)
    # clips available but neither ratio nor opener => identical; ratio set but no clips => identical
    cfg2 = cfg_for(click_wav, image_dir, length=10, min_gap_beats=0, cut_mode="beats", clips_ratio=0.5)
    other = R.build_plan(cfg2, make_analysis(120), imgs, 3, clips=[])
    assert other.image_order() == base.image_order() and all(s.clip is None for s in other.shots)
    assert [s.seed for s in other.shots] == [s.seed for s in base.shots]


def test_clip_opener_and_ratio(click_wav, image_dir, clip_dir):
    _, p = plan_for(click_wav, image_dir, clip_dir, clip_opener=True)
    assert p.shots[0].clip is not None and sum(s.clip is not None for s in p.shots) == 1
    _, p = plan_for(click_wav, image_dir, clip_dir, clips_ratio=0.5)
    n = len(p.shots)
    assert sum(s.clip is not None for s in p.shots) == round(0.5 * n)
    _, p = plan_for(click_wav, image_dir, clip_dir, clips_ratio=0.01)
    assert sum(s.clip is not None for s in p.shots) == 1  # at least one when ratio > 0
    _, p2 = plan_for(click_wav, image_dir, clip_dir, clips_ratio=0.01)
    assert [(s.clip, s.clip_in) for s in p.shots] == [(s.clip, s.clip_in) for s in p2.shots]  # deterministic


def test_loop_closing_shot_repeats_clip(click_wav, image_dir, clip_dir):
    _, p = plan_for(click_wav, image_dir, clip_dir, clip_opener=True, loop=True, loop_seam="hero")
    first, last = p.shots[0], p.shots[-1]
    assert first.clip and (last.clip, last.clip_in) == (first.clip, first.clip_in)
    # a still opener + hero loop never ends on a clip (the closing shot is the hero still)
    _, p = plan_for(click_wav, image_dir, clip_dir, clips_ratio=1.0, loop=True, loop_seam="hero")
    assert p.shots[-1].clip is None


def test_cut_loop_last_clip_shot_differs_from_the_opener(click_wav, image_dir, clip_dir):
    # loop_seam cut (default): the last shot sits right before shot 0 in the loop, so it is not the opener
    _, p = plan_for(click_wav, image_dir, clip_dir, clip_opener=True, clips_ratio=1.0, loop=True)
    assert p.shots[0].clip is not None and p.shots[-1].clip is not None
    assert p.shots[-1].clip != p.shots[0].clip


def test_in_point_inside_clip():
    assert CL.pick_in_point(10.0, 2.0, 5) == CL.pick_in_point(10.0, 2.0, 5)
    assert 0 <= CL.pick_in_point(10.0, 2.0, 5) <= 8.0
    assert CL.pick_in_point(1.0, 2.0, 5) == 0.0


def test_assign_windows_sequential_and_wrap():
    w = CL.assign_windows(20.0, [2.0, 3.0, 1.5])
    assert w == [0.0, 2.0, 5.0]
    # remaining tail too short -> wrap to start, no crash
    assert CL.assign_windows(5.0, [2.0, 2.0, 2.0]) == [0.0, 2.0, 0.0]
    assert CL.assign_windows(1.0, [2.0, 2.0]) == [0.0, 0.0]
    assert CL.assign_windows(10.0, []) == []


def test_shared_source_windows_advance_and_hero_repeat(tmp_path, click_wav, image_dir):
    d = tmp_path / "one"
    d.mkdir()
    synth_clip(d / "long.mp4", 30.0, "160x120")
    _, p = plan_for(click_wav, image_dir, d, clips_ratio=1.0, clip_opener=True, loop=True, loop_seam="hero")
    cs = [s for s in p.shots if s.clip is not None]
    assert cs[0] is p.shots[0] and cs[0].clip_in == 0.0
    body = [s for s in cs if s is not p.shots[-1]]
    for a, b in zip(body, body[1:], strict=False):
        if b.clip_in > 0:  # not wrapped
            assert b.clip_in == pytest.approx(a.clip_in + (a.end - a.start), abs=0.01)
    last = p.shots[-1]
    assert (last.clip, last.clip_in) == (p.shots[0].clip, p.shots[0].clip_in)


def test_single_clip_shot_starts_at_zero(click_wav, image_dir, clip_dir):
    _, p = plan_for(click_wav, image_dir, clip_dir, clip_opener=True, clips_ratio=0.0)
    assert p.shots[0].clip_in == 0.0


@pytest.mark.parametrize("layout", ["framed", "full", "stretch"])
def test_stream_fit_size_trim_and_mute(clip_dir, layout):
    w, h, fps = 270, 480, 25
    cmd = CL.clip_command(clip_dir / "a.mp4", 0.5, 10, 3.0, layout, w, h, fps)
    assert "-an" in cmd
    s = CL.ClipStream(cmd, w, h)
    frames = [s.read().copy() for _ in range(12)]  # 2 past the 10 requested: last frame is held
    s.close()
    assert frames[0].shape == (h, w, 3) and frames[0].std() > 5
    assert np.array_equal(frames[9], frames[11])  # exactly 10 frames decoded, then the last is held
    assert not np.array_equal(frames[0], frames[9])  # it moves


def test_short_clip_loops(tmp_path):
    w, h = 108, 192
    short = synth_clip(tmp_path / "short.mp4", 1.0)
    cmd = CL.clip_command(short, 0.0, 50, 1.0, "full", w, h, 25)  # 2 s from a 1 s clip
    s = CL.ClipStream(cmd, w, h)
    frames = [s.read().copy() for _ in range(50)]
    s.close()
    assert frames[49].std() > 5 and not np.array_equal(frames[48], frames[49])  # still decoding past 1 s


def test_render_with_clip_opener(tmp_path, click_wav, image_dir, clip_dir, has_ffprobe):
    cfg = cfg_for(
        click_wav,
        image_dir,
        start=1,
        length=8,
        cut_mode="beats",
        min_gap_beats=1,
        clips=[clip_dir],
        clip_opener=True,
        loop=True,
        fit="crop",
    )
    plans, timings = [], []
    outs = R.render_variants(
        cfg,
        list_images(image_dir),
        tmp_path,
        variants=1,
        preview=True,
        analysis=make_analysis(120),
        plans=plans,
        timings=timings,
    )
    assert plans[0].shots[0].clip is not None and len(timings) == 1
    info = probe(outs[0])
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    assert (v["width"], v["height"]) == (540, 960)
    assert [s["codec_type"] for s in info["streams"]].count("audio") == 1  # the song only
    assert abs(float(info["format"]["duration"]) - plans[0].length) < 0.3

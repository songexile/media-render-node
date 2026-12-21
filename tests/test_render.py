import json
import subprocess

import pytest
from test_beats import make_analysis

from music_slideshow import hook as HK
from music_slideshow import render as R
from music_slideshow.audio import beats as B
from music_slideshow.config import ProjectConfig
from music_slideshow.visuals.media import list_images


def cfg_for(track, imgs, **kw):
    return ProjectConfig(track=track, images=imgs, name="t", **kw).validate()


def test_same_seed_same_plan(click_wav, image_dir):
    cfg = cfg_for(click_wav, image_dir, start=2, length=10, min_gap_beats=0, cut_mode="beats")
    a = make_analysis(120)
    imgs = list_images(image_dir)
    p1, p2 = R.build_plan(cfg, a, imgs, 7), R.build_plan(cfg, a, imgs, 7)
    assert p1.cut_list() == p2.cut_list() and p1.image_order() == p2.image_order()
    assert [s.seed for s in p1.shots] == [s.seed for s in p2.shots]
    p3 = R.build_plan(cfg, a, imgs, 8)
    assert p3.image_order() != p1.image_order()


def test_no_back_to_back_repeat(click_wav, image_dir):
    cfg = cfg_for(click_wav, image_dir, length=10, min_gap_beats=0, cut_mode="beats")
    plan = R.build_plan(cfg, make_analysis(120), list_images(image_dir), 3)
    names = plan.image_order()
    assert all(x != y for x, y in zip(names, names[1:], strict=False))


def probe(path):
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,width,height,pix_fmt:format=duration",
            "-of",
            "json",
            str(path),
        ]
    )
    return json.loads(out)


@pytest.mark.parametrize("layout", ["full", "framed"])
def test_preview_render_ffprobe(tmp_path, click_wav, image_dir, has_ffprobe, layout):
    cfg = cfg_for(click_wav, image_dir, start=1, length=10, cut_mode="beats", min_gap_beats=1)
    outs = R.render_variants(
        cfg,
        list_images(image_dir),
        tmp_path,
        variants=1,
        preview=True,
        analysis=make_analysis(120),
        layout=layout,
    )
    info = probe(outs[0])
    v = [s for s in info["streams"] if s["codec_type"] == "video"][0]
    assert (v["width"], v["height"], v["pix_fmt"]) == (540, 960, "yuv420p")
    assert any(s["codec_type"] == "audio" for s in info["streams"])
    assert float(info["format"]["duration"]) == pytest.approx(10, abs=0.1)
    assert outs[0].name.endswith("_v1_preview.mp4")


def test_default_render_is_clean_static_cuts(click_wav, image_dir):
    """USER DIRECTIVE: by default frames are the plain laid-out image, no motion/grain/grade."""
    import numpy as np

    from music_slideshow.visuals import media as M

    cfg = cfg_for(click_wav, image_dir, start=1, length=10, cut_mode="beats", min_gap_beats=1)
    plan = R.build_plan(cfg, make_analysis(120), list_images(image_dir), 3, "full")
    frames = list(R.iter_frames(plan, cfg, 108, 192, 30))
    s0 = plan.shots[0]
    n0 = round((plan.shots[1].start - s0.start) * 30)
    assert all(np.array_equal(frames[0], f) for f in frames[1:n0])  # no motion within a shot
    ref = M.layout(
        M.load_image(s0.image),
        "full",
        108,
        192,
        (float(np.random.default_rng(s0.seed).uniform(0.3, 0.7)), 0.5),
    )
    assert np.array_equal(frames[0], ref)  # no grade / crunch / grain


@pytest.mark.parametrize("flag", ["camcorder", "push_in"])
def test_motion_flags_move_frames(click_wav, image_dir, flag):
    import numpy as np

    from music_slideshow.config import LookConfig

    cfg = cfg_for(
        click_wav,
        image_dir,
        start=1,
        length=10,
        cut_mode="beats",
        min_gap_beats=2,
        look=LookConfig(**{flag: True}),
    )
    plan = R.build_plan(cfg, make_analysis(120), list_images(image_dir), 3, "full")
    frames = list(R.iter_frames(plan, cfg, 108, 192, 30))
    assert not np.array_equal(frames[0], frames[10])


def test_era_look_flag_changes_pixels(click_wav, image_dir):
    import numpy as np

    from music_slideshow.config import LookConfig

    base = cfg_for(click_wav, image_dir, start=1, length=10, cut_mode="beats", min_gap_beats=2)
    era = cfg_for(
        click_wav,
        image_dir,
        start=1,
        length=10,
        cut_mode="beats",
        min_gap_beats=2,
        look=LookConfig(era_look=True),
    )
    plan = R.build_plan(base, make_analysis(120), list_images(image_dir), 3, "full")
    a = next(R.iter_frames(plan, base, 108, 192, 30))
    b = next(R.iter_frames(plan, era, 108, 192, 30))
    assert not np.array_equal(a, b)


@pytest.mark.parametrize("mode", ["beats", "every_n_beats", "onsets"])
def test_beat_alignment_plan_and_video(tmp_path, click_wav, image_dir, has_ffprobe, mode):
    """Every cut is within ~1 frame of a beat (beats / every_n_beats), in the plan and in the MP4."""
    from music_slideshow import check as C

    cfg = cfg_for(
        click_wav, image_dir, start=1, length=10, cut_mode=mode, min_gap_beats=1, every_n_beats=2, bpm=120
    )
    a = make_analysis(120)
    cuts = HK.cuts_for(cfg, a)  # what the render uses (incl. the first cut by beat 2)
    assert cuts[:3] == B.cut_times(a, cfg.start, cfg.length, mode, cfg.every_n_beats, cfg.min_gap_beats)[
        :3
    ] or (mode == "every_n_beats" and cuts[1] == pytest.approx(0.5))
    outs = R.render_variants(cfg, list_images(image_dir), tmp_path, variants=1, preview=True, analysis=a)
    pr = C.check_plan(cuts, a, cfg.start, 30)
    vr = C.check_video(outs[0], a, cfg.start, cuts)
    if mode != "onsets":  # onsets sit 10 ms after the beat in this fake analysis, still < 1 frame
        assert pr.ok and vr.ok, (C.format_report("plan", pr), C.format_report("video", vr))
    assert 0 < len(vr.cuts) <= len(cuts) - 1
    assert vr.worst <= 1 / 30 + 1e-6


def test_probe_fps_without_ffprobe(tmp_path, click_wav, image_dir):
    from music_slideshow import check as C

    cfg = cfg_for(click_wav, image_dir, start=1, length=10, cut_mode="beats", min_gap_beats=4)
    out = R.render_variants(
        cfg, list_images(image_dir), tmp_path, variants=1, preview=True, analysis=make_analysis(120)
    )[0]
    assert C._probe_fps(out) == 30


def test_check_video_fails_when_cuts_missing(tmp_path, click_wav, image_dir):
    from music_slideshow import check as C

    a = make_analysis(120)
    cfg = cfg_for(click_wav, image_dir, start=1, length=10, cut_mode="beats", min_gap_beats=1)
    cuts = B.cut_times(a, cfg.start, cfg.length, "beats", 2, 1)
    out = R.render_variants(cfg, list_images(image_dir), tmp_path, variants=1, preview=True, analysis=a)[0]
    assert C.check_video(out, a, cfg.start, cuts).ok
    claimed = cuts + [x + 0.01 for x in cuts[1:]]  # pretend twice as many cuts were planned
    assert not C.check_video(out, a, cfg.start, claimed).ok


@pytest.mark.parametrize(
    ("fit", "expected"), [("stretch", {"stretch"}), ("crop", {"full"}), ("blur", {"full", "framed"})]
)
def test_fit_selects_layout(click_wav, image_dir, fit, expected):
    cfg = cfg_for(click_wav, image_dir, length=10, min_gap_beats=0, fit=fit)
    imgs = list_images(image_dir)
    got = {R.build_plan(cfg, make_analysis(120), imgs, s).layout for s in range(4)}
    assert got == expected


def test_invalid_fit_rejected(click_wav, image_dir):
    from music_slideshow.config import ConfigError

    with pytest.raises(ConfigError):
        cfg_for(click_wav, image_dir, fit="zoom")

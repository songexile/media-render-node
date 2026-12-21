import numpy as np
import pytest
from test_beats import make_analysis
from test_render import cfg_for

from music_slideshow import render as R
from music_slideshow.config import ConfigError
from music_slideshow.visuals import effects as E
from music_slideshow.visuals.media import list_images


def test_params_deterministic_and_varied():
    assert E.kenburns_params(5) == E.kenburns_params(5)
    assert len({E.kenburns_params(s) for s in range(40)}) > 3


def test_frames_smooth_and_inside_canvas():
    rng = np.random.default_rng(1)
    base = (rng.random((48, 27)) * 255).astype(np.uint8)
    canvas = np.repeat(np.repeat(base, 8, 0), 8, 1)[..., None].repeat(3, 2)  # blocky 384x216 content
    for seed in range(12):
        kb = E.kenburns_params(seed)
        fr = [E.kenburns_frame(canvas, k / 30, 2.0, kb).astype(np.float32) for k in range(60)]
        steps = [np.abs(a - b).mean() for a, b in zip(fr, fr[1:], strict=False)]
        assert max(steps) < 6  # no jumps/jitter between neighbouring frames
        assert fr[0].shape == canvas.shape
    # start of a push-in is the untouched canvas
    kb = next(E.kenburns_params(s) for s in range(50) if E.kenburns_params(s).zoom_in)
    assert np.array_equal(E.kenburns_frame(canvas, 0.0, 2.0, kb), canvas)
    assert not np.array_equal(E.kenburns_frame(canvas, 2.0, 2.0, kb), canvas)


def shot_renderer(click_wav, image_dir, **kw):
    cfg = cfg_for(click_wav, image_dir, length=8, min_gap_beats=0, cut_mode="beats", **kw)
    plan = R.build_plan(cfg, make_analysis(120), list_images(image_dir), 3)
    return cfg, plan, [R.ShotRenderer(s, cfg, 108, 192, 30) for s in plan.shots]


def test_default_none_is_static(click_wav, image_dir):
    _, _, rs = shot_renderer(click_wav, image_dir)
    assert all(r.kb is None for r in rs)
    assert np.array_equal(rs[1].frame(0, 5), rs[1].frame(7, 12))  # identical frames: no zoom


def test_kenburns_moves_stills_only_and_replaces_push_in_first(click_wav, image_dir):
    cfg, plan, rs = shot_renderer(click_wav, image_dir, motion="kenburns")
    assert all(r.kb is not None for r in rs)
    r1 = rs[1]
    n = int((plan.shots[1].end - plan.shots[1].start) * 30) - 1
    assert not np.array_equal(r1.frame(0, 0), r1.frame(n, n))
    # push_in_first + kenburns: shot 1 uses kenburns only (look not switched to push_in)
    cfg2, _, rs2 = shot_renderer(click_wav, image_dir, motion="kenburns")
    cfg2.hook.push_in_first = True
    r0 = R.ShotRenderer(plan.shots[0], cfg2, 108, 192, 30)
    assert r0.kb is not None and not r0.look.push_in
    # push_in_first alone still uses the push_in path
    cfg3, _, _ = shot_renderer(click_wav, image_dir)
    cfg3.hook.push_in_first = True
    assert R.ShotRenderer(plan.shots[0], cfg3, 108, 192, 30).look.push_in


def test_invalid_motion(click_wav, image_dir):
    with pytest.raises(ConfigError):
        cfg_for(click_wav, image_dir, motion="spin")

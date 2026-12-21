"""Flash opener (hero 1 beat, quarter-beat burst, then beats; no hero return) and hook_text_mode."""

import numpy as np
import pytest
from test_beats import make_analysis
from test_config import write
from test_hook import _args, cfg_for

from music_slideshow import hook as HK
from music_slideshow import render as R
from music_slideshow.audio import beats as B
from music_slideshow.config import ConfigError, HookConfig, hook_preset, load_project
from music_slideshow.visuals.media import list_images

KW = dict(start=2.0, length=10, min_gap_beats=1, bpm=120)  # 120 bpm: beat 0.5 s, bar 2 s


def flash_cfg(click_wav, image_dir, burst=4, **extra):
    return cfg_for(
        click_wav, image_dir, hook=HookConfig(flash_intro=True, flash_burst=burst), **{**KW, **extra}
    )


def test_flash_cut_pattern_hero_burst_then_beats(click_wav, image_dir):
    a = make_analysis(120)
    cfg = flash_cfg(click_wav, image_dir)
    cuts = HK.cuts_for(cfg, a)
    beat, n = 0.5, 4
    assert cuts[0] == 0.0
    assert cuts[1] == pytest.approx(beat)  # hero lasts exactly one beat, like every other still
    burst = cuts[1 : 1 + n]
    assert burst == pytest.approx([beat + j * beat / 4 for j in range(n)])  # quarter beats
    assert cuts[1 + n] == pytest.approx(2 * beat)  # no hero return: normal cuts take over on beat 3
    normal = np.diff(cuts[1 + n :])
    assert normal == pytest.approx([beat] * len(normal))  # then plain on-beat cuts
    assert HK.fine_window(cfg, a) == (pytest.approx(2 * beat), 4)


@pytest.mark.parametrize(("n", "back"), [(3, 2), (5, 3), (6, 3)])
def test_flash_burst_ends_on_a_whole_beat(click_wav, image_dir, n, back):
    cuts, used = HK.flash_plan(flash_cfg(click_wav, image_dir, burst=n), make_analysis(120))
    assert used == n and cuts[1] == pytest.approx(0.5)
    assert cuts[n + 1] == pytest.approx(back * 0.5)  # first normal cut on a whole beat
    shots = np.diff(cuts)
    assert max(shots[: n + 1]) <= 0.5 + 1e-6  # no opener shot (hero or burst) is longer than a beat


def test_flash_images_hero_burst_then_new(click_wav, image_dir):
    a = make_analysis(120)
    cfg = flash_cfg(click_wav, image_dir)
    imgs = list_images(image_dir)  # 5 images
    plan = R.build_plan(cfg, a, imgs, 3, "full")
    order = plan.image_order()
    n = 4
    hero = order[0]
    burst = order[1 : n + 1]
    assert hero not in burst and len(set(burst)) == n  # burst = different shots, none is the hero
    assert order[n + 1] not in (hero, burst[-1])  # no hero return, no repeat right after the burst
    assert hero not in order[1 : 3 + n]  # the hero is not re-shown anywhere near the opener
    assert len(plan.shots) == len(HK.cuts_for(cfg, a))


def test_flash_burst_size_and_off_by_default(click_wav, image_dir):
    a = make_analysis(120)
    off = cfg_for(click_wav, image_dir, **KW)
    assert HK.flash_plan(off, a) is None and not off.hook.flash_intro
    for n in (3, 6):
        cuts, used = HK.flash_plan(flash_cfg(click_wav, image_dir, burst=n), a)
        assert used == n
    with pytest.raises(ConfigError):
        flash_cfg(click_wav, image_dir, burst=9)


def test_flash_not_implied_by_hook_and_combinable():
    assert not hook_preset().flash_intro
    h = hook_preset(HookConfig(flash_intro=True))
    assert h.flash_intro and h.best_first and h.text == ""


def test_flash_flags_and_yaml(tmp_path):
    from music_slideshow.cli import _project

    p = write(tmp_path, "track: a.mp3\n")
    assert not _project(str(p), args=_args(["render", str(p), "--hook"])).hook.flash_intro
    cfg = _project(str(p), args=_args(["render", str(p), "--hook", "--flash-intro"]))
    assert cfg.hook.flash_intro and cfg.hook.best_first and "flash_intro" in cfg.hook.options()
    y = load_project(write(tmp_path, "track: a.mp3\nflash_intro: true\n"), tmp_path)
    assert y.hook.flash_intro


def test_flash_too_short_clip_falls_back(click_wav, image_dir):
    a = make_analysis(25)  # beat 2.4 s: the first cut after the burst would land after 60% of the clip
    cfg = cfg_for(click_wav, image_dir, hook=HookConfig(flash_intro=True), start=0, length=7, bpm=60)
    assert B.flash_cuts(a, 0, 7) is None
    assert HK.cuts_for(cfg, make_analysis(60))[0] == 0.0  # still a valid plain cut list


def test_flash_with_hero_loop_ends_on_hero(click_wav, image_dir):
    a = make_analysis(120)
    cfg = flash_cfg(click_wav, image_dir, loop=True, loop_seam="hero", length=8)
    order = R.build_plan(cfg, a, list_images(image_dir), 3, "full").image_order()
    assert order[-1] == order[0]


def test_flash_with_cut_loop_ends_on_a_different_image(click_wav, image_dir):
    a = make_analysis(120)
    cfg = flash_cfg(click_wav, image_dir, loop=True, length=8)  # loop_seam cut (default)
    plan = R.build_plan(cfg, a, list_images(image_dir), 3, "full")
    order = plan.image_order()
    assert order[-1] != order[0] and plan.shots[-1].end == pytest.approx(cfg.length)


# ---- hook_text_mode
def frames(click_wav, image_dir, **hook):
    kw = dict(start=1, length=10, min_gap_beats=8)  # one long shot so only the overlay changes frames
    plain = cfg_for(click_wav, image_dir, **kw)
    cfg = cfg_for(click_wav, image_dir, hook=HookConfig(**hook), **kw)
    plan = R.build_plan(plain, make_analysis(120), list_images(image_dir), 3, "full")
    return list(R.iter_frames(plan, plain, 108, 192, 30)), list(R.iter_frames(plan, cfg, 108, 192, 30))


def test_text_mode_intro_is_default_and_vanishes(click_wav, image_dir):
    assert HookConfig().text_mode == "intro"
    a, b = frames(click_wav, image_dir, text="my words")
    assert not np.array_equal(a[0], b[0]) and np.array_equal(a[100], b[100])


def test_text_mode_full_stays_on_screen(click_wav, image_dir):
    a, b = frames(click_wav, image_dir, text="my words", text_mode="full")
    for i in (0, 45, 100, 200, len(a) - 1):
        assert not np.array_equal(a[i], b[i])
    assert np.array_equal(b[100], b[115])  # constant overlay on a still shot


def test_no_text_when_empty_in_either_mode(click_wav, image_dir):
    for mode in ("intro", "full"):
        a, b = frames(click_wav, image_dir, text="", text_mode=mode)
        assert all(np.array_equal(x, y) for x, y in zip(a[::30], b[::30], strict=False))


def test_text_mode_config_and_cli(tmp_path):
    from music_slideshow.cli import _project

    d1, d2, d3 = (tmp_path / n for n in "abc")
    for d in (d1, d2, d3):
        d.mkdir()
    p = write(d1, "track: a.mp3\nhook_text: mine\nhook_text_mode: full\n")
    assert load_project(p, tmp_path).hook.text_mode == "full"
    cfg = _project(str(p), args=_args(["render", str(p), "--hook-text-mode", "intro"]))
    assert cfg.hook.text_mode == "intro" and cfg.hook.text == "mine"
    with pytest.raises(ConfigError):
        load_project(write(d3, "track: a.mp3\nhook_text_mode: forever\n"), d3)
    nohook = _project(str(p), args=_args(["render", str(p), "--hook"]))
    assert nohook.hook.text == "mine"  # user text kept; --hook itself adds none
    plain = write(d2, "track: a.mp3\n")
    assert (
        _project(str(plain), args=_args(["render", str(plain), "--hook-text-mode", "full"])).hook.text == ""
    )


def test_big_text_style_band_larger_top_third():
    from music_slideshow.visuals import text as T

    w, h = 540, 960
    n_layer, n_box = T.text_layer("hong kong 2008", w, h)
    b_layer, b_box = T.text_layer("hong kong 2008", w, h, "big")
    x, y, bw, bh = b_box
    assert (x, bw) == (0, w) and 0.15 * h < y and y + bh <= h / 3 + 1  # full-width band in the top third
    assert 0 < b_layer[0, 0, 3] < 255  # the band itself is semi-opaque
    assert b_layer[0, 0, :3].max() < 40  # ... and dark
    assert n_layer[0, 0, 3] == 0  # normal style has no band
    assert b_box != n_box

    # glyph height: the text rows in the big layer cover more rows than in the normal one
    def text_rows(layer):
        return int((layer[..., :3].max(axis=2) > 200).any(axis=1).sum())

    assert text_rows(b_layer) > text_rows(n_layer)
    # long text still fits the band
    _, (x, y, bw, bh) = T.text_layer("word " * 20, w, h, "big")
    assert y + bh <= h / 3 + 1


def test_big_style_only_with_user_text_and_config(tmp_path, click_wav, image_dir):
    from music_slideshow.cli import _project

    assert HookConfig().text_style == "normal"
    a, b = frames(click_wav, image_dir, text="", text_style="big")
    assert all(np.array_equal(x, y) for x, y in zip(a[::30], b[::30], strict=False))  # no text => no band
    a, b = frames(click_wav, image_dir, text="my words", text_style="big")
    assert not np.array_equal(a[0], b[0]) and np.array_equal(a[100], b[100])  # intro mode still applies
    p = write(tmp_path, "track: a.mp3\nhook_text: mine\nhook_text_style: big\n")
    assert load_project(p, tmp_path).hook.text_style == "big"
    assert (
        _project(str(p), args=_args(["render", str(p), "--hook-text-style", "normal"])).hook.text_style
        == "normal"
    )
    with pytest.raises(ConfigError):
        load_project(write(tmp_path, "track: a.mp3\nhook_text_style: huge\n"), tmp_path)
    c = load_project(write(tmp_path, "track: a.mp3\nhook: true\nhook_text_style: big\n"), tmp_path)
    assert c.hook.text == ""  # style never invents text

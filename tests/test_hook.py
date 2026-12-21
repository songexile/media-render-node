import json

import pytest
from fakes import FakeEmbedder
from test_beats import make_analysis
from test_config import write

from music_slideshow import hook as HK
from music_slideshow import render as R
from music_slideshow.config import (
    ConfigError,
    HookConfig,
    OpenerRules,
    ProjectConfig,
    hook_preset,
    load_project,
)
from music_slideshow.visuals.media import list_images


def cfg_for(track, imgs, **kw):
    return ProjectConfig(track=track, images=imgs, name="t", **kw).validate()


# ---- config
def test_hook_defaults_off(tmp_path):
    cfg = load_project(write(tmp_path, "track: a.mp3\n"), root=tmp_path)
    assert cfg.hook == HookConfig() and not cfg.hook.any_on()
    assert cfg.hook.options() == "none" and cfg.loop is False and cfg.start_auto is False


def test_hook_yaml_forms(tmp_path):
    c = load_project(write(tmp_path, "track: a.mp3\nhook: {best_first: true, fast_intro: 1.5}\n"), tmp_path)
    assert c.hook.best_first and c.hook.fast_intro == 1.5 and not c.hook.push_in_first
    for body in ("hook: true", "preset_hook: true"):
        c = load_project(write(tmp_path, f"track: a.mp3\n{body}\n"), tmp_path)
        # push-in is retired from the preset (user motion-sickness rule, 6 Dec 2026)
        assert (c.hook.best_first, c.hook.fast_intro, c.hook.push_in_first) == (True, 2.0, False)
        assert c.hook.text == ""  # the preset never adds hook text


def test_hook_invalid(tmp_path):
    for body in ("hook: {nope: 1}", "hook: {fast_intro: -1}", "hook: {fast_intro: 99}", "hook: 3"):
        with pytest.raises(ConfigError):
            load_project(write(tmp_path, f"track: a.mp3\n{body}\n"), tmp_path)


def test_preset_keeps_user_text_and_explicit_intro():
    h = hook_preset(HookConfig(text="mine", fast_intro=1.0))
    assert h.text == "mine" and h.fast_intro == 1.0 and h.best_first and not h.push_in_first


# ---- item 1: best first
def test_best_first_puts_top_score_first_and_shuffles_rest(click_wav, image_dir):
    imgs = list_images(image_dir)
    scores = {p: float(i) for i, p in enumerate(imgs)}
    best = imgs[-1]
    cfg = cfg_for(click_wav, image_dir, length=10, min_gap_beats=0, hook=HookConfig(best_first=True))
    a = make_analysis(120)
    plans = [R.build_plan(cfg, a, imgs, s, scores=scores) for s in (1, 2, 3)]
    assert all(p.shots[0].image == best for p in plans)
    assert len({tuple(p.image_order()[1:]) for p in plans}) > 1  # rest still depends on the seed
    assert all(best not in p.image_order()[1:] for p in plans)
    again = R.build_plan(cfg, a, imgs, 1, scores=scores)
    assert again.image_order() == plans[0].image_order()


def test_best_first_off_by_default(click_wav, image_dir):
    imgs = list_images(image_dir)
    cfg = cfg_for(click_wav, image_dir, length=10, min_gap_beats=0)
    scores = {p: float(i) for i, p in enumerate(imgs)}
    a = make_analysis(120)
    assert (
        R.build_plan(cfg, a, imgs, 4, scores=scores).image_order()
        == R.build_plan(cfg, a, imgs, 4).image_order()
    )


def test_best_first_fallback_is_file_name_order(click_wav, image_dir):
    imgs = list_images(image_dir)
    cfg = cfg_for(click_wav, image_dir, length=10, min_gap_beats=0, hook=HookConfig(best_first=True))
    plan = R.build_plan(cfg, make_analysis(120), imgs, 5)
    assert plan.shots[0].image.name == sorted(p.name for p in imgs)[0]


def test_scores_file(tmp_path, image_dir):
    imgs = list_images(image_dir)
    f = tmp_path / "s.json"
    f.write_text(json.dumps({"img3.jpg": 0.9, "img1": 0.5}))
    sc = HK.scores_for(imgs, HK.load_scores_file(f))
    assert HK.best_image(imgs, sc).name == "img3.jpg"
    f.write_text("nope")
    with pytest.raises(ConfigError):
        HK.load_scores_file(f)


def test_boost():
    rules = OpenerRules(rank={"people": 1.0, "neon": 0.5}, penalise={"empty_skyline": 1.0}, image_scale=0.1)
    assert HK.boosted_score(0.5) == 0.5
    assert HK.boosted_score(0.5, {"people": 1.0, "neon": 1.0}) == 0.5  # no rules = no taste boost
    assert HK.boosted_score(0.5, {"people": 1.0, "neon": 1.0, "empty_skyline": 1.0}, rules) == pytest.approx(
        0.5 + 0.1 * (1.0 + 0.5 - 1.0)
    )


def test_taste_scores_with_fake_embedder(image_dir, tmp_path):
    imgs = list_images(image_dir)
    sc = HK.taste_scores(imgs, FakeEmbedder(), library=tmp_path / "no_library")
    assert set(sc) == set(imgs) and all(0 <= v <= 1 for v in sc.values())


# ---- item 2: fast intro
def half_beat_analysis(bpm=72.0):
    return make_analysis(bpm)


def test_fast_intro_cuts_on_half_beats_then_normal():
    from music_slideshow.audio import beats as B

    a = half_beat_analysis(72)
    beat = 60 / 72
    cuts = B.cut_times(a, 0.0, 10, "beats", 2, 0.5, fast_intro=2.0)
    intro = [c for c in cuts if c < 2.0]
    assert len(intro) == 5  # 0, .42, .83, 1.25, 1.67
    assert all(abs(c / (beat / 2) - round(c / (beat / 2))) < 1e-3 for c in intro)
    rest = [c for c in cuts if c >= 2.0]
    assert all(abs(c / beat - round(c / beat)) < 1e-3 for c in rest)  # normal section on beats
    gaps = [y - x for x, y in zip(cuts, cuts[1:], strict=False)]
    assert min(gaps) >= beat / 2 - 1e-3


def test_fast_intro_off_matches_old_behaviour():
    from music_slideshow.audio import beats as B

    a = half_beat_analysis(72)
    assert B.cut_times(a, 3.1, 12, "beats", 2, 0.5) == B.cut_times(a, 3.1, 12, "beats", 2, 0.5, 0.0)


def test_fast_intro_respects_min_gap_after_intro():
    from music_slideshow.audio import beats as B

    a = half_beat_analysis(120)  # beat 0.5
    cuts = B.cut_times(a, 0.0, 10, "beats", 2, 2.0, fast_intro=2.0)  # normal section: >= 2 beats apart
    after = [c for c in cuts if c >= 2.0]
    assert all(y - x >= 1.0 - 1e-3 for x, y in zip(after, after[1:], strict=False))


def test_fast_intro_plan_and_check(click_wav, image_dir):
    from music_slideshow import check as C

    cfg = cfg_for(click_wav, image_dir, length=10, hook=HookConfig(fast_intro=2.0), bpm=120)
    a = make_analysis(120)
    cuts = HK.cuts_for(cfg, a)
    assert sum(c < 2.0 for c in cuts) == 8  # half-beat = 0.25 s at 120 bpm
    assert C.check_plan(cuts, a, cfg.start, 30, 2.0).ok
    assert not C.check_plan(cuts, a, cfg.start, 30, 0.0).ok  # half-beats are not beats


# ---- item 3: push-in on shot 1 only
def test_push_in_first_moves_only_shot_one(click_wav, image_dir):
    import numpy as np

    cfg = cfg_for(
        click_wav, image_dir, start=1, length=10, min_gap_beats=2, hook=HookConfig(push_in_first=True)
    )
    plan = R.build_plan(cfg, make_analysis(120), list_images(image_dir), 3, "full")
    frames = list(R.iter_frames(plan, cfg, 108, 192, 30))
    n0 = round(plan.shots[1].start * 30)
    assert not np.array_equal(frames[0], frames[n0 - 1])  # shot 1 pushes in
    n1 = round(plan.shots[2].start * 30)
    assert all(np.array_equal(frames[n0], f) for f in frames[n0:n1])  # shot 2 is static
    assert not (cfg.look.push_in or cfg.look.camcorder or cfg.look.era_look)  # config untouched


def test_push_in_first_matches_look_push_in_on_shot_one(click_wav, image_dir):
    import numpy as np

    from music_slideshow.config import LookConfig

    kw = dict(start=1, length=10, min_gap_beats=2)
    a = cfg_for(click_wav, image_dir, hook=HookConfig(push_in_first=True), **kw)
    b = cfg_for(click_wav, image_dir, look=LookConfig(push_in=True), **kw)
    plan = R.build_plan(a, make_analysis(120), list_images(image_dir), 3, "full")
    fa = list(R.iter_frames(plan, a, 108, 192, 30))
    fb = list(R.iter_frames(plan, b, 108, 192, 30))
    n0 = round(plan.shots[1].start * 30)
    assert all(np.array_equal(x, y) for x, y in zip(fa[:n0], fb[:n0], strict=True))


# ---- item 4: user-supplied hook text
def test_hook_text_yaml_and_never_defaults(tmp_path):
    assert load_project(write(tmp_path, "track: a.mp3\n"), tmp_path).hook.text == ""
    c = load_project(write(tmp_path, "track: a.mp3\nhook_text: hello world\n"), tmp_path)
    assert c.hook.text == "hello world" and c.captions is False and c.hook.any_on()
    c = load_project(write(tmp_path, "track: a.mp3\nhook: true\n"), tmp_path)
    assert c.hook.text == ""  # preset never adds text
    with pytest.raises(ConfigError):
        load_project(write(tmp_path, "track: a.mp3\nhook_text: " + "x" * 200 + "\n"), tmp_path)


def test_text_layer_in_safe_area():
    from music_slideshow.visuals import text as T

    for w, h in ((1080, 1920), (540, 960)):
        layer, (x, y, bw, bh) = T.text_layer("hong kong 2008 hits different", w, h)
        left, top, right, bottom = T.safe_box(w, h)
        assert left <= x and x + bw <= right and top <= y and y + bh <= bottom
        assert y + bh < 0.74 * h and y > 0.15 * h  # clear of IG top/bottom UI
        assert layer[..., 3].max() == 255
    # a long text still fits the box
    layer, (x, y, bw, bh) = T.text_layer("word " * 20, 1080, 1920)
    assert x >= 0 and x + bw <= 1080 and y + bh <= 1920 * 0.74


def test_text_shows_only_first_two_seconds(click_wav, image_dir):
    import numpy as np

    kw = dict(start=1, length=10, min_gap_beats=8)  # one long shot so only the overlay changes frames
    plain = cfg_for(click_wav, image_dir, **kw)
    texty = cfg_for(click_wav, image_dir, hook=HookConfig(text="my words"), **kw)
    plan = R.build_plan(plain, make_analysis(120), list_images(image_dir), 3, "full")
    a = list(R.iter_frames(plan, plain, 108, 192, 30))
    b = list(R.iter_frames(plan, texty, 108, 192, 30))
    assert not np.array_equal(a[0], b[0])  # text present at the start
    assert np.array_equal(a[70], b[70])  # gone after 2 s (frame 60)
    assert np.array_equal(a[-1], b[-1])


def test_font_fallback_works(monkeypatch):
    from PIL import ImageFont

    from music_slideshow.visuals import text as T

    monkeypatch.setattr(T, "BOLD_FONTS", ("does-not-exist.ttf",))
    assert T.load_font(30) is not None
    layer, _ = T.text_layer("abc", 540, 960)
    assert layer.shape[2] == 4 and isinstance(T.load_font(20), ImageFont.ImageFont | ImageFont.FreeTypeFont)


# ---- item 5: --hook preset
def _args(argv):
    from music_slideshow.cli import build_parser

    return build_parser().parse_args(argv)


def test_hook_flag_bundles_two_options_no_text_no_push_in(tmp_path):
    from music_slideshow.cli import _project

    p = write(tmp_path, "track: a.mp3\n")
    args = _args(["render", str(p), "--hook"])
    cfg = _project(str(p), args=args)
    assert (cfg.hook.best_first, cfg.hook.fast_intro, cfg.hook.push_in_first) == (True, 2.0, False)
    assert cfg.hook.text == "" and cfg.loop is False and cfg.captions is False
    assert not (cfg.look.era_look or cfg.look.camcorder or cfg.look.push_in)


def test_hook_flag_keeps_user_text_and_explicit_overrides(tmp_path):
    from music_slideshow.cli import _project

    p = write(tmp_path, "track: a.mp3\nhook_text: mine\n")
    cfg = _project(str(p), args=_args(["make", str(p), "--hook", "--fast-intro", "1"]))
    assert cfg.hook.text == "mine" and cfg.hook.fast_intro == 1.0 and cfg.hook.best_first


def test_no_flags_leaves_project_alone(tmp_path):
    from music_slideshow.cli import _project

    p = write(tmp_path, "track: a.mp3\n")
    assert _project(str(p), args=_args(["render", str(p)])).hook == HookConfig()


def test_hook_text_flag(tmp_path):
    from music_slideshow.cli import _project

    p = write(tmp_path, "track: a.mp3\n")
    cfg = _project(str(p), args=_args(["render", str(p), "--hook-text", "typed by me"]))
    assert cfg.hook.text == "typed by me" and not cfg.hook.best_first


# ---- item 8: auto start
def energy_analysis(drop_at: float, bpm=120.0, duration=120.0, first_beat=0.0):
    import numpy as np

    from music_slideshow.audio.beats import Analysis

    beat = 60 / bpm
    beats = [first_beat + i * beat for i in range(int((duration - first_beat) / beat))]
    hop = 0.25
    t = np.arange(int(duration / hop)) * hop
    e = np.where(t >= drop_at, 1.0, 0.1)
    return Analysis(bpm, "input", duration, beats, [], [float(x) for x in e], hop)


@pytest.mark.parametrize("drop", [60.0, 60.5, 47.0])
def test_auto_start_lands_on_the_drop_downbeat(drop):
    from music_slideshow.audio import beats as B

    a = energy_analysis(drop)
    s = B.auto_start(a, 15)
    assert s in a.beats and abs(s - drop) <= 0.01  # the downbeat at the drop, not mid-bar
    assert s + 15 <= a.duration


def test_auto_start_is_on_estimated_bar_grid():
    from music_slideshow.audio import beats as B

    a = energy_analysis(60.0, first_beat=0.13)
    s = B.auto_start(a, 12)
    k = round((s - 0.13) / 0.5)
    assert k % 4 == 0 and abs(s - (0.13 + k * 0.5)) < 1e-6


def test_auto_start_without_energy_uses_onsets():
    from music_slideshow.audio import beats as B
    from music_slideshow.audio.beats import Analysis

    beats = [i * 0.5 for i in range(240)]
    onsets = [t * 0.25 for t in range(0, 480)]  # dense hits only after 60 s
    onsets = [o for o in onsets if o >= 60]
    a = Analysis(120.0, "input", 120.0, beats, onsets)
    s = B.auto_start(a, 15)
    assert 55 <= s <= 105


def test_start_parsing(tmp_path):
    from music_slideshow.config import parse_start

    assert parse_start("auto") == (0.0, True) and parse_start("AUTO") == (0.0, True)
    assert parse_start(30) == (30.0, False) and parse_start("12.5") == (12.5, False)
    with pytest.raises(ConfigError):
        parse_start("soon")
    c = load_project(write(tmp_path, "track: a.mp3\nstart: auto\n"), tmp_path)
    assert c.start_auto and c.start == 0.0
    c = load_project(write(tmp_path, "track: a.mp3\nstart: 183\n"), tmp_path)
    assert not c.start_auto and c.start == 183.0
    c = load_project(write(tmp_path, "track: a.mp3\nstart: 12.5\n"), tmp_path)
    assert c.start == 12.5
    with pytest.raises(ConfigError):
        load_project(write(tmp_path, "track: a.mp3\nstart_auto: true\n"), tmp_path)


def test_resolve_timing_auto_vs_manual():
    a = energy_analysis(60.0)
    auto = ProjectConfig(track=__import__("pathlib").Path("x.mp3"), start_auto=True).validate()
    r, info = HK.resolve_timing(auto, a)
    assert info["start_source"] == "auto" and r.start == info["start"] and not r.start_auto
    assert abs(r.start - 60.0) <= 0.01
    assert HK.resolve_timing(r, a)[0].start == r.start  # idempotent
    manual = ProjectConfig(track=auto.track, start=30.0).validate()
    r2, info2 = HK.resolve_timing(manual, a)
    assert r2.start == 30.0 and info2["start_source"] == "manual"
    assert "auto" in HK.describe_timing(info) and "manual" in HK.describe_timing(info2)


def test_cli_start_override(tmp_path):
    from music_slideshow.cli import _project

    p = write(tmp_path, "track: a.mp3\nstart: 20\n")
    assert _project(str(p), args=_args(["beats", str(p), "--start", "auto"])).start_auto
    cfg = _project(str(p), args=_args(["beats", str(p), "--start", "45.5"]))
    assert cfg.start == 45.5 and not cfg.start_auto
    p2 = write(tmp_path, "track: a.mp3\nstart: auto\n")
    cfg = _project(str(p2), args=_args(["beats", str(p2), "--start", "30"]))
    assert cfg.start == 30 and not cfg.start_auto  # an explicit number wins


def test_real_audio_has_energy_and_json_reports_start(tmp_path, click_wav, image_dir, capsys, monkeypatch):
    from music_slideshow.cli import main

    monkeypatch.chdir(tmp_path)
    p = tmp_path / "s.yaml"
    p.write_text(f"track: {click_wav}\nimages: {image_dir}\nstart: auto\nlength: 10\nbpm: 120\n")
    code = main(["--out", "o", "beats", str(p), "--json"])
    obj = json.loads(capsys.readouterr().out)
    assert code == 0 and obj["start_source"] == "auto" and obj["start"] >= 0
    assert abs(obj["start"] / 0.5 - round(obj["start"] / 0.5)) < 0.1  # on a beat


def test_old_analysis_cache_is_recomputed(tmp_path, click_wav):
    import json as _json

    from music_slideshow.audio import beats as B

    cache = tmp_path / "c"
    a = B.analyse(click_wav, 120, cache)
    assert a.energy
    f = next(cache.glob("*.json"))
    d = _json.loads(f.read_text())
    d["energy"] = []
    f.write_text(_json.dumps(d))
    assert B.analyse(click_wav, 120, cache).energy


# ---- item 9: shorter lengths + seamless loop
def test_loop_length_ends_on_a_bar_boundary():
    from music_slideshow.audio import beats as B

    a = make_analysis(72)  # beat 0.8333 s, bar 3.333 s
    for start in (0.0, 5 * 60 / 72, 12.3):
        first = next(i for i, b in enumerate(a.beats) if b >= start - 0.05)
        for want in (7.0, 8.0, 12.2, 15.0, 19.9):
            n = B.loop_length(a, start, want)
            end = start + n
            assert 7 - 1e-6 <= n <= 20 + 1e-6
            k = min(range(len(a.beats)), key=lambda i: abs(a.beats[i] - end))
            assert abs(a.beats[k] - end) < 1e-3 and (k - first) % 4 == 0  # a bar line, not just a beat
            assert abs(n - want) <= 4 * 60 / 72 + 0.01  # close to the request
    assert B.loop_length(a, 0.0, 9.0) == pytest.approx(10.0, abs=1e-3)  # 3 bars
    assert B.loop_length(a, 0.0, 8.0) == pytest.approx(10.0, abs=1e-3)  # 2 bars = 6.67 s is under 7 s


def test_loop_not_set_keeps_length():
    a = make_analysis(72)
    cfg = ProjectConfig(track=__import__("pathlib").Path("x.mp3"), length=15).validate()
    r, info = HK.resolve_timing(cfg, a)
    assert r.length == 15 and info["length"] == 15 and not info["loop"]


def test_resolve_loop_idempotent_and_warns_off_grid():
    from pathlib import Path

    a = make_analysis(72)
    cfg = ProjectConfig(track=Path("x.mp3"), length=8, loop=True, start=0.0).validate()
    r, info = HK.resolve_timing(cfg, a)
    assert min(abs(r.start + r.length - b) for b in a.beats) < 1e-3 and not info["warnings"]
    assert HK.resolve_timing(r, a)[0].length == r.length
    off = ProjectConfig(track=Path("x.mp3"), length=8, loop=True, start=0.4).validate()
    assert HK.resolve_timing(off, a)[1]["warnings"]
    assert "loop" in HK.describe_timing(info)


def test_loop_last_shot_is_the_hero_and_first_frame_matches(click_wav, image_dir):
    import numpy as np

    kw = dict(start=1, length=8, min_gap_beats=2, bpm=120)
    a = make_analysis(120)
    plain = cfg_for(click_wav, image_dir, **kw)
    looped = cfg_for(click_wav, image_dir, loop=True, loop_seam="hero", **kw)
    imgs = list_images(image_dir)
    plan = R.build_plan(plain, a, imgs, 3, "full")
    plan_l = R.build_plan(looped, a, imgs, 3, "full")
    assert plan_l.loop and not plan.loop
    order = plan_l.image_order()
    assert order[-1] == order[0] and order[-2] != order[0]  # closing shot = shot 1, no back-to-back repeat
    assert plan_l.shots[-1].seed == plan_l.shots[0].seed
    fp = list(R.iter_frames(plan, plain, 108, 192, 30))
    fl = list(R.iter_frames(plan_l, looped, 108, 192, 30))
    d_plain = np.abs(fp[-1].astype(int) - fl[0].astype(int)).mean()
    d_loop = np.abs(fl[-1].astype(int) - fl[0].astype(int)).mean()
    assert d_loop < 1.0 < d_plain  # last frame equals the first frame (hero), a plain clip would jump


def test_cut_loop_ends_on_the_bar_line_with_a_new_image_and_no_dissolve(click_wav, image_dir):
    import numpy as np

    kw = dict(start=1, length=8, min_gap_beats=1, bpm=120)
    a = make_analysis(120)
    looped = cfg_for(click_wav, image_dir, loop=True, **kw)  # loop_seam: cut (default)
    assert looped.loop_seam == "cut"
    plan = R.build_plan(looped, a, list_images(image_dir), 3, "full")
    order = plan.image_order()
    assert plan.seam == "cut" and order[-1] != order[0] and order[-1] != order[-2]
    assert plan.shots[-1].end == pytest.approx(8.0)  # the last shot runs exactly to the bar line = the end
    fr = list(R.iter_frames(plan, looped, 108, 192, 30))
    assert len(fr) == 240
    # no dissolve: the last frame is the plain last image, a hard cut away from frame 0
    assert np.abs(fr[-1].astype(int) - fr[0].astype(int)).mean() > 5
    assert np.array_equal(fr[-1], fr[-5])


def test_seven_second_clip_renders(tmp_path, click_wav, image_dir, has_ffprobe):
    from test_render import probe

    cfg = cfg_for(click_wav, image_dir, start=1, length=7, min_gap_beats=2, bpm=120)
    out = R.render_variants(
        cfg, list_images(image_dir), tmp_path, variants=1, preview=True, analysis=make_analysis(120)
    )[0]
    assert float(probe(out)["format"]["duration"]) == pytest.approx(7, abs=0.1)


def test_loop_and_length_flags(tmp_path):
    from music_slideshow.cli import _project

    p = write(tmp_path, "track: a.mp3\nloop: true\nlength: 8\n")
    assert _project(str(p), args=_args(["render", str(p)])).loop
    cfg = _project(str(p), args=_args(["render", str(p), "--length", "15"]))
    assert cfg.length == 15 and cfg.loop  # loop is independent of the hook preset
    q = write(tmp_path, "track: a.mp3\n")
    cfg = _project(str(q), args=_args(["make", str(q), "--hook"]))
    assert cfg.loop is False
    with pytest.raises(ConfigError):
        _project(str(q), args=_args(["make", str(q), "--length", "5"]))


def test_numeric_start_pins_both_lengths_and_beats_auto(tmp_path):
    """Fair A/B: --start SEC overrides `start: auto`, so an 8 s loop and a 15 s clip share one start."""
    from music_slideshow.cli import _project

    p = write(tmp_path, "track: a.mp3\nstart: auto\n")
    a = make_analysis(120)
    starts = []
    for extra in (["--length", "8", "--loop"], ["--length", "15"]):
        cfg = _project(str(p), args=_args(["render", str(p), "--start", "12.5", *extra]))
        assert cfg.start == 12.5 and not cfg.start_auto
        r, info = HK.resolve_timing(cfg, a)
        assert info["start_source"] == "manual"
        starts.append(r.start)
    assert starts == [12.5, 12.5]
    auto = _project(str(p), args=_args(["render", str(p)]))
    assert auto.start_auto  # without a number, auto stays on


def test_push_in_first_only_as_its_own_explicit_flag(tmp_path):
    from music_slideshow.cli import _project

    p = write(tmp_path, "track: a.mp3\n")
    cfg = _project(str(p), args=_args(["render", str(p), "--hook", "--push-in-first"]))
    assert cfg.hook.push_in_first and cfg.hook.best_first
    assert not _project(str(p), args=_args(["render", str(p)])).hook.push_in_first

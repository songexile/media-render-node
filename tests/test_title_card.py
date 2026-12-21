"""MC-26 title card (`--title-card`, Windows Movie Maker 2007 "Two-Line Title, Fly Out"): timing, layout,
beat snap, lo-fi, CLI flags, render integration and live progress. Offline: synthetic audio + images."""

import dataclasses
import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from test_beats import make_analysis
from test_render import cfg_for

from music_slideshow import progress as PG
from music_slideshow import render as R
from music_slideshow import title_card as TC
from music_slideshow.cli import CliError, _apply_hook_args, _title_card_from_args, build_parser, main
from music_slideshow.config import ConfigError, ProjectConfig, TitleCardConfig
from music_slideshow.library.index import Library
from music_slideshow.visuals.media import list_images

FF = shutil.which("ffmpeg")
needs_ffmpeg = pytest.mark.skipif(FF is None, reason="ffmpeg not available")
BG = np.array(TC.BG)


def card(text="my own words", **kw):
    return TitleCardConfig(text, **kw).validate()


# ------------------------------------------------------------------------------------ timing


def test_timing_table_at_4s():
    tm = TC.card_timing(4.0)
    assert tm.fade_start == pytest.approx(0.07)
    assert tm.fade_in == pytest.approx(0.70)
    assert tm.fade_start + tm.fade_in == pytest.approx(0.77)
    assert tm.fly1_start == pytest.approx(2.67)  # hold 0.77 -> 2.67 = 1.90 s
    assert tm.fly1_start - (tm.fade_start + tm.fade_in) == pytest.approx(1.90)
    assert tm.fly2_start - tm.fly1_start == pytest.approx(0.27)
    assert tm.fly2_end == pytest.approx(3.77) and tm.tail == pytest.approx(0.23)
    assert TC.n_frames(4.0, 30) == 120


def test_alpha_and_fly_are_linear():
    tm = TC.card_timing(4.0)
    assert TC.line_alpha(0.0, tm) == 0.0 and TC.line_alpha(0.069, tm) == 0.0
    assert TC.line_alpha(0.07 + 0.35, tm) == pytest.approx(0.5)
    assert TC.line_alpha(1.0, tm) == 1.0 and TC.line_alpha(3.5, tm) == 1.0  # opaque while flying
    assert TC.fly_offset(2.67, tm.fly1_start, 540) == 0.0
    assert TC.fly_offset(2.77, tm.fly1_start, 540) == pytest.approx(60.0)  # 600 px/s at 540 wide
    assert TC.fly_offset(2.77, tm.fly1_start, 1080) == pytest.approx(120.0)  # scaled by width
    t2 = TC.card_timing(2.0)
    # below 4 s, speed x 4/duration so 2 s is twice as fast
    assert TC.fly_offset(t2.fly1_start + 0.1, t2.fly1_start, 540, 2.0) == pytest.approx(120.0)


def test_shorter_scales_proportionally_longer_extends_hold():
    t2 = TC.card_timing(2.0)
    assert (t2.fade_start, t2.fade_in, t2.fly1_start) == pytest.approx((0.035, 0.35, 1.335))
    assert t2.fly2_start - t2.fly1_start == pytest.approx(0.135)  # stagger scales too
    assert t2.tail == pytest.approx(0.115)
    t15 = TC.card_timing(1.5)
    assert t15.fly1_start == pytest.approx(2.67 * 1.5 / 4)
    with pytest.raises(ValueError):
        TC.card_timing(1.4)
    t6 = TC.card_timing(6.0)  # 4 s fade / fly clock kept, hold 2 s longer
    assert (t6.fade_start, t6.fade_in) == pytest.approx((0.07, 0.70))
    assert t6.fly1_start == pytest.approx(4.67) and t6.fly2_start - t6.fly1_start == pytest.approx(0.27)
    assert t6.tail == pytest.approx(0.23)
    with pytest.raises(ConfigError):
        card(duration=1.2)


@pytest.mark.parametrize("duration", [1.5, 2.0, 3.0, 4.0])
def test_text_fully_exits_by_last_frame(duration):
    """Both lines leave the frame before the card ends, leaving a few empty-blue frames."""
    fps = 30
    n = TC.n_frames(duration, fps)
    tm = TC.card_timing(duration)
    # tail is a few frames of solid blue (1.5 s still has ~2 frames)
    assert tm.tail * fps >= 2 - 1e-6
    for title, sub in (
        ("YOUR HOOK HERE", ""),
        ("YOUR HOOK HERE", "optional second line"),
        ("my own words", "and mine"),
    ):
        r = TC.CardRenderer(title, sub, 1080, 1920, duration)
        hold = r.frame((tm.fade_start + tm.fade_in + tm.fly1_start) / 2)
        assert (hold != BG).any()  # text is actually on screen during the hold
        # every frame from the start of the blue tail to the last card frame is empty
        first_tail = math.ceil(tm.fly2_end * fps - 1e-9)
        assert first_tail < n
        for i in range(first_tail, n):
            f = r.frame(i / fps)
            assert (f == BG).all(), f"{duration}s {title!r}/{sub!r} frame {i} t={i / fps:.3f} still has text"
        assert (r.frame((n - 1) / fps) == BG).all()


# ------------------------------------------------------------------------------------ layout


def _white_rows(f):
    return np.where((f > 200).all(axis=2).any(axis=1))[0]


def _white_cols(f, rows):
    return np.where((f[rows] > 200).all(axis=2).any(axis=0))[0]


def test_background_and_empty_first_frames():
    r = TC.CardRenderer("my own words", "", 540, 960, 4.0)
    for t in (0.0, 1 / 30, 3.9):
        f = r.frame(t)
        assert f.shape == (960, 540, 3) and (f == BG).all()  # solid #0F4180, no gradient, no text
    assert tuple(TC.BG) == (15, 65, 128)


def test_one_line_sits_near_centre_two_lines_stack():
    one = TC.CardRenderer("my own words", "", 1080, 1920, 4.0)
    rows = _white_rows(one.frame(2.0))
    assert abs((rows.min() + rows.max()) / 2 - 960 - 7) < 25  # 3.5 px below centre at 360 -> x2 scale
    assert one.layout.size1 == 122  # 61 px at 540 wide, x2
    two = TC.CardRenderer("my own words", "and mine", 1080, 1920, 4.0)
    f = two.frame(2.0)
    rows = _white_rows(f)
    assert two.layout.size2 == 70
    assert two.layout.cy2 - two.layout.cy1 == pytest.approx((235 - 183.5) * 2)
    assert rows.max() > two.layout.cy2  # second line drawn below the first
    # the top and bottom of the 9:16 frame stay solid blue (the 3:2 card is not stretched)
    assert (f[:600] == BG).all() and (f[-600:] == BG).all()


def test_newline_makes_second_line_and_sub_wins():
    assert TC.split_lines("line one\nline two") == ("line one", "line two")
    assert TC.split_lines("only one") == ("only one", "")
    assert TC.split_lines("a\nb", "sub") == ("a b", "sub")


def test_long_line_shrinks_to_86_percent():
    text = "this is a very long hook line written by the user"
    lay = TC.card_layout(1080, 1920, text, "")
    assert lay.size1 < 122
    assert TC._text_width(text, str(TC.font_path()), lay.size1) <= 0.86 * 1080
    assert TC.fit_font_size("x" * 400, 122, 100, str(TC.font_path())) == TC.MIN_FONT


def test_no_zoom_same_box_through_fade_and_hold_then_fly_right():
    r = TC.CardRenderer("my own words", "and mine", 540, 960, 4.0)
    a = r.frame(0.5)  # mid fade
    b = r.frame(1.5)
    c = r.frame(2.6)
    assert (b == c).all()  # the hold is a still frame: no zoom, no drift, no shake

    def centroid(f):
        w = np.abs(f.astype(float) - BG).sum(axis=2)
        ys, xs = np.indices(w.shape)
        return (w * ys).sum() / w.sum(), (w * xs).sum() / w.sum()

    assert centroid(a) == pytest.approx(centroid(b), abs=1.0)  # fades in place (no fly-in, no zoom)
    d = r.frame(2.67 + 0.1)  # line 1 moved 60 px, line 2 not yet
    l1 = slice(int(r.layout.cy1 - 20), int(r.layout.cy1 + 20))
    l2 = slice(int(r.layout.cy2 - 10), int(r.layout.cy2 + 10))
    x_b = _white_cols(b, np.arange(960)[l1]).min()
    x_d = _white_cols(d, np.arange(960)[l1]).min()
    assert x_d - x_b == pytest.approx(60, abs=2)
    assert _white_cols(d, np.arange(960)[l2]).min() == _white_cols(b, np.arange(960)[l2]).min()


def test_bundled_font_and_licence():
    assert TC.BUNDLED_FONT.is_file() and TC.font_path() == TC.BUNDLED_FONT
    lic = (TC.BUNDLED_FONT.parent / "LICENSE").read_text()
    assert "SIL OPEN FONT LICENSE Version 1.1" in lic and "Reserved Font Name Liberation" in lic


# ------------------------------------------------------------------------------------ beat snap


def test_snap_4s_at_136_bpm_is_9_beats():
    sec, beats = TC.snap_to_beats(4.0, 136.0)
    assert beats == 9 and sec == pytest.approx(9 * 60 / 136) and abs(sec - 4.0) < 0.05


def test_snap_never_goes_below_the_floor():
    for bpm in np.arange(40, 200, 3.7):
        sec, _ = TC.snap_to_beats(1.5, float(bpm))
        assert sec >= 1.5 - 1e-9
    assert TC.snap_to_beats(4.0, None) == (4.0, None)


def test_resolve_auto_follows_the_grid_and_flags_win():
    c = card()
    assert TC.resolve_duration(c, 136.0, grid_ok=True)[1] == 9
    assert TC.resolve_duration(c, 136.0, grid_ok=False) == (4.0, None)  # onset / phrase / no grid
    assert TC.resolve_duration(card(snap=True), 136.0, grid_ok=False)[1] == 9
    assert TC.resolve_duration(card(snap=False), 136.0, grid_ok=True) == (4.0, None)


# ------------------------------------------------------------------------------------ CLI


@pytest.mark.parametrize(
    "argv",
    [
        ["render", "p.yaml"],
        ["make", "p.yaml"],
        ["make-song", "s.mp3"],
        ["variants", "--song", "s.mp3"],
    ],
)
def test_flags_exist_and_are_off_by_default(argv):
    a = build_parser().parse_args(argv)
    assert a.title_card is None and a.title_sub is None and a.title_style is None
    assert a.title_duration is None and a.title_lofi is None and a.title_snap is None
    assert _title_card_from_args(a) is None  # no card, nothing invented
    a = build_parser().parse_args([*argv, "--title-card", "mine", "--no-title-snap-beats"])
    c = _title_card_from_args(a)
    assert c is not None and c.text == "mine" and c.sub == ""
    assert (c.style, c.lofi, c.duration, c.snap) == ("wmm2007", "heavy", 4.0, False)


def test_bad_title_flags():
    p = build_parser()
    with pytest.raises(CliError, match="needs --title-card"):
        _title_card_from_args(p.parse_args(["render", "p.yaml", "--title-sub", "x"]))
    with pytest.raises(CliError, match="needs --title-card"):
        _title_card_from_args(p.parse_args(["render", "p.yaml", "--title-lofi", "heavy"]))
    with pytest.raises(CliError, match="title style"):
        _title_card_from_args(
            p.parse_args(["render", "p.yaml", "--title-card", "x", "--title-style", "vista"])
        )
    with pytest.raises(CliError, match="1.5"):
        _title_card_from_args(
            p.parse_args(["render", "p.yaml", "--title-card", "x", "--title-duration", "1"])
        )
    with pytest.raises(CliError, match="own non-empty words"):
        _title_card_from_args(p.parse_args(["render", "p.yaml", "--title-card", "  "]))


def test_hook_text_never_enables_the_card(click_wav, image_dir):
    cfg = cfg_for(click_wav, image_dir)
    _apply_hook_args(cfg, build_parser().parse_args(["render", "p.yaml", "--hook-text", "overlay"]))
    assert cfg.hook.text == "overlay" and cfg.title_card is None
    _apply_hook_args(cfg, build_parser().parse_args(["render", "p.yaml", "--title-card", "card words"]))
    assert cfg.title_card is not None and cfg.title_card.text == "card words" and cfg.hook.text == "overlay"


def test_text_has_no_default():
    fields = {f.name: f for f in dataclasses.fields(TitleCardConfig)}
    assert fields["text"].default is dataclasses.MISSING
    assert ProjectConfig(track=Path("x")).title_card is None
    assert TC.describe(card("exact words", sub="sub words"), 4.0, None)["title_card"] == "exact words"


def test_title_card_and_ambient_intro_conflict(click_wav, image_dir):
    with pytest.raises(ConfigError, match="ambient"):
        cfg_for(click_wav, image_dir, ambient_intro=2.0, title_card=card())


# ------------------------------------------------------------------------------------ lo-fi


def test_lofi_sizes_and_commands(tmp_path):
    assert TC.lofi_size("none", 1080, 1920) is None
    assert TC.lofi_size("light", 1080, 1920) == (480, 854)
    assert TC.lofi_size("heavy", 1080, 1920) == (360, 640)
    enc, dec = TC.lofi_commands(tmp_path / "c.mp4", (480, 854), (1080, 1920), 30, 120, TC.LOFI["light"])
    assert "mpeg4" in enc and "yuv420p" in enc and "-q:v" in enc
    assert any("scale=1080:1920:flags=bilinear" in x for x in dec)
    assert TC.LOFI["heavy"].qscale > TC.LOFI["light"].qscale  # type: ignore[union-attr]


@needs_ffmpeg
def test_lofi_levels_differ_and_keep_size_and_count():
    out = {}
    for lv in ("none", "light", "heavy"):
        fr = list(TC.card_frames(card("MY HOOK", sub="second", lofi=lv), 2.0, 540, 960, 30))
        assert len(fr) == 60 and all(f.shape == (960, 540, 3) for f in fr)
        out[lv] = fr[40].astype(np.int16)  # hold
    d_light = np.abs(out["light"] - out["none"]).mean()
    d_heavy = np.abs(out["heavy"] - out["none"]).mean()
    assert 0 < d_light < d_heavy  # softer, then softer + blockier

    def edge(f):  # strongest horizontal edges (text outlines)
        return float(np.percentile(np.abs(np.diff(f.mean(axis=2), axis=1)), 99.9))

    def white(f):  # pure-white text pixels
        return int((f > 245).all(axis=2).sum())

    assert edge(out["none"]) > edge(out["light"]) > edge(out["heavy"])  # soft text, softer
    assert white(out["none"]) > white(out["light"]) > white(out["heavy"])  # bleed into the blue


# ------------------------------------------------------------------------------------ render


def _frames(path, w=540, h=960):
    raw = subprocess.run(
        [FF, "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def _probe(path):
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,start_time,duration", "-of", "json"]
        + [str(path)]
    )
    return {s["codec_type"]: s for s in json.loads(out)["streams"]}


@pytest.fixture()
def bright_imgs(tmp_path):
    d = tmp_path / "bright"
    d.mkdir()
    for i, col in enumerate([(250, 40, 40), (40, 250, 40), (250, 250, 40), (240, 120, 240), (30, 30, 30)]):
        Image.new("RGB", (300, 400), col).save(d / f"i{i}.png")
    return d


@needs_ffmpeg
@pytest.mark.skipif(shutil.which("ffprobe") is None, reason="ffprobe not available")
def test_render_with_card_is_longer_hard_cut_and_audio_from_zero(tmp_path, click_wav, bright_imgs):
    a = make_analysis(120)  # one beat = 0.5 s
    imgs = list_images(bright_imgs)
    base = cfg_for(
        click_wav, bright_imgs, start=2, length=7, min_gap_beats=0, cut_mode="beats", fit="stretch"
    )
    plain = R.build_plan(base, a, imgs, 3)
    cfg = dataclasses.replace(base, title_card=card("MY WORDS", lofi="none", duration=2.1, snap=True))
    plan = R.build_plan(cfg, a, imgs, 3)
    # planning of the body is unchanged; the card is snapped to whole beats (2.1 s -> 4 beats = 2.0 s)
    assert plan.title == pytest.approx(2.0) and plan.title_beats == 4
    assert [s.start for s in plan.shots] == [s.start for s in plain.shots]
    assert plan.image_order() == plain.image_order() and plan.length == plain.length
    assert plain.title == 0 and plain.total == plain.length
    assert plan.cut_list()[0] == pytest.approx(2.0)  # shot 1 starts when the card ends
    assert plan.cut_list()[1] - plan.cut_list()[0] == pytest.approx(0.5)  # first still = one beat

    p0 = R.render_plan(plain, base, tmp_path / "plain.mp4", "preview", loudness={})
    p1 = R.render_plan(plan, cfg, tmp_path / "card.mp4", "preview", loudness={})
    s0, s1 = _probe(p0), _probe(p1)
    assert float(s1["video"]["duration"]) - float(s0["video"]["duration"]) == pytest.approx(2.0, abs=0.04)
    assert float(s0["video"]["duration"]) == pytest.approx(7.0, abs=0.04)  # no card = same length as today
    assert float(s1["audio"]["start_time"]) == pytest.approx(0.0, abs=0.03)
    assert float(s1["audio"]["duration"]) == pytest.approx(9.0, abs=0.1)
    fr = _frames(p1)
    n = TC.n_frames(2.0, 30)
    assert len(fr) == pytest.approx(270, abs=1)
    assert np.abs(fr[n - 1].astype(int) - BG).mean() < 6  # last card frame = blue tail
    assert np.abs(fr[n].astype(int) - BG).mean() > 30  # next frame = shot 1, no crossfade
    assert np.abs(fr[n].astype(int) - _frames(p0)[0].astype(int)).mean() < 12  # same first image
    # the song plays under the card (clicks every beat from t = 0)
    raw = subprocess.run(
        [FF, "-v", "error", "-i", str(p1), "-t", "2", "-f", "f32le", "-ac", "1", "-ar", "22050", "-"],
        capture_output=True,
        check=True,
    ).stdout
    assert np.abs(np.frombuffer(raw, np.float32)).max() > 0.05


@needs_ffmpeg
def test_graded_body_keeps_the_card_blue(tmp_path, click_wav, bright_imgs):
    from music_slideshow.grade import Grade

    a = make_analysis(120)
    cfg = cfg_for(click_wav, bright_imgs, start=2, length=7, min_gap_beats=0, fit="stretch")
    cfg = dataclasses.replace(cfg, grade=Grade(grain=0), title_card=card("X", lofi="none", duration=1.5))
    plan = R.build_plan(cfg, a, list_images(bright_imgs), 3)
    fr = _frames(R.render_plan(plan, cfg, tmp_path / "g.mp4", "preview", silent=True))
    assert np.abs(fr[0].astype(int) - BG).mean() < 6  # card not graded
    assert len(fr) == pytest.approx(round((1.5 + 7) * 30), abs=1)


# ------------------------------------------------------------------------------------ CLI + progress


@pytest.fixture()
def box(tmp_path, click_wav, monkeypatch):
    monkeypatch.chdir(tmp_path)
    shutil.copy(click_wav, tmp_path / "song.wav")
    lib = Library(tmp_path / "library")
    rng = np.random.default_rng(0)
    for k in range(4):
        src = tmp_path / f"n{k}.jpg"
        Image.fromarray((rng.random((90, 120, 3)) * 255).astype(np.uint8)).save(src)
        lib.add_image(src, f"night_city_{k}", ["night_city"], 0.5, {"query": "q"})
    lib.save()
    return tmp_path


TINY = ["variants", "--song", "song.wav", "--duration", "3", "--preview", "--min-shots", "3"]
TINY += ["--themes", "night_city", "--count", "1", "--cut-mode", "beat", "--quiet"]


def test_variants_dry_run_shows_the_card_plan(box, capsys):
    code = main(["--json", *TINY, "--dry-run", "--title-card", "my words", "--title-duration", "2"])
    out = json.loads(capsys.readouterr().out)
    assert code == 0 and out["ok"]
    p = out["planned"][0]
    assert p["title_card"] == "my words" and p["title_style"] == "wmm2007" and p["title_lofi"] == "heavy"
    assert p["title_beats"] == 4 and p["title_duration"] == pytest.approx(2.0)  # 120 BPM grid
    assert not (box / "out" / "song" / "variants" / "v01.mp4").exists()
    code = main(["--json", *TINY, "--dry-run"])
    assert "title_card" not in json.loads(capsys.readouterr().out)["planned"][0]  # off by default


def test_make_song_dry_run_records_the_card(box, capsys):
    argv = ["--json", "make-song", "song.wav", "--styles", "default", "--dry-run", "--min-shots", "3"]
    code = main([*argv, "--title-card", "my words", "--title-sub", "my sub", "--title-lofi", "heavy"])
    out = json.loads(capsys.readouterr().out)
    assert code == 0
    t = out["results"][0]["title"]
    assert t["title_card"] == "my words" and t["title_sub"] == "my sub" and t["title_lofi"] == "heavy"
    assert out["options"]["default"]["title_card"]["text"] == "my words"
    code = main(argv)
    assert json.loads(capsys.readouterr().out)["results"][0]["title"] == {}


@needs_ffmpeg
def test_variants_render_with_card_progress_and_manifest(box, capsys, monkeypatch):
    stages: list[str] = []
    orig = PG.RenderProgress.stage

    def spy(self, name):
        stages.append(name)
        orig(self, name)

    monkeypatch.setattr(PG.RenderProgress, "stage", spy)
    code = main(
        ["--json", *TINY, "--title-card", "my words", "--title-duration", "1.5", "--title-lofi", "light"]
    )
    cap = capsys.readouterr()
    out = json.loads(cap.out)
    assert code == 0 and out["count"] == 1
    assert "title" in stages and stages.index("title") < len(stages) - 1
    assert stages[stages.index("title") + 1] == "rendering"
    d = json.loads((box / "out" / "progress" / "current.json").read_text())
    assert d["done"] is True and d["stage"] == "done" and d["percent"] == 100 and d["error"] is None
    v = out["variants"][0]
    assert v["title_card"] == "my words" and v["title_lofi"] == "light"
    assert v["title_beats"] == 3 and v["title_duration"] == pytest.approx(1.5)
    assert v["duration"] == pytest.approx(v["body_duration"] + 1.5, abs=1e-3)
    man = json.loads((box / "out" / "song" / "variants" / "manifest.json").read_text())
    assert man["variants"][0]["title_duration"] == pytest.approx(1.5)

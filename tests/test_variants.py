"""variants: one song -> N different reels (planner, cut styles, silent mode, manifest, CLI). Offline."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from music_slideshow import render as R
from music_slideshow import variants as VA
from music_slideshow.audio import beats as B
from music_slideshow.audio import grid as G
from music_slideshow.cli import main
from music_slideshow.library.index import Library

BPM = 128.0
BEAT = 60 / BPM
BAR = 4 * BEAT
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not available")


def stub_analysis(trusted: bool = True, duration: float = 240.0) -> B.Analysis:
    """intro (bar 0) | build (bar 16) | drop1 (bar 24) | breakdown (bar 56) | drop2 (bar 72), two loops."""
    g = G.Grid(
        bpm=BPM,
        offset=0.0,
        beat_period=BEAT,
        downbeat_phase=0,
        grid_error_ms=4.0 if trusted else 48.0,
        matched_fraction=0.6 if trusted else 0.05,
        duration=duration,
    )

    def sec(label, bar, bars, energy, name=""):
        return G.Section(label, g.downbeat_time(bar), bars, bars * BAR, energy, bar, name)

    sections = [
        sec("intro", 0, 16, 0.5),
        sec("build", 16, 8, 0.6),
        sec("drop", 24, 32, 0.95, "drop1"),
        sec("breakdown", 56, 16, 0.3),
        sec("drop", 72, 32, 0.95, "drop2"),
    ]
    loops = [
        G.Loop(1, g.downbeat_time(24), 4, 4 * BAR, 0.97, 1.0, 24, True, True, 0.9),
        G.Loop(2, g.downbeat_time(40), 8, 8 * BAR, 0.95, 0.9, 40, False, True, 0.9),
        G.Loop(3, g.downbeat_time(80), 4, 4 * BAR, 0.94, 0.9, 80, False, True, 0.9),
    ]
    beats = g.beats()
    # onsets: every beat plus off-beat hats, with a 1.5 s pause every 8 bars (phrase boundaries)
    onsets = [b + 0.005 for b in beats] + [b + BEAT / 2 for b in beats]
    onsets = sorted(t for t in onsets if (t % (8 * BAR)) < 8 * BAR - 1.5)
    return B.Analysis(BPM, "input", duration, beats, onsets, grid=g, sections=sections, loops=loops)


def pools(**sizes):
    return {t: [f"{t}_{k}" for k in range(n)] for t, n in sizes.items()}


THEMES = pools(night_city=30, boy_racer=30, cold_east=30)


def keys(batch):
    return [s.key() for s in batch.specs]


# ------------------------------------------------------------------------------------------ planner


def test_default_plan_mixes_lengths_modes_sections_and_themes():
    a = stub_analysis()
    b = VA.plan_variants(a, THEMES, 10)
    assert len(b.specs) == 10 and b.trusted
    assert len(set(keys(b))) == 10  # (section_id, theme_key, seed, length, cut_mode) unique
    assert len({(s.section_id, s.theme_key, s.duration, s.cut_mode) for s in b.specs}) == 10
    durs = {s.duration for s in b.specs}
    assert any(abs(d - 4 * BAR) < 1e-3 for d in durs)  # the 7 s slot = a 4-bar loop window (7.5 s)
    assert any(d >= 14 for d in durs) and any(d >= 29 for d in durs)  # 15 s and 30 s, whole bars
    assert all(abs(d / BAR - round(d / BAR)) < 1e-3 for d in durs)
    modes = {s.cut_mode for s in b.specs}
    assert "beat" in modes and modes & {"half", "double", "drop-switch"} and len(modes) >= 4
    assert len({s.section_id for s in b.specs}) >= 4 and len({s.start for s in b.specs}) >= 3
    assert len({s.theme_key for s in b.specs}) >= 3
    assert [s.seed for s in b.specs] == list(range(2, 12))
    assert [s.id for s in b.specs] == [f"v{i:02d}" for i in range(1, 11)]
    for s in b.specs:  # never past the end, every start a grid downbeat
        assert s.start + s.duration <= a.duration
        assert abs(a.grid.snap_downbeat(s.start) - s.start) < 1e-3


def test_drop_switch_puts_the_drop_inside_the_window():
    a = stub_analysis()
    b = VA.plan_variants(a, THEMES, 4, cut_modes=["drop-switch"])
    drops = {d.start for d in a.structure().drops()}
    for s in b.specs:
        assert s.section_id.startswith("pre-drop") and 0 < s.switch_at < s.duration
        assert any(abs(s.start + s.switch_at - d) < 1e-3 for d in drops)
        cuts = VA.cuts_for_mode(a, s.start, s.duration, s.cut_mode, s.switch_at)
        before = [c for c in cuts if c < s.switch_at - 1e-6]
        after = [c for c in cuts if c >= s.switch_at + BAR - 1e-6]
        assert np.diff(before) == pytest.approx([2 * BEAT] * (len(before) - 1), abs=1e-3)
        assert np.diff(after) == pytest.approx([BEAT] * (len(after) - 1), abs=1e-3)
        assert any(abs(c - s.switch_at - BEAT / 2) < 1e-3 for c in cuts)  # half beats right after the drop


def test_two_themes_both_appear_and_tiny_theme_is_skipped():
    b = VA.plan_variants(stub_analysis(), pools(night_city=20, boy_racer=20, hustler_tech=6), 6)
    assert {"night_city", "boy_racer"} <= {s.theme_key for s in b.specs}
    assert b.skipped_themes == {"hustler_tech": 6}
    assert any("hustler_tech" in w and "not padded" in w for w in b.warnings)
    assert all("hustler_tech" not in s.themes for s in b.specs)
    limited = VA.plan_variants(stub_analysis(), THEMES, 4, themes=["night_city", "boy_racer"])
    assert {t for s in limited.specs for t in s.themes} == {"night_city", "boy_racer"}


def test_mix_prefers_the_nomad_pair_and_never_mixes_insta():
    usable, _ = VA.theme_palette(pools(boy_racer=20, night_city=20, nomad_travel=20, insta_2012=20), 12)
    assert "night_city+nomad_travel" in usable
    assert not any("insta_2012" in k and "+" in k for k in usable)


def test_no_usable_theme_plans_nothing():
    b = VA.plan_variants(stub_analysis(), pools(cold_east=3), 5)
    assert b.specs == [] and b.skipped_themes == {"cold_east": 3}


def test_pinned_duration_and_cut_mode():
    a = stub_analysis()
    b = VA.plan_variants(a, THEMES, 6, duration=8, cut_modes=["beat"])
    assert {s.cut_mode for s in b.specs} == {"beat"}
    assert {s.duration for s in b.specs} == {round(round(8 / BAR) * BAR, 4)}  # 4 bars = 7.5 s
    assert len(set(keys(b))) == 6 and len({s.section_id for s in b.specs}) >= 3


def test_low_grid_confidence_prefers_onset_and_phrase():
    a = stub_analysis(trusted=False)
    ok, why = VA.grid_trust(a)
    assert not ok and "grid error" in why
    b = VA.plan_variants(a, THEMES, 10)
    assert {s.cut_mode for s in b.specs} == {"onset", "phrase"}
    assert any("not trusted" in w for w in b.warnings)
    assert len({s.duration for s in b.specs}) >= 2  # lengths still vary (plain seconds, no bars)
    pinned = VA.plan_variants(a, THEMES, 3, cut_modes=["beat"])
    assert {s.cut_mode for s in pinned.specs} == {"beat"}
    assert any("anyway" in w for w in pinned.warnings)


def test_untrusted_by_crosscheck_and_no_grid():
    a = stub_analysis()
    a.grid.xcheck_agrees, a.grid.xcheck_bpm = False, 97.0
    assert not VA.grid_trust(a)[0]
    a.grid = None
    assert VA.grid_trust(a) == (False, "no steady pulse: no beat grid")


def test_cut_mode_parsing():
    assert VA.parse_cut_modes(None) is None
    assert VA.parse_cut_modes("beat, half,beat") == ["beat", "half"]
    with pytest.raises(VA.VariantsError):
        VA.parse_cut_modes("beats")


def test_short_song_falls_back_to_a_length_that_fits():
    a = stub_analysis(duration=24.0)
    a.sections, a.loops = a.sections[:2], []
    b = VA.plan_variants(a, THEMES, 3)
    assert all(s.start + s.duration <= 24.0 for s in b.specs)
    assert any("does not fit" in w for w in b.warnings)
    with pytest.raises(VA.VariantsError):
        VA.plan_variants(a, THEMES, 1, duration=60)


def test_clips_go_to_some_on_theme_variants_only():
    b = VA.plan_variants(stub_analysis(), THEMES, 10, clip_themes={"night_city"})
    with_clips = [s for s in b.specs if s.clips_ratio > 0]
    assert with_clips and all("night_city" in s.themes for s in with_clips)
    on_theme = [s for s in b.specs if "night_city" in s.themes]
    assert len(with_clips) < len(on_theme)  # some, not all
    assert all(s.clips_ratio == VA.DEFAULT_CLIPS_RATIO for s in with_clips)
    none = VA.plan_variants(stub_analysis(), THEMES, 10, clip_themes={"night_city"}, clips_ratio=0)
    assert all(s.clips_ratio == 0 for s in none.specs)


def test_grade_only_on_insta_variants(tmp_path):
    b = VA.plan_variants(stub_analysis(), pools(insta_2012=20, boy_racer=20, night_city=20), 6)
    insta = [s for s in b.specs if s.theme_key == "insta_2012"]
    other = [s for s in b.specs if s.theme_key != "insta_2012"]
    assert insta and other
    for s in insta:
        cfg = VA.variant_config(tmp_path / "x.wav", s, None, tmp_path)
        assert s.style == "insta_2012" and cfg.grade is not None and cfg.grade.preset == "valencia_xpro"
        assert (cfg.fit, cfg.motion, cfg.captions) == ("stretch", "none", False)
    for s in other:
        cfg = VA.variant_config(tmp_path / "x.wav", s, None, tmp_path)
        assert s.style is None and cfg.grade is None and cfg.style == ""


# ----------------------------------------------------------------------------------------- cut styles


@pytest.mark.parametrize("mode,unit", [("beat", 1), ("half", 0.5), ("double", 2)])
def test_first_still_is_one_grid_unit(tmp_path, image_dir, mode, unit):
    a = stub_analysis()
    s = VA.VariantSpec("v01", 1, "drop1", "drop1", a.sections[2].start, 8 * BAR, mode, "x", ["x"], 2)
    cuts = VA.cuts_for_mode(a, s.start, s.duration, mode)
    cfg = VA.variant_config(tmp_path / "x.wav", s, None, tmp_path)
    plan = R.build_plan(cfg, a, sorted(image_dir.glob("*.jpg")), s.seed, None, cuts=cuts)
    durs = [sh.end - sh.start for sh in plan.shots]
    assert durs == pytest.approx([unit * BEAT] * len(durs), abs=1e-3)  # first == every other, no hold
    assert plan.loop and cfg.motion == "none" and not cfg.look.push_in and not cfg.hook.push_in_first


@pytest.mark.parametrize("mode", ["onset", "phrase"])
def test_onset_and_phrase_need_no_grid(tmp_path, image_dir, mode):
    a = stub_analysis()
    a.grid, a.sections, a.loops = None, [], []
    b = VA.plan_variants(a, THEMES, 3, cut_modes=[mode], duration=12)
    assert {s.cut_mode for s in b.specs} == {mode}
    for s in b.specs:
        cuts = VA.cuts_for_mode(a, s.start, s.duration, mode)
        assert cuts[0] == 0.0 and all(0 < c < s.duration for c in cuts[1:]) and cuts == sorted(cuts)
        gaps = np.diff([*cuts, s.duration])
        lo = VA.ONSET_MIN_GAP if mode == "onset" else VA.PHRASE_MIN
        assert gaps.min() >= lo - 1e-3
        cfg = VA.variant_config(tmp_path / "x.wav", s, None, tmp_path)
        plan = R.build_plan(cfg, a, sorted(image_dir.glob("*.jpg")), s.seed, None, cuts=cuts)
        assert plan.shots[0].end == pytest.approx(cuts[1] if len(cuts) > 1 else s.duration)
        assert cfg.motion == "none" and not cfg.look.camcorder and not cfg.look.push_in


def test_phrase_cuts_follow_pauses():
    a = stub_analysis()
    start = a.sections[2].start  # drop1, bar 24: pauses at the end of every 8-bar block
    cuts = VA.phrase_cuts(a, start, 16 * BAR)
    pause_end = 8 * BAR * 4 - start  # next block starts at bar 32 (the onset after the 1.5 s pause)
    assert any(abs(c - pause_end) < 0.05 for c in cuts)
    assert all(b - c >= VA.PHRASE_MIN - 1e-3 for c, b in zip(cuts, cuts[1:], strict=False))
    assert max(np.diff([*cuts, 16 * BAR])) <= VA.PHRASE_MAX + 1e-3


def test_pick_variant_ids_prefers_unused():
    ids = [f"i{k}" for k in range(40)]
    used: dict[str, int] = {}
    seen = []
    for s in range(4):
        got = VA.pick_variant_ids(ids, 10, used, np.random.default_rng(s))
        assert not set(got) & set(seen)  # a big pool: no id twice across these four variants
        seen += got
        for i in got:
            used[i] = used.get(i, 0) + 1
    tiny = VA.pick_variant_ids(ids[:3], 10, used, np.random.default_rng(9))
    assert sorted(tiny) == ids[:3]


# ------------------------------------------------------------------------------------- render + CLI


@pytest.fixture()
def box(tmp_path, click_wav, monkeypatch):
    """cwd = tmp: a 25 s click song and a library with night_city 4, boy_racer 4, insta_2012 4."""
    monkeypatch.chdir(tmp_path)
    shutil.copy(click_wav, tmp_path / "song.wav")
    lib = Library(tmp_path / "library")
    rng = np.random.default_rng(0)
    for t in ("night_city", "boy_racer", "insta_2012"):
        for k in range(4):
            src = tmp_path / f"{t}{k}.jpg"
            Image.fromarray((rng.random((90, 120, 3)) * 255).astype(np.uint8)).save(src)
            lib.add_image(src, f"{t}_{k}", [t], 0.5, {"query": "q"})
    lib.save()
    return tmp_path


def run(capsys, *argv):
    code = main(["--json", *argv])
    cap = capsys.readouterr()
    return code, json.loads(cap.out), cap.err


TINY = ["variants", "--song", "song.wav", "--duration", "3", "--preview", "--min-shots", "3"]


def test_default_count_is_ten():
    from music_slideshow.cli import build_parser

    args = build_parser().parse_args(["variants", "--song", "x.wav"])
    assert args.count == 10 and args.duration is None and args.cut_mode is None and not args.silent


def test_bad_song_exits_2(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    code, out, _ = run(capsys, "variants", "--song", "missing.mp3")
    assert code == 2 and out["error"]["code"] == "no_song"
    code, out, _ = run(capsys, "variants", "--song", "missing.mp3", "--cut-mode", "zoom")
    assert code == 2


@needs_ffmpeg
def test_cli_renders_manifest_and_sheet(box, capsys):
    code, out, err = run(
        capsys, *TINY, "--count", "3", "--themes", "night_city,boy_racer,insta_2012", "--clips-ratio", "0.3"
    )
    assert code == 0 and out["ok"] and out["count"] == 3
    vdir = box / "out" / "song" / "variants"
    assert Path(out["manifest"]) == Path("out/song/variants/manifest.json")
    assert Path(out["sheet"]).name == "variants_sheet.jpg" and (box / out["sheet"]).is_file()
    man = json.loads((vdir / "manifest.json").read_text())
    assert man["count"] == 3 and man["count_requested"] == 3
    ids = [v["id"] for v in man["variants"]]
    assert ids == ["v01", "v02", "v03"] and all((vdir / f"{i}.mp4").is_file() for i in ids)
    for v in man["variants"]:
        for k in ("file", "start", "start_source", "duration", "cut_mode", "section_id", "themes", "seed"):
            assert k in v
        assert v["clip_ids"] == [] and v["image_ids"]  # no clips folder: the hook is a no-op
        assert (v["fit"], v["motion"], v["captions"], v["hook_text"], v["silent"]) == (
            "stretch",
            "none",
            False,
            "",
            False,
        )
        assert v["render_seconds"] > 0 and v["duration"] == pytest.approx(3, abs=1.1)
        assert (v["grade"] == "valencia_xpro") == (v["themes"] == ["insta_2012"])
    assert any(v["reuse_count"] > 0 for v in man["variants"]) is (man["image_use"]["max_per_id"] > 1)
    with Image.open(box / out["sheet"]) as im:
        assert im.width >= 3 * 216


@needs_ffmpeg
def test_silent_mode_has_a_silent_audio_track(box, capsys):
    code, out, _ = run(capsys, *TINY, "--count", "1", "--silent", "--cut-mode", "onset")
    assert code == 0
    v = out["variants"][0]
    assert v["silent"] is True and v["cut_mode"] == "onset" and "Instagram" in v["ig_music_note"]
    assert f"{v['start']:.3f}" in v["ig_music_note"]
    pcm = R.decode_pcm(box / v["file"], 0, v["duration"])
    assert len(pcm) > 0 and float(np.abs(pcm).max()) < 1e-4  # a real (stereo AAC) track, silent
    code, out, _ = run(capsys, *TINY, "--count", "1", "--cut-mode", "onset")
    loud = R.decode_pcm(box / out["variants"][0]["file"], 0, out["variants"][0]["duration"])
    assert float(np.abs(loud).max()) > 0.01  # default still muxes the song


@needs_ffmpeg
def test_tiny_pool_reuses_and_records_it(box, capsys):
    code, out, _ = run(capsys, *TINY, "--count", "3", "--themes", "night_city")
    assert code == 0 and out["count"] == 3
    keys_ = {
        (v["section_id"], v["themes"][0], v["seed"], v["duration"], v["cut_mode"]) for v in out["variants"]
    }
    assert len(keys_) == 3  # unique even when the click song offers few sections
    assert sum(v["reuse_count"] for v in out["variants"]) > 0  # 4 images over 3 reels: reuse is visible
    assert any("reuse" in w for w in out["warnings"])


def test_render_plan_silent_flag_defaults_off():
    import inspect

    assert inspect.signature(R.render_plan).parameters["silent"].default is False
    assert inspect.signature(R.build_plan).parameters["cuts"].default is None


def test_onset_planner_skips_windows_without_onsets():
    a = stub_analysis()
    bd = a.sections[3]  # breakdown: make it silent (no onsets at all)
    a.onsets = [t for t in a.onsets if not bd.start - 1 <= t < bd.start + bd.duration]
    b = VA.plan_variants(a, THEMES, 6, cut_modes=["onset"], duration=8)
    assert all(s.section_id != "breakdown" for s in b.specs)
    for s in b.specs:
        assert len(VA.cuts_for_mode(a, s.start, s.duration, "onset")) >= 2

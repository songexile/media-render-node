import csv
import json
import shutil

import pytest
import soundfile as sf
from test_beats import make_analysis
from test_clips import synth_clip
from test_render import cfg_for

from music_slideshow import ab as AB
from music_slideshow import clips as CL
from music_slideshow import make as MK
from music_slideshow import render as R
from music_slideshow.cli import main
from music_slideshow.config import ConfigError
from music_slideshow.visuals.media import list_images

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not available")


@pytest.fixture()
def clips_dir(tmp_path):
    d = tmp_path / "clips"
    d.mkdir()
    synth_clip(d / "a.mp4", 12.0, "160x120")
    return d


def cfg(click_wav, image_dir, clips, **kw):
    kw = {"start": 4.0, "length": 8, "cut_mode": "beats", "min_gap_beats": 1, "clips": [clips], **kw}
    return cfg_for(click_wav, image_dir, **kw)


def plans(c, image_dir, infos, openers=AB.OPENERS, seed=3):
    a = make_analysis(120)
    imgs = list_images(image_dir)
    return {
        o: R.build_plan(AB.opener_config(c, o), a, imgs, seed, None, None, infos, align_body=True)
        for o in openers
    }


def test_parse_openers():
    assert AB.parse_openers("flash, clip_motion,flash") == ["flash", "clip_motion"]
    with pytest.raises(ConfigError, match="unknown opener"):
        AB.parse_openers("flash,zoom")
    with pytest.raises(ConfigError):
        AB.parse_openers(" , ")


def test_opener_switches(click_wav, image_dir, clips_dir):
    c = cfg(click_wav, image_dir, clips_dir, ambient_intro=0, clip_opener=True)
    f, m, a = (AB.opener_config(c, o) for o in AB.OPENERS)
    assert (f.hook.flash_intro, f.clip_opener, f.ambient_intro) == (True, False, 0.0)
    assert (m.hook.flash_intro, m.clip_opener, m.ambient_intro) == (False, True, 0.0)
    assert (a.hook.flash_intro, a.clip_opener, a.ambient_intro) == (False, False, 3.0)
    assert (
        AB.opener_config(cfg(click_wav, image_dir, clips_dir, ambient_intro=2), "ambient").ambient_intro == 2
    )


def test_body_identical_after_opener(click_wav, image_dir, clips_dir):
    c = cfg(click_wav, image_dir, clips_dir)
    p = plans(c, image_dir, CL.load_clips([clips_dir]))
    flash, motion, amb = p["flash"], p["clip_motion"], p["ambient"]
    assert flash.start == motion.start == amb.start == 4.0  # same song section
    assert amb.intro == 3.0 and motion.intro == 0 and flash.intro == 0
    assert motion.shots[0].clip is not None and flash.shots[0].clip is None
    by_start = {round(s.start, 3): s for s in motion.shots}
    n_prefix = 5  # hero (1 beat) + 4 burst; the body starts at the first beat cut after the burst
    assert len(flash.shots) > n_prefix + 3
    for s in flash.shots[n_prefix:]:
        twin = by_start[round(s.start, 3)]
        assert (s.image, s.seed, s.end) == (twin.image, twin.seed, twin.end)
    assert [s.image for s in amb.shots[1:]] == [s.image for s in motion.shots]  # ambient = plain, shifted
    assert [s.seed for s in amb.shots[1:]] == [s.seed for s in motion.shots]
    assert [round(s.start - 3, 3) for s in amb.shots[1:]] == [round(s.start, 3) for s in motion.shots]


def test_flash_not_aligned_by_default(click_wav, image_dir, clips_dir):
    c = AB.opener_config(cfg(click_wav, image_dir, clips_dir), "flash")
    imgs = list_images(image_dir)
    a = R.build_plan(c, make_analysis(120), imgs, 3)
    b = R.build_plan(c, make_analysis(120), imgs, 3, align_body=True)
    assert a.cut_list() == b.cut_list()  # only images/seeds after the prefix may differ


def test_run_ab_files_log_and_json(tmp_path, click_wav, image_dir, clips_dir, has_ffprobe):
    c = cfg(click_wav, image_dir, clips_dir, target_lufs=None)
    c.hook.text = "my own words"
    c.hook.text_style = "big"
    out = tmp_path / "o"
    res = AB.run_ab(
        c, list_images(image_dir), out, ["flash", "ambient"], preview=True,
        analysis=make_analysis(120), date="2026-01-01",
    )  # fmt: skip
    assert [r.file.name for r in res] == ["2026-01-01_flash_preview.mp4", "2026-01-01_ambient_preview.mp4"]
    assert all(r.file.exists() for r in res)
    assert res[0].duration == pytest.approx(8) and res[1].duration == pytest.approx(11)
    assert res[1].ambient_intro == 3 and res[0].start == res[1].start == 4.0
    d = res[1].as_dict()
    assert d["opener"] == "ambient" and d["hook_text"] == "my own words" and d["render_seconds"] > 0
    rows = list(csv.DictReader(open(out / "log.csv", newline="")))
    assert [r["opener"] for r in rows] == ["flash", "ambient"]
    assert rows[0]["variant_id"].endswith("-flash") and "flash_intro" in rows[0]["hook_opts"]
    assert "ambient_intro=3" in rows[1]["hook_opts"] and rows[1]["posted"] == "" and rows[1]["views"] == ""
    # second run the same day does not overwrite
    res2 = AB.run_ab(
        c,
        list_images(image_dir),
        out,
        ["flash"],
        preview=True,
        analysis=make_analysis(120),
        date="2026-01-01",
    )
    assert res2[0].file.name == "2026-01-01-2_flash_preview.mp4"


def test_missing_clips_is_config_error(tmp_path, click_wav, image_dir):
    empty = tmp_path / "none"
    empty.mkdir()
    c = cfg(click_wav, image_dir, empty, target_lufs=None)
    for o in ("clip_motion", "ambient"):
        with pytest.raises(ConfigError, match="needs a video clip"):
            AB.run_ab(
                c, list_images(image_dir), tmp_path / "o", [o], preview=True, analysis=make_analysis(120)
            )
    assert not (tmp_path / "o").exists() or not list((tmp_path / "o").rglob("*.mp4"))


def test_cli_render_ab(tmp_path, click_wav, image_dir, clips_dir, monkeypatch, capsys, has_ffprobe):
    monkeypatch.chdir(tmp_path)
    p = tmp_path / "s.yaml"
    p.write_text(
        f"track: {click_wav}\nimages: {image_dir}\nclips: {clips_dir}\nstart: 4\n"
        "snap: off\nlength: 8\nbpm: 120\ncut_mode: beats\nmin_gap_beats: 1\n"
    )
    args = ["--out", "o", "render-ab", str(p), "--preview", "--no-loudness", "--json"]
    assert (
        main([*args, "--openers", "flash,clip_motion", "--hook-text", "hello", "--hook-text-style", "big"])
        == 0
    )
    obj = json.loads(capsys.readouterr().out)
    assert [o["opener"] for o in obj["outputs"]] == ["flash", "clip_motion"]
    assert all(o["hook_text"] == "hello" and o["start"] == 4.0 for o in obj["outputs"])
    assert main([*args, "--openers", "bogus"]) == 2
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "config_error"
    empty = tmp_path / "e"
    empty.mkdir()
    assert main([*args, "--openers", "ambient", "--clips", str(empty)]) == 2
    assert "needs a video clip" in json.loads(capsys.readouterr().out)["error"]["message"]


def test_log_migration_adds_opener(tmp_path):
    log = tmp_path / "log.csv"
    log.write_text(",".join(MK.NO_OPENER_COLUMNS) + "\n2026-01-01,a,t,f.mp4,i,1,yes,5,,,,,n,vid,opts\n")
    MK.append_log(log, {"date": "2026-01-02", "opener": "flash"})
    rows = list(csv.DictReader(open(log, newline="")))
    assert list(rows[0]) == MK.LOG_COLUMNS and rows[0]["opener"] == "" and rows[0]["views"] == "5"
    assert rows[1]["opener"] == "flash"


def test_song_unused_fixture_ok(click_wav):
    assert sf.info(click_wav).duration > 20

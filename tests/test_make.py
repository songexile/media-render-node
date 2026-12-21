import csv

import numpy as np
import pytest
from PIL import Image
from test_beats import make_analysis
from test_render import probe

from music_slideshow import make as MK
from music_slideshow.config import ProjectConfig
from music_slideshow.library.index import Library


def fake_library(tmp_path, themes=("night_city", "boy_racer", "hustler_tech"), per=40, seed=0):
    lib = Library(tmp_path / "library")
    src = tmp_path / "src.jpg"
    Image.fromarray((np.random.default_rng(seed).random((90, 120, 3)) * 255).astype(np.uint8)).save(src)
    rng = np.random.default_rng(seed)
    for t in themes:
        for k in range(per):
            lib.add_image(src, f"{t}_{k}", [t], rng.random(), {"query": "q"})
    lib.save()
    return lib


def simulate(lib, n_runs, cfg=None, allow=()):
    mcfg = cfg or MK.MakeConfig()
    used = []
    for _r in range(n_runs):
        rng = np.random.default_rng([1, len(lib.data["clips"])])
        theme = MK.choose_theme(lib, allow, 12, [], mcfg, rng)
        pool = MK.pick_pool(lib, theme, 12, mcfg, rng)
        lib.record_clip("t", theme, pool, 1)
        used.append((theme, pool))
    return used


def test_four_runs_rotate_and_never_repeat(tmp_path):
    lib = fake_library(tmp_path, per=40)
    runs = simulate(lib, 4)
    themes = [t for t, _ in runs]
    assert all(a != b for a, b in zip(themes, themes[1:], strict=False))
    all_imgs = [i for _, p in runs for i in p]
    assert len(all_imgs) == len(set(all_imgs))  # no image reused in last-10 window


def test_allow_list_and_exhaustion(tmp_path):
    lib = fake_library(tmp_path, per=14)
    runs = simulate(lib, 1, allow=["boy_racer"])
    assert runs[0][0] == "boy_racer"
    with pytest.raises(MK.MakeError):  # only 2 fresh left in boy_racer, others excluded
        simulate(lib, 1, allow=["boy_racer"])


def test_skips_theme_with_too_few_fresh(tmp_path):
    lib = fake_library(tmp_path, per=40)
    for i in range(35):
        del lib.images[f"boy_racer_{i}"]
    for _ in range(5):
        t = simulate(lib, 1)[0][0]
        assert t != "boy_racer"
        lib.data["clips"].clear()


def test_performance_weighting():
    rows = [
        {"theme": "a", "views": "1000"},
        {"theme": "a", "views": "900"},
        {"theme": "b", "views": "10"},
    ] * 40
    w = MK.theme_weights(["a", "b", "c"], rows, MK.MakeConfig())
    assert w["a"] > w["c"] > w["b"]
    assert MK.theme_weights(["a", "b"], [], MK.MakeConfig()) == {"a": 1.0, "b": 1.0}


def test_make_end_to_end_preview(tmp_path, click_wav, has_ffprobe):
    lib = fake_library(tmp_path, per=30)
    cfg = ProjectConfig(
        track=click_wav,
        name="song",
        title="My Song",
        artist="Me",
        start=1,
        length=10,
        cut_mode="beats",
        min_gap_beats=2,
    ).validate()
    msgs = []
    out = tmp_path / "out"
    r = MK.make(
        cfg,
        lib,
        out,
        preview=True,
        variants=2,
        analysis=make_analysis(120),
        date="2026-01-01",
        log=msgs.append,
        record=True,
    )
    assert len(r["variants"]) == 2 and all(p.exists() for p in r["variants"])
    assert r["caption"] is None and not list((out / "song").glob("*_caption.txt"))  # captions off by default
    rows = list(csv.DictReader(open(out / "log.csv")))
    assert rows[0]["theme"] == r["theme"] and rows[0]["posted"] == "" and list(rows[0]) == MK.LOG_COLUMNS
    assert len(rows) == 2 and [x["variant_id"] for x in rows] == ["song-2026-01-01-v1", "song-2026-01-01-v2"]
    assert rows[0]["hook_opts"] == "len=10" and rows[0]["variant_files"] == str(r["variants"][0])
    assert Library(tmp_path / "library").data["clips"][0]["images"] == r["images"]
    assert any("WARNING" in m for m in msgs)  # 30 - 12 < 30 fresh left
    info = probe(r["variants"][0])
    assert float(info["format"]["duration"]) == pytest.approx(10, abs=0.1)
    r2 = MK.make(
        cfg,
        Library(tmp_path / "library"),
        out,
        preview=True,
        variants=1,
        analysis=make_analysis(120),
        date="2026-01-01",
        log=msgs.append,
        record=True,
    )
    assert r2["theme"] != r["theme"] and not set(r2["images"]) & set(r["images"])
    assert r2["variants"][0].name == "2026-01-01-2_v1_preview.mp4"  # same-day rerun doesn't overwrite
    assert list(csv.DictReader(open(out / "log.csv")))[1]["date"] == "2026-01-01"


def test_captions_flag_writes_file(tmp_path, click_wav):
    lib = fake_library(tmp_path, per=30)
    cfg = ProjectConfig(
        track=click_wav,
        name="song",
        title="My Song",
        artist="Me",
        start=1,
        length=10,
        cut_mode="beats",
        min_gap_beats=4,
        captions=True,
    ).validate()
    r = MK.make(
        cfg,
        lib,
        tmp_path / "out",
        preview=True,
        variants=1,
        analysis=make_analysis(120),
        date="2026-01-01",
        log=lambda m: None,
    )
    assert r["caption"].read_text().strip() == "My Song - Me"


def test_preview_does_not_record(tmp_path, click_wav):
    lib = fake_library(tmp_path, per=30)
    cfg = ProjectConfig(
        track=click_wav, name="song", start=1, length=10, cut_mode="beats", min_gap_beats=4
    ).validate()
    out = tmp_path / "out"
    MK.make(cfg, lib, out, preview=True, variants=1, analysis=make_analysis(120), log=lambda m: None)
    assert not (out / "log.csv").exists() and lib.data["clips"] == []


def test_old_log_header_is_rotated(tmp_path):
    log = tmp_path / "log.csv"
    log.write_text("date,track,theme,variants,images,seed,posted,views,saves\n2026-01-01,a,b,c,d,1,,,\n")
    MK.append_log(log, {"date": "2026-02-01", "theme": "x"})
    rows = list(csv.DictReader(open(log)))
    assert list(rows[0]) == MK.LOG_COLUMNS and len(rows) == 1
    assert len(list(tmp_path.glob("log.old-*.csv"))) == 1


def test_hook_opts_recorded_per_variant(tmp_path, click_wav):
    from music_slideshow.config import HookConfig

    lib = fake_library(tmp_path, per=30)
    cfg = ProjectConfig(
        track=click_wav,
        name="song",
        start=1,
        length=10,
        cut_mode="beats",
        min_gap_beats=4,
        hook=HookConfig(best_first=True, fast_intro=2.0, push_in_first=True, text="my own words"),
    ).validate()
    out = tmp_path / "out"
    MK.make(
        cfg,
        lib,
        out,
        preview=True,
        variants=2,
        analysis=make_analysis(120),
        date="2026-01-01",
        log=lambda m: None,
        record=True,
    )
    rows = list(csv.DictReader(open(out / "log.csv")))
    assert {r["hook_opts"] for r in rows} == {"best_first+fast_intro=2+push_in_first+hook_text+len=10"}
    assert "my own words" not in open(out / "log.csv").read()


def test_legacy_log_header_is_migrated_in_place(tmp_path):
    log = tmp_path / "log.csv"
    log.write_text(",".join(MK.LEGACY_COLUMNS) + "\n2026-01-01,a,night_city,f.mp4,i1,1,yes,500,3,4,5,6,hi\n")
    MK.append_log(log, {"date": "2026-02-01", "theme": "x", "hook_opts": "best_first", "variant_id": "v"})
    rows = list(csv.DictReader(open(log)))
    assert list(rows[0]) == MK.LOG_COLUMNS and len(rows) == 2
    assert rows[0]["views"] == "500" and rows[0]["hook_opts"] == "" and rows[1]["hook_opts"] == "best_first"
    assert not list(tmp_path.glob("log.old-*.csv"))

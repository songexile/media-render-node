"""People-first opener: zero-shot flags persisted on library records and used by `make` for shot 1."""

from pathlib import Path

import numpy as np
from fakes import FakeEmbedder
from PIL import Image
from test_beats import make_analysis

from music_slideshow import hook as HK
from music_slideshow import make as MK
from music_slideshow import styles as ST
from music_slideshow.config import HookConfig, ProjectConfig
from music_slideshow.library import flags as FL
from music_slideshow.library.index import Library

NOMAD = ST.load_style(Path(__file__).resolve().parents[1] / "styles" / "nomad_night.yaml").opener


def scoring():
    return {"zero_shot": {g: {"positive": ["JUNK a"], "negative": ["photo b"]} for g in FL.FLAG_GROUPS}}


def lib_with_images(tmp_path, n=3):
    lib = Library(tmp_path / "library")
    for k in range(n):
        src = tmp_path / f"s{k}.jpg"
        Image.fromarray(np.full((40, 30, 3), (30 + 60 * k, 40, 200), np.uint8)).save(src)
        lib.add_image(src, f"i{k}", ["night_city"], 0.5, {"query": "q"})
    lib.save()
    return lib


def test_backfill_writes_flags_only_and_is_idempotent(tmp_path):
    lib = lib_with_images(tmp_path)
    before = {i: {k: v for k, v in r.items()} for i, r in lib.images.items()}
    assert len(FL.missing_ids(lib)) == 3
    assert FL.backfill(lib, FakeEmbedder(), scoring(), log=lambda m: None) == 3
    assert FL.missing_ids(lib) == []
    again = Library(tmp_path / "library")  # persisted
    for i, r in again.images.items():
        assert set(r["flags"]) == set(FL.FLAG_GROUPS)
        assert {k: v for k, v in r.items() if k != "flags"} == before[i]
    assert FL.backfill(again, FakeEmbedder(), scoring(), log=lambda m: None) == 0  # no-op second time
    emb, ids = again.embeddings()
    assert len(ids) == 3  # embeddings cached for later runs


def test_boost_penalises_empty_skyline():
    plain = HK.boosted_score(0.6, {"empty_skyline": 1.0}, NOMAD)
    people = HK.boosted_score(0.5, {"people": 1.0, "neon": 1.0}, NOMAD)
    assert people > plain


def test_make_best_first_opens_on_people_neon_image(tmp_path, click_wav):
    lib = Library(tmp_path / "library")
    src = tmp_path / "s.jpg"
    Image.fromarray(np.full((40, 30, 3), 120, np.uint8)).save(src)
    for k in range(12):
        lib.add_image(src, f"x{k}", ["night_city"], 0.55 if k == 0 else 0.5, {"query": "q"})
    for k in range(12):  # x0 = highest raw score but a plain skyline; x7 = people + neon
        lib.images[f"x{k}"]["flags"] = {"people": 0.0, "neon": 0.0, "empty_skyline": 1.0 if k == 0 else 0.0}
    lib.images["x7"]["flags"] = {"people": 1.0, "neon": 1.0, "empty_skyline": 0.0}
    cfg = ProjectConfig(
        track=click_wav,
        name="song",
        start=1,
        length=8,
        min_gap_beats=2,
        hook=HookConfig(best_first=True),
        opener_rules=NOMAD,
    ).validate()
    seen = []

    def spy(*a, **k):
        seen.append(k["scores"])
        return []

    import music_slideshow.make as mk

    orig = mk.R.render_variants
    mk.R.render_variants = spy
    try:
        MK.make(
            cfg,
            lib,
            tmp_path / "out",
            variants=1,
            analysis=make_analysis(120),
            log=lambda m: None,
            record=False,
        )
    finally:
        mk.R.render_variants = orig
    sc = seen[0]
    pool_best = max(sc, key=lambda p: sc[p])
    names = {p.stem for p in sc}
    assert "x7" in names and "x0" in names  # whole library is in the pool
    assert pool_best.stem == "x7"

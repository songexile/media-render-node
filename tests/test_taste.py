from pathlib import Path

import numpy as np
from PIL import Image

from music_slideshow.library.index import Library


def img(p: Path, color=(100, 100, 100)):
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (60, 40), color).save(p)
    return p


def test_migration_and_prune_synthetic(tmp_path):
    lib = Library(tmp_path / "lib")
    lib.add_image(img(tmp_path / "a.jpg"), "real1", ["night_city"], 0.5, {"query": "bkknight before:2012"})
    lib.add_image(img(tmp_path / "b.jpg"), "demo1", ["night_city"], 0.5, {"query": "demo"})
    lib.add_image(img(tmp_path / "c.jpg"), "demo2", ["cold_east"], 0.5, {})
    lib.add_embeddings(["real1", "demo1"], np.eye(2, 4, dtype=np.float32))
    lib.save()
    lib = Library(tmp_path / "lib")  # reload: migration marks placeholders
    assert sorted(lib.synthetic_ids()) == ["demo1", "demo2"]
    assert lib.migrate() == 0  # idempotent
    assert "synthetic" not in lib.images["real1"]
    files = [lib.path_of(i) for i in lib.synthetic_ids()]
    removed = lib.prune_synthetic()
    lib.save()
    assert sorted(removed) == ["demo1", "demo2"] and list(lib.images) == ["real1"]
    assert not any(f.exists() for f in files)
    _, ids = lib.embeddings()
    assert ids == ["real1"]


def test_cli_prune_is_dry_run_by_default(tmp_path, monkeypatch, capsys):
    from music_slideshow.cli import main

    lib = Library(tmp_path / "library")
    lib.add_image(img(tmp_path / "b.jpg"), "demo1", ["night_city"], 0.5, {"query": "demo"})
    lib.save()
    monkeypatch.chdir(tmp_path)
    assert main(["library", "prune", "--synthetic"]) == 0
    assert "dry run" in capsys.readouterr().out
    assert len(Library(tmp_path / "library").images) == 1
    assert main(["library", "prune", "--synthetic", "--yes"]) == 0
    assert len(Library(tmp_path / "library").images) == 0


def test_junk_group_auto_rejects_only_above_threshold(tmp_path):
    from fakes import GOOD, JUNK, FakeEmbedder

    from music_slideshow.discover.score import Scorer

    scoring = {
        "zero_shot": {"clipart": {"positive": ["JUNK clipart"], "negative": ["PHOTO"]}},
        "junk_reject_prob": {"clipart": 0.9},
    }
    themes = {"night_city": {"prompts": ["PHOTO night"]}}
    sc = Scorer(FakeEmbedder(), themes, scoring, [], tmp_path)
    paths = [img(tmp_path / "j.png", JUNK), img(tmp_path / "g.png", GOOD)]
    s = sc.score(["j", "g"], paths)
    assert s[0].reject_reason == "junk_clipart" and s[0].flags["clipart"] > 0.9
    assert s[1].reject_reason is None and s[1].flags["clipart"] < 0.5
    scoring["junk_reject_prob"]["clipart"] = 1.01  # flag-only
    s = Scorer(FakeEmbedder(), themes, scoring, [], tmp_path).score(["j"], paths[:1])
    assert s[0].reject_reason is None and s[0].flags["clipart"] > 0.9


def test_scoring_yaml_declares_every_junk_group():
    from music_slideshow.paths import load_yaml

    cfg = load_yaml(Path(__file__).resolve().parents[1] / "config/scoring.yaml")
    assert set(cfg["junk_reject_prob"]) <= set(cfg["zero_shot"])
    assert {"clipart", "manga_cover", "map", "screenshot", "document", "logo", "product_render"} <= set(
        cfg["junk_reject_prob"]
    )

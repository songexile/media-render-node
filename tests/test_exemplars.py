"""Exemplar ranking (MC-17): offline, fake embedder, no SerpAPI, no network."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from fakes import GOOD, JUNK, FakeEmbedder
from PIL import Image

from music_slideshow import cli
from music_slideshow.library import exemplars as EX
from music_slideshow.library.embcache import EmbCache
from music_slideshow.library.index import Library

CFG = {
    "nsfw_prob": 0.8,
    "near_duplicate_cosine": 0.95,
    "zero_shot": {"clipart": {"positive": ["JUNK clipart"], "negative": ["PHOTO"]}},
    "junk_reject_prob": {"clipart": 0.9},
}


def unit(*v):
    a = np.asarray(v, np.float32)
    return a / np.linalg.norm(a)


def make_img(p: Path, color, size=(64, 48)):
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((size[1], size[0], 3), color, np.uint8)).save(p)
    return p


class CountingEmbedder(FakeEmbedder):
    def __init__(self):
        super().__init__()
        self.embedded: list[str] = []

    def embed_images(self, paths):
        self.embedded += [Path(p).name for p in paths]
        return super().embed_images(paths)


# -- pure ranking -------------------------------------------------------------------------------


def test_higher_similarity_to_exemplars_ranks_higher():
    ex = np.stack([unit(1, 0, 0), unit(0.9, 0.1, 0)])
    cands = np.stack([unit(0, 0, 1), unit(1, 0.05, 0.3), unit(0.6, 0.4, 0.7)])
    acc, vet = EX.rank_by_exemplars(["far", "close", "mid"], cands, ["e1", "e2"], ex, dup_cosine=0.999)
    assert [r.id for r in acc] == ["close", "mid", "far"]
    assert not vet
    assert acc[0].score > acc[1].score > acc[2].score
    assert acc[0].nearest_exemplar == "e1"


def test_exemplars_themselves_are_never_ranked():
    ex = np.stack([unit(1, 0)])
    acc, vet = EX.rank_by_exemplars(["e1", "c"], np.stack([unit(1, 0), unit(1, 1)]), ["e1"], ex)
    assert [r.id for r in acc + vet] == ["c"]


@pytest.mark.parametrize(
    "flags,reason",
    [({"nsfw": 0.95}, "nsfw"), ({"clipart": 0.97}, "junk_clipart"), ({"modern_ui": 0.99}, "modern_ui")],
)
def test_junk_and_nsfw_still_veto_even_the_best_match(flags, reason):
    ex = np.stack([unit(1, 0, 0)])
    cands = np.stack([unit(1, 0.2, 0), unit(0.5, 0.5, 0.5)])
    acc, vet = EX.rank_by_exemplars(
        ["best", "ok"], cands, ["e"], ex, {"best": flags, "ok": {"nsfw": 0.1}}, {**CFG, "modern_ui_prob": 0.7}
    )
    assert [r.id for r in acc] == ["ok"]
    assert vet[0].id == "best" and vet[0].reject_reason == reason


def test_near_duplicates_of_keeps_and_of_each_other_are_vetoed():
    ex = np.stack([unit(1, 0, 0)])
    cands = np.stack([unit(1, 0.001, 0), unit(0.7, 0.7, 0.1), unit(0.7, 0.7, 0.1001), unit(0, 0, 1)])
    acc, vet = EX.rank_by_exemplars(["copy_of_keep", "a", "a_dup", "z"], cands, ["keep1"], ex, dup_cosine=0.9)
    by = {r.id: r for r in vet}
    assert by["copy_of_keep"].reject_reason == "near_duplicate_of_keep"
    assert by["copy_of_keep"].near_dup_of == "keep1"
    dup = by.get("a_dup") or by.get("a")
    assert dup is not None and dup.reject_reason == "near_duplicate"
    assert {r.id for r in acc} == {"z", "a" if "a_dup" in by else "a_dup"}


def test_no_exemplars_gives_zero_scores_without_crashing():
    acc, _ = EX.rank_by_exemplars(["a"], np.stack([unit(1, 0)]), [], np.zeros((0, 2), np.float32))
    assert acc[0].score == 0.0


def test_exemplar_ids_uses_manual_keeps_with_tag(tmp_path):
    lib = Library(tmp_path / "lib")
    src = make_img(tmp_path / "x.png", GOOD)
    lib.add_image(src, "m1", ["gym_aesthetic"], 0.5, {"query": "q"})
    lib.add_image(src, "a1", ["gym_aesthetic"], 0.5, {"query": "q"}, label_source="auto")
    lib.add_image(src, "n1", ["night_city"], 0.5, {"query": "q"})
    assert EX.exemplar_ids(lib) == ["m1"]
    assert EX.exemplar_ids(lib, manual_only=False) == ["a1", "m1"]
    assert EX.exemplar_ids(lib, ["night_city", "gym_aesthetic"]) == ["m1", "n1"]


# -- embeddings: caches first, missing files skipped (MC-16 behaviour) ------------------------


def test_gather_uses_caches_skips_missing_files_and_caches_new(tmp_path):
    a = make_img(tmp_path / "a.png", GOOD)
    b = make_img(tmp_path / "b.png", (40, 40, 200))
    gone = tmp_path / "gone.png"  # never downloaded
    broken = tmp_path / "broken.png"
    broken.write_bytes(b"not an image")
    emb = CountingEmbedder()
    cache = EmbCache(tmp_path / "cache.npz")
    cached = {"a": unit(*([0.0] * 7 + [1.0]))}
    ids, e, skipped = EX.gather_embeddings(
        ["a", "b", "gone", "broken"], [a, b, gone, broken], [cached], emb, cache
    )
    assert ids == ["a", "b"] and skipped == ["gone", "broken"]
    assert emb.embedded == ["b.png"]  # a came from the cache; missing/broken never reach the embedder
    assert e.shape == (2, 8)
    np.testing.assert_allclose(e[0], cached["a"])
    assert set(EmbCache(tmp_path / "cache.npz").emb) == {"b"}  # no placeholder rows were cached
    emb2 = CountingEmbedder()
    EX.gather_embeddings(["b"], [b], [], emb2, EmbCache(tmp_path / "cache.npz"))
    assert emb2.embedded == []  # second run is cache-only


# -- CLI end to end ---------------------------------------------------------------------------


def _repo(tmp_path):
    root = tmp_path / "repo"
    (root / "config").mkdir(parents=True)
    (root / "config/scoring.yaml").write_text(yaml.safe_dump(CFG))
    lib = Library(root / "library")
    for cid, col in {"k1": GOOD, "k2": (35, 30, 210)}.items():
        src = make_img(tmp_path / f"{cid}.png", col)
        lib.add_image(src, cid, ["gym_aesthetic"], 0.5, {"query": "q"})
    lib.save()
    cand = root / "media/candidates"
    spec = {"close": (40, 40, 200), "far": (40, 220, 40), "junk": JUNK, "gone": None, "done": GOOD}
    items = {}
    for cid, col in spec.items():
        if col is not None:
            make_img(cand / f"{cid}.png", col)
        items[cid] = {"id": cid, "file": f"{cid}.png", "sha1": cid, "query": "q"}
    items["done"]["status"] = "rejected"
    cand.mkdir(parents=True, exist_ok=True)
    (cand / "index.json").write_text(json.dumps(items))
    make_img(root / "frames/vid1/f001.jpg", (60, 30, 200))
    return root


def test_cli_rank_exemplars_ranks_vetoes_skips_and_applies_nothing(tmp_path, monkeypatch, capsys):
    root = _repo(tmp_path)
    monkeypatch.chdir(root)
    monkeypatch.setattr(cli, "_embedder", lambda paths: FakeEmbedder())
    before = (root / "media/candidates/index.json").read_text()
    code = cli.main(
        [
            "rank-exemplars",
            "--extra-dir",
            "frames",
            "--dup-cosine",
            "0.9999",
            "--out",
            "out/rank.json",
            "--json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    res = json.loads((root / "out/rank.json").read_text())
    ranked = [r["id"] for r in res["ranked"]]
    assert set(res["exemplars"]) == {"k1", "k2"}
    assert ranked.index("close") < ranked.index("far")
    assert "extra:frames/vid1/f001.jpg" in ranked
    assert {r["id"]: r["reject_reason"] for r in res["vetoed"]} == {"junk": "junk_clipart"}
    assert res["skipped_missing"] == ["gone"]
    assert "done" not in ranked + [r["id"] for r in res["vetoed"]]  # decided: never re-shown
    assert (root / "media/candidates/index.json").read_text() == before  # ranking never decides
    assert (root / "frames/emb_cache.npz").exists()


def test_cli_rank_exemplars_pool_and_exclude(tmp_path, monkeypatch, capsys):
    root = _repo(tmp_path)
    monkeypatch.chdir(root)
    monkeypatch.setattr(cli, "_embedder", lambda paths: FakeEmbedder())
    (root / "pool.json").write_text(json.dumps({"1": "close", "2": "far", "3": "junk", "4": "done"}))
    (root / "excl.json").write_text(json.dumps(["far"]))
    assert (
        cli.main(
            [
                "rank-exemplars",
                "--pool",
                "pool.json",
                "--exclude",
                "excl.json",
                "--dup-cosine",
                "0.9999",
                "--out",
                "r.json",
            ]
        )
        == 0
    )
    res = json.loads((root / "r.json").read_text())
    assert [r["id"] for r in res["ranked"]] == ["close"]
    assert res["counts"]["excluded"] == 1
    assert res["counts"]["already_decided"] == 1  # a decided id in --pool is still never re-shown


def test_cli_rank_exemplars_without_exemplars_is_exit_2(tmp_path, monkeypatch, capsys):
    root = _repo(tmp_path)
    monkeypatch.chdir(root)
    monkeypatch.setattr(cli, "_embedder", lambda paths: FakeEmbedder())
    assert cli.main(["rank-exemplars", "--tag", "boy_racer", "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["ok"] is False

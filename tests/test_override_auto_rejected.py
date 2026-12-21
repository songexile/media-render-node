"""review --apply --override-auto-rejected: manual decisions may replace auto_rejected, nothing else."""

import io
import json
from argparse import Namespace

import numpy as np
import pytest
from PIL import Image

from music_slideshow.discover import fetch as F
from music_slideshow.discover import queries as Q
from music_slideshow.discover import score as S
from music_slideshow.library import review as RV
from music_slideshow.library.index import Library

STATUSES = {
    "a1": "auto_rejected",
    "a2": "auto_rejected",
    "k1": "kept",
    "r1": "rejected",
    "p1": None,
    "o1": "something_else",
}


def _jpg(seed: int) -> bytes:
    a = np.random.default_rng(seed).integers(0, 255, (64, 48, 3)).astype(np.uint8)
    b = io.BytesIO()
    Image.fromarray(a).save(b, "JPEG")
    return b.getvalue()


def _setup(tmp_path):
    folder = tmp_path / "media/candidates"
    folder.mkdir(parents=True)
    store = F.CandidateStore(folder)
    for i, (cid, st) in enumerate(STATUSES.items()):
        (folder / f"{cid}.jpg").write_bytes(_jpg(i))
        c = {
            "id": cid,
            "file": f"{cid}.jpg",
            "sha1": f"sha{cid}",
            "query": f"q {cid}",
            "source_url": f"https://img.test/{cid}.jpg",
            "page_title": "t",
            "page_url": "",
            "theme_hint": "gym_aesthetic",
        }
        if st:
            c["status"] = st
        store.items[cid] = c
    store.save()
    scores = [
        S.Scored(cid, 0.5, {"gym_aesthetic": 1.0}, ["gym_aesthetic"], "nsfw" if st else None)
        for cid, st in STATUSES.items()
    ]
    lib = Library(tmp_path / "library")
    stats = Q.QueryStats(tmp_path / "library/query_stats.json")
    return store, scores, lib, stats


def _all(action="keep"):
    d = {"action": action}
    if action == "keep":
        d["tags"] = ["gym_aesthetic"]
    return {cid: dict(d) for cid in STATUSES}


def test_without_flag_auto_rejected_is_skipped(tmp_path):
    store, scores, lib, stats = _setup(tmp_path)
    dec = {"a1": {"action": "keep", "tags": ["gym_aesthetic"]}, "a2": {"action": "reject"}}
    res = RV.apply_decisions(dec, store, scores, lib, stats)
    assert res == {"kept": 0, "rejected": 0, "skipped": 2, "overridden": 0}
    store2 = F.CandidateStore(store.folder)
    assert store2.items["a1"]["status"] == "auto_rejected" and store2.items["a2"]["status"] == "auto_rejected"
    assert "status_was" not in store2.items["a1"]
    assert Library(lib.folder).images == {}


def test_flag_keeps_and_rejects_auto_rejected(tmp_path):
    store, scores, lib, stats = _setup(tmp_path)
    dec = {"a1": {"action": "keep", "tags": ["gym_aesthetic"]}, "a2": {"action": "reject"}}
    emb = {"a1": np.ones(4, np.float32) / 2}
    res = RV.apply_decisions(dec, store, scores, lib, stats, emb, override_auto_rejected=True)
    assert res == {"kept": 1, "rejected": 1, "skipped": 0, "overridden": 2}
    store2 = F.CandidateStore(store.folder)
    assert store2.items["a1"]["status"] == "kept" and store2.items["a1"]["status_was"] == "auto_rejected"
    assert store2.items["a2"]["status"] == "rejected"
    lib2 = Library(lib.folder)
    rec = lib2.images["a1"]
    assert rec["tags"] == ["gym_aesthetic"] and rec["label_source"] == "manual"
    assert (lib2.folder / rec["file"]).exists()
    _, ids = lib2.embeddings()
    assert list(ids) == ["a1"]
    assert any(r["id"] == "a2" and r["reason"] == "manual" and not r["auto"] for r in lib2.data["rejections"])
    # idempotent: a second run skips both (they are now kept / rejected)
    again = RV.apply_decisions(dec, store2, scores, lib2, stats, override_auto_rejected=True)
    assert again["skipped"] == 2 and again["overridden"] == 0


@pytest.mark.parametrize("action", ["keep", "reject"])
def test_flag_never_overwrites_kept_rejected_or_other_statuses(tmp_path, action):
    store, scores, lib, stats = _setup(tmp_path)
    res = RV.apply_decisions(_all(action), store, scores, lib, stats, override_auto_rejected=True)
    store2 = F.CandidateStore(store.folder)
    assert store2.items["k1"]["status"] == "kept"
    assert store2.items["r1"]["status"] == "rejected"
    assert store2.items["o1"]["status"] == "something_else"
    for cid in ("k1", "r1", "o1"):
        assert "status_was" not in store2.items[cid]
    want = "kept" if action == "keep" else "rejected"
    assert store2.items["a1"]["status"] == want and store2.items["a2"]["status"] == want
    assert store2.items["p1"]["status"] == want  # pending candidates behave as before
    assert res["overridden"] == 2 and res["skipped"] == 3
    assert res["kept" if action == "keep" else "rejected"] == 3


def test_model_auto_decisions_never_override(tmp_path):
    store, scores, lib, stats = _setup(tmp_path)
    dec = {"a1": {"action": "keep", "auto": True, "tags": ["gym_aesthetic"]}}
    res = RV.apply_decisions(dec, store, scores, lib, stats, override_auto_rejected=True)
    assert res["skipped"] == 1 and F.CandidateStore(store.folder).items["a1"]["status"] == "auto_rejected"


def test_cli_flag_requires_apply(tmp_path, monkeypatch):
    from music_slideshow import cli

    monkeypatch.chdir(tmp_path)
    args = Namespace(override_auto_rejected=True, apply=None, apply_numbers=None, eval=False, json=False)
    with pytest.raises(cli.CliError) as e:
        cli.cmd_review(args)
    assert e.value.code == "bad_args"


def test_cli_parser_has_flag():
    from music_slideshow import cli

    p = cli.build_parser()
    a = p.parse_args(["review", "--apply", "d.json", "--override-auto-rejected"])
    assert a.override_auto_rejected and a.apply == "d.json"
    assert not p.parse_args(["review", "--apply", "d.json"]).override_auto_rejected


def test_decisions_file_roundtrip(tmp_path):
    store, scores, lib, stats = _setup(tmp_path)
    f = tmp_path / "dec.json"
    f.write_text(json.dumps({"a1": {"action": "reject"}}))
    dec = json.loads(f.read_text())
    res = RV.apply_decisions(dec, store, scores, lib, stats, override_auto_rejected=True)
    assert res["rejected"] == 1

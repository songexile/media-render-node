"""Phone review flow: review-sheet / review-reply. Offline: map embedder, tmp repo, no SerpAPI, no network."""

from __future__ import annotations

import json
import os
import socket
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from music_slideshow import cli
from music_slideshow.discover import fetch as F
from music_slideshow.discover import score as S
from music_slideshow.library import exemplars as EX
from music_slideshow.library import review_flow as RF
from music_slideshow.library.index import Library

DIM = 64
THEME = "gym_aesthetic"


def _vec(junk: float = 0.0, keep: float = 0.6, own: int = 0, rej: float = 0.0) -> np.ndarray:
    """dim0 = junk/nudity text direction, dim1 = photo text direction, dim2 = 'like the keeps',
    dim3 = 'like the rejects', dims 4+ = one private dim per image (keeps them apart: no near-dups)."""
    v = np.zeros(DIM, np.float32)
    v[0], v[1], v[2], v[3] = junk, 0.5, keep, rej
    v[4 + own] = 0.6
    return v / np.linalg.norm(v)


class MapEmbedder:
    """Image embedding = VEC[file stem]; text 'JUNK...' -> dim0, anything else -> dim1."""

    def __init__(self, vecs: dict[str, np.ndarray]):
        self.vecs = vecs
        self.images: list[str] = []
        self.texts: list[str] = []

    def embed_images(self, paths):
        self.images += [Path(p).stem for p in paths]
        return np.stack([self.vecs[Path(p).stem] for p in paths]) if paths else np.zeros((0, DIM))

    def embed_texts(self, texts):
        self.texts += list(texts)
        out = np.zeros((len(texts), DIM), np.float32)
        for i, t in enumerate(texts):
            out[i, 0 if t.startswith("JUNK") else 1] = 1.0
        return out


CFG = {
    "nsfw_prob": 0.8,
    "near_duplicate_cosine": 0.95,
    "taste_prior": {"center": 0.5, "scale": 0.1},
    "triage": {"full_model_labels": 2},
    "zero_shot": {
        "nsfw": {"positive": ["JUNK a nude person"], "negative": ["PHOTO"]},
        "clipart": {"positive": ["JUNK clipart"], "negative": ["PHOTO"]},
    },
    "junk_reject_prob": {"clipart": 0.9},
    "theme_overrides": {
        THEME: {
            "nsfw_prob": 0.8,
            "zero_shot": {"nsfw": {"positive": ["JUNK explicit"], "negative": ["PHOTO shirtless gym"]}},
        }
    },
}

# pending backlog p00..p09 (p00 most like the keeps), one junk (vetoed), one missing, one unreadable;
# nsfw auto-rejects a1 (rescued) and a2 (really explicit, still vetoed); a3 auto-rejected for clipart (not
# re-checked); decided + other-theme items that must never appear
PENDING = [f"p{i:02d}" for i in range(10)]


def _make_repo(tmp_path: Path) -> tuple[Path, MapEmbedder]:
    root = tmp_path / "repo"
    (root / "config").mkdir(parents=True)
    (root / "config/scoring.yaml").write_text(yaml.safe_dump(CFG))
    (root / "config/themes.yaml").write_text(yaml.safe_dump({"themes": {THEME: {"prompts": ["PHOTO gym"]}}}))
    (root / "docs").mkdir()
    (root / "docs/picks_log.md").write_text("# picks_log.md\n")
    vecs: dict[str, np.ndarray] = {"ref": _vec(keep=0.9, own=59)}
    own = iter(range(58))
    lib = Library(root / "library")
    for k in ("k1", "k2", "k3"):
        vecs[k] = _vec(keep=0.9, own=next(own))
        src = tmp_path / "src" / f"{k}.png"
        _img(src)
        lib.add_image(src, k, [THEME], 0.5, {"query": "kept query"})
    lib.save()
    cand = root / "media/candidates"
    items: dict[str, dict] = {}
    scores: list[S.Scored] = []

    def add(cid, status=None, theme=THEME, reason=None, nsfw=0.1, file=True, vec=None, query=None):
        vecs[cid] = vec if vec is not None else _vec(own=next(own))
        if file is True:
            _img(cand / f"{cid}.png")
        elif file == "bad":
            (cand / f"{cid}.png").write_bytes(b"not an image")
        it = {
            "id": cid,
            "file": f"{cid}.png",
            "sha1": cid,
            "query": query or f"query for {cid} 2014",
            "theme_hint": theme,
            "source_url": f"https://img.test/{cid}.png",
            "page_title": "t",
            "page_url": "",
        }
        if status:
            it["status"] = status
        items[cid] = it
        scores.append(S.Scored(cid, 0.5, {theme: 1.0}, [theme], reason, {"nsfw": nsfw, "clipart": 0.0}))

    for i, cid in enumerate(PENDING):
        add(cid, vec=_vec(keep=0.95 - 0.05 * i, own=next(own)))
    add("pjunk", vec=_vec(junk=3.0, keep=0.95, own=next(own)), nsfw=0.99)
    add("pgone", file=False)
    add("pbad", file="bad")
    add("a1", status="auto_rejected", reason="nsfw", nsfw=0.97, vec=_vec(keep=0.93, own=next(own)))
    add("a2", status="auto_rejected", reason="nsfw", nsfw=0.99, vec=_vec(junk=3.0, keep=0.9, own=next(own)))
    add("a3", status="auto_rejected", reason="junk_clipart")
    add("kept1", status="kept", vec=_vec(keep=0.99, own=next(own)))
    add("rej1", status="rejected", vec=_vec(keep=0.5, rej=0.9, own=next(own)))
    add("rej_gone", status="rejected", file=False)
    add("other", theme="night_city", vec=_vec(keep=0.99, own=next(own)))
    lib.log_rejection("rej1", "manual", 0.5, "q", auto=False)
    lib.log_rejection("rej_gone", "manual", 0.5, "q", auto=False)
    lib.save()
    (cand / "index.json").write_text(json.dumps(items, indent=1))
    S.save_scores(cand / "scores.json", scores)
    _img(root / "references/ref.png")
    return root, MapEmbedder(vecs)


def _img(p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((40, 30, 3), (40, 40, 200), np.uint8)).save(p)


@pytest.fixture()
def repo(tmp_path, monkeypatch):
    root, emb = _make_repo(tmp_path)
    monkeypatch.chdir(root)
    monkeypatch.setattr(cli, "_embedder", lambda paths: emb)
    stage = tmp_path / "stage"
    return root, emb, stage


def _sheet(capsys, stage, *extra) -> tuple[int, dict]:
    code = cli.main(["review-sheet", "--theme", THEME, "--stage-dir", str(stage), "--json", *extra])
    out = capsys.readouterr().out
    return code, json.loads(out)


def _reply(capsys, *extra) -> tuple[int, dict]:
    code = cli.main(["review-reply", "--json", *extra])
    return code, json.loads(capsys.readouterr().out)


def _snapshot(root: Path) -> dict[str, bytes]:
    files = [
        "media/candidates/index.json",
        "library/index.json",
        "docs/picks_log.md",
        "out/review_flow/state.json",
    ]
    return {f: (root / f).read_bytes() for f in files if (root / f).exists()}


# -- review-sheet ---------------------------------------------------------------------------------------


def test_sheet_pool_ranking_files_state_and_staging(repo, capsys):
    root, emb, stage = repo
    code, p = _sheet(capsys, stage, "--n", "8")
    assert code == 0 and p["ok"] is True and p["reused"] is False
    sid = p["sheet_id"]
    assert sid.startswith(f"{THEME}-") and len(sid) == len(THEME) + 1 + 13
    pool = p["pool"]
    assert pool["pending"] == 13 and pool["nsfw_rechecks"] == 2  # 10 + junk + gone + bad; a1 + a2
    assert pool["missing_skipped"] == 2  # pgone (no file) + pbad (unreadable)
    assert pool["vetoed"] == 2  # pjunk + a2 fail the theme's own nudity check
    assert pool["ranked"] == 11  # 10 pending + rescued a1
    sdir = root / "out/review_flow" / sid
    order = json.loads((sdir / "review_order.json").read_text())
    meta = json.loads((sdir / "review_order_meta.json").read_text())
    assert list(order) == [str(i) for i in range(1, 9)] and p["count"] == 8
    shown = list(order.values())
    assert shown[:2] == ["p00", "a1"]  # most like the keeps first; a1 is the nsfw rescue
    assert meta["2"]["rescued"] is True and p["rescues"] == 1
    assert {"score", "nearest_keep", "query", "rescued", "reject_sim"} <= set(meta["1"])
    assert meta["1"]["nearest_keep"] in ("k1", "k2", "k3")
    for bad in ("pjunk", "pgone", "pbad", "a2", "a3", "kept1", "rej1", "other", "k1"):
        assert bad not in shown
    with Image.open(sdir / "sheet.jpg") as im:
        assert im.size == (5 * (384 + 8) + 8, 90 + 2 * (384 + 8) + 8)  # 5 columns, 2 rows for 8
    staged = Path(p["media_path"])
    assert staged.is_absolute() and staged == (stage / f"review_{sid}.jpg").resolve()
    assert staged.read_bytes() == (sdir / "sheet.jpg").read_bytes()
    st = json.loads((root / "out/review_flow/state.json").read_text())
    assert st["sheets"][0]["id"] == sid and st["sheets"][0]["status"] == "open"
    assert st["sheets"][0]["ids"] == shown and st["sheets"][0]["created"].endswith("Z")
    assert "keep 1,2,3" in p["caption"] and "drop 14 25" in p["caption"] and sid in p["caption"]
    # nothing decided: the candidate index is untouched apart from nothing at all
    items = json.loads((root / "media/candidates/index.json").read_text())
    assert items["a1"]["status"] == "auto_rejected" and "status" not in items["p00"]


def test_next_returns_the_open_sheet_without_ranking_again(repo, capsys, monkeypatch):
    root, emb, stage = repo
    _, first = _sheet(capsys, stage, "--n", "5")
    staged = Path(first["media_path"])
    staged.unlink()  # e.g. the gateway's 24 h cache cleanup removed it
    monkeypatch.setattr(EX, "rank_by_exemplars", lambda *a, **k: pytest.fail("ranked again"))
    monkeypatch.setattr(cli, "_embedder", lambda paths: pytest.fail("CLIP loaded"))
    code, again = _sheet(capsys, stage, "--next")
    assert code == 0 and again["reused"] is True and again["sheet_id"] == first["sheet_id"]
    assert again["media_path"] == first["media_path"] and staged.exists()  # staged again


def test_fresh_never_reshows_and_reshow_needs_fresh(repo, capsys):
    root, emb, stage = repo
    _, a = _sheet(capsys, stage, "--n", "5")
    code, b = _sheet(capsys, stage, "--fresh", "--n", "5")
    assert code == 0 and b["sheet_id"] != a["sheet_id"]
    flow = root / "out/review_flow"
    ids = [json.loads((flow / s["sheet_id"] / "review_order.json").read_text()) for s in (a, b)]
    assert not set(ids[0].values()) & set(ids[1].values())
    assert b["pool"]["already_shown"] == 5
    code, c = _sheet(capsys, stage, "--fresh", "--n", "5")
    assert code == 0 and c["count"] == 1  # 11 rankable, 10 already shown: only one is left


def test_fresh_reshow_and_empty_pool(repo, capsys):
    root, emb, stage = repo
    code, e = _sheet(capsys, stage, "--reshow")
    assert code == 2 and e["error"]["code"] == "bad_args"
    _, a = _sheet(capsys, stage, "--n", "11")
    assert a["count"] == 11
    code, e = _sheet(capsys, stage, "--fresh")
    assert code == 1 and e["error"]["code"] == "empty_pool"
    code, r = _sheet(capsys, stage, "--fresh", "--reshow", "--n", "3")
    assert code == 0 and r["count"] == 3  # ids of the unanswered sheet may come back with --reshow


def test_reject_weight_zero_and_default_overlap(repo, capsys):
    root, emb, stage = repo
    code, p = _sheet(capsys, stage, "--n", "4", "--reject-weight", "0")
    assert code == 0 and p["reject_weight"] == 0 and p["w0_overlap"] == 4
    assert p["rejects"] == 1  # rej1; rej_gone has no file and no cached embedding


def test_lock_refuses_while_another_clip_job_runs(repo, capsys):
    root, emb, stage = repo
    with RF.clip_lock(root / "out", "test job"):
        code, p = _sheet(capsys, stage)
        assert code == 1 and p["error"]["code"] == "busy"
        code, r = _reply(capsys, "--drop", "1", "--dry-run")
        assert code == 1 and r["error"]["code"] == "busy"
        assert cli.main(["rank-exemplars", "--json"]) == 1
        capsys.readouterr()
    code, p = _sheet(capsys, stage)
    assert code == 0


def test_embeddings_and_prompts_come_from_caches_the_second_time(repo, capsys, monkeypatch):
    root, emb, stage = repo
    _sheet(capsys, stage, "--n", "3")
    assert emb.images and emb.texts
    emb.images.clear()
    emb.texts.clear()
    monkeypatch.setattr(cli, "_embedder", lambda paths: pytest.fail("CLIP loaded although all is cached"))
    code, p = _sheet(capsys, stage, "--fresh", "--n", "3")
    assert code == 0 and not emb.images and not emb.texts
    assert (root / "out/review_flow/embed_cache.npz").exists()
    cached = EX.load_npz_cache(root / "media/candidates/emb_cache.npz")
    assert {"p00", "a1"} <= set(cached)


class _Boom(AssertionError):
    pass


@pytest.fixture()
def no_network(monkeypatch):
    """Any search client, HTTP call, socket connect or SERPAPI_KEY read fails the test."""

    def boom(*a, **k):
        raise _Boom("network / search client touched")

    monkeypatch.setattr(F, "SerpApiClient", boom)
    monkeypatch.setattr(F, "make_client", boom)
    monkeypatch.setattr(F, "http_get", boom)
    import requests

    monkeypatch.setattr(requests, "get", boom)
    monkeypatch.setattr(requests.Session, "request", boom)
    monkeypatch.setattr(socket.socket, "connect", boom)
    monkeypatch.setattr(socket, "create_connection", boom)
    import dotenv

    monkeypatch.setattr(dotenv, "load_dotenv", boom)

    class GuardEnv(dict):
        def __getitem__(self, k):
            if "SERPAPI" in str(k).upper():
                raise _Boom(f"read {k}")
            return super().__getitem__(k)

        def get(self, k, default=None):
            if "SERPAPI" in str(k).upper():
                raise _Boom(f"read {k}")
            return super().get(k, default)

        def __contains__(self, k):
            if "SERPAPI" in str(k).upper():
                raise _Boom(f"read {k}")
            return super().__contains__(k)

    env = GuardEnv(os.environ)
    env["SERPAPI_KEY"] = "must-never-be-read"
    monkeypatch.setattr(os, "environ", env)
    monkeypatch.setattr(os, "getenv", lambda k, d=None: env.get(k, d))


def test_review_sheet_and_reply_never_touch_the_network_or_search_client(repo, capsys, no_network):
    root, emb, stage = repo
    code, p = _sheet(capsys, stage, "--n", "4")
    assert code == 0, p
    code, r = _reply(capsys, "--drop", "2", "--dry-run")
    assert code == 0, r
    code, r = _reply(capsys, "--drop", "2")
    assert code == 0 and r["applied"] is True, r
    src = Path(RF.__file__).read_text()
    banned = ("SerpApiClient", "make_client", "SERPAPI", "dotenv", "http_get", "requests", "fetch_candidates")
    for word in banned:
        assert word not in src


# -- review-reply ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text,want",
    [
        ("14 25", [14, 25]),
        ("#14, #25", [14, 25]),
        ("3-6 and 9", [3, 4, 5, 6, 9]),
        ("1 - 3, 2", [1, 2, 3]),
        ("6-3", [3, 4, 5, 6]),
        ("none", None),
        (" None ", None),
    ],
)
def test_parse_list(text, want):
    assert RF.parse_list(text) == want


@pytest.mark.parametrize("text", ["", "abc", "1,x", "keep 3", "all"])
def test_parse_list_rejects_garbage(text):
    with pytest.raises(RF.FlowError):
        RF.parse_list(text)


def _open_sheet(capsys, stage, n=5) -> dict:
    code, p = _sheet(capsys, stage, "--n", str(n))
    assert code == 0
    return p


def test_drop_keeps_the_rest_overrides_auto_rejected_and_logs(repo, capsys):
    root, emb, stage = repo
    p = _open_sheet(capsys, stage)
    sid = p["sheet_id"]
    order = json.loads((root / f"out/review_flow/{sid}/review_order.json").read_text())
    assert order["2"] == "a1"
    code, r = _reply(capsys, "--drop", "#4 and 5")
    assert code == 0 and r["applied"] is True
    assert r["keep"] == [1, 2, 3] and r["reject"] == [4, 5]
    assert r["result"] == {"kept": 3, "rejected": 2, "skipped": 0, "overridden": 1}
    assert r["keeps_before"] == 3 and r["keeps_after"] == 6
    items = json.loads((root / "media/candidates/index.json").read_text())
    assert items["a1"]["status"] == "kept" and items["a1"]["status_was"] == "auto_rejected"
    assert items[order["4"]]["status"] == "rejected" and items[order["1"]]["status"] == "kept"
    lib = Library(root / "library")
    assert lib.images["a1"]["tags"] == [THEME] and lib.images["a1"]["label_source"] == "manual"
    rejs = lib.data["rejections"]
    assert any(x["id"] == order["5"] and x["reason"] == "manual" and not x["auto"] for x in rejs)
    assert "a1" in lib.embeddings()[1]
    assert (root / "library/taste_model.npz").exists()
    st = json.loads((root / "out/review_flow/state.json").read_text())
    assert st["sheets"][0]["status"] == "answered" and st["sheets"][0]["kept"] == 3
    sdir = root / f"out/review_flow/{sid}"
    assert json.loads((sdir / "decisions.json").read_text())["a1"] == {"action": "keep", "tags": [THEME]}
    assert json.loads((sdir / "result.json").read_text())["hit_rate"] == "3/5"
    log = (root / "docs/picks_log.md").read_text()
    assert f"## Review flow {sid} {THEME}" in log and "Hit rate: 3/5" in log and "keeps: 3 -> 6" in log
    assert f"#4 `{order['4']}`" in log and '--drop "#4 and 5"' in log
    assert "kept 3, rejected 2" in r["summary"] and "3 -> 6" in r["summary"]


@pytest.mark.parametrize(
    "flag,value,kept,rejected",
    [
        ("--keep", "1-2", [1, 2], [3, 4, 5]),
        ("--keep", "none", [], [1, 2, 3, 4, 5]),
        ("--drop", "none", [1, 2, 3, 4, 5], []),
        ("--keep", "1, 3-5", [1, 3, 4, 5], [2]),
    ],
)
def test_keep_and_none_forms(repo, capsys, flag, value, kept, rejected):
    root, emb, stage = repo
    _open_sheet(capsys, stage)
    code, r = _reply(capsys, "--sheet", "latest", flag, value)
    assert code == 0 and r["keep"] == kept and r["reject"] == rejected
    assert r["result"]["kept"] == len(kept) and r["result"]["rejected"] == len(rejected)


def test_bad_numbers_apply_nothing(repo, capsys):
    root, emb, stage = repo
    _open_sheet(capsys, stage)
    before = _snapshot(root)
    for args in (["--drop", "4 99"], ["--keep", "0"], ["--drop", "four"]):
        code, r = _reply(capsys, *args)
        assert code == 2 and r["error"]["code"] == "bad_numbers"
    assert "Nothing was applied" in r["error"]["message"] or "cannot read" in r["error"]["message"]
    assert _snapshot(root) == before


def test_double_apply_is_refused(repo, capsys):
    root, emb, stage = repo
    p = _open_sheet(capsys, stage)
    assert _reply(capsys, "--drop", "none")[0] == 0
    after_first = _snapshot(root)
    code, r = _reply(capsys, "--sheet", p["sheet_id"], "--drop", "none")
    assert code == 2 and r["error"]["code"] == "already_answered"
    code, r = _reply(capsys, "--drop", "none")  # latest: no open sheet any more
    assert code == 2 and r["error"]["code"] == "no_open_sheet"
    assert _snapshot(root) == after_first
    assert (root / "docs/picks_log.md").read_text().count("## Review flow") == 1


def test_dry_run_changes_nothing(repo, capsys):
    root, emb, stage = repo
    _open_sheet(capsys, stage)
    before = _snapshot(root)
    lib_files = sorted(p.name for p in (root / "library").rglob("*"))
    code, r = _reply(capsys, "--drop", "1 3", "--dry-run")
    assert code == 0 and r["dry_run"] is True and r["applied"] is False
    assert r["reject"] == [1, 3] and r["keep"] == [2, 4, 5] and r["overrides_auto_rejected"] == 1
    assert _snapshot(root) == before
    assert sorted(p.name for p in (root / "library").rglob("*")) == lib_files


def test_unknown_sheet_and_both_flags(repo, capsys):
    root, emb, stage = repo
    _open_sheet(capsys, stage)
    code, r = _reply(capsys, "--sheet", "gym_aesthetic-19990101-0000", "--drop", "1")
    assert code == 2 and r["error"]["code"] == "unknown_sheet"
    code, r = _reply(capsys, "--drop", "1", "--keep", "2")
    assert code == 2 and r["ok"] is False


def test_latest_is_the_newest_open_sheet(repo, capsys):
    root, emb, stage = repo
    _sheet(capsys, stage, "--n", "3")
    _, b = _sheet(capsys, stage, "--fresh", "--n", "3")
    code, r = _reply(capsys, "--keep", "1", "--dry-run")
    assert code == 0 and r["sheet_id"] == b["sheet_id"]


def test_default_stage_dir_follows_hermes_layout(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "nohome"))
    assert RF.default_stage_dir() is None
    home = tmp_path / "h"
    (home / "image_cache").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    assert RF.default_stage_dir() == home / "cache" / "images"  # empty legacy dir does not count
    (home / "image_cache" / "x.jpg").write_bytes(b"x")
    assert RF.default_stage_dir() == home / "image_cache"

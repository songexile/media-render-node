import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from fakes import GOOD, JUNK, FakeEmbedder
from PIL import Image

from music_slideshow import cli
from music_slideshow.discover import fetch as F
from music_slideshow.discover import score as S
from music_slideshow.library import contact as CT
from music_slideshow.library import triage as TR
from music_slideshow.library.embcache import EmbCache
from music_slideshow.library.index import Library
from music_slideshow.library.taste import TasteModel, gather_labels, model_weight, prior_prob

REPO = Path(__file__).resolve().parents[1]
THEMES = ["night_city", "boy_racer"]
MID = (100, 140, 60)  # reference similarity ~0.73: neither a confident keep nor reject

CFG = {
    "taste_prior": {"center": 0.7, "scale": 0.1},
    "triage": {
        "keep_min": 0.85,
        "reject_max": 0.10,
        "junk_block": 0.5,
        "full_model_labels": 2,
        "per_sheet": 4,
    },
    "zero_shot": {"clipart": {"positive": ["JUNK clipart"], "negative": ["PHOTO"]}},
    "junk_reject_prob": {"clipart": 0.9},
}


def make_img(p: Path, color, size=(80, 60)):
    p.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((size[1], size[0], 3), color, np.uint8)
    arr[:, : size[0] // 2] = np.clip(np.array(color) + 9, 0, 255)  # break symmetry, still same hue
    Image.fromarray(arr).save(p)
    return p


def make_repo(tmp_path):
    root = tmp_path / "repo"
    (root / "config").mkdir(parents=True)
    (root / "config/scoring.yaml").write_text(yaml.safe_dump(CFG))
    (root / "config/themes.yaml").write_text(
        yaml.safe_dump({"themes": {t: {"prompts": ["PHOTO " + t]} for t in THEMES}})
    )
    make_img(root / "references/ref_blue.png", GOOD)
    cand = root / "media/candidates"
    spec = {
        "b1": GOOD,
        "b2": (40, 40, 200),
        "b3": (20, 20, 235),
        "r1": JUNK,
        "r2": (230, 20, 20),
        "p1": MID,
    }
    items, scores = {}, []
    for cid, col in spec.items():
        make_img(cand / f"{cid}.png", col)
        items[cid] = {
            "id": cid,
            "file": f"{cid}.png",
            "sha1": cid,
            "query": "q1",
            "source_url": f"https://x/{cid}.png",
            "page_title": "t",
            "page_url": "",
            "width": 80,
            "height": 60,
        }
        scores.append(S.Scored(cid, 0.5, {t: 0.5 for t in THEMES}, ["night_city"]))
    cand.mkdir(parents=True, exist_ok=True)
    (cand / "index.json").write_text(json.dumps(items))
    S.save_scores(cand / "scores.json", scores)
    return root


@pytest.fixture()
def repo(tmp_path, monkeypatch):
    root = make_repo(tmp_path)
    monkeypatch.chdir(root)
    monkeypatch.setattr(cli, "_embedder", lambda paths: FakeEmbedder())
    return root


def test_taste_model_learns_and_roundtrips(tmp_path):
    rng = np.random.default_rng(0)
    pos = rng.normal(size=(20, 16)) * 0.1 + np.eye(16)[0]
    neg = rng.normal(size=(6, 16)) * 0.1 + np.eye(16)[1]
    X = np.vstack([pos, neg])
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    y = np.array([1] * 20 + [0] * 6)
    m = TasteModel.fit(X, y)
    p = m.prob(X)
    assert p[:20].min() > 0.5 > p[20:].max() and (m.n_pos, m.n_neg) == (20, 6)
    m.save(tmp_path / "m.npz")
    m2 = TasteModel.load(tmp_path / "m.npz")
    assert m2 is not None and np.allclose(m2.prob(X), p)
    assert TasteModel.load(tmp_path / "none.npz") is None


def test_prior_and_model_weight_grow_with_labels():
    assert prior_prob(np.array([0.2, 0.5]), CFG).tolist()[0] < 0.5 < prior_prob(np.array([0.5]), CFG)[0] + 1
    assert model_weight(None, CFG) == 0.0
    small = TasteModel(np.zeros(2), 0.0, np.zeros(2), 1, 5)
    big = TasteModel(np.zeros(2), 0.0, np.zeros(2), 9, 9)
    assert model_weight(small, CFG) == 0.5 and model_weight(big, CFG) == 1.0


def test_labels_ignore_synthetic_and_auto(tmp_path):
    lib = Library(tmp_path / "lib")
    src = {"query": "q"}
    for cid, col, kw in [
        ("keep1", GOOD, {}),
        ("auto1", GOOD, {"label_source": "auto"}),
        ("syn1", GOOD, {}),
    ]:
        lib.add_image(
            make_img(tmp_path / f"{cid}.png", col),
            cid,
            ["night_city"],
            0.5,
            src if cid != "syn1" else {},
            **kw,
        )
    lib.migrate()
    cand = tmp_path / "cand"
    items = {}
    for cid in ("man_rej", "auto_rej"):
        make_img(cand / f"{cid}.png", JUNK)
        items[cid] = {"file": f"{cid}.png"}
    lib.log_rejection("man_rej", "manual", 0.1, "q", auto=False)
    lib.log_rejection("auto_rej", "auto_junk_clipart", 0.1, "q", auto=True)
    lab = gather_labels(lib, cand, items, EmbCache(tmp_path / "c.npz"), FakeEmbedder())
    assert sorted(lab.ids) == ["keep1", "man_rej"] and lab.y.tolist() == [1, 0]


def test_buckets():
    emb_good = FakeEmbedder().embed_images([])  # empty shapes are handled
    assert TR.triage_embeddings([], emb_good, None, None, CFG) == []  # type: ignore[arg-type]
    assert TR.bucket_for(0.95, {"clipart": 0.1}, CFG)[0] == TR.AUTO_KEEP
    assert TR.bucket_for(0.95, {"clipart": 0.6}, CFG) == (
        TR.ASK_USER,
        "flag_clipart",
    )  # blocked, not rejected
    assert TR.bucket_for(0.4, {"clipart": 0.95}, CFG) == (TR.AUTO_REJECT, "junk_clipart")
    # detector fires but the image looks like the user's taste: do not reject on one signal, ask
    assert TR.bucket_for(0.95, {"clipart": 0.95}, CFG) == (TR.ASK_USER, "flag_clipart")
    assert TR.bucket_for(0.05, {}, CFG) == (TR.AUTO_REJECT, "low_taste")
    assert TR.bucket_for(0.5, {}, CFG) == (TR.ASK_USER, "uncertain")


def test_review_defaults_to_suggest_only_and_sheet(repo, capsys):
    assert cli.main(["review", "--sheet"]) == 0
    out = capsys.readouterr().out
    assert "suggest only" in out and "triage of 6 pending" in out
    store = F.CandidateStore(repo / "media/candidates")
    assert all(not c.get("status") for c in store.items.values())  # nothing applied
    assert not (repo / "library/index.json").exists()
    order = json.loads((repo / "media/review/review_order.json").read_text())
    assert sorted(order, key=int) == [str(i) for i in range(1, 7)]
    assert set(order.values()) == set(store.items)
    assert order["6"] in ("r1", "r2")  # best first: junk goes last
    sheets = sorted((repo / "media/review").glob("sheet_*.jpg"))
    assert len(sheets) == 2  # per_sheet=4 in this config
    assert Image.open(sheets[0]).size == (1600, 870)


def test_auto_applies_confident_buckets_but_never_trains_on_them(repo, capsys):
    assert cli.main(["review", "--auto", "--sheet"]) == 0
    store = F.CandidateStore(repo / "media/candidates")
    st = {i: c.get("status") for i, c in store.items.items()}
    assert st == {"b1": "kept", "b2": "kept", "b3": "kept", "r1": "rejected", "r2": "rejected", "p1": None}
    lib = Library(repo / "library")
    assert {r["label_source"] for r in lib.images.values()} == {"auto"}
    assert all(r["auto"] and r["reason"].startswith("auto_") for r in lib.data["rejections"])
    assert not (repo / "library/taste_model.npz").exists()  # auto decisions are not labels
    order = json.loads((repo / "media/review/review_order.json").read_text())
    assert list(order.values()) == ["p1"]  # only the uncertain one is left to ask
    q = (
        json.loads((repo / "library/query_stats.json").read_text())
        if (repo / "library/query_stats.json").exists()
        else {}
    )
    assert not q.get("q1", {}).get("kept")  # query learning ignores model guesses


def test_apply_numbers_applies_retrains_and_validates(repo, capsys):
    assert cli.main(["review", "--sheet"]) == 0
    order = json.loads((repo / "media/review/review_order.json").read_text())
    num = {v: k for k, v in order.items()}
    bad = cli.main(["review", "--apply-numbers", "keep 99"])
    assert bad == 2 and not (repo / "library/index.json").exists()
    text = f"keep 1-3, {num['p1']}; reject {num['r1']},{num['r2']}; {num['p1']}=boy_racer+night_city"
    assert cli.main(["review", "--apply-numbers", text]) == 0
    lib = Library(repo / "library")
    assert set(lib.images) == {"b1", "b2", "b3", "p1"}
    assert (
        lib.images["p1"]["tags"] == ["boy_racer", "night_city"]
        and lib.images["p1"]["label_source"] == "manual"
    )
    assert sum(not r["auto"] for r in lib.data["rejections"]) == 2
    m = TasteModel.load(repo / "library/taste_model.npz")
    assert m is not None and (m.n_pos, m.n_neg) == (4, 2)
    assert "retrained on 4 keeps / 2 rejects" in capsys.readouterr().out
    # idempotent: applying again changes nothing
    assert cli.main(["review", "--apply-numbers", text]) == 0
    assert len(Library(repo / "library").images) == 4


def test_apply_numbers_without_sheet_fails(repo, capsys):
    assert cli.main(["review", "--apply-numbers", "keep 1"]) == 2
    assert "review --sheet" in capsys.readouterr().err


# -- parser
@pytest.mark.parametrize(
    "text,expect",
    [
        ("keep all except 21, 39", {n: "keep" for n in range(1, 41) if n not in (21, 39)}),
        ("keep 1-12,15", {n: "keep" for n in [*range(1, 13), 15]}),
        ("reject 3,7", {3: "reject", 7: "reject"}),
        ("KEEP all except 2; reject 2", {**{n: "keep" for n in range(1, 41) if n != 2}, 2: "reject"}),
        ("keep 1-3\nreject 5", {1: "keep", 2: "keep", 3: "keep", 5: "reject"}),
        ("reject all except 1-38", {39: "reject", 40: "reject"}),
        ("keep 12-10", {10: "keep", 11: "keep", 12: "keep"}),
        ("keep 3 except 5", {3: "keep"}),
        ("keep 1-6 except 5", {n: "keep" for n in (1, 2, 3, 4, 6)}),
        ("keep 1-3, 8 except 2, 8", {1: "keep", 3: "keep"}),
        (
            "reject 4-6 except 5; keep all except 1-6",
            {4: "reject", 6: "reject", **{n: "keep" for n in range(7, 41)}},
        ),
    ],
)
def test_parse_numbers(text, expect):
    got = CT.parse_numbers(text, 40, THEMES)
    assert {n: d["action"] for n, d in got.items()} == expect


def test_parse_retag_and_errors():
    got = CT.parse_numbers("keep 1-6, 5=boy racer; 6=night-city+boy_racer", 40, THEMES)
    assert got[5]["tags"] == ["boy_racer"] and got[6]["tags"] == ["night_city", "boy_racer"]
    for bad in [
        "keep 41",
        "keep 0",
        "keep 1; reject 1",
        "1-3",
        "keep abc",
        "keep 1, 9=boy_racer",
        "keep 1, 1=mars",
    ]:
        with pytest.raises(CT.NumberSyntaxError):
            CT.parse_numbers(bad, 40, THEMES)


def test_contact_sheet_layout(tmp_path):
    items = [
        TR.TriageItem(f"i{k}", TR.ASK_USER, 0.5, 0.5, None, "uncertain", ["cold_east"]) for k in range(13)
    ]
    for it in items:
        make_img(tmp_path / f"{it.id}.png", GOOD)
    files, order = CT.write_contact_sheets(items, lambda i: tmp_path / f"{i}.png", tmp_path / "out")
    assert len(files) == 2 and order["13"] == "i12" and (tmp_path / "out/review_order.json").exists()
    assert Image.open(files[0]).size == (1600, 870)
    # a rerun with fewer items removes stale sheets
    files, _ = CT.write_contact_sheets(items[:3], lambda i: tmp_path / f"{i}.png", tmp_path / "out")
    assert len(list((tmp_path / "out").glob("sheet_*.jpg"))) == 1


def test_scorer_helper_methods_match_score(tmp_path):
    p = make_img(tmp_path / "j.png", JUNK)
    sc = S.Scorer(FakeEmbedder(), {t: {"prompts": ["PHOTO " + t]} for t in THEMES}, CFG, [], tmp_path)
    emb = FakeEmbedder().embed_images([p])
    s = sc.score(["j"], [p])[0]
    assert abs(sc.flags_of(emb)["clipart"][0] - s.flags["clipart"]) < 1e-6
    assert sc.suggest(sc.theme_probs(emb)[0]) == s.suggested


def test_review_eval_reports_loo_and_orphan_sheets(repo, capsys):
    assert cli.main(["review", "--sheet"]) == 0
    order = json.loads((repo / "media/review/review_order.json").read_text())
    num = {v: k for k, v in order.items()}
    text = f"keep {num['b1']}, {num['b2']}, {num['b3']}; reject {num['r1']}, {num['r2']}"
    assert cli.main(["review", "--apply-numbers", text]) == 0
    for k, col in enumerate([GOOD, JUNK, MID]):
        make_img(repo / "media/orphaned_live_run" / f"o{k}.png", col)
    capsys.readouterr()
    assert cli.main(["review", "--eval"]) == 0
    loo = json.loads((repo / "out/review_eval/loo.json").read_text())
    assert (loo["n_keeps"], loo["n_rejects"]) == (3, 2) and "tiny dataset" in loo["caveat"]
    assert loo["auc"]["blend_loo"] is not None
    assert sum(v["keeps"] + v["rejects"] for v in loo["buckets_of_labeled"].values()) == 5
    summ = json.loads((repo / "out/review_eval/summary.json").read_text())
    assert summ["n"] == 3 and sum(summ["buckets"].values()) == 3
    assert list((repo / "out/review_eval").glob("*/sheet_01.jpg"))


def test_assign_numbers_stable_across_runs(tmp_path):
    f = tmp_path / "nums.json"
    first = CT.assign_numbers(["a", "b", "c"], f)
    assert first == {"a": 1, "b": 2, "c": 3}
    # b was decided, d is new, order changed: a and c keep numbers, d gets a never-used number
    second = CT.assign_numbers(["d", "c", "a"], f)
    assert second == {"d": 4, "c": 3, "a": 1}
    # numbers are never reused even after an id left the map
    assert CT.assign_numbers(["e", "a"], f) == {"e": 5, "a": 1}


def test_numbers_all_only_covers_shown_numbers():
    order = {"1": "a", "3": "c", "4": "d"}  # 2 was decided meanwhile
    dec, notes = CT.numbers_to_decisions("keep all except 3", order, THEMES)
    assert dec == {"a": {"action": "keep"}, "d": {"action": "keep"}}
    assert notes == ["1 of 3 numbers left undecided"]


def test_sort_uncertain_puts_borderline_ask_user_first():
    mk = lambda i, b, p: TR.TriageItem(i, b, p, p, None, "x", [])  # noqa: E731
    items = [mk("hi", TR.AUTO_KEEP, 0.95), mk("far", TR.ASK_USER, 0.8), mk("mid", TR.ASK_USER, 0.52)]
    assert [t.id for t in TR.sort_uncertain(items)] == ["mid", "far", "hi"]


TASTE_CFG = {
    **CFG,
    "taste_signals": {"people_boost": 0.1, "device_only_penalty": 0.1, "empty_skyline_penalty": 0.1},
}


def test_taste_nudge_signs_and_off_switch():
    assert TR.taste_nudge({"people": 1.0}, TASTE_CFG) == pytest.approx(0.1)
    assert TR.taste_nudge({"device_only": 1.0, "empty_skyline": 0.5}, TASTE_CFG) == pytest.approx(-0.15)
    assert TR.taste_nudge({"people": 1.0}, CFG) == 0.0  # no taste_signals config => no effect


def test_taste_only_moves_between_keep_and_ask_never_reject():
    # people boost lifts a 0.80 image over keep_min; the penalty drops a 0.88 one to ask_user
    assert TR.bucket_for(0.80 + 0.1, {}, TASTE_CFG, 0.80)[0] == TR.AUTO_KEEP
    assert TR.bucket_for(0.88 - 0.1, {}, TASTE_CFG, 0.88)[0] == TR.ASK_USER
    # a penalty that pushes the nudged value below reject_max must not auto-reject (base is 0.15)
    assert TR.bucket_for(0.05, {}, TASTE_CFG, 0.15)[0] == TR.ASK_USER
    # ...but a genuinely low base still rejects, whatever the boost
    assert TR.bucket_for(0.15, {}, TASTE_CFG, 0.05)[0] == TR.AUTO_REJECT


def test_triage_embeddings_applies_nudge(tmp_path):
    cfg = {
        **TASTE_CFG,
        "zero_shot": {
            **CFG["zero_shot"],
            "people": {"positive": ["PHOTO people"], "negative": ["JUNK none"]},
        },
    }
    p = make_img(tmp_path / "g.png", GOOD)
    emb = FakeEmbedder().embed_images([p])
    sc = S.Scorer(FakeEmbedder(), {t: {"prompts": ["PHOTO " + t]} for t in THEMES}, cfg, [], tmp_path)
    (it,) = TR.triage_embeddings(["g"], emb, sc, None, cfg)
    assert it.p_base is not None and it.flags["people"] > 0.9
    assert it.p_keep == pytest.approx(min(1.0, it.p_base + 0.1 * it.flags["people"]), abs=1e-6)


def test_model_is_class_balanced_with_82_vs_7_labels():
    rng = np.random.default_rng(0)
    pos = rng.normal(0.0, 1.0, (82, 6)) + np.array([1.5, 0, 0, 0, 0, 0])
    neg = rng.normal(0.0, 1.0, (7, 6)) - np.array([1.5, 0, 0, 0, 0, 0])
    X, y = np.vstack([pos, neg]), np.array([1] * 82 + [0] * 7)
    m = TasteModel.fit(X / 10, y)
    p = m.prob(X / 10)
    # unweighted, the 7 rejects get swamped (mean p near 0.9); balanced weights keep the classes apart
    assert p[y == 0].mean() < 0.5 < p[y == 1].mean()


def test_ranges_and_except_over_gaps_in_stable_numbers():
    order = {"1": "a", "3": "c", "4": "d", "6": "f"}  # 2 and 5 were decided meanwhile
    dec, _ = CT.numbers_to_decisions("keep 1-4 except 3", order, THEMES)
    assert set(dec) == {"a", "d"}
    dec, _ = CT.numbers_to_decisions("keep all except 2-5", order, THEMES)
    assert set(dec) == {"a", "f"}
    with pytest.raises(CT.NumberSyntaxError):
        CT.numbers_to_decisions("keep 5", order, THEMES)  # an explicitly named absent number is an error

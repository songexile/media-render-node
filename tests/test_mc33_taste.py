"""MC-33 taste scorer: metric helpers, train / score determinism, review-sheet ordering + hide +
auto-keep (off by default), cold start, clip moments (positives only), picker sort payload, clip reuse
across batch letters.
Offline: tiny fake embeddings, tmp repos, no CLIP, no network."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pytest
import test_review_flow as RFT
import yaml

from music_slideshow import cli
from music_slideshow import clipled as CLD
from music_slideshow import clips_picker as PK
from music_slideshow.library import review_flow as RF
from music_slideshow.library import taste as T
from music_slideshow.library import taste_flow as TF
from music_slideshow.library.index import Library

REPO = Path(__file__).resolve().parents[1]


def blobs(n_pos=40, n_neg=40, dim=16, sep=1.5, seed=0):
    rng = np.random.default_rng(seed)
    pos = rng.normal(0, 1, (n_pos, dim))
    neg = rng.normal(0, 1, (n_neg, dim))
    pos[:, 0] += sep
    neg[:, 0] -= sep
    X = np.vstack([pos, neg])
    y = np.array([1] * n_pos + [0] * n_neg)
    return X, y


# ---------------------------------------------------------------- metric helpers


def test_auc_known_values_and_ties():
    assert T.auc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert T.auc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]) == 0.0
    assert T.auc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]) == 0.5
    assert T.auc([0.3, 0.7], [1, 1]) is None


def test_stratified_folds_are_balanced_and_seeded():
    y = np.array([1] * 10 + [0] * 15)
    f = T.stratified_folds(y, 5, 33)
    assert (f == T.stratified_folds(y, 5, 33)).all()
    for k in range(5):
        assert (y[f == k] == 1).sum() == 2 and (y[f == k] == 0).sum() == 3


def test_choose_hide_respects_the_false_hide_budget():
    p = np.array([0.05, 0.1, 0.2, 0.3, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99] + [0.01, 0.02, 0.03, 0.15, 0.4])
    y = np.array([1] * 10 + [0] * 5)
    h = T.choose_hide(p, y, 0.1)  # 1 of 10 keeps may be hidden
    assert h["keeps_hidden"] <= 1 and h["false_hide_rate"] <= 0.1
    assert h["rejects_hidden"] == 3 and h["threshold"] <= 0.1
    assert T.choose_hide(p, y, 0.0)["keeps_hidden"] == 0


def test_choose_auto_keep_needs_precision_and_items():
    p = np.array([0.99, 0.98, 0.97, 0.96, 0.5, 0.4])
    y = np.array([1, 1, 1, 0, 1, 0])
    ak = T.choose_auto_keep(p, y, 0.95, 3)
    assert ak["threshold"] == 0.97 and ak["items"] == 3 and ak["precision"] == 1.0
    assert T.choose_auto_keep(p, y, 0.95, 5)["threshold"] is None


def test_platt_is_monotone():
    s = np.linspace(-3, 3, 50)
    y = (s + np.random.default_rng(1).normal(0, 1, 50) > 0).astype(int)
    a, _b = T.platt(s, y)
    assert a > 0


# ---------------------------------------------------------------- scorer


def test_fit_is_deterministic_and_learns():
    X, y = blobs()
    cfg = T.ScorerConfig(folds=4, knn_k=3, l2=1.0)
    s1, s2 = T.fit_scorer(X, y, cfg), T.fit_scorer(X, y, cfg)
    p1, p2 = s1.prob(X), s2.prob(X)
    assert np.array_equal(p1, p2) and ((p1 >= 0) & (p1 <= 1)).all()
    assert s1.meta["oof"]["auc"] > 0.85
    assert s1.hide_below == s2.hide_below and s1.meta["oof"]["hide"]["false_hide_rate"] <= cfg.max_false_hide


def test_save_load_roundtrip(tmp_path):
    X, y = blobs(seed=3)
    s = T.fit_scorer(X, y, T.ScorerConfig(folds=3, knn_k=3))
    s.meta.pop("_p_oof")
    s.save(tmp_path / "m.npz")
    r = T.TasteScorer.load(tmp_path / "m.npz")
    assert r is not None and np.allclose(r.prob(X), s.prob(X)) and r.hide_below == s.hide_below
    assert T.TasteScorer.load(tmp_path / "nope.npz") is None


def test_evaluate_reports_holdout_loto_and_curve():
    X, y = blobs(60, 60, seed=5)
    groups = ["a"] * 30 + ["b"] * 30 + ["a"] * 30 + ["b"] * 30
    m = T.evaluate(X, y, groups, T.ScorerConfig(folds=5, knn_k=3))
    assert m["labels"] == {"pos": 60, "neg": 60} and m["oof_auc"] > 0.85
    assert m["holdout_20"]["test"] == 24 and m["holdout_20"]["auc"] > 0.8
    assert set(m["leave_one_theme_out"]) == {"a", "b"} and set(m["within_theme_auc"]) == {"a", "b"}
    assert "0.90" in m["auto_keep_curve"]


def test_config_defaults_and_shipped_auto_keep_off():
    c = T.ScorerConfig.from_scoring({})
    assert c.auto_keep is False and c.hide_below is None and c.enabled
    shipped = yaml.safe_load((REPO / "config/scoring.yaml").read_text())
    sc = T.ScorerConfig.from_scoring(shipped)
    assert shipped["taste"]["auto_keep"] is False and sc.auto_keep is False
    c2 = T.ScorerConfig.from_scoring({"taste": {"hide_below": "auto", "auto_keep": True, "knn_k": "7"}})
    assert c2.hide_below is None and c2.auto_keep is True and c2.knn_k == 7


# ---------------------------------------------------------------- labels: only manual decisions


def test_image_labels_use_manual_decisions_only(tmp_path):
    root, _emb = RFT._make_repo(tmp_path)
    lib = Library(root / "library")
    items = json.loads((root / "media/candidates/index.json").read_text())
    lib.log_rejection("a3", "auto_junk", 0.1, "q", auto=True)
    ids, ys, groups = TF.image_labels(lib, items)
    pos = {i for i, y in zip(ids, ys, strict=True) if y == 1}
    neg = {i for i, y in zip(ids, ys, strict=True) if y == 0}
    assert pos == {"k1", "k2", "k3"}
    assert neg == {"rej1", "rej_gone"}  # pending / auto-rejected / unkept are never negatives
    assert not ({"p00", "p05", "a1", "a3", "other"} & (pos | neg))
    assert groups[ids.index("rej1")] == RFT.THEME


# ---------------------------------------------------------------- review sheets


def _scorer_for_repo(root: Path, emb, hide_below=None, auto=None, min_keeps=1):
    """A scorer trained on the fixture's vector directions (dim2 = like keeps, dim3 = like rejects)."""
    rng = np.random.default_rng(0)
    pos = np.array([RFT._vec(keep=0.95, own=int(o)) for o in rng.integers(0, 50, 30)])
    neg = np.array([RFT._vec(keep=0.1, rej=0.9, own=int(o)) for o in rng.integers(0, 50, 30)])
    X, y = np.vstack([pos, neg]), np.array([1] * 30 + [0] * 30)
    s = T.fit_scorer(X, y, T.ScorerConfig(folds=3, knn_k=3, l2=1.0))
    s.meta.pop("_p_oof")
    s.meta["trained_at"] = "test"
    s.save(root / "library" / T.SCORER_NAME)
    cfg = yaml.safe_load((root / "config/scoring.yaml").read_text())
    cfg["taste"] = {"auto_keep": bool(auto is not None), "hide_min_theme_keeps": min_keeps}
    if hide_below is not None:
        cfg["taste"]["hide_below"] = hide_below
    if auto is not None:
        cfg["taste"]["auto_keep_above"] = auto
    (root / "config/scoring.yaml").write_text(yaml.safe_dump(cfg))
    pool = [*RFT.PENDING, "pjunk", "a1", "a2"]  # everything the gym sheet's pool can hold
    p = {k: float(v) for k, v in zip(pool, s.prob(np.stack([emb.vecs[k] for k in pool])), strict=True)}
    return s, p


@pytest.fixture()
def repo(tmp_path, monkeypatch):
    root, emb = RFT._make_repo(tmp_path)
    monkeypatch.chdir(root)
    monkeypatch.setattr(cli, "_embedder", lambda paths: emb)
    return root, emb, tmp_path / "stage"


def _sheet(capsys, stage, *extra):
    code = cli.main(["review-sheet", "--theme", RFT.THEME, "--stage-dir", str(stage), "--json", *extra])
    return code, json.loads(capsys.readouterr().out)


def test_sheet_is_best_first_by_taste_and_hides_obvious_misses(repo, capsys):
    root, emb, stage = repo
    _s, p = _scorer_for_repo(root, emb)
    clean = sorted((k for k in p if k not in ("pjunk", "a2")), key=lambda k: -p[k])  # pjunk / a2 are vetoed
    cut = (p[clean[-2]] + p[clean[-3]]) / 2  # the two lowest showable items fall under the hide threshold
    hidden = {k for k in p if p[k] < cut}
    assert set(clean[-2:]) <= hidden
    _scorer_for_repo(root, emb, hide_below=cut)
    code, out = _sheet(capsys, stage, "--n", "20")
    assert code == 0 and out["ranking"] == "taste" and out["taste_hidden"] == len(hidden)
    sdir = root / "out/review_flow" / out["sheet_id"]
    order = list(json.loads((sdir / "review_order.json").read_text()).values())
    meta = json.loads((sdir / "review_order_meta.json").read_text())
    shown_p = [meta[n]["p_keep"] for n in sorted(meta, key=int)]
    assert shown_p == sorted(shown_p, reverse=True)  # best first by p_keep
    assert all(meta[n]["p_keep"] is not None for n in meta)
    assert not hidden & set(order)
    items = json.loads((root / "media/candidates/index.json").read_text())
    for h in hidden:  # recoverable: still pending, flagged, file still there
        assert items[h].get("status") in (None, "auto_rejected") and items[h]["taste"]["hidden"] is True
        assert (root / "media/candidates" / items[h]["file"]).is_file()
    assert "obvious misses hidden" in out["caption"]
    rk = json.loads((sdir / "ranking.json").read_text())
    assert {d["id"] for d in rk["hidden"]} == hidden and rk["taste"]["auto_keep"] is False
    # --show-hidden lists them (not on an open sheet, still pending), builds nothing
    code, sh = _sheet(capsys, stage, "--show-hidden")
    assert code == 0 and {r["id"] for r in sh["hidden"]} == hidden
    # --include-hidden: a fresh sheet shows them again
    code, again = _sheet(capsys, stage, "--fresh", "--include-hidden")
    order2 = json.loads((root / "out/review_flow" / again["sheet_id"] / "review_order.json").read_text())
    assert code == 0 and set(clean[-2:]) <= set(order2.values()) and again["taste_hidden"] == 0


def test_auto_keep_is_off_by_default_and_never_keeps(repo, capsys):
    root, emb, stage = repo
    _scorer_for_repo(root, emb, hide_below=0.0)
    before = json.loads((root / "library/index.json").read_text())
    code, out = _sheet(capsys, stage)
    assert code == 0 and out["ranking"] == "taste"
    items = json.loads((root / "media/candidates/index.json").read_text())
    assert not any(items[k].get("status") == "kept" for k in RFT.PENDING)
    assert json.loads((root / "library/index.json").read_text())["images"].keys() == before["images"].keys()


def test_auto_keep_on_keeps_as_auto_and_never_as_a_label(repo, capsys):
    root, emb, stage = repo
    _s, p = _scorer_for_repo(root, emb)
    pend = {k: p[k] for k in RFT.PENDING}  # an auto keep never overrides an auto_rejected rescue
    top = sorted(pend, key=lambda k: -pend[k])[:2]
    thr = (pend[top[1]] + sorted(pend.values())[-3]) / 2
    _scorer_for_repo(root, emb, hide_below=0.0, auto=thr)
    code, out = _sheet(capsys, stage)
    order = json.loads((root / "out/review_flow" / out["sheet_id"] / "review_order.json").read_text())
    lib = Library(root / "library")
    assert code == 0 and set(top) <= set(lib.images) and not set(top) & set(order.values())
    assert all(lib.images[k]["label_source"] == "auto" for k in top)
    ids, _ys, _g = TF.image_labels(lib, json.loads((root / "media/candidates/index.json").read_text()))
    assert not set(top) & set(ids)  # auto keeps never train the model


def test_cold_start_theme_borrows_exemplar_themes_and_hides_nothing(repo, capsys):
    root, emb, stage = repo
    _scorer_for_repo(root, emb, hide_below=0.99, min_keeps=10)  # 3 own keeps < 10: no hiding at all
    # a brand-new theme with no keeps of its own: themes.yaml exemplar_themes supply the tie-break keeps
    th = yaml.safe_load((root / "config/themes.yaml").read_text())
    th["themes"]["neon_new"] = {"prompts": ["PHOTO rain"], "exemplar_themes": [RFT.THEME]}
    (root / "config/themes.yaml").write_text(yaml.safe_dump(th))
    items = json.loads((root / "media/candidates/index.json").read_text())
    for k in ("p08", "p09"):
        items[k]["theme_hint"] = "neon_new"
    (root / "media/candidates/index.json").write_text(json.dumps(items))
    s = RF.make_sheet(root, root / "out", "neon_new", lambda: emb, stage_dir=None, log=lambda m: None)
    assert s["count"] == 2 and s["ranking"] == "taste" and s["exemplar_themes"] == [RFT.THEME]
    assert "cold start" in s["hide_note"]
    code, out = _sheet(capsys, stage)
    assert code == 0 and out["taste_hidden"] == 0 and out["count"] >= 8


def test_without_a_scorer_the_old_exemplar_ranking_is_unchanged(repo, capsys):
    root, _emb, stage = repo
    code, out = _sheet(capsys, stage, "--n", "8")
    order = json.loads((root / "out/review_flow" / out["sheet_id"] / "review_order.json").read_text())
    assert code == 0 and out["ranking"] == "exemplars" and list(order.values())[:2] == ["p00", "a1"]


def _seed_label_embeddings(root: Path, emb) -> None:
    """Write the fixture's fake vectors into the on-disk caches so taste train/score stay offline."""
    lib = Library(root / "library")
    lib_ids = [i for i in lib.images if i in emb.vecs]
    if lib_ids:
        lib.add_embeddings(lib_ids, np.stack([emb.vecs[i] for i in lib_ids]))
    items = json.loads((root / "media/candidates/index.json").read_text())
    cand_ids = [
        i
        for i in emb.vecs
        if i not in lib.images and (root / "media/candidates" / items.get(i, {}).get("file", "")).is_file()
    ]
    if cand_ids:
        np.savez(
            root / "media/candidates/emb_cache.npz",
            ids=np.array(cand_ids),
            emb=np.stack([emb.vecs[i] for i in cand_ids]),
        )


def test_taste_train_and_report_cli_on_the_user_labels(repo, capsys):
    root, emb, _stage = repo
    lib = Library(root / "library")
    items = json.loads((root / "media/candidates/index.json").read_text())
    for k in ("p08", "p09"):  # two more manual rejects so both classes have >= 2 labels with embeddings
        items[k]["status"] = "rejected"
        lib.log_rejection(k, "manual", 0.1, "q", auto=False)
    lib.save()
    (root / "media/candidates/index.json").write_text(json.dumps(items))
    _seed_label_embeddings(root, emb)
    assert cli.main(["taste", "train", "--json"]) == 0
    res = json.loads(capsys.readouterr().out)
    assert res["ok"] and res["n_pos"] == 3 and res["n_neg"] == 3
    assert (root / "library" / T.SCORER_NAME).is_file()
    assert cli.main(["taste", "report"]) == 0
    assert "held-out" in capsys.readouterr().out
    assert cli.main(["taste", "score", "--no-clips", "--theme", RFT.THEME, "--no-clip", "--json"]) == 0
    sc = json.loads(capsys.readouterr().out)
    assert sc["pending"]["pending"] >= 8 and (root / "out/taste" / f"{RFT.THEME}_scores.json").is_file()


def test_taste_lock_only_for_train_and_score():
    p = cli.build_parser()
    assert cli._needs_clip_lock(p.parse_args(["taste", "train"]))
    assert cli._needs_clip_lock(p.parse_args(["taste", "score"]))
    assert not cli._needs_clip_lock(p.parse_args(["taste", "report"]))


# ---------------------------------------------------------------- clip moments


def _clip_setup():
    X, y = blobs(30, 30, dim=8, seed=2)
    s = T.fit_scorer(X, y, T.ScorerConfig(folds=3, knn_k=3))
    rng = np.random.default_rng(4)
    emb = {}
    for n in range(1, 41):
        v = rng.normal(0, 1, 8)
        v[0] += 3.0 if n <= 10 else -1.5  # 1-10 look like the keeps
        emb[n] = v / np.linalg.norm(v)
    return s, emb


def test_clip_scores_rank_like_your_keeps_and_never_self_match():
    s, emb = _clip_setup()
    cfg = T.ScorerConfig(clip_knn_k=3)
    kept = [1, 2, 3, 4, 5, 6]
    a = T.clip_scores(s, emb, kept, cfg)
    assert a == T.clip_scores(s, emb, kept, cfg)  # deterministic
    assert all(0 <= v["p_keep"] <= 1 for v in a.values())
    assert a[1]["sim_keep"] < 0.999  # its own embedding is not its neighbour
    unrev = [n for n in emb if n not in kept]
    top = sorted(unrev, key=lambda n: -a[n]["p_keep"])[:4]
    assert set(top) <= set(range(7, 11))  # the unreviewed moments that look like the keeps come first


def test_clip_holdout_is_positive_unlabelled():
    s, emb = _clip_setup()
    h = T.clip_holdout(s, emb, list(range(1, 11)), list(range(11, 41)), T.ScorerConfig())
    assert h["held_out_keeps"] == 2 and h["unreviewed"] == 30 and h["p_keep"]["auc_vs_unreviewed"] > 0.8
    assert T.clip_holdout(s, emb, [1, 2], [3], T.ScorerConfig())["skipped"]


def test_shot_embeddings_average_the_thumbs(tmp_path):
    class E:
        def embed_paths(self, paths):
            out = [np.eye(4)[int(Path(p).stem[-1])] for p in paths]
            return np.array(out), list(range(len(paths)))

    doc = {"shots": {"1": {"n": 1, "thumbs": ["a0.jpg", "a1.jpg"]}, "2": {"n": 2, "thumbs": []}}}
    got = TF.shot_embeddings(doc, E(), log=lambda m: None)
    assert list(got) == [1] and np.allclose(got[1], np.array([1, 1, 0, 0]) / np.sqrt(2))


# ---------------------------------------------------------------- picker sort payload


def test_picker_moments_carry_the_taste_sort(tmp_path):
    import test_clips_picker as PKT

    side_root = tmp_path / "h"
    side_root.mkdir()
    _tmp, side = PKT.harvest.__wrapped__(side_root)  # type: ignore[attr-defined]
    pool = tmp_path / "pool"
    pool.mkdir()
    st = PK.PickerState(side, tmp_path / "clips", log=lambda s: None, pool_dir=pool)
    d = st.moments_payload()
    assert d["taste"] is None and all(m["taste"] is None for m in d["moments"])
    (pool / "taste_scores.json").write_text(
        json.dumps(
            {"updated": "x", "moments": {"2": {"p_keep": 0.9, "rank": 1}, "3": {"p_keep": 0.2, "rank": 2}}}
        )
    )
    d = st.moments_payload()
    by = {m["n"]: m for m in d["moments"]}
    assert d["taste"]["updated"] == "x" and "moments" not in d["taste"]
    assert (by[2]["taste"], by[2]["taste_rank"], by[3]["taste"], by[1]["taste"]) == (0.9, 1, 0.2, None)
    assert d["picks"]["kept"] == []  # sorting never changes keeps
    page = PK.PAGE_FILE.read_text()
    assert 'id="sort"' in page and "most like your keeps" in page and "applySort" in page


# ---------------------------------------------------------------- clip reuse across batch letters


def _cands(ns, src="s"):
    return [({"n": n, "source": f"{src}{n}", "user_kept": True}, 0.5, "auto") for n in ns]


def test_draw_prefers_clips_not_used_by_earlier_letters():
    rng = lambda: np.random.default_rng(1)  # noqa: E731
    cands = _cands(range(1, 9))
    plain = [p.shot["n"] for p in CLD.draw_shots(cands, 4, rng())]
    same = [p.shot["n"] for p in CLD.draw_shots(cands, 4, rng(), frozenset())]
    assert plain == same  # no avoid set: unchanged behaviour
    avoid = frozenset(plain)
    fresh = [p.shot["n"] for p in CLD.draw_shots(cands, 4, rng(), avoid)]
    assert not set(fresh) & avoid
    # only 6 fresh would be needed but 8 asked: all fresh first, then the reused ones
    mixed = [p.shot["n"] for p in CLD.draw_shots(cands, 8, rng(), frozenset({1, 2}))]
    assert set(mixed[:6]) == set(range(3, 9)) and set(mixed[6:]) == {1, 2}


def test_plan_material_reuses_only_after_unique_then_stills(tmp_path):
    imgs = [(f"i{k}", tmp_path / f"i{k}.jpg") for k in range(5)]
    picks, info = CLD.plan_material(
        6, _cands([1, 2, 3, 4]), imgs, np.random.default_rng(3), avoid=frozenset({1, 2})
    )
    shots = [p.shot["n"] for p in picks if p.shot is not None]
    assert sorted(shots) == [1, 2, 3, 4] and info["filler_stills"] == 2
    assert info["reused_from_earlier_letters"] == [1, 2]
    assert shots[0] in (3, 4)  # the reel opens on a fresh clip


def test_render_themes_letters_get_different_clips(tmp_path, monkeypatch):
    M = pytest.importorskip("test_mc32_footage")

    pdir, _vocab = M.tagged_pool(tmp_path)
    song = tmp_path / "audio" / "demo_song.mp3"
    song.parent.mkdir()
    song.write_bytes(b"ID3fake")
    clips = tmp_path / "media" / "clips"
    fo = CLD.Footage.load(pdir, tmp_path / "config", clips)
    shots = list(fo.doc["shots"].values())  # approved clips only (the gate)
    ns = sorted({int(s["n"]) for s in shots})
    assert len(ns) == 3
    by_n = {int(s["n"]): s for s in shots}
    # both vibes match the same 3 approved clips; a short reel (a few cuts) so uniqueness is visible
    monkeypatch.setattr(fo, "for_vibe", lambda v: [(by_n[n], 0.6, "auto") for n in ns])
    batch = CLD.render_themes(
        song, M.stub_analysis(), fo, ["gym", "night_drive"], M.FakeLib(tmp_path), tmp_path / "out" / "r",
        duration=2.0, seed=7, dry_run=True, log=lambda m: None, clips_dir=clips,
        now=dt.datetime(2026, 12, 5, 6, 0, tzinfo=dt.UTC),
    )  # fmt: skip
    a, b = batch["renders"]
    sa, sb = set(a["shot_numbers"]), set(b["shot_numbers"])
    assert a["cuts"] >= 2
    if len(sa) + len(sb) <= 3:
        assert not sa & sb  # enough unique clips: the letters share none
    else:
        assert set(b["reused_from_earlier_letters"]) == sa & sb  # reuse only after the unique ones ran out
        assert set(ns) - sa <= sb  # every clip A did not use went to B first

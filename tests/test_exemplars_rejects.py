"""Exemplar ranking with the user's manual rejects (score -= W * sim to rejects). Offline, no CLIP."""

import numpy as np
from fakes import FakeEmbedder
from PIL import Image

from music_slideshow.library import exemplars as EX
from music_slideshow.library.index import Library


def unit(*v):
    a = np.asarray(v, np.float32)
    return a / np.linalg.norm(a)


def _old_score(emb, ex_emb, k=3):
    """The pre-reject formula, written out independently."""
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    ex = ex_emb / np.linalg.norm(ex_emb, axis=1, keepdims=True)
    sims = emb @ ex.T
    top = np.sort(sims, axis=1)[:, -min(k, sims.shape[1]) :].mean(axis=1)
    cen = ex.mean(axis=0)
    return 0.5 * top + 0.5 * (emb @ (cen / np.linalg.norm(cen)))


KEEPS = np.stack([unit(1, 0, 0, 0.1, 0), unit(1, 0, 0.1, 0, 0)])
REJECTS = np.stack([unit(0, 1, 0, 0, 0), unit(0.1, 1, 0, 0, 0)])
# a_near and b_far are equally close to the keeps; a_near also looks like the rejects
CANDS = np.stack([unit(0.8, 0.6, 0, 0, 0), unit(0.8, 0, 0, 0, 0.6), unit(0.3, 0, 0.9, 0.3, 0)])
IDS = ["a_near", "b_far", "c_weak"]


def test_item_near_a_reject_ranks_below_an_otherwise_equal_item():
    acc0, _ = EX.rank_by_exemplars(IDS, CANDS, ["k1", "k2"], KEEPS, dup_cosine=0.999)
    acc, _ = EX.rank_by_exemplars(
        IDS,
        CANDS,
        ["k1", "k2"],
        KEEPS,
        dup_cosine=0.999,
        rej_ids=["r1", "r2"],
        rej_emb=REJECTS,
        reject_weight=0.25,
    )
    s0 = {r.id: r.score for r in acc0}
    assert s0["a_near"] == s0["b_far"]  # equal on the keeps alone (the tie goes to a_near by id)
    assert [r.id for r in acc0].index("a_near") < [r.id for r in acc0].index("b_far")
    order = [r.id for r in acc]
    assert order.index("b_far") < order.index("a_near")
    by = {r.id: r for r in acc}
    assert by["a_near"].reject_sim > 0.5 > by["b_far"].reject_sim
    assert by["a_near"].nearest_reject in ("r1", "r2")
    assert by["a_near"].score < s0["a_near"]


def test_w0_reproduces_the_old_scores_exactly():
    old = _old_score(CANDS, KEEPS)
    s_plain = EX.exemplar_scores(CANDS, KEEPS)
    s_w0 = EX.exemplar_scores(CANDS, KEEPS, rej_emb=REJECTS, reject_weight=0.0)
    assert np.array_equal(s_plain["score"], s_w0["score"])
    assert np.allclose(s_w0["score"], old, atol=1e-6)
    a, _ = EX.rank_by_exemplars(IDS, CANDS, ["k1", "k2"], KEEPS, dup_cosine=0.999)
    b, _ = EX.rank_by_exemplars(
        IDS,
        CANDS,
        ["k1", "k2"],
        KEEPS,
        dup_cosine=0.999,
        rej_ids=["r1", "r2"],
        rej_emb=REJECTS,
        reject_weight=0,
    )
    assert [(r.id, r.score) for r in a] == [(r.id, r.score) for r in b]
    assert all(r.reject_sim == 0.0 and r.nearest_reject == "" for r in b)


def test_no_rejects_is_the_old_behaviour_even_with_a_weight():
    a, _ = EX.rank_by_exemplars(IDS, CANDS, ["k1", "k2"], KEEPS, dup_cosine=0.999)
    for rej in (None, np.zeros((0, 5), np.float32)):
        b, _ = EX.rank_by_exemplars(
            IDS, CANDS, ["k1", "k2"], KEEPS, dup_cosine=0.999, rej_ids=[], rej_emb=rej, reject_weight=0.25
        )
        assert [(r.id, r.score) for r in a] == [(r.id, r.score) for r in b]


def test_vetoes_are_unchanged_by_the_reject_term():
    flags = {"b_far": {"nsfw": 0.99}}
    _, vet = EX.rank_by_exemplars(
        IDS,
        CANDS,
        ["k1", "k2"],
        KEEPS,
        flags,
        {"nsfw_prob": 0.8},
        dup_cosine=0.999,
        rej_ids=["r1", "r2"],
        rej_emb=REJECTS,
        reject_weight=0.25,
    )
    assert [(r.id, r.reject_reason) for r in vet] == [("b_far", "nsfw")]


def _img(p, color):
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((20, 20, 3), color, np.uint8)).save(p)


def test_manual_reject_ids_and_missing_reject_files_are_skipped(tmp_path):
    lib = Library(tmp_path / "library")
    folder = tmp_path / "cand"
    items = {
        "r_ok": {"file": "r_ok.png", "status": "rejected", "theme_hint": "gym_aesthetic"},
        "r_gone": {"file": "r_gone.png", "status": "rejected", "theme_hint": "gym_aesthetic"},
        "r_auto": {"file": "r_auto.png", "status": "rejected", "theme_hint": "gym_aesthetic"},
        "r_other": {"file": "r_other.png", "status": "rejected", "theme_hint": "night_city"},
        "pend": {"file": "pend.png", "theme_hint": "gym_aesthetic"},
    }
    for cid in ("r_ok", "r_auto", "r_other", "pend"):
        _img(folder / f"{cid}.png", (30, 30, 200))
    for cid in ("r_ok", "r_gone", "r_other"):
        lib.log_rejection(cid, "manual", 0.5, "q", auto=False)
    lib.log_rejection("r_auto", "auto_triage", 0.5, "q", auto=True)
    rej = EX.manual_reject_ids(lib, items, "gym_aesthetic")
    assert rej == ["r_gone", "r_ok"]  # manual + theme only; auto triage rejects never count
    paths = [folder / items[i]["file"] for i in rej]
    found, emb, skipped = EX.gather_embeddings(rej, paths, [], FakeEmbedder())
    assert found == ["r_ok"] and skipped == ["r_gone"] and emb.shape[0] == 1

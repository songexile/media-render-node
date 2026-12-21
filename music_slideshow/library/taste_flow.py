"""`taste train | score | report` (MC-33): the taste scorer (library/taste.py) on the user's real decisions.

train   labels = manual library keeps (+1) and manual rejects (0) of the image review sheets; pending /
        unkept candidates and auto decisions are never labels. Embeddings come from the caches first
        (library, candidate and review-flow caches); CLIP is only loaded for a label image with no cached
        embedding. Fits the scorer, measures it held-out (k-fold OOF, an 80/20 check, leave-one-theme-out)
        and writes library/taste_scorer.npz + .json (model, thresholds, metrics). Re-run any time: it
        always rebuilds from the current labels (review-reply calls it after every applied sheet).
score   clip moments of the shot pool (media/shots): mean CLIP embedding of each shot's 3 thumbnails
        (cached in media/shots/taste_emb.npz), scored vs the approved clips (positives only: unreviewed
        moments are NOT negatives) -> media/shots/taste_scores.json, which the clips picker reads for "most
        like your keeps". With --theme, also that theme's pending candidates -> out/taste/<theme>_scores.json.
report  prints the stored metrics; never loads CLIP.

Offline: no search, no download, no API key. Nothing is kept, rejected or deleted here.
"""

from __future__ import annotations

import datetime as _dt
import json
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from ..paths import Paths, load_yaml
from . import taste as T

TASTE_EMB = "taste_emb.npz"
TASTE_SCORES = "taste_scores.json"


def _now() -> str:
    return _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def scorer_path(paths: Paths) -> Path:
    return paths.library / T.SCORER_NAME


def config(paths: Paths) -> T.ScorerConfig:
    return T.ScorerConfig.from_scoring(load_yaml(paths.config / "scoring.yaml"))


def image_labels(lib, items: dict) -> tuple[list[str], list[int], list[str]]:
    """(ids, y, theme) from the user's manual decisions only.

    +1: library images with label_source manual (not synthetic). 0: candidates the user rejected (status
    `rejected` with a non-auto entry in the rejection log). Theme = first tag / the candidate's theme_hint."""
    ids: list[str] = []
    ys: list[int] = []
    groups: list[str] = []
    for cid, rec in sorted(lib.images.items()):
        if rec.get("synthetic") or rec.get("label_source", "manual") != "manual":
            continue
        ids.append(cid)
        ys.append(1)
        groups.append((rec.get("tags") or ["?"])[0])
    seen = set(ids)
    manual = sorted({r["id"] for r in lib.data.get("rejections", []) if not r.get("auto")})
    for cid in manual:
        c = items.get(cid)
        if cid in seen or not c or c.get("status") != "rejected":
            continue
        ids.append(cid)
        ys.append(0)
        groups.append(c.get("theme_hint") or "?")
        seen.add(cid)
    return ids, ys, groups


def _repo(root: Path, out_dir: Path, embedder_factory: Callable[[], object]):
    from . import review_flow as RF

    return RF._Repo(Path(root), Path(out_dir), embedder_factory)


def train(
    root: Path,
    out_dir: Path,
    embedder_factory: Callable[[], object],
    repo=None,
    log: Callable[[str], None] = print,
) -> dict:
    """Fit + evaluate + save. Returns the report dict (also stored in library/taste_scorer.json)."""
    repo = repo or _repo(root, out_dir, embedder_factory)
    cfg = config(repo.paths)
    ids, ys, groups = image_labels(repo.lib, repo.store.items)
    if not ids:
        return {"trained": False, "reason": "no manual labels"}
    paths = [repo.lib.path_of(i) if y == 1 else repo.cand_path(i) for i, y in zip(ids, ys, strict=True)]
    found, emb, missing = repo.embeddings(ids, paths)
    pos = dict(zip(ids, ys, strict=True))
    grp = dict(zip(ids, groups, strict=True))
    y = np.array([pos[i] for i in found], int)
    if len(set(y.tolist())) < 2 or min(int(y.sum()), int(len(y) - y.sum())) < 2:
        return {
            "trained": False,
            "reason": f"need >= 2 keeps and >= 2 rejects with embeddings ({len(found)} found)",
        }
    X = np.asarray(emb, np.float64)
    metrics = T.evaluate(X, y, [grp[i] for i in found], cfg)
    scorer = T.fit_scorer(X, y, cfg)
    scorer.meta.pop("_p_oof", None)
    scorer.meta.update(
        trained_at=_now(),
        labels={
            "images_pos": int(y.sum()),
            "images_neg": int(len(y) - y.sum()),
            "clips_pos_used_for_clip_knn": "see media/shots/taste_scores.json",
            "missing_embedding": len(missing),
            "per_theme": _per_theme([grp[i] for i in found], y),
        },
        metrics=metrics,
        label_ids_sha=_ids_sha(found),
    )
    scorer.save(scorer_path(repo.paths))
    log(
        f"taste scorer: {int(y.sum())} keeps / {int(len(y) - y.sum())} rejects (images; {len(missing)} "
        f"without an embedding skipped); held-out AUC {metrics['oof_auc']:.3f}; "
        f"hide_below {scorer.hide_below} "
        f"(false-hide {metrics['hide']['false_hide_rate']:.1%}); auto_keep_above {scorer.auto_keep_above} "
        f"(off unless taste.auto_keep: true) -> {scorer_path(repo.paths)}"
    )
    return {"trained": True, "path": str(scorer_path(repo.paths)), **scorer.meta,
            "hide_below": scorer.hide_below, "auto_keep_above": scorer.auto_keep_above}  # fmt: skip


def _per_theme(groups: Sequence[str], y: np.ndarray) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for g, v in zip(groups, y.tolist(), strict=True):
        d = out.setdefault(g, {"pos": 0, "neg": 0})
        d["pos" if v == 1 else "neg"] += 1
    return dict(sorted(out.items()))


def _ids_sha(ids: Sequence[str]) -> str:
    import hashlib

    return hashlib.sha1("\n".join(sorted(ids)).encode()).hexdigest()[:12]


# -- clip moments ------------------------------------------------------------------------------------------


def shot_embeddings(
    pool_doc: dict, embedder, chunk: int = 60, log: Callable[[str], None] = print
) -> dict[int, np.ndarray]:
    """{shot number: mean unit embedding of its thumbnails}; `embedder` = a review_flow.CachedEmbedder (its
    cache is saved after every chunk, so an interrupted run resumes). Shots without a readable thumb:
    absent."""
    shots = sorted(pool_doc.get("shots", {}).values(), key=lambda s: int(s["n"]))
    out: dict[int, np.ndarray] = {}
    for a in range(0, len(shots), chunk):
        part = shots[a : a + chunk]
        flat: list[Path] = []
        owner: list[int] = []
        for s in part:
            for t in s.get("thumbs") or ([s["thumb"]] if s.get("thumb") else []):
                flat.append(Path(t))
                owner.append(int(s["n"]))
        if not flat:
            continue
        emb, ok = embedder.embed_paths(flat)
        rows: dict[int, list[np.ndarray]] = {}
        for e, j in zip(emb, ok, strict=True):
            rows.setdefault(owner[j], []).append(np.asarray(e, np.float64))
        for n, es in rows.items():
            v = np.mean(es, axis=0)
            out[n] = v / (np.linalg.norm(v) or 1.0)
        if a + chunk < len(shots) and (a // chunk) % 5 == 4:
            log(f"  embedded shots {a + len(part)}/{len(shots)}")
    return out


def score_clips(
    root: Path,
    embedder_factory: Callable[[], object],
    scorer: T.TasteScorer | None = None,
    pool_dir: Path | None = None,
    harvest_side: Path | None = None,
    clips_dir: Path | None = None,
    log: Callable[[str], None] = print,
) -> dict:
    """Score every shot of the pool; write <pool>/taste_scores.json. Approved = shots the user kept
    (picker keeps / library clips). Unreviewed = harvest moments not kept: ranked, never used as negatives."""
    from .. import shots as SH
    from .review_flow import CachedEmbedder

    paths = Paths(Path(root))
    cfg = config(paths)
    scorer = scorer or T.TasteScorer.load(scorer_path(paths))
    if scorer is None:
        raise FileNotFoundError("no taste scorer yet: run `python -m music_slideshow taste train` first")
    pdir = Path(pool_dir) if pool_dir else SH.pool_dir(paths.root)
    doc = SH.load_pool(pdir)
    sc = load_yaml(paths.config / "scoring.yaml")
    key = f"{sc.get('model', 'ViT-B-32')}/{sc.get('pretrained', 'laion2b_s34b_b79k')}"
    emb_cache = CachedEmbedder(embedder_factory, pdir / TASTE_EMB, key)
    emb = shot_embeddings(doc, emb_cache, log=log)
    side = Path(harvest_side) if harvest_side else paths.root / "out" / "inbox" / "moments.json"
    cdir = Path(clips_dir) if clips_dir else paths.media / "clips"
    reviewed = SH.reviewed_numbers(side, cdir)
    shots = doc.get("shots", {})
    kept = sorted(int(n) for n, s in shots.items() if s.get("user_kept") or int(n) in reviewed)
    unrev = sorted(
        int(n) for n, s in shots.items() if s.get("origin") == "moment" and int(n) not in set(kept)
    )
    scores = T.clip_scores(scorer, emb, kept, cfg)
    order = sorted((n for n in unrev if n in scores), key=lambda n: (-scores[n]["p_keep"], n))
    for r, n in enumerate(order, 1):
        scores[n]["rank"] = r
    held = T.clip_holdout(scorer, emb, kept, unrev, cfg)
    res = {
        "kind": "taste_scores",
        "updated": _now(),
        "method": f"p_keep = {1 - cfg.clip_blend:g}*image taste scorer(mean of 3 thumbs) + {cfg.clip_blend:g}"
        f"*sigmoid(z(mean top-{cfg.clip_knn_k} cosine to your approved clips)); relative score, not a "
        "probability (unreviewed moments are not negatives)",
        "model_trained_at": scorer.meta.get("trained_at"),
        "approved": len(kept),
        "unreviewed": len(unrev),
        "scored": len(scores),
        "no_embedding": sorted(int(n) for n in shots if int(n) not in emb),
        "holdout": held,
        "top_unreviewed": order[:40],
        "moments": {str(n): v for n, v in sorted(scores.items())},
    }
    out = pdir / TASTE_SCORES
    from ..shots import atomic_write_json

    atomic_write_json(out, res)
    log(
        f"clip moments: {len(scores)} scored ({len(kept)} approved, {len(unrev)} unreviewed ranked) "
        f"-> {out}; "
        f"held-out keeps AUC vs unreviewed {(held.get('p_keep') or {}).get('auc_vs_unreviewed')}"
    )
    return {k: v for k, v in res.items() if k != "moments"} | {"file": str(out)}


# -- pending image candidates ------------------------------------------------------------------------------


def score_pending(
    root: Path,
    out_dir: Path,
    theme: str,
    embedder_factory: Callable[[], object],
    use_clip: bool = True,
    log: Callable[[str], None] = print,
) -> dict:
    """p_keep for the theme's pending candidates (no status), best first; hidden = under hide_below. Writes
    out/taste/<theme>_scores.json. Changes nothing in the store."""
    from . import exemplars as EX

    repo = _repo(root, out_dir, embedder_factory)
    cfg = config(repo.paths)
    scorer = T.TasteScorer.load(scorer_path(repo.paths))
    if scorer is None:
        raise FileNotFoundError("no taste scorer yet: run `python -m music_slideshow taste train` first")
    hide, ak = scorer.thresholds(cfg)
    ids = sorted(
        i for i, c in repo.store.items.items() if c.get("theme_hint") == theme and not c.get("status")
    )
    files = [repo.cand_path(i) for i in ids]
    if use_clip:
        found, emb, missing = repo.embeddings(ids, files)
    else:
        found, emb, missing = EX.gather_embeddings(ids, files, repo.sources, _CacheOnly(repo.embedder), None)
    p = scorer.prob(emb) if found else np.zeros(0)
    rows = sorted(
        (
            {"id": i, "p_keep": round(float(v), 4), "hidden": bool(v < hide)}
            for i, v in zip(found, p, strict=True)
        ),
        key=lambda r: (-r["p_keep"], r["id"]),
    )
    res = {
        "theme": theme,
        "updated": _now(),
        "hide_below": hide,
        "auto_keep_above": ak,
        "auto_keep": cfg.auto_keep,
        "pending": len(ids),
        "scored": len(found),
        "no_embedding": len(missing),
        "hidden": sum(r["hidden"] for r in rows),
        "would_auto_keep": 0 if ak is None else sum(r["p_keep"] >= ak for r in rows),
        "items": rows,
    }
    d = Path(out_dir) / "taste"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{theme}_scores.json").write_text(json.dumps(res, indent=1))
    log(
        f"{theme}: {len(found)}/{len(ids)} pending scored, {res['hidden']} under hide_below {hide} "
        f"(hidden from sheets, kept on disk), {res['would_auto_keep']} at/above auto_keep_above {ak} "
        f"(auto_keep {'ON' if cfg.auto_keep else 'off'})"
    )
    return {k: v for k, v in res.items() if k != "items"} | {"top": rows[:10]}


class _CacheOnly:
    """embed_paths from a review_flow.CachedEmbedder's cache only (never loads CLIP)."""

    def __init__(self, cached):
        self.cached = cached

    def embed_paths(self, paths: Sequence[Path]) -> tuple[np.ndarray, list[int]]:
        keys = [self.cached._img_key(Path(p)) for p in paths]
        ok = [i for i, k in enumerate(keys) if k is not None and k in self.cached.cache.emb]
        if not ok:
            return np.zeros((0, 1), np.float32), []
        return np.stack([self.cached.cache.emb[keys[i]] for i in ok]), ok


def report(root: Path) -> dict:
    """The stored model facts + metrics (no CLIP, no training)."""
    paths = Paths(Path(root))
    p = scorer_path(paths).with_suffix(".json")
    if not p.is_file():
        raise FileNotFoundError("no taste scorer yet: run `python -m music_slideshow taste train` first")
    meta = json.loads(p.read_text())
    cfg = config(paths)
    clip = paths.media / "shots" / TASTE_SCORES
    clip_doc = json.loads(clip.read_text()) if clip.is_file() else {}
    hide = meta.get("hide_below") if cfg.hide_below is None else cfg.hide_below
    ak = meta.get("auto_keep_above") if cfg.auto_keep_above is None else cfg.auto_keep_above
    return {
        "trained_at": meta.get("trained_at"),
        "labels": meta.get("labels"),
        "metrics": meta.get("metrics"),
        "hide_below_in_force": hide,
        "auto_keep_above_suggested": ak,
        "auto_keep_enabled": cfg.auto_keep,
        "clips": {k: clip_doc.get(k) for k in ("updated", "approved", "unreviewed", "scored", "holdout")}
        if clip_doc
        else None,
    }


def report_lines(r: dict) -> list[str]:
    m = r.get("metrics") or {}
    lab = r.get("labels") or {}
    h, ak = m.get("hide") or {}, m.get("auto_keep") or {}
    lines = [
        f"taste scorer trained {r.get('trained_at')}: images {lab.get('images_pos')} keeps / "
        f"{lab.get('images_neg')} rejects ({lab.get('missing_embedding', 0)} without an embedding skipped)",
        f"held-out ({m.get('split')}): AUC {_f(m.get('oof_auc'))} (logistic only "
        f"{_f(m.get('oof_auc_logistic_only'))}, kNN only {_f(m.get('oof_auc_knn_only'))})",
        f"hide_below {r.get('hide_below_in_force')}: false-hide {h.get('false_hide_rate')} "
        f"({h.get('keeps_hidden')}/{h.get('keeps_total')} keeps), rejects hidden {h.get('rejects_hidden')}/"
        f"{h.get('rejects_total')} ({h.get('reject_hide_rate')})",
        f"auto_keep_above {r.get('auto_keep_above_suggested')} (auto_keep "
        f"{'ON' if r.get('auto_keep_enabled') else 'OFF'}): would keep {ak.get('items')} items, precision "
        f"{ak.get('precision')}, keep recall {ak.get('keep_recall')}",
    ]
    ho = m.get("holdout_20")
    if ho:
        hh, aa = ho.get("hide") or {}, ho.get("auto_keep") or {}
        lines.append(
            f"80/20 check (thresholds from the 80 % only, {ho.get('test')} test items): AUC "
            f"{_f(ho.get('auc'))}, "
            f"hide_below {ho.get('hide_below')} false-hide {hh.get('false_hide_rate')} "
            f"({hh.get('keeps_hidden')}/{hh.get('keeps_total')}), rejects hidden {hh.get('rejects_hidden')}/"
            f"{hh.get('rejects_total')}; auto_keep_above {ho.get('auto_keep_above')}: "
            f"{aa.get('items')} items, "
            f"precision {aa.get('precision')}"
        )
    cur = m.get("auto_keep_curve") or {}
    if cur:
        lines.append(
            "precision if auto-kept at p_keep >= t (held-out): "
            + ", ".join(
                f"{t}: {v.get('items')} items, precision {v.get('precision')}" for t, v in cur.items()
            )
        )
    wt = m.get("within_theme_auc") or {}
    if wt:
        lines.append(
            "within-theme held-out AUC (sheet ordering): "
            + ", ".join(f"{t} {_f(v.get('auc'))} ({v['pos']}/{v['neg']})" for t, v in wt.items())
        )
    lo = m.get("leave_one_theme_out") or {}
    if lo:
        lines.append(
            "leave-one-theme-out AUC (new-niche proxy): "
            + ", ".join(f"{t} {_f(v.get('auc'))} ({v['pos']}/{v['neg']})" for t, v in lo.items())
        )
    c = r.get("clips")
    if c:
        ho = c.get("holdout") or {}
        pk = ho.get("p_keep") or {}
        lines.append(
            f"clips: {c.get('approved')} approved, {c.get('unreviewed')} unreviewed ranked; held-out "
            f"{ho.get('held_out_keeps')} approved clips: AUC vs unreviewed "
            f"{_f(pk.get('auc_vs_unreviewed'))}, median rank top {pk.get('median_top_pct')} % (image-only "
            f"{_f((ho.get('p_img') or {}).get('auc_vs_unreviewed'))}, kNN-only "
            f"{_f((ho.get('sim_keep') or {}).get('auc_vs_unreviewed'))})"
        )
    return lines


def _f(x) -> str:
    return "n/a" if x is None else f"{float(x):.3f}"

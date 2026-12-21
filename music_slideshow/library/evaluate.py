"""Honest evaluation: leave-one-out on the user's labels + bucket report on unlabeled images."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..discover.fetch import CandidateStore
from .contact import write_contact_sheets
from .index import Library
from .taste import TasteModel, blended_prob, gather_labels, junk_checker, model_weight
from .triage import ASK_USER, AUTO_KEEP, AUTO_REJECT, Context, bucket_for, triage_embeddings

IMG_EXT = (".jpg", ".jpeg", ".png", ".gif")


def auc(scores: np.ndarray, y: np.ndarray) -> float | None:
    pos, neg = scores[y == 1], scores[y == 0]
    if not len(pos) or not len(neg):
        return None
    return float(np.mean([(a > b) + 0.5 * (a == b) for a in pos for b in neg]))


def leave_one_out(ctx: Context, lib: Library, store: CandidateStore) -> dict:
    """LOO over manual labels: each label is predicted by a model trained on all the others."""
    lab = gather_labels(
        lib, store.folder, store.items, ctx.cache, ctx.embedder, junk_checker(ctx.scorer, ctx.cfg)
    )
    n = len(lab.y)
    out: dict = {
        "n_labels": n,
        "n_keeps": int(lab.y.sum()),
        "n_rejects": int(n - lab.y.sum()),
        "conflicting_keeps_dropped": lab.conflicts,
        "caveat": "tiny dataset: AUCs here are noisy, treat them as sanity checks, not performance claims",
    }
    if n < 3 or lab.y.min() == lab.y.max():
        out["error"] = "need at least one keep and one reject"
        return out
    taste = ctx.scorer.taste(lab.X)
    flags = ctx.scorer.flags_of(lab.X)
    l2 = float(ctx.cfg.get("triage", {}).get("l2", 1.0))
    p_model = np.zeros(n)
    p_blend = np.zeros(n)
    for i in range(n):
        m = np.arange(n) != i
        if len(set(lab.y[m].tolist())) < 2:
            p_model[i] = p_blend[i] = 0.5
            continue
        mod = TasteModel.fit(lab.X[m], lab.y[m], l2=l2)
        pb, _, mp = blended_prob(lab.X[i : i + 1], taste[i : i + 1], mod, ctx.cfg)
        p_model[i], p_blend[i] = (mp[0] if mp is not None else 0.5), pb[0]
    prior = blended_prob(lab.X, taste, None, ctx.cfg)[0]
    out["auc"] = {
        "prior_only": auc(prior, lab.y),
        "model_only_loo": auc(p_model, lab.y),
        "blend_loo": auc(p_blend, lab.y),
    }
    full = TasteModel.fit(lab.X, lab.y, l2=l2)
    out["model_weight_at_this_size"] = model_weight(full, ctx.cfg)
    table = {AUTO_KEEP: [0, 0, 0], AUTO_REJECT: [0, 0, 0], ASK_USER: [0, 0, 0]}  # [keeps, rejects] per bucket
    for i in range(n):
        f = {k: float(v[i]) for k, v in flags.items()}
        b, _ = bucket_for(float(p_blend[i]), f, ctx.cfg)
        table[b][0 if lab.y[i] == 1 else 1] += 1
    out["buckets_of_labeled"] = {b: {"keeps": v[0], "rejects": v[1]} for b, v in table.items()}
    k, r = out["n_keeps"], out["n_rejects"]
    out["keep_recall_auto_keep"] = table[AUTO_KEEP][0] / k if k else None
    out["keeps_wrongly_auto_rejected"] = table[AUTO_REJECT][0]
    out["rejects_wrongly_auto_kept"] = table[AUTO_KEEP][1]
    out["rejects_caught_auto_reject"] = f"{table[AUTO_REJECT][1]}/{r}"
    return out


def report_unlabeled(ctx: Context, folder: Path, out_dir: Path) -> dict:
    """Predict buckets for every image in `folder` (no labels); per-bucket numbered contact sheets."""
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMG_EXT)
    if not files:
        return {"n": 0}
    keys = ["orph:" + p.name for p in files]
    emb = ctx.cache.get(keys, files, ctx.embedder)
    model = TasteModel.load(ctx.model_path)
    items = triage_embeddings([p.name for p in files], emb, ctx.scorer, model, ctx.cfg)
    items.sort(key=lambda t: -t.p_keep)
    out_dir = Path(out_dir)
    summary: dict = {"n": len(items), "buckets": {}, "reasons": {}}
    for b in (AUTO_KEEP, AUTO_REJECT, ASK_USER):
        sel = [t for t in items if t.bucket == b]
        summary["buckets"][b] = len(sel)
        if sel:
            write_contact_sheets(sel, lambda i: Path(folder) / i, out_dir / b)
    for t in items:
        summary["reasons"][t.reason] = summary["reasons"].get(t.reason, 0) + 1
    summary["items"] = [
        {"file": t.id, "bucket": t.bucket, "reason": t.reason, "p_keep": round(t.p_keep, 3)} for t in items
    ]
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary

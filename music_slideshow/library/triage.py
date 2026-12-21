"""Three-bucket triage of pending candidates: auto_keep / auto_reject / ask_user (suggest only by default)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..discover.fetch import CandidateStore
from ..discover.score import Scorer, flag_reject_reason
from ..paths import Paths, load_yaml
from .embcache import EmbCache
from .index import Library
from .taste import TasteModel, blended_prob, train

AUTO_KEEP, AUTO_REJECT, ASK_USER = "auto_keep", "auto_reject", "ask_user"


@dataclass
class TriageItem:
    id: str
    bucket: str
    p_keep: float
    prior: float
    model_p: float | None
    reason: str
    suggested: list[str]
    flags: dict[str, float] = field(default_factory=dict)
    query: str = ""
    p_base: float | None = None  # p_keep before taste signals (the auto_reject decision uses this one)


def blocking_flags(cfg: dict) -> list[str]:
    """Flags that should stop an auto_keep: nsfw/modern_ui plus junk groups that are actually enforced."""
    junk = [g for g, t in (cfg.get("junk_reject_prob") or {}).items() if t <= 1.0]
    return ["nsfw", "modern_ui", *junk]


def taste_nudge(flags: dict[str, float], cfg: dict) -> float:
    """Signed p_keep nudge from the people / device-only / empty-skyline zero-shot groups (taste_signals)."""
    w = cfg.get("taste_signals") or {}
    return (
        float(w.get("people_boost", 0.0)) * flags.get("people", 0.0)
        - float(w.get("device_only_penalty", 0.0)) * flags.get("device_only", 0.0)
        - float(w.get("empty_skyline_penalty", 0.0)) * flags.get("empty_skyline", 0.0)
    )


def bucket_for(
    p_keep: float, flags: dict[str, float], cfg: dict, p_base: float | None = None
) -> tuple[str, str]:
    """`p_keep` may include the taste nudge; rejection always looks at `p_base` (default p_keep), so taste
    signals alone can only move an item between auto_keep and ask_user, never into auto_reject."""
    t = cfg.get("triage", {})
    base = p_keep if p_base is None else p_base
    why = flag_reject_reason(flags, cfg)
    if why:
        # a detector firing on an image that otherwise looks like the user's taste is not trusted alone
        if base < t.get("flag_reject_max_p", 0.6):
            return AUTO_REJECT, why
        return ASK_USER, f"flag_{why.removeprefix('junk_')}"
    if base <= t.get("reject_max", 0.10):
        return AUTO_REJECT, "low_taste"
    top = max(((flags.get(g, 0.0), g) for g in blocking_flags(cfg)), default=(0.0, ""))
    if top[0] >= t.get("junk_block", 0.5):
        return ASK_USER, f"flag_{top[1]}"
    if p_keep >= t.get("keep_min", 0.85):
        return AUTO_KEEP, "high_taste"
    return ASK_USER, "uncertain"


def triage_embeddings(
    ids: list[str], emb: np.ndarray, scorer: Scorer, model: TasteModel | None, cfg: dict
) -> list[TriageItem]:
    if not len(ids):
        return []
    taste = scorer.taste(emb)
    p, prior, mp = blended_prob(emb, taste, model, cfg)
    flags = scorer.flags_of(emb)
    probs = scorer.theme_probs(emb)
    out = []
    for i, cid in enumerate(ids):
        f = {k: float(v[i]) for k, v in flags.items()}
        pb = float(p[i])
        pk = float(np.clip(pb + taste_nudge(f, cfg), 0.0, 1.0))
        b, why = bucket_for(pk, f, cfg, pb)
        out.append(
            TriageItem(
                cid,
                b,
                pk,
                float(prior[i]),
                None if mp is None else float(mp[i]),
                why,
                scorer.suggest(probs[i]),
                f,
                p_base=pb,
            )
        )
    return out


@dataclass
class Context:
    paths: Paths
    cfg: dict
    themes: dict
    scorer: Scorer
    cache: EmbCache
    embedder: object

    @property
    def model_path(self) -> Path:
        return self.paths.library / "taste_model.npz"


def make_context(paths: Paths, embedder) -> Context:
    cfg = load_yaml(paths.config / "scoring.yaml")
    themes = load_yaml(paths.config / "themes.yaml")["themes"]
    refs = sorted(p for p in paths.references.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    scorer = Scorer(embedder, themes, cfg, refs, paths.root)
    return Context(paths, cfg, themes, scorer, EmbCache(paths.candidates / "emb_cache.npz"), embedder)


def retrain(ctx: Context, lib: Library, store: CandidateStore) -> TasteModel | None:
    """Re-fit library/taste_model.npz from the user's manual decisions (never synthetic/auto labels)."""
    return train(lib, store.folder, store.items, ctx.cache, ctx.embedder, ctx.cfg, ctx.model_path, ctx.scorer)


def triage_pending(ctx: Context, store: CandidateStore) -> list[TriageItem]:
    """Triage every undecided candidate, best (highest p_keep) first."""
    ids = [i for i, c in store.items.items() if not c.get("status")]
    if not ids:
        return []
    emb = ctx.cache.get(ids, [store.folder / store.items[i]["file"] for i in ids], ctx.embedder)
    items = triage_embeddings(ids, emb, ctx.scorer, TasteModel.load(ctx.model_path), ctx.cfg)
    for it in items:
        it.query = store.items[it.id].get("query", "")
    items.sort(key=lambda t: -t.p_keep)
    return items


def auto_decisions(items: list[TriageItem]) -> dict[str, dict]:
    """Decisions for the confident buckets, marked auto so they are never used as training labels."""
    dec: dict[str, dict] = {}
    for it in items:
        if it.bucket == AUTO_KEEP:
            dec[it.id] = {"action": "keep", "tags": it.suggested, "auto": True}
        elif it.bucket == AUTO_REJECT:
            dec[it.id] = {"action": "reject", "auto": True, "reason": it.reason}
    return dec


def sort_uncertain(items: list[TriageItem]) -> list[TriageItem]:
    """Borderline first: ask_user items closest to p_keep = 0.5 (auto buckets after, also by closeness)."""
    return sorted(items, key=lambda t: (t.bucket != ASK_USER, abs(t.p_keep - 0.5)))

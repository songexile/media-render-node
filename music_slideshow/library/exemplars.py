"""Rank candidates by CLIP image-embedding similarity to the user's kept exemplars (MC-17).

Text prompts alone ranked generic gym selfies high (round 2 kept 3/90). This ranks by how much a
candidate *looks like* the images the user actually kept (e.g. library images tagged gym_aesthetic):

    score = 0.5 * mean(top-k cosine to the exemplars) + 0.5 * cosine to the exemplar centroid
            - W * mean(top-k cosine to the user's manual rejects)       (W = reject_weight, default 0.25)

W = 0, or no rejects, gives exactly the keep-only score. Rejects are the user's manual rejects for the
same theme (`manual_reject_ids`), so a candidate that looks like what the user turned down sinks.

The existing vetoes still apply: zero-shot junk / NSFW / UI flags (`flag_reject_reason`, same
thresholds as discover, plus the ranked theme's `theme_overrides` in config/scoring.yaml, e.g.
gym_aesthetic's own nudity check that treats shirtless gym / bodybuilder photos as negatives)
and near-duplicates (of an exemplar, or of a higher-ranked candidate).
Missing / unreadable files are skipped (never embedded, never ranked), as in discover (MC-16).
Embeddings come from caches first; only missing ones are computed (CPU) and written to one cache.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from ..discover.score import (
    _norm,
    embed_readable,
    flag_reject_reason,
    theme_scoring,
    theme_zero_shot_groups,
    zero_shot_prob,
)
from .embcache import EmbCache
from .index import Library

TOP_K = 3
REJECT_WEIGHT = 0.25  # modest: rejects nudge the order, keeps still decide it
SHEET_DUP_COSINE = 0.90  # stricter than discover's 0.95: a review sheet should not show the same shot twice


@dataclass
class Ranked:
    id: str
    score: float
    top_k_sim: float
    centroid_sim: float
    nearest_exemplar: str
    reject_reason: str | None = None
    near_dup_of: str | None = None
    flags: dict[str, float] = field(default_factory=dict)
    reject_sim: float = 0.0  # mean top-k cosine to the user's manual rejects (0 when none / W = 0)
    nearest_reject: str = ""
    p_keep: float | None = None  # MC-33 taste scorer (when the sheet is ordered by it)

    def to_dict(self) -> dict:
        return asdict(self)


def exemplar_ids(
    lib: Library, tags: Sequence[str] = ("gym_aesthetic",), manual_only: bool = True
) -> list[str]:
    """Library images carrying any of `tags`; by default only the user's manual keeps (not auto keeps)."""
    want = set(tags)
    out = []
    for cid, rec in lib.images.items():
        if not want & set(rec.get("tags", [])):
            continue
        if manual_only and rec.get("label_source", "manual") != "manual":
            continue
        out.append(cid)
    return sorted(out)


def manual_reject_ids(lib: Library, items: Mapping[str, Mapping], theme: str) -> list[str]:
    """Candidates the user rejected by hand for `theme`: status `rejected`, theme_hint `theme`, and a
    non-auto entry in the library rejection log (auto triage rejects never count as the user's taste)."""
    manual = {r["id"] for r in lib.data.get("rejections", []) if not r.get("auto")}
    return sorted(
        cid
        for cid, c in items.items()
        if c.get("status") == "rejected" and c.get("theme_hint") == theme and cid in manual
    )


def load_npz_cache(path: Path) -> dict[str, np.ndarray]:
    """{id: embedding} from an npz with `ids` + `emb` arrays (missing file -> {})."""
    path = Path(path)
    if not path.exists():
        return {}
    z = np.load(path, allow_pickle=False)
    if "ids" not in z.files or "emb" not in z.files:
        return {}
    return {str(k): np.asarray(v, np.float32) for k, v in zip(z["ids"], z["emb"], strict=True)}


def gather_embeddings(
    ids: Sequence[str],
    paths: Sequence[Path],
    sources: Iterable[Mapping[str, np.ndarray]],
    embedder=None,
    write_cache: EmbCache | None = None,
) -> tuple[list[str], np.ndarray, list[str]]:
    """Embeddings for `ids` (paths[i] is the image of ids[i]).

    Looks in `sources` (and `write_cache`) first. The rest are embedded with `embedder` if their file
    can be read, and stored in `write_cache`. Returns (ids_found, emb rows aligned with ids_found,
    ids_skipped). Missing/unreadable files without a cached embedding are skipped, never given a
    placeholder embedding.
    """
    pool: dict[str, np.ndarray] = {}
    for src in sources:
        for k, v in src.items():
            pool.setdefault(k, v)
    if write_cache is not None:
        for k, v in write_cache.emb.items():
            pool.setdefault(k, v)
    todo = [i for i, k in enumerate(ids) if k not in pool]
    if todo and embedder is not None:
        emb, ok = embed_readable(embedder, [Path(paths[i]) for i in todo])
        new_keys = [ids[todo[j]] for j in ok]
        for k, e in zip(new_keys, emb, strict=True):
            pool[k] = np.asarray(e, np.float32)
        if write_cache is not None and new_keys:
            write_cache.put(new_keys, np.asarray(emb))
    found = [k for k in ids if k in pool]
    skipped = [k for k in ids if k not in pool]
    if not found:
        return [], np.zeros((0, 1), np.float32), skipped
    return found, _norm(np.stack([pool[k] for k in found]).astype(np.float32)), skipped


def _top_k_mean(sims: np.ndarray, top_k: int) -> np.ndarray:
    k = max(1, min(int(top_k), sims.shape[1]))
    return np.sort(sims, axis=1)[:, -k:].mean(axis=1)


def exemplar_scores(
    emb: np.ndarray,
    ex_emb: np.ndarray,
    top_k: int = TOP_K,
    rej_emb: np.ndarray | None = None,
    reject_weight: float = 0.0,
) -> dict[str, np.ndarray]:
    """Per candidate: score, mean top-k cosine, centroid cosine, index of the nearest exemplar, and
    (with rejects) mean top-k cosine to the rejects + index of the nearest reject.

    score = 0.5 * top_k + 0.5 * centroid - reject_weight * reject_sim. With reject_weight 0 or no
    rejects the reject term is not computed at all, so the score is bit-for-bit the keep-only score.
    """
    n = len(emb)
    z = np.zeros(n, np.float32)
    if not n or not len(ex_emb):
        return {
            "score": z,
            "top_k": z,
            "centroid": z,
            "nearest": np.zeros(n, int),
            "reject_sim": z,
            "nearest_reject": np.full(n, -1),
        }
    emb, ex_emb = _norm(emb), _norm(ex_emb)
    sims = emb @ ex_emb.T
    top = _top_k_mean(sims, top_k)
    cen = emb @ _norm(ex_emb.mean(axis=0))
    score = 0.5 * top + 0.5 * cen
    rej_sim, near_rej = z, np.full(n, -1)
    if reject_weight and rej_emb is not None and len(rej_emb):
        rs = emb @ _norm(rej_emb).T
        rej_sim = _top_k_mean(rs, top_k)
        near_rej = rs.argmax(axis=1)
        score = score - float(reject_weight) * rej_sim
    return {
        "score": score,
        "top_k": top,
        "centroid": cen,
        "nearest": sims.argmax(axis=1),
        "reject_sim": rej_sim,
        "nearest_reject": near_rej,
    }


def rank_by_exemplars(
    ids: Sequence[str],
    emb: np.ndarray,
    ex_ids: Sequence[str],
    ex_emb: np.ndarray,
    flags: Mapping[str, Mapping[str, float]] | None = None,
    cfg: Mapping | None = None,
    top_k: int = TOP_K,
    dup_cosine: float = SHEET_DUP_COSINE,
    keep_dup_cosine: float | None = None,
    theme: str | None = None,
    rej_ids: Sequence[str] = (),
    rej_emb: np.ndarray | None = None,
    reject_weight: float = 0.0,
    order_scores: Mapping[str, float] | None = None,
) -> tuple[list[Ranked], list[Ranked]]:
    """Rank candidates (most like the exemplars first). Returns (accepted, vetoed).

    `order_scores` (MC-33: the taste scorer's p_keep per id) orders best-first by that score instead; the
    exemplar score is then the tie-break (then the id). Vetoes / near-dup checks are the same either way.

    With `rej_emb` (the user's manual rejects, ids `rej_ids`) and `reject_weight` W > 0 the score is
    lowered by W * mean top-k cosine to the rejects; the vetoes below are unchanged.

    Vetoes, in order: a junk/NSFW/UI flag at its auto-reject threshold (`cfg`, as in discover; with
    `theme`, its `theme_overrides` apply and `flags` must hold that theme's recomputed groups);
    near-duplicate of an exemplar (cosine >= keep_dup_cosine, default dup_cosine); near-duplicate
    of a higher-ranked accepted candidate (cosine >= dup_cosine). Exemplars are never ranked.
    """
    cfg = cfg or {}
    flags = flags or {}
    keep_dup = dup_cosine if keep_dup_cosine is None else keep_dup_cosine
    ex_set = set(ex_ids)
    sel = [i for i, k in enumerate(ids) if k not in ex_set]
    ids = [ids[i] for i in sel]
    emb = _norm(emb[sel]) if len(sel) else np.zeros((0, ex_emb.shape[1] if len(ex_emb) else 1), np.float32)
    ex_emb = _norm(ex_emb) if len(ex_emb) else ex_emb
    s = exemplar_scores(emb, ex_emb, top_k, rej_emb, reject_weight)
    if order_scores is not None:
        order = sorted(
            range(len(ids)),
            key=lambda i: (-float(order_scores.get(ids[i], -1.0)), -float(s["score"][i]), ids[i]),
        )
    else:
        order = sorted(range(len(ids)), key=lambda i: (-float(s["score"][i]), ids[i]))
    accepted: list[Ranked] = []
    vetoed: list[Ranked] = []
    acc_emb: list[np.ndarray] = []
    for i in order:
        f = {k: float(v) for k, v in (flags.get(ids[i]) or {}).items()}
        r = Ranked(
            ids[i],
            round(float(s["score"][i]), 5),
            round(float(s["top_k"][i]), 5),
            round(float(s["centroid"][i]), 5),
            ex_ids[int(s["nearest"][i])] if len(ex_ids) else "",
            flags=f,
            reject_sim=round(float(s["reject_sim"][i]), 5),
            nearest_reject=rej_ids[int(s["nearest_reject"][i])] if int(s["nearest_reject"][i]) >= 0 else "",
            p_keep=None if order_scores is None else round(float(order_scores.get(ids[i], -1.0)), 5),
        )
        why = flag_reject_reason(f, cfg, theme) if f else None
        if why:
            r.reject_reason = why
        elif len(ex_emb):
            ks = ex_emb @ emb[i]
            j = int(np.argmax(ks))
            if ks[j] >= keep_dup:
                r.reject_reason, r.near_dup_of = "near_duplicate_of_keep", ex_ids[j]
        if not r.reject_reason and acc_emb:
            cs = np.stack(acc_emb) @ emb[i]
            j = int(np.argmax(cs))
            if cs[j] >= dup_cosine:
                r.reject_reason, r.near_dup_of = "near_duplicate", accepted[j].id
        if r.reject_reason:
            vetoed.append(r)
        else:
            accepted.append(r)
            acc_emb.append(emb[i])
    return accepted, vetoed


def flags_for(emb: np.ndarray, ids: Sequence[str], flags_of: Callable[[np.ndarray], dict]) -> dict:
    """{id: {flag: prob}} from a Scorer.flags_of-style function (zero-shot groups on embeddings)."""
    if not len(ids):
        return {}
    fl = flags_of(emb)
    return {cid: {k: float(v[i]) for k, v in fl.items()} for i, cid in enumerate(ids)}


def theme_flags(
    found: Sequence[str],
    emb: np.ndarray,
    stored: Mapping[str, Mapping[str, float]],
    cfg: Mapping,
    theme: str | None,
    embed_texts: Callable[[list[str]], np.ndarray],
) -> tuple[dict[str, dict[str, float]], list[str]]:
    """Zero-shot flags for `found` (rows of `emb`) as the veto for `theme` needs them.

    Stored flags (`stored`, from scoring) are reused; items without any get every group computed; the
    groups the theme overrides (`theme_overrides` in scoring.yaml, e.g. gym_aesthetic's nudity check)
    are recomputed for everyone because the stored ones came from the global prompts. Returns
    (flags, recomputed group names). Text prompts are embedded with `embed_texts` only if needed.
    """
    flags = {cid: dict(stored[cid]) for cid in found if stored.get(cid)}
    need = [i for i, cid in enumerate(found) if cid not in flags]
    tcfg = theme_scoring(cfg, theme)
    redo = theme_zero_shot_groups(cfg, theme)
    groups = {k: v for k, v in tcfg.get("zero_shot", {}).items() if need or k in redo}
    if groups and len(found):
        zs = {k: (len(v["positive"]), embed_texts(v["positive"] + v["negative"])) for k, v in groups.items()}
        if need:
            flags.update(
                flags_for(
                    emb[need],
                    [found[i] for i in need],
                    lambda e: {k: zero_shot_prob(e, t, n) for k, (n, t) in zs.items()},
                )
            )
        if redo:
            fresh = flags_for(emb, found, lambda e: {k: zero_shot_prob(e, zs[k][1], zs[k][0]) for k in redo})
            for cid, f in fresh.items():
                flags.setdefault(cid, {}).update(f)
    return flags, redo

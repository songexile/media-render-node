"""Persist zero-shot taste flags (people, neon, device_only, empty_skyline) on library image records.

`make` ranks shot 1 from these (`hook.boosted_score`), so a hook video opens on a people/neon image instead
of a plain skyline. Flags come from the cached library embeddings (library/embeddings.npz): the backfill only
needs the CLIP *text* tower unless an image has no cached embedding. CPU only.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from ..discover.score import zero_shot_prob
from .index import Library

FLAG_GROUPS = ("people", "neon", "device_only", "empty_skyline")


def pick_flags(flags: dict[str, float] | None) -> dict[str, float]:
    """Only the taste groups, rounded (what is stored on a record)."""
    return {g: round(float(flags[g]), 4) for g in FLAG_GROUPS if flags and g in flags}


def compute_flags(
    emb: np.ndarray, scoring: dict, embedder, extra: dict[str, dict] | None = None
) -> list[dict[str, float]]:
    """Zero-shot group probabilities for each row of `emb`. `extra` = more groups (name -> {positive,
    negative}), e.g. the inline `opener.groups` of the styles."""
    zs = {**scoring.get("zero_shot", {}), **(extra or {})}
    cols: dict[str, np.ndarray] = {}
    for g in (*FLAG_GROUPS, *(extra or {})):
        if g in zs:
            spec = zs[g]
            text = embedder.embed_texts(list(spec["positive"]) + list(spec["negative"]))
            cols[g] = zero_shot_prob(emb, text, len(spec["positive"]))
    return [{g: round(float(v[i]), 4) for g, v in cols.items()} for i in range(len(emb))]


def missing_ids(lib: Library, extra: dict[str, dict] | None = None) -> list[str]:
    """Records without a complete set of taste flags (the base groups + any style `extra` groups)."""
    need = set(FLAG_GROUPS) | set(extra or {})
    return [i for i, r in lib.images.items() if not need <= set(r.get("flags") or {})]


def backfill(
    lib: Library,
    embedder,
    scoring: dict,
    force: bool = False,
    log: Callable[[str], None] = print,
    extra: dict[str, dict] | None = None,
) -> int:
    """Write `flags` onto records that lack them (all of them with force). Returns how many were written.

    Embeddings come from the library cache; images missing from it are embedded once and cached.
    Never changes keep/reject decisions, tags or scores.
    """
    ids = list(lib.images) if force else missing_ids(lib, extra)
    if not ids:
        return 0
    cached, cached_ids = lib.embeddings()
    row = {i: k for k, i in enumerate(cached_ids)}
    todo = [i for i in ids if i not in row]
    if todo:
        log(f"embedding {len(todo)} library images missing from the cache (CPU)")
        new = embedder.embed_images([Path(lib.path_of(i)) for i in todo])
        lib.add_embeddings(todo, new)
        cached, cached_ids = lib.embeddings()
        row = {i: k for k, i in enumerate(cached_ids)}
    emb = cached[[row[i] for i in ids]]
    for i, f in zip(ids, compute_flags(emb, scoring, embedder, extra), strict=True):
        lib.images[i]["flags"] = {**(lib.images[i].get("flags") or {}), **f}
    lib.save()
    return len(ids)

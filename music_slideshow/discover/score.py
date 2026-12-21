"""Taste + theme scoring and auto-reject (6.3), on top of a CLIP-style embedder.

`Embedder` is a tiny interface (embed_images / embed_texts -> L2-normalised float arrays) so
tests can use a deterministic fake and the real `OpenClipEmbedder` (CPU) is imported lazily.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image


class Embedder(Protocol):
    def embed_images(self, paths: Sequence[Path]) -> np.ndarray: ...
    def embed_texts(self, texts: Sequence[str]) -> np.ndarray: ...


def _norm(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9, None)


class UnreadableImagesError(ValueError):
    """Some images could not be opened; no placeholder embedding is ever made for them."""

    def __init__(self, failed: Sequence[Path]):
        self.failed = [Path(p) for p in failed]
        head = ", ".join(str(p) for p in self.failed[:3])
        more = f" (+{len(self.failed) - 3} more)" if len(self.failed) > 3 else ""
        super().__init__(f"{len(self.failed)} image(s) missing or unreadable: {head}{more}")


def is_readable_image(path: Path) -> bool:
    """True if the file exists and PIL can identify it (cheap header check, no full decode)."""
    try:
        with Image.open(Path(path)) as im:
            im.verify()
    except Exception:
        return False
    return True


def embed_readable(embedder: Embedder, paths: Sequence[Path]) -> tuple[np.ndarray, list[int]]:
    """Embed only the images that can be read. Returns (embeddings, indices into `paths`).

    Uses the embedder's own `embed_paths` when it has one (OpenClipEmbedder), otherwise
    pre-filters with `is_readable_image`. Missing/unreadable files never get an embedding.
    """
    paths = [Path(p) for p in paths]
    if hasattr(embedder, "embed_paths"):
        emb, ok = embedder.embed_paths(paths)
        return emb, list(ok)
    ok = [i for i, p in enumerate(paths) if is_readable_image(p)]
    return embedder.embed_images([paths[i] for i in ok]), ok


class OpenClipEmbedder:
    def __init__(self, model: str = "ViT-B-32", pretrained: str = "laion2b_s34b_b79k", batch: int = 32):
        import open_clip
        import torch

        self.torch = torch
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(model, pretrained=pretrained)
        self.model.eval()
        self.tok = open_clip.get_tokenizer(model)
        self.batch = batch

    def embed_paths(self, paths) -> tuple[np.ndarray, list[int]]:
        """Embed the readable images; returns (embeddings, indices of `paths` that were embedded).

        A file that is missing or fails to open is reported by its absence from the indices; it
        never gets a placeholder (a blank tensor would embed identically for every failure and
        look like a near-duplicate of every other failure).
        """
        out, ok = [], []
        with self.torch.no_grad():
            for i in range(0, len(paths), self.batch):
                ims = []
                for k, p in enumerate(paths[i : i + self.batch], start=i):
                    try:
                        with Image.open(p) as im:
                            ims.append(self.preprocess(im.convert("RGB")))
                    except Exception:
                        continue
                    ok.append(k)
                if ims:
                    f = self.model.encode_image(self.torch.stack(ims))
                    out.append(f.float().numpy())
        return (_norm(np.concatenate(out)) if out else np.zeros((0, 512), np.float32)), ok

    def embed_images(self, paths):
        """One row per path; raises UnreadableImagesError instead of inventing embeddings."""
        emb, ok = self.embed_paths(paths)
        if len(ok) != len(paths):
            okset = set(ok)
            raise UnreadableImagesError([p for k, p in enumerate(paths) if k not in okset])
        return emb

    def embed_texts(self, texts):
        with self.torch.no_grad():
            f = self.model.encode_text(self.tok(list(texts)))
        return _norm(f.float().numpy())


@dataclass
class Scored:
    id: str
    taste: float
    themes: dict[str, float]  # theme -> probability
    suggested: list[str]
    reject_reason: str | None = None
    flags: dict[str, float] = field(default_factory=dict)
    near_dup_of: str | None = None


def softmax(x: np.ndarray, t: float) -> np.ndarray:
    z = x * t
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def zero_shot_prob(img_emb: np.ndarray, text_emb: np.ndarray, n_pos: int, temp: float = 100.0) -> np.ndarray:
    """Probability mass on the first n_pos prompts, softmax over all prompts."""
    logits = img_emb @ text_emb.T * temp
    logits -= logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    return (e / e.sum(axis=1, keepdims=True))[:, :n_pos].sum(axis=1)


def theme_scoring(cfg: Mapping, theme: str | None) -> dict:
    """`cfg` with `theme_overrides[theme]` applied (other themes / no theme: `cfg` unchanged).

    Top-level keys of the override (e.g. nsfw_prob) replace the global ones; its `zero_shot` groups
    replace the global groups of the same name (e.g. gym_aesthetic's own nsfw prompts). Flags scored
    with the global prompts are NOT valid for an overridden group: recompute them
    (`theme_zero_shot_groups`) before calling `flag_reject_reason(..., theme=...)`.
    """
    out = dict(cfg)
    ov = (cfg.get("theme_overrides") or {}).get(theme) if theme else None
    if not ov:
        return out
    for k, v in ov.items():
        if k == "zero_shot":
            out["zero_shot"] = {**(cfg.get("zero_shot") or {}), **v}
        else:
            out[k] = v
    return out


def theme_zero_shot_groups(cfg: Mapping, theme: str | None) -> list[str]:
    """Zero-shot groups whose prompts `theme` overrides (their flags must be recomputed for it)."""
    ov = (cfg.get("theme_overrides") or {}).get(theme) if theme else None
    return sorted((ov or {}).get("zero_shot") or {})


def flag_reject_reason(flags: dict[str, float], cfg: Mapping, theme: str | None = None) -> str | None:
    """First zero-shot flag at/above its configured auto-reject threshold (nsfw, ui, watermark, junk_*).

    With `theme`, that theme's `theme_overrides` thresholds apply (flags must come from its prompts).
    """
    cfg = theme_scoring(cfg, theme)
    for key, thr in (
        ("nsfw", cfg.get("nsfw_prob", 0.8)),
        ("watermark", cfg.get("watermark_prob", 0.8)),
        ("modern_ui", cfg.get("modern_ui_prob", 0.8)),
    ):
        if key in flags and flags[key] >= thr:
            return key
    for grp, thr in (cfg.get("junk_reject_prob") or {}).items():
        if flags.get(grp, 0.0) >= thr:
            return f"junk_{grp}"
    return None


class Scorer:
    def __init__(
        self,
        embedder: Embedder,
        themes: dict,
        scoring: dict,
        references: Sequence[Path],
        root: Path = Path("."),
    ):
        self.emb, self.cfg = embedder, scoring
        self.skipped: list[str] = []
        self.ref_emb = embed_readable(embedder, list(references))[0] if references else np.zeros((0, 1))
        self.theme_names = list(themes)
        centroids = []
        for name in self.theme_names:
            t = themes[name]
            vecs = [embedder.embed_texts(t.get("prompts", [name]))]
            imgs = [Path(root) / p for p in t.get("reference_images", []) if (Path(root) / p).exists()]
            if imgs:
                img_emb = embed_readable(embedder, imgs)[0]
                if len(img_emb):
                    vecs.append(img_emb)
            centroids.append(_norm(np.concatenate(vecs).mean(axis=0)))
        self.theme_emb = np.stack(centroids)
        self.zs = {
            k: (len(v["positive"]), embedder.embed_texts(v["positive"] + v["negative"]))
            for k, v in scoring.get("zero_shot", {}).items()
        }

    def taste(self, emb: np.ndarray) -> np.ndarray:
        if len(self.ref_emb) == 0:
            return np.zeros(len(emb))
        sims = emb @ self.ref_emb.T
        k = min(int(self.cfg.get("taste_top_k", 2)), sims.shape[1])
        return np.sort(sims, axis=1)[:, -k:].mean(axis=1)

    def theme_probs(self, emb: np.ndarray) -> np.ndarray:
        if not len(emb):
            return np.zeros((0, len(self.theme_names)))
        temp = self.cfg.get("theme_temperature", 100.0)
        return np.stack([softmax(e @ self.theme_emb.T, temp) for e in emb])

    def suggest(self, prob_row: np.ndarray) -> list[str]:
        order = np.argsort(-prob_row)
        sugg = [self.theme_names[j] for j in order[:2] if prob_row[j] >= self.cfg.get("theme_min_prob", 0.25)]
        if not sugg and len(order):
            sugg = [self.theme_names[order[0]]]
        return sugg

    def flags_of(self, emb: np.ndarray) -> dict[str, np.ndarray]:
        return {k: zero_shot_prob(emb, t, n) for k, (n, t) in self.zs.items()}

    def score(
        self,
        ids: Sequence[str],
        paths: Sequence[Path],
        known_emb: np.ndarray | None = None,
        known_ids: Sequence[str] = (),
    ) -> list[Scored]:
        """Score candidates. known_emb/known_ids = embeddings already in the library (dedupe).

        Missing/unreadable files are skipped (not scored, not returned); their ids are left in
        `self.skipped` so callers can count them. They never take part in near-duplicate checks.
        """
        c = self.cfg
        emb, ok = embed_readable(self.emb, list(paths))
        okset = set(ok)
        self.skipped = [cid for k, cid in enumerate(ids) if k not in okset]
        ids = [ids[k] for k in ok]
        taste = self.taste(emb)
        probs = self.theme_probs(emb)
        flags = self.flags_of(emb)
        out: list[Scored] = []
        seen_emb = [] if known_emb is None else list(known_emb)
        seen_ids = list(known_ids)
        for i, cid in enumerate(ids):
            sugg = self.suggest(probs[i])
            s = Scored(
                cid,
                float(taste[i]),
                {n: float(p) for n, p in zip(self.theme_names, probs[i], strict=False)},
                sugg,
                flags={k: float(v[i]) for k, v in flags.items()},
            )
            if seen_emb:
                sims = np.stack(seen_emb) @ emb[i]
                j = int(np.argmax(sims))
                if sims[j] >= c.get("near_duplicate_cosine", 0.95):
                    s.reject_reason, s.near_dup_of = "near_duplicate", seen_ids[j]
            if not s.reject_reason:
                s.reject_reason = flag_reject_reason(s.flags, c)
            seen_emb.append(emb[i])
            seen_ids.append(cid)
            out.append(s)
        return out


def save_scores(path: Path, scored: Sequence[Scored]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps([asdict(s) for s in scored], indent=1))


def load_scores(path: Path) -> list[Scored]:
    return [Scored(**d) for d in json.loads(Path(path).read_text())]


class HashEmbedder:
    """Deterministic fake for tests: image -> colour-histogram vector, text -> hashed vector."""

    dim = 48

    def embed_images(self, paths):
        out = []
        for p in paths:
            a = np.asarray(Image.open(p).convert("RGB").resize((32, 32))).reshape(-1, 3)
            v = np.concatenate([np.histogram(a[:, c], bins=16, range=(0, 255))[0] for c in range(3)]).astype(
                np.float32
            )
            out.append(v)
        return _norm(np.stack(out)) if out else np.zeros((0, self.dim), np.float32)

    def embed_texts(self, texts):
        out = []
        for t in texts:
            seed = int(hashlib.sha1(t.encode()).hexdigest()[:8], 16)
            out.append(np.random.default_rng(seed).random(self.dim).astype(np.float32))
        return _norm(np.stack(out))

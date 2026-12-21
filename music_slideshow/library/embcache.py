"""On-disk cache of image embeddings keyed by a stable string (candidate id, file stem...)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np


class EmbCache:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.emb: dict[str, np.ndarray] = {}
        if self.path.exists():
            z = np.load(self.path, allow_pickle=False)
            self.emb = {str(k): v for k, v in zip(z["ids"], z["emb"], strict=True)}

    def get(self, keys: Sequence[str], paths: Sequence[Path], embedder) -> np.ndarray:
        """Embeddings for keys; missing ones are computed with `embedder` and cached (saved)."""
        missing = [i for i, k in enumerate(keys) if k not in self.emb]
        if missing:
            new = embedder.embed_images([Path(paths[i]) for i in missing])
            for i, e in zip(missing, new, strict=True):
                self.emb[keys[i]] = np.asarray(e, np.float32)
            self.save()
        if not keys:
            return np.zeros((0, 1), np.float32)
        return np.stack([self.emb[k] for k in keys])

    def put(self, keys: Sequence[str], emb: np.ndarray) -> None:
        for k, e in zip(keys, emb, strict=True):
            self.emb[k] = np.asarray(e, np.float32)
        self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        keys = sorted(self.emb)
        if keys:
            np.savez(self.path, emb=np.stack([self.emb[k] for k in keys]), ids=np.array(keys))

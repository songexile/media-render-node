"""Deterministic fake CLIP embedder for tests: 2-D space, image colour decides the direction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

JUNK = (220, 30, 30)  # red image => "junk" direction
GOOD = (30, 30, 220)  # blue image => "photo" direction


class FakeEmbedder:
    """Images: junk-ness = red share; text: 'JUNK...' -> [1,0], everything else -> [0,1]."""

    def __init__(self, dim: int = 8):
        self.dim = dim

    def embed_images(self, paths):
        out = []
        for p in paths:
            a = np.asarray(Image.open(Path(p)).convert("RGB"), np.float32).reshape(-1, 3).mean(axis=0)
            j = a[0] / 255.0
            v = np.zeros(self.dim, np.float32)
            v[0], v[1] = j, 1 - j
            # extra dims carry a little image-specific signal (blue/green) so a classifier can learn
            v[2], v[3] = a[2] / 255.0, a[1] / 255.0
            out.append(v / np.linalg.norm(v))
        return np.stack(out) if out else np.zeros((0, self.dim), np.float32)

    def embed_texts(self, texts):
        out = []
        for t in texts:
            v = np.zeros(self.dim, np.float32)
            v[0 if t.startswith("JUNK") else 1] = 1.0
            out.append(v)
        return np.stack(out)

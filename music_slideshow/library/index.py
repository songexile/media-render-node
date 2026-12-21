"""library/index.json: approved images, tags, scores, usage history, rejection log."""

from __future__ import annotations

import datetime as _dt
import json
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np


def today() -> str:
    return _dt.date.today().isoformat()


class Library:
    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.path = self.folder / "index.json"
        self.emb_path = self.folder / "embeddings.npz"
        self.data: dict[str, Any] = {"images": {}, "rejections": [], "clips": []}
        if self.path.exists():
            self.data.update(json.loads(self.path.read_text(encoding="utf-8")))
        self.migrate()

    def migrate(self) -> int:
        """Mark placeholder images (no real source query, or the 'demo' query) `synthetic: true`.

        Idempotent; persisted on the next save(). Returns how many records were newly marked.
        """
        n = 0
        for rec in self.images.values():
            if "synthetic" in rec:
                continue
            q = (rec.get("source") or {}).get("query")
            if not q or q == "demo":
                rec["synthetic"] = True
                n += 1
        return n

    def synthetic_ids(self) -> list[str]:
        return [i for i, r in self.images.items() if r.get("synthetic")]

    def prune_synthetic(self, delete_files: bool = True) -> list[str]:
        """Remove synthetic records (and their files/embeddings). Caller decides when to call."""
        ids = self.synthetic_ids()
        for i in ids:
            f = self.path_of(i)
            if delete_files and f.is_file():
                f.unlink()
            del self.images[i]
        old, old_ids = self.embeddings()
        if len(old_ids) and set(ids) & set(old_ids):
            keep = [k for k, i in enumerate(old_ids) if i not in set(ids)]
            np.savez(self.emb_path, emb=old[keep], ids=np.array([old_ids[k] for k in keep]))
        return ids

    # -- persistence
    def save(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)

    @property
    def images(self) -> dict[str, dict]:
        return self.data["images"]

    # -- images
    def add_image(
        self,
        src: Path,
        cid: str,
        tags: Sequence[str],
        score: float,
        source: dict,
        date: str | None = None,
        label_source: str = "manual",
        flags: dict[str, float] | None = None,
    ) -> dict:
        self.folder.mkdir(parents=True, exist_ok=True)
        dest = self.folder / "images" / f"{cid}{Path(src).suffix.lower()}"
        dest.parent.mkdir(exist_ok=True)
        shutil.copy2(src, dest)
        rec = {
            "file": f"images/{dest.name}",
            "tags": list(tags),
            "score": round(float(score), 4),
            "source": source,
            "date_added": date or today(),
            "label_source": label_source,  # manual = user decision (trainable); auto = suggested by the model
        }
        if flags:
            rec["flags"] = dict(flags)  # zero-shot people/neon/... (hook ranking, see library/flags.py)
        self.images[cid] = rec
        return rec

    def path_of(self, cid: str) -> Path:
        return self.folder / self.images[cid]["file"]

    def retag(self, cid: str, tags: Sequence[str]) -> None:
        self.images[cid]["tags"] = list(tags)

    def log_rejection(
        self, cid: str, reason: str, score: float, query: str, auto: bool, date: str | None = None
    ) -> None:
        self.data["rejections"].append(
            {
                "id": cid,
                "reason": reason,
                "score": round(float(score), 4),
                "query": query,
                "auto": auto,
                "date": date or today(),
            }
        )

    # -- embeddings (for near-duplicate checks against the library)
    def embeddings(self):
        if not self.emb_path.exists():
            return np.zeros((0, 1), np.float32), []
        z = np.load(self.emb_path, allow_pickle=False)
        return z["emb"], [str(i) for i in z["ids"]]

    def add_embeddings(self, ids: Sequence[str], emb: np.ndarray) -> None:
        old, old_ids = self.embeddings()
        if len(old_ids):
            emb = np.concatenate([old, emb])
            ids = list(old_ids) + list(ids)
        self.folder.mkdir(parents=True, exist_ok=True)
        np.savez(self.emb_path, emb=emb, ids=np.array(list(ids)))

    # -- usage history (Sprint 3 writes clips; Sprint 2 reads counts)
    def record_clip(
        self, track: str, theme: str, image_ids: Sequence[str], seed: int, date: str | None = None
    ) -> None:
        self.data["clips"].append(
            {"date": date or today(), "track": track, "theme": theme, "images": list(image_ids), "seed": seed}
        )

    def recently_used(self, last_n_clips: int) -> set:
        used = set()
        for c in self.data["clips"][-last_n_clips:] if last_n_clips > 0 else []:
            used.update(c["images"])
        return used

    def fresh_ids(self, theme: str, last_n_clips: int = 10) -> list[str]:
        used = self.recently_used(last_n_clips)
        return [
            i
            for i, r in self.images.items()
            if theme in r["tags"] and i not in used and not r.get("synthetic")
        ]

    def counts_per_theme(self, last_n_clips: int = 10) -> dict[str, dict[str, int]]:
        themes = sorted({t for r in self.images.values() if not r.get("synthetic") for t in r["tags"]})
        return {
            t: {
                "total": sum(t in r["tags"] and not r.get("synthetic") for r in self.images.values()),
                "fresh": len(self.fresh_ids(t, last_n_clips)),
            }
            for t in themes
        }

"""Query generator (6.1) + query learning (6.5)."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np


def generate(
    templates: dict, theme: str | None = None, n_per_theme: int = 30, seed: int = 0
) -> list[tuple[str, str]]:
    """Return [(theme, query)]: subjects x places x era operators, some with amateur signals."""
    rng = np.random.default_rng(seed)
    eras = templates.get("era_operators", ["before:2011"])
    amateur = templates.get("amateur_signals", [])
    out: list[tuple[str, str]] = []
    for name, t in templates["themes"].items():
        if theme and name != theme:
            continue
        combos = list(itertools.product(t["subjects"], t.get("places", [""])))
        order = rng.permutation(len(combos))[:n_per_theme]
        seen = set()
        for k, idx in enumerate(order):
            subj, place = combos[idx]
            parts = [subj, place]
            if amateur and k % 2 == 1:  # half get an amateur signal
                parts.append(amateur[int(rng.integers(len(amateur)))])
            parts.append(eras[int(rng.integers(len(eras)))])
            q = " ".join(p for p in parts if p)
            if q not in seen:
                seen.add(q)
                out.append((name, q))
    return out


def write_queries(path: Path, queries: list[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# theme | query   (edit freely; lines starting with # are ignored)"]
    lines += [f"{t} | {q}" for t, q in queries]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_queries(path: Path, theme: str | None = None) -> list[tuple[str, str]]:
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "|" not in line:
            continue
        t, q = (s.strip() for s in line.split("|", 1))
        if q and (theme is None or t == theme):
            out.append((t, q))
    return out


class QueryStats:
    """Per-query hit rate: kept / shown, persisted as JSON (library/query_stats.json)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.data: dict[str, dict[str, int]] = {}
        if self.path.exists():
            self.data = json.loads(self.path.read_text())

    def _row(self, q: str) -> dict[str, int]:
        return self.data.setdefault(q, {"searches": 0, "shown": 0, "kept": 0})

    def record_search(self, q: str) -> None:
        self._row(q)["searches"] += 1

    def record_shown(self, q: str, n: int = 1) -> None:
        self._row(q)["shown"] += n

    def record_kept(self, q: str, n: int = 1) -> None:
        self._row(q)["kept"] += n

    def hit_rate(self, q: str, prior: float = 0.25, strength: float = 4.0) -> float:
        """Smoothed hit rate; unseen queries get the prior (so they still get explored)."""
        r = self.data.get(q)
        if not r:
            return prior
        if self.is_dead(q):
            return 0.0
        return (r["kept"] + prior * strength) / (r["shown"] + strength)

    def is_dead(self, q: str) -> bool:
        """Searched but nothing came back (0 shown, 0 kept): the query phrasing does not work."""
        r = self.data.get(q)
        return r is not None and r["searches"] > 0 and r["shown"] == 0 and r["kept"] == 0

    def keeps_per_search(self, q: str) -> float:
        r = self.data.get(q)
        return r["kept"] / r["searches"] if r and r["searches"] > 0 else 0.0

    def proven(self) -> list[tuple[str, float]]:
        """Queries that produced keeps, best keeps-per-search first."""
        rows = [(q, self.keeps_per_search(q)) for q, r in self.data.items() if r["kept"] > 0]
        return sorted(rows, key=lambda x: (-x[1], x[0]))

    def rank(self, queries: list[tuple[str, str]]) -> list[tuple[str, str]]:
        """Best-performing first, dead (0-result) queries last; stable for ties (keeps file order)."""
        return sorted(queries, key=lambda tq: (self.is_dead(tq[1]), -self.hit_rate(tq[1])))

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=1, sort_keys=True))

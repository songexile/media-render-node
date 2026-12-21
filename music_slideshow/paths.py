"""Standard locations (all relative to a root dir, default cwd) and YAML loaders."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class Paths:
    root: Path = Path(".")

    @property
    def config(self):
        return self.root / "config"

    @property
    def references(self):
        return self.root / "references"

    @property
    def media(self):
        return self.root / "media"

    @property
    def candidates(self):
        return self.media / "candidates"

    @property
    def queries_file(self):
        return self.media / "queries.txt"

    @property
    def review_dir(self):
        return self.media / "review"

    @property
    def library(self):
        return self.root / "library"

    @property
    def out(self):
        return self.root / "out"


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}

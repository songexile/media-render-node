"""Live render progress: one small JSON file (the source of truth) plus an optional terminal bar.

`variants`, `render` and `make` create a `RenderProgress` and hand its `frame` method to the encoder as the
usual `progress(i, n_total)` callback (`render.render_plan` fires it every 15 frames), and `variant_event`
as the `on_variant("start"|"done", index, path)` hook. The file is rewritten atomically (temp file in the
same folder + fsync + os.replace) at most every `min_interval` seconds while frames are encoded, and at
once on every stage / variant change, so readers (the clips picker's Renders panel) never see half a file.

Default path: `<--out>/progress/current.json` (= `out/progress/current.json`). The file is kept after the
job: the last job stays visible as finished (`done: true`, or `done: true` + `error`). Shape:

    {"job_id": "2026-12-01T11:20:00Z-variants", "command": "variants", "song": "audio/x.mp3", "pid": 123,
     "stage": "analysing|planning|title|rendering|done|error", "percent": 42, "variant_percent": 84,
     "variant": 1, "of": 2, "variant_id": "v01", "file": "out/x/variants/v01.mp4",
     "eta_seconds": 18, "started_at": "...Z", "updated_at": "...Z", "done": false, "error": null,
     "variants": [{"id": "v01", "percent": 100, "done": true, "file": "out/x/variants/v01.mp4"}, ...]}

`percent` is the whole job (finished variants + the current one's share), `variant_percent` the current
variant. `eta_seconds` is a best-effort estimate from the encode time so far (null until ~1 %).
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

STAGES = ("analysing", "planning", "title", "rendering", "done", "error")  # title = MC-26 title card frames
STALE_SECONDS = 30.0
MIN_INTERVAL = 0.3


def default_path(out_dir: str | Path) -> Path:
    return Path(out_dir) / "progress" / "current.json"


def _iso(t: float | None = None) -> str:
    d = _dt.datetime.fromtimestamp(time.time() if t is None else t, _dt.UTC)
    return d.strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write_json(path: Path, data: Any) -> None:
    """Write JSON to a temp file in the same folder, fsync, then rename over `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1, default=str)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def read_progress(path: Path, now: float | None = None) -> dict[str, Any] | None:
    """The progress JSON with a computed `stale` flag (not done and untouched for STALE_SECONDS), or None
    when the file is missing / unreadable / not an object."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    stale = False
    if not data.get("done"):
        try:
            upd = _dt.datetime.strptime(str(data.get("updated_at")), "%Y-%m-%dT%H:%M:%SZ")
            age = (time.time() if now is None else now) - upd.replace(tzinfo=_dt.UTC).timestamp()
            stale = age > STALE_SECONDS
        except ValueError:
            stale = True
    data["stale"] = stale
    return data


class RenderProgress:
    """Tracks one job. `frame(i, n)` is the encoder callback; `variant_event` the per-variant hook.

    Writing never raises into the render: an OSError on the progress file is reported once on stderr and
    the render carries on. `quiet=True` = no terminal bar (the JSON is still written)."""

    def __init__(
        self,
        path: Path | None,
        command: str,
        song: str | Path | None = None,
        *,
        quiet: bool = False,
        min_interval: float = MIN_INTERVAL,
        clock: Callable[[], float] = time.monotonic,
        bar_file: Any = None,
    ):
        self.path = Path(path) if path is not None else None
        self.clock = clock
        self.min_interval = min_interval
        self.quiet = quiet
        self._bar: Any = None
        self._bar_file = bar_file
        self._last_write = float("-inf")
        self._t_render: float | None = None
        self._warned = False
        self.active = False  # nothing is written until start(): bad input / --dry-run keep the last job
        started = _iso()
        self.data: dict[str, Any] = {
            "job_id": f"{started}-{command}",
            "command": command,
            "song": str(song) if song is not None else None,
            "pid": os.getpid(),
            "stage": "analysing",
            "percent": 0,
            "variant_percent": 0,
            "variant": 0,
            "of": 0,
            "variant_id": None,
            "file": None,
            "eta_seconds": None,
            "started_at": started,
            "updated_at": started,
            "done": False,
            "error": None,
            "variants": [],
        }

    def start(self, song: str | Path | None = None, stage: str = "analysing") -> None:
        """Real work begins: stamp the job and write the first file."""
        started = _iso()
        self.active = True
        self.data.update(job_id=f"{started}-{self.data['command']}", started_at=started, stage=stage)
        if song is not None:
            self.data["song"] = str(song)
        self.write(force=True)

    # ------------------------------------------------------------------ state

    def plan(self, ids: list[str], files: list[str | None] | None = None) -> None:
        """Known variant ids (and output files if known) before rendering starts."""
        files = files or [None] * len(ids)
        self.data["variants"] = [
            {"id": i, "percent": 0, "done": False, "file": f} for i, f in zip(ids, files, strict=True)
        ]
        self.data["of"] = len(ids)
        self.write(force=True)

    def stage(self, name: str) -> None:
        self.data["stage"] = name
        self.write(force=True)

    def _entry(self, index: int) -> dict[str, Any]:
        vs = self.data["variants"]
        while len(vs) < index:
            vs.append({"id": f"v{len(vs) + 1:02d}", "percent": 0, "done": False, "file": None})
        self.data["of"] = max(self.data["of"], len(vs))
        return vs[index - 1]

    def variant_event(self, event: str, index: int, path: str | Path | None = None) -> None:
        """`on_variant` hook: ("start", i, path) before variant i (1-based), ("done", i, path) after."""
        e = self._entry(index)
        if path is not None:
            e["file"] = str(path)
        if event == "start":
            if self._t_render is None:
                self._t_render = self.clock()
            e.update(percent=0, done=False)
            self.data.update(
                stage="rendering", variant=index, variant_id=e["id"], file=e["file"], variant_percent=0
            )
            self._bar_start()
        elif event == "done":
            e.update(percent=100, done=True)
            self.data["variant_percent"] = 100
        self._recompute()
        self.write(force=True)
        self._bar_sync()

    def frame(self, i: int, n_total: int) -> None:
        """Encoder callback (fired every 15 frames)."""
        if self.data["variant"] == 0:  # no start hook seen: treat as variant 1
            self.variant_event("start", 1)
        pct = max(0, min(99, int(i * 100 / n_total))) if n_total > 0 else 0
        e = self._entry(self.data["variant"])
        e["percent"] = pct
        self.data["variant_percent"] = pct
        self._recompute()
        self._bar_sync()
        self.write()

    def _recompute(self) -> None:
        vs = self.data["variants"]
        n = max(1, self.data["of"], len(vs))
        total = sum(100 if v["done"] else v["percent"] for v in vs)
        pct = total / n
        self.data["percent"] = int(min(100, pct))
        eta = None
        if self._t_render is not None and 1 <= pct < 100:
            el = self.clock() - self._t_render
            eta = int(round(el * (100 - pct) / pct))
        self.data["eta_seconds"] = eta if pct < 100 else 0

    def finish(self, **extra: Any) -> None:
        for v in self.data["variants"]:
            if v["file"] and not v["done"] and Path(v["file"]).is_file():
                v.update(done=True, percent=100)
        self.data.update(stage="done", done=True, percent=100, eta_seconds=0, **extra)
        if self.data["variant"]:
            self.data["variant_percent"] = 100
        self.write(force=True)
        self.close_bar()

    def fail(self, message: str) -> None:
        self.data.update(stage="error", done=True, error=str(message)[:300], eta_seconds=None)
        self.write(force=True)
        self.close_bar()

    # ------------------------------------------------------------------ output

    def write(self, force: bool = False) -> None:
        if self.path is None or not self.active:
            return
        now = self.clock()
        if not force and now - self._last_write < self.min_interval:
            return
        self._last_write = now
        self.data["updated_at"] = _iso()
        try:
            atomic_write_json(self.path, self.data)
        except OSError as e:
            if not self._warned:
                self._warned = True
                print(f"warning: cannot write progress file {self.path}: {e}", file=sys.stderr)

    def _bar_start(self) -> None:
        if self.quiet:
            return
        from tqdm import tqdm

        if self._bar is None:
            self._bar = tqdm(
                total=100,
                unit="%",
                leave=False,
                file=self._bar_file or sys.stderr,
                bar_format="{desc} {percentage:3.0f}%|{bar}| {postfix}",
            )
        self._bar.set_description_str(
            f"{self.data['variant_id']} ({self.data['variant']}/{self.data['of']})", refresh=False
        )

    def _bar_sync(self) -> None:
        if self._bar is None:
            return
        self._bar.update(max(0, self.data["percent"] - self._bar.n))
        eta = self.data["eta_seconds"]
        post = f"variant {self.data['variant_percent']}%" + (f", eta {eta}s" if eta else "")
        self._bar.set_postfix_str(post, refresh=True)

    def close_bar(self) -> None:
        if self._bar is not None:
            self._bar.close()
            self._bar = None

    # ------------------------------------------------------------------ context manager

    def __enter__(self) -> RenderProgress:
        return self

    def __exit__(self, et, ev, tb) -> None:
        if et is None:
            if not self.data["done"]:
                self.finish()
        elif not self.data["done"]:
            if et is KeyboardInterrupt:
                self.fail("interrupted")
            else:
                msg = getattr(ev, "message", None) or str(ev) or et.__name__
                self.fail(f"{et.__name__}: {msg}")
        self.close_bar()

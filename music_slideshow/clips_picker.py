"""clips picker: a small LAN web page to preview harvest moments and pick numbers (no quality scoring).

`python -m music_slideshow clips picker [--host 0.0.0.0] [--port 8765] [--sheet latest]` serves ONE page
(`picker.html`, next to this module) for the `moments.json` of a `clips harvest`. The grid shows the same
numbers as the contact sheets; hover (desktop) or tap (phone) plays the moment muted and looped.

Picks live on the server in `<harvest dir>/picks.json` ({"kept": [3, 40], "updated": "...Z"}), written
atomically (temp file + rename), so a refresh, another browser or a phone on the LAN see the same keeps.
"Save to library" calls `clips_harvest.keep_moments(..., keep="3 40", drop=None)`, the same code path as
`clips harvest-keep --keep "3 40" --no-scan`: copy only, CLIP tagging is left to `library clips scan`.

API (JSON in and out; POST/PUT need `Content-Type: application/json`):
  GET  /api/moments   every moment (n, page, source, start, end, duration, thumb + video URLs) + picks
  GET  /api/picks     {"kept": [...], "updated": ..., "total": N}
  PUT  /api/picks     {"kept": [3, 40]}               replace the whole keep list
  POST /api/picks     {"add": [3], "remove": [40]}    change some numbers (what the page sends per click)
  POST /api/save      {"dry_run": true|false}          keep_moments on the saved picks (empty = refused)
  POST /api/tags      {"numbers": [12], "vibes": ["gym"], "op": "add" | "remove"}: the USER's tag change
                      (MC-32), saved server-side in media/shots/tags.json (source user; it always wins over
                      CLIP and a re-tag never overwrites it). Numbers = the moment numbers of this page
                      (library clips 9001+). Unknown vibe / number = 400 and nothing is written.
Vibe tags (MC-32): /api/moments also carries each moment's effective tags (`tags`: auto from CLIP with a
confidence, or the user's), the catalogue `flag` (near_dup / static: info only), the vibe vocabulary + counts
(`vibes`, `tag_counts`) and `library`: approved clips that are not harvest moments (grabs, 9001+; tags only,
no keep button). Tags never approve anything: keeps / Save are exactly as before.
  GET  /api/progress  the live render progress (`out/progress/current.json`, see progress.py) for the
                      Renders panel: {"ok", "idle", "job": {...} | null}; each variant gets a `url` when its
                      mp4 can be served (read-only; a missing file = idle payload, never an error)
Unknown numbers = 400 and picks.json is not touched.
Taste sort (MC-33): /api/moments also carries `taste` (p_keep, "most like your keeps", from
media/shots/taste_scores.json written by `taste score`) and `taste_rank` per moment; the page's sort control
orders the grid by it (unscored last). Display order only: keeps / Save / tags are unchanged.

Security: this is a LAN tool, not a public internet app (no login). Only files under the harvest dir are
served, and only `moments/*.mp4`, `thumbs/*.jpg`, `sheet_NN.jpg`, `moments.json` and `picks.json` there
(never logs, scripts, media/, .env or anything else). Paths are resolved (symlinks followed) and must stay
inside the harvest dir. Finished renders are served read-only as `/out/<path>.mp4`: only `.mp4` files whose
resolved path stays inside the app's `out/` directory (no dot-folders, no `..`, no symlink escape).
Video supports HTTP Range (206) for Safari / iOS. Writes need a JSON content type and a matching Origin
when the browser sends one, so another web site cannot post to it.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import re
import socket
import tempfile
import threading
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from . import clips_harvest as HV
from . import progress as PG

PICKS_NAME = "picks.json"
TASTE_SCORES = "taste_scores.json"  # MC-33: written by `taste score` into the shot pool dir
PAGE_FILE = Path(__file__).with_name("picker.html")
MAX_BODY = 1 << 20
CHUNK = 1 << 16
SCAN_NOTE = (
    "copied only, not tagged yet: run `python -m music_slideshow library clips scan` later "
    "(CLIP tags only; nothing is rejected)"
)
TYPES = {".mp4": "video/mp4", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".json": "application/json"}
SHEET_RE = re.compile(r"sheet_\d+\.jpg")
RANGE_RE = re.compile(r"bytes=(\d*)-(\d*)")


class PickerError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def _now() -> str:
    return _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write_json(path: Path, data: Any) -> None:
    """Write JSON to a temp file in the same folder, fsync, then rename over `path`."""
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


class PickerState:
    """One harvest: its moments, the picks file, where Save copies to and where the log entry goes."""

    def __init__(
        self,
        side: Path,
        clips_dir: Path,
        picks_log: Path | None = None,
        log: Callable[[str], None] = print,
        out_root: Path | None = None,
        progress_path: Path | None = None,
        pool_dir: Path | None = None,
        config_dir: Path | None = None,
        token: str = "",
    ):
        self.token = token
        self.side = Path(side)
        self.root = self.side.parent.resolve()
        self.doc = json.loads(self.side.read_text())
        if self.doc.get("kind") != HV.KIND:
            raise HV.HarvestError("bad_sidecar", f"{self.side} is not a clips harvest sidecar")
        self.by_n: dict[int, dict] = {int(m["n"]): m for m in self.doc["moments"]}
        self.clips_dir = Path(clips_dir)
        self.picks_path = self.root / PICKS_NAME
        self.picks_log = picks_log
        self.log = log
        self.lock = threading.Lock()  # picks.json read-modify-write
        self.save_lock = threading.Lock()  # one library copy at a time
        # finished renders: mp4s under the app's out/ dir (default ./out) are served as /out/<rel path>
        self.out_root = Path(out_root if out_root is not None else Path.cwd() / "out").resolve()
        self.progress_path = Path(progress_path) if progress_path else PG.default_path(self.out_root)
        # MC-32 Tags view: the shot pool + vibe vocabulary (None = the view says "no shot pool")
        self.pool_dir = Path(pool_dir).resolve() if pool_dir else None
        self.config_dir = Path(config_dir) if config_dir else None
        self.tags_lock = threading.Lock()
        self._pool_cache: tuple[int, dict] | None = None
        self._taste_cache: tuple[int, dict] | None = None

    # ---------------------------------------------------------------- picks

    def read_picks(self) -> dict[str, Any]:
        try:
            raw = json.loads(self.picks_path.read_text())
        except FileNotFoundError:
            raw = {}
        except (OSError, ValueError) as e:
            self.log(f"warning: {self.picks_path} unreadable ({e}); starting with no picks")
            raw = {}
        kept = sorted({int(n) for n in raw.get("kept", []) if isinstance(n, int) and n in self.by_n})
        return {"kept": kept, "updated": raw.get("updated"), "total": len(self.by_n)}

    def _check(self, nums: Any, field: str) -> list[int]:
        if not isinstance(nums, list) or not all(type(n) is int for n in nums):
            raise PickerError(400, "bad_request", f"`{field}` must be a list of moment numbers")
        bad = sorted(set(nums) - set(self.by_n))
        if bad:
            lo, hi = min(self.by_n), max(self.by_n)
            raise PickerError(
                400, "bad_numbers", f"unknown number(s) {bad} (this harvest has {lo}-{hi}); nothing saved"
            )
        return nums

    def write_picks(self, kept: list[int]) -> dict[str, Any]:
        data = {"kept": sorted(set(kept)), "updated": _now(), "sidecar": str(self.side)}
        atomic_write_json(self.picks_path, data)
        return {"kept": data["kept"], "updated": data["updated"], "total": len(self.by_n)}

    def set_picks(self, body: dict) -> dict[str, Any]:
        """PUT {"kept": [...]} replaces; POST {"add": [...], "remove": [...]} edits. Validated first."""
        with self.lock:
            if "kept" in body:
                return self.write_picks(self._check(body["kept"], "kept"))
            add = self._check(body.get("add", []), "add")
            remove = self._check(body.get("remove", []), "remove")
            if not add and not remove:
                raise PickerError(400, "bad_request", 'send {"kept": [...]} or {"add"/"remove": [...]}')
            kept = (set(self.read_picks()["kept"]) | set(add)) - set(remove)
            return self.write_picks(sorted(kept))

    # ---------------------------------------------------------------- page data

    def moments_payload(self) -> dict[str, Any]:
        rows = []
        for n in sorted(self.by_n):
            m = self.by_n[n]
            th = Path(m["thumb"]).name if m.get("thumb") else None
            rows.append(
                {
                    "n": n,
                    "page": m.get("page"),
                    "source": m.get("source", ""),
                    "start": m.get("start"),
                    "end": m.get("end"),
                    "duration": m.get("duration"),
                    "width": m.get("width"),
                    "height": m.get("height"),
                    "short": bool(m.get("short")),
                    # a few harvest thumbs may be missing: the page shows a "play to see" placeholder
                    "thumb": f"/thumbs/{th}" if th and (self.root / "thumbs" / th).is_file() else None,
                    "video": f"/moments/{Path(m['moment_file']).name}",
                }
            )
        tp = self.tags_payload()
        for r in rows:
            t = tp["tags"].get(str(r["n"])) or {}
            r["tags"] = t.get("tags") or []
            r["flag"] = t.get("flag")
            if r["thumb"] is None and t.get("thumb"):
                r["thumb"] = t["thumb"]  # a missing harvest thumb: the catalogue's middle frame
        taste = self.taste_payload()
        tm = taste.pop("moments", {}) if taste else {}
        for r in rows:
            t = tm.get(str(r["n"])) or {}
            r["taste"] = t.get("p_keep")  # MC-33 "most like your keeps" (None = not scored)
            r["taste_rank"] = t.get("rank")  # 1 = the unreviewed moment most like your approved clips
        sources: dict[str, int] = {}
        for r in rows:
            sources[r["source"]] = sources.get(r["source"], 0) + 1
        return {
            "taste": taste or None,
            "vibes": tp["vibes"],
            "tag_counts": tp["tag_counts"],
            "library": tp["library"],
            "tags_error": tp.get("tags_error"),
            "name": self.root.name,
            "sidecar": str(self.side),
            "total": len(rows),
            "sources": [{"source": s, "count": c} for s, c in sorted(sources.items())],
            "moments": rows,
            "picks": self.read_picks(),
            "clips_dir": str(self.clips_dir),
        }

    # ---------------------------------------------------------------- taste sort (MC-33)

    def taste_payload(self) -> dict[str, Any]:
        """<pool>/taste_scores.json (written by `taste score`): per moment p_keep + rank. {} when absent or
        unreadable (the page then only offers the number order). Re-read when the file changes."""
        if self.pool_dir is None:
            return {}
        p = self.pool_dir / TASTE_SCORES
        try:
            key = p.stat().st_mtime_ns
        except OSError:
            return {}
        if self._taste_cache is None or self._taste_cache[0] != key:
            try:
                doc = json.loads(p.read_text())
            except (OSError, ValueError):
                return {}
            self._taste_cache = (key, doc)
        doc = self._taste_cache[1]
        return {
            "updated": doc.get("updated"),
            "model_trained_at": doc.get("model_trained_at"),
            "method": doc.get("method"),
            "scored": doc.get("scored"),
            "moments": dict(doc.get("moments") or {}),
        }

    # ---------------------------------------------------------------- save

    def save(self, dry_run: bool) -> dict[str, Any]:
        """keep_moments on the saved picks: the harvest-keep path (copy only, no CLIP scan)."""
        with self.save_lock:
            kept = self.read_picks()["kept"]
            if not kept:
                raise PickerError(400, "empty", "no moments kept yet: nothing to save (nothing applied)")
            keep = " ".join(str(n) for n in kept)
            try:
                res = HV.keep_moments(self.side, self.clips_dir, keep, None, None, dry_run, log=self.log)
            except HV.HarvestError as e:
                status = 400 if e.exit_code == 2 else 500
                raise PickerError(status, e.code, e.message) from None
            res.update(action="clips-picker-save", scanned=False, note=SCAN_NOTE)
            if not dry_run and self.picks_log is not None and self.picks_log.parent.is_dir():
                with self.picks_log.open("a", encoding="utf-8") as f:
                    f.write(HV.picks_entry(res, self.by_n, f"clips picker, keep {keep!r}"))
                res["picks_log"] = str(self.picks_log)
            return res

    # ---------------------------------------------------------------- vibe tags (MC-32)

    def _pool(self) -> tuple[dict, dict, dict]:
        from . import shots as SH
        from . import vibes as VB

        if self.pool_dir is None or not (self.pool_dir / SH.INDEX_NAME).is_file():
            raise PickerError(404, "no_pool", "no tag catalogue yet (run: shots build, shots tag)")
        vocab = VB.load_vocab(self.config_dir) if self.config_dir else {}
        if not vocab:
            raise PickerError(404, "no_vibes", "no vibe vocabulary (config/themes.yaml `vibes:`)")
        p = self.pool_dir / SH.INDEX_NAME
        key = p.stat().st_mtime_ns
        if self._pool_cache is None or self._pool_cache[0] != key:
            self._pool_cache = (key, SH.load_pool(self.pool_dir))
        return self._pool_cache[1], VB.load_user(self.pool_dir), vocab

    def tags_payload(self) -> dict[str, Any]:
        """Per number: effective tags + flag + catalogue thumb; library (non-harvest approved) rows; vocab."""
        from . import vibes as VB

        try:
            doc, user, vocab = self._pool()
        except PickerError as e:
            return {"tags_error": e.message, "vibes": [], "tag_counts": {}, "tags": {}, "library": []}
        tags: dict[str, dict] = {}
        library = []
        for k, sh in doc["shots"].items():
            eff = VB.effective(sh, user.get(k))
            th = [f"/shots/thumbs/{Path(t).name}" for t in sh.get("thumbs") or [] if "/shots/" in str(t)]
            row = {
                "tags": eff,
                "flag": sh.get("flag"),
                "thumb": th[1] if len(th) > 1 else (th[0] if th else None),
            }
            if sh.get("origin") == "library":
                library.append(
                    {
                        "n": sh["n"],
                        "source": sh.get("source", ""),
                        "start": sh.get("start"),
                        "end": sh.get("end"),
                        "duration": sh.get("duration"),
                        **row,
                    }
                )
            else:
                tags[k] = row
        return {
            "vibes": list(vocab),
            "tag_counts": VB.counts(doc, user),
            "tags": tags,
            "library": sorted(library, key=lambda r: int(r["n"])),
        }

    def set_tags(self, body: dict) -> dict[str, Any]:
        from . import vibes as VB

        nums, vibes, op = body.get("numbers"), body.get("vibes"), body.get("op")
        if not isinstance(nums, list) or not all(type(n) is int for n in nums):
            raise PickerError(400, "bad_request", "`numbers` must be a list of shot numbers")
        if not isinstance(vibes, list) or not all(isinstance(v, str) for v in vibes):
            raise PickerError(400, "bad_request", "`vibes` must be a list of vibe names")
        if op not in ("add", "remove"):
            raise PickerError(400, "bad_request", '`op` must be "add" or "remove"')
        doc, _user, vocab = self._pool()
        assert self.pool_dir is not None
        with self.tags_lock:
            try:
                res = VB.apply_user(self.pool_dir, nums, vibes, op, vocab, doc=doc)
            except VB.TagError as e:
                raise PickerError(400, "bad_tag", e.message) from None
        self.log(f"tags: {op} {res['vibes']} on {res['numbers']} (user)")
        return {
            "op": op,
            "numbers": res["numbers"],
            "vibes": res["vibes"],
            "tags": {str(n): t for n, t in res["effective"].items()},
        }

    def shot_thumb(self, url_path: str) -> Path | None:
        """`/shots/thumbs/shNNNN_K.jpg` -> the pool thumbnail, or None (= 404)."""
        if self.pool_dir is None or "\x00" in url_path or "\\" in url_path:
            return None
        m = re.fullmatch(r"/shots/thumbs/(sh\d{4,}_[0-2]\.jpg)", url_path)
        if not m:
            return None
        try:
            p = (self.pool_dir / "thumbs" / m.group(1)).resolve()
        except (OSError, RuntimeError):
            return None
        if not p.is_relative_to(self.pool_dir) or not p.is_file():
            return None
        return p

    # ---------------------------------------------------------------- render progress

    def file_url(self, file: Any) -> str | None:
        """URL for a rendered file named in the progress JSON, or None if the picker would not serve it."""
        if not isinstance(file, str) or not file or "\x00" in file:
            return None
        try:
            p = Path(file)
            p = (p if p.is_absolute() else Path.cwd() / p).resolve()
        except (OSError, RuntimeError, ValueError):
            return None
        from urllib.parse import quote

        if p.is_relative_to(self.out_root):
            rel = p.relative_to(self.out_root).as_posix()
            if self.out_file("/out/" + rel) == p:
                return "/out/" + quote(rel)
        if p.is_relative_to(self.root):
            rel = p.relative_to(self.root).as_posix()
            if self.static_file("/" + rel) == p:
                return "/" + quote(rel)
        return None

    def progress_payload(self) -> dict[str, Any]:
        job = PG.read_progress(self.progress_path)
        if job is None:
            return {"idle": True, "job": None, "message": "No render running."}
        for v in job.get("variants") or []:
            if isinstance(v, dict):
                v["url"] = self.file_url(v.get("file")) if v.get("done") else None
        job["file_url"] = None  # the current file is still being written; links only for done variants
        idle = bool(job.get("done")) or bool(job.get("stale"))
        return {"idle": idle, "job": job}

    # ---------------------------------------------------------------- files

    def out_file(self, url_path: str) -> Path | None:
        """`/out/<rel>.mp4` -> a finished render inside the app's out/ dir, or None (= 404)."""
        if "\x00" in url_path or "\\" in url_path or not url_path.startswith("/out/"):
            return None
        parts = url_path[len("/out/") :].split("/")
        if not parts or any(p in ("", ".", "..") or p.startswith(".") for p in parts):
            return None
        if Path(parts[-1]).suffix.lower() != ".mp4":
            return None
        try:
            p = self.out_root.joinpath(*parts).resolve()
        except (OSError, RuntimeError, ValueError):
            return None
        if not p.is_relative_to(self.out_root) or p.suffix.lower() != ".mp4" or not p.is_file():
            return None
        return p

    def static_file(self, url_path: str) -> Path | None:
        """The file for a URL path, or None (= 404). Only the allow-listed harvest files are served."""
        if "\x00" in url_path or "\\" in url_path:
            return None
        parts = url_path.lstrip("/").split("/")
        if any(p in ("", ".", "..") for p in parts):
            return None
        if len(parts) == 2:
            folder, name = parts
            if (folder, Path(name).suffix.lower()) not in (("moments", ".mp4"), ("thumbs", ".jpg")):
                return None
        elif len(parts) == 1:
            name = parts[0]
            if not (SHEET_RE.fullmatch(name) or name in (HV.SIDE_NAME, PICKS_NAME)):
                return None
        else:
            return None
        try:
            p = self.root.joinpath(*parts).resolve()
        except (OSError, RuntimeError):
            return None
        if not p.is_relative_to(self.root) or not p.is_file():
            return None
        return p


# -------------------------------------------------------------------- HTTP


class Handler(BaseHTTPRequestHandler):
    server_version = "ClipsPicker/1"
    state: PickerState  # set on the subclass made by make_server

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 (stdlib signature)
        print(f"{self.address_string()} - [{self.log_date_time_string()}] {format % args}", flush=True)

    # ---------------------------------------------------------------- helpers

    def _path(self) -> str:
        from urllib.parse import unquote

        raw = self.path.split("?", 1)[0].split("#", 1)[0]
        return unquote(raw)

    def _send_json(self, status: int, data: Any) -> None:
        body = json.dumps(data, default=str).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _error(self, status: int, code: str, message: str) -> None:
        self._send_json(status, {"ok": False, "error": {"code": code, "message": message}})

    def _body(self) -> dict:
        ctype = self.headers.get("Content-Type", "").split(";")[0].strip().lower()
        if ctype != "application/json":
            raise PickerError(415, "bad_content_type", "send Content-Type: application/json")
        origin = self.headers.get("Origin")
        if origin and origin != "null":
            from urllib.parse import urlsplit

            if urlsplit(origin).netloc != self.headers.get("Host", ""):
                raise PickerError(403, "bad_origin", "cross-site request refused")
        try:
            n = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            n = -1
        if n < 0 or n > MAX_BODY:
            raise PickerError(400, "bad_request", "missing or too large body")
        try:
            data = json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            raise PickerError(400, "bad_json", "body is not valid JSON") from None
        if not isinstance(data, dict):
            raise PickerError(400, "bad_json", "body must be a JSON object")
        return data

    def _send_file(self, p: Path, live: bool = False) -> None:
        """`live` = no-store (renders under out/ are overwritten by the next batch with the same name)."""
        size = p.stat().st_size
        start, end = 0, size - 1
        status = HTTPStatus.OK
        rng = self.headers.get("Range")
        if rng:
            m = RANGE_RE.fullmatch(rng.strip())
            if m and (m.group(1) or m.group(2)):
                a, b = m.group(1), m.group(2)
                if a:
                    start, end = int(a), min(int(b), size - 1) if b else size - 1
                else:  # suffix: the last N bytes
                    start = max(0, size - int(b))
                if start >= size or start > end:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                status = HTTPStatus.PARTIAL_CONTENT
            # anything else (multi-range, other units): ignore it and send the whole file
        length = end - start + 1 if size else 0
        self.send_response(status)
        self.send_header("Content-Type", TYPES.get(p.suffix.lower(), "application/octet-stream"))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        live = live or p.name in (PICKS_NAME, HV.SIDE_NAME)
        self.send_header("Cache-Control", "no-store" if live else "max-age=3600")
        self.end_headers()
        if self.command == "HEAD" or not length:
            return
        with p.open("rb") as f:
            f.seek(start)
            left = length
            while left > 0:
                chunk = f.read(min(CHUNK, left))
                if not chunk:
                    break
                self.wfile.write(chunk)
                left -= len(chunk)

    # ---------------------------------------------------------------- verbs

    def _authorized(self) -> bool:
        token = getattr(self.state, "token", "") or ""
        if not token:
            return True
        if self._path() in ("/healthz", "/health"):
            return True
        header = self.headers.get("Authorization", "")
        if header == f"Bearer {token}":
            return True
        query = self.path.split("?", 1)[1] if "?" in self.path else ""
        from urllib.parse import parse_qs

        got = parse_qs(query).get("token", [""])[0]
        return got == token

    def _guard(self, fn: Callable[[], None]) -> None:
        try:
            if not self._authorized():
                raise PickerError(401, "unauthorized", "missing or invalid bearer token")
            fn()
        except PickerError as e:
            self._error(e.status, e.code, e.message)
        except (BrokenPipeError, ConnectionResetError):
            pass  # the browser dropped a video request (scrolling / hover out): normal

    def do_GET(self) -> None:
        self._guard(self._get)

    def do_HEAD(self) -> None:
        self._guard(self._get)

    def do_PUT(self) -> None:
        self._guard(self._write)

    def do_POST(self) -> None:
        self._guard(self._write)

    def _get(self) -> None:
        path = self._path()
        if path in ("/healthz", "/health"):
            self._send_json(200, {"ok": True, "service": "clips-picker"})
            return
        if path == "/songs" or path.startswith("/songs/"):  # songs1: song pages (additive, songs_web.py)
            from .optional import load

            SW = load("songs_web")
            if SW is None:
                self._error(404, "not_found", "not found")
                return
            SW.get(self, path)
            return
        if path in ("/", "/index.html"):
            body = PAGE_FILE.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)
        elif path == "/api/moments":
            self._send_json(200, {"ok": True, **self.state.moments_payload()})
        elif path == "/api/picks":
            self._send_json(200, {"ok": True, **self.state.read_picks()})
        elif path == "/api/progress":
            self._send_json(200, {"ok": True, **self.state.progress_payload()})
        elif path.startswith("/shots/"):
            p = self.state.shot_thumb(path)
            if p is None:
                self._error(404, "not_found", "not found")
            else:
                self._send_file(p)
        else:
            is_out = path.startswith("/out/")
            p = self.state.out_file(path) if is_out else self.state.static_file(path)
            if p is None:
                self._error(404, "not_found", "not found")
            else:
                self._send_file(p, live=is_out)

    def _write(self) -> None:
        path = self._path()
        if path.startswith("/songs/"):  # songs1: Mark posted / Undo on the song pages
            from .optional import load

            SW = load("songs_web")
            if SW is None:
                self._error(404, "not_found", "not found")
                return
            SW.post(self, path)
            return
        if path == "/api/picks":
            self._send_json(200, {"ok": True, **self.state.set_picks(self._body())})
        elif path == "/api/tags" and self.command == "POST":
            self._send_json(200, {"ok": True, **self.state.set_tags(self._body())})
        elif path == "/api/save" and self.command == "POST":
            body = self._body()
            dry = body.get("dry_run", True)
            if not isinstance(dry, bool):
                raise PickerError(400, "bad_request", "`dry_run` must be true or false")
            self._send_json(200, {"ok": True, **self.state.save(dry)})
        else:
            self._error(404, "not_found", "not found")


def make_server(state: PickerState, host: str, port: int, token: str = "") -> ThreadingHTTPServer:
    state.token = token
    handler = type("PickerHandler", (Handler,), {"state": state})
    srv = ThreadingHTTPServer((host, port), handler)
    srv.daemon_threads = True
    return srv


def lan_ip() -> str | None:
    """This machine's LAN address (a UDP connect sends no packet), or None."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))
            ip = str(s.getsockname()[0])
            return None if ip.startswith("127.") else ip
    except OSError:
        return None


def urls(host: str, port: int) -> list[str]:
    if host in ("0.0.0.0", "", "::"):
        out = [f"http://127.0.0.1:{port}"]
        ip = lan_ip()
        if ip:
            out.append(f"http://{ip}:{port}")
        return out
    return [f"http://{host}:{port}"]


def run_server(state: PickerState, host: str, port: int, token: str = "") -> None:
    """Serve until Ctrl-C."""
    srv = make_server(state, host, port, token=token)
    real_port = srv.server_address[1]
    print(f"clips picker: {len(state.by_n)} moments from {state.side}; picks -> {state.picks_path}")
    if token:
        print("bearer token required (Authorization: Bearer … or ?token=)", flush=True)
    if host in ("0.0.0.0", "", "::") and not token:
        print("WARNING: bound on all interfaces without a token; keep this on a trusted LAN only", flush=True)
    for u in urls(host, int(real_port)):
        print(f"listening on {u}", flush=True)
    print("Ctrl-C to stop", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("stopped", flush=True)
    finally:
        srv.server_close()

"""Fetch (6.2): run queries through a search client, download candidates robustly.

SerpAPI is only touched through `SearchClient`; tests and offline use inject a fake or a
fixture replayer, so no searches are spent. `max_searches` is a hard cap.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol
from urllib.parse import urlsplit

import requests
from PIL import Image

from .image_result import ImageResult

USER_AGENT = "Mozilla/5.0 (compatible; music_slideshow/0.1; personal research)"
CONNECT_TIMEOUT = 4.0  # seconds to open the connection
READ_TIMEOUT = 8.0  # seconds of silence allowed between reads
TOTAL_TIMEOUT = 20.0  # wall-clock cap per download, so a slow-drip site cannot stall a worker
MAX_BYTES = 15 * 1024 * 1024
# Downloads are I/O-bound (threads mostly wait on sockets), so 16 fits a 4-core / 3.8 GB box: each worker
# holds at most one image (MAX_BYTES 15 MB raw + one decode), CLIP / overlay process counts are separate.
# 24 is a hard cap so a typo cannot open hundreds of sockets. Config: `discover:` in config/scoring.yaml.
DOWNLOAD_WORKERS = 16  # default images downloaded at once; results are still applied in source order
MAX_DOWNLOAD_WORKERS = 24
SEARCH_WORKERS = 10  # searches in flight at once (each is one blocking HTTPS call); max_searches still caps
MAX_SEARCH_WORKERS = 16
HOST_FAIL_LIMIT = 3  # discover default: N consecutive source-order failures of a host -> skip the rest


class SearchClient(Protocol):
    searches: int

    def search(self, query: str, page: int = 0) -> list[ImageResult]: ...


class SerpApiClient:
    """Real client. Each search() call costs one SerpAPI search; counted in .searches."""

    def __init__(self, api_key: str, tbs: str | None = None):
        from ..optional import load

        searcher = load("scraper.image_searcher")
        if searcher is None:
            raise RuntimeError("live search client is not installed in this checkout")
        self._s = searcher.ImageSearcher(api_key, tbs=tbs)
        self.searches = 0
        self.tbs = tbs
        self._lock = threading.Lock()  # fetch runs searches concurrently

    @property
    def errors(self) -> list[dict]:
        """[{query, error}] for calls that failed (redacted; the key never appears)."""
        return list(self._s.errors)

    def search(self, query: str, page: int = 0) -> list[ImageResult]:
        with self._lock:
            self.searches += 1
        return self._s.search(query, page)


def serpapi_account(api_key: str, get: Callable | None = None) -> dict:
    """Remaining SerpAPI credits from the free account endpoint (it does not spend a search).

    Returns only whitelisted numbers (searches left, month usage, plan size) and any renewal date; never
    the key, the e-mail or the account id. Errors are redacted. `get` = requests.get (tests inject a fake)."""
    get = get or requests.get
    try:
        r = get("https://serpapi.com/account.json", params={"api_key": api_key}, timeout=20)
        r.raise_for_status()
        doc = r.json()
    except Exception as e:  # noqa: BLE001 - reported, never raised with the key in it
        return {"ok": False, "error": redact_key(f"{type(e).__name__}: {e}", api_key)}
    keep = (
        "total_searches_left",
        "plan_searches_left",
        "extra_credits",
        "this_month_usage",
        "searches_per_month",
    )
    out: dict = {"ok": True, **{k: doc[k] for k in keep if isinstance(doc.get(k), int | float)}}
    for k, v in doc.items():
        if "renew" in k.lower() and isinstance(v, str) and len(v) <= 40 and api_key not in v:
            out[k] = v
    return out


def redact_key(text: str, key: str | None) -> str:
    """`text` with the key (and any api_key=... query value) replaced by ***."""
    if key:
        text = text.replace(key, "***")
    return re.sub(r"(api_key=)[^&\s'\"]+", r"\1***", text)


class FixtureClient:
    """Replays recorded SerpAPI JSON (a dict query->response, or one response for any query)."""

    def __init__(self, fixture: Path):
        data = json.loads(Path(fixture).read_text(encoding="utf-8"))
        self.by_query = data if "images_results" not in data else None
        self.single = data if self.by_query is None else None
        self.searches = 0
        self._lock = threading.Lock()

    def search(self, query: str, page: int = 0) -> list[ImageResult]:
        with self._lock:
            self.searches += 1
        resp: dict = self.single if self.single is not None else (self.by_query or {}).get(query, {})
        return [ImageResult(r) for r in resp.get("images_results", [])]


@dataclass
class Candidate:
    id: str
    file: str
    sha1: str
    query: str
    theme_hint: str
    source_url: str
    page_title: str
    page_url: str
    width: int
    height: int


Getter = Callable[[str], tuple[bytes, str]]  # url -> (content, content_type)


def http_get(url: str) -> tuple[bytes, str]:
    deadline = time.monotonic() + TOTAL_TIMEOUT
    with requests.get(
        url, timeout=(CONNECT_TIMEOUT, READ_TIMEOUT), headers={"User-Agent": USER_AGENT}, stream=True
    ) as r:
        r.raise_for_status()
        ctype = r.headers.get("Content-Type", "").split(";")[0].strip().lower()
        if not ctype.startswith("image/"):
            raise ValueError(f"not an image: content-type {ctype!r}")
        buf = bytearray()
        for chunk in r.iter_content(64 * 1024):
            buf += chunk
            if len(buf) > MAX_BYTES:
                raise ValueError("image too large")
            if time.monotonic() > deadline:
                raise TimeoutError(f"download took longer than {TOTAL_TIMEOUT:.0f}s")
    return bytes(buf), ctype


@dataclass
class _Download:
    data: bytes
    width: int
    height: int
    fmt: str


def _download(get: Getter, url: str) -> _Download | str:
    """Worker: fetch + decode one image.

    Returns a `_Download` on success, `"timeout"` on a wall-clock/read timeout,
    or `"failed"` on any other error (never raises into the pool).
    """
    try:
        data, _ctype = get(url)
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            w, h = im.size
            fmt = (im.format or "JPEG").lower()
    except TimeoutError:
        return "timeout"
    except Exception:
        return "failed"
    return _Download(data, w, h, fmt)


class CandidateStore:
    """media/candidates/: images named <sha1[:12]>.<ext> + index.json (metadata, dedupe by hash)."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.index_path = self.folder / "index.json"
        self.items: dict[str, dict] = {}
        if self.index_path.exists():
            self.items = json.loads(self.index_path.read_text())
        self.hashes = {v["sha1"] for v in self.items.values()}

    def save(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        self.index_path.write_text(json.dumps(self.items, indent=1))


def clamp_workers(n: int | None, default: int = DOWNLOAD_WORKERS) -> int:
    """Download pool size, clamped to [1, MAX_DOWNLOAD_WORKERS]; None -> `default`."""
    return max(1, min(MAX_DOWNLOAD_WORKERS, int(default if n is None else n)))


def fetch_settings(scoring: dict | None, workers: int | None = None) -> dict:
    """`discover:` knobs from config/scoring.yaml; an explicit `workers` (CLI flag) wins. Clamped."""
    cfg = (scoring or {}).get("discover") or {}
    default = clamp_workers(cfg.get("download_workers"), DOWNLOAD_WORKERS)
    return dict(
        workers=clamp_workers(workers, default),
        search_workers=max(1, min(MAX_SEARCH_WORKERS, int(cfg.get("search_workers", SEARCH_WORKERS)))),
        host_fail_limit=max(0, int(cfg.get("host_fail_limit", HOST_FAIL_LIMIT))),
    )


def url_host(url: str) -> str:
    return (urlsplit(url).hostname or "").lower()


def fetch_candidates(
    queries: list[tuple[str, str]],
    client: SearchClient,
    store: CandidateStore,
    max_searches: int,
    get: Getter = http_get,
    min_short_side: int = 150,
    per_query: int | None = None,
    on_search: Callable | None = None,
    stats=None,
    workers: int = DOWNLOAD_WORKERS,
    search_workers: int = SEARCH_WORKERS,
    host_fail_limit: int = 0,
) -> dict:
    """Run up to max_searches queries; returns counters. Never exceeds max_searches.

    Pipeline (MC-31): the searches run concurrently (`search_workers` at a time) and each query's
    downloads are queued on the shared pool (`workers`, clamped to [1, 24]) the moment its results
    return. Keep / too_small / dup / store decisions are still made strictly in source order (query
    list order, then the client's result order), so the same inputs always give the same candidate
    ids, files and counters whatever order searches or downloads finish in.

    Host fail-fast (`host_fail_limit` N > 0; run_discover passes config, default 3): walking that same
    source order, after N consecutive failures (failed/timeout) of one host its later URLs are not
    downloaded and are counted as `skipped_host` (one that was already in flight is discarded, also
    `skipped_host`). 0 = off. `on_search` fires in query order.
    """
    counts: dict = dict(
        searches=0, results=0, downloaded=0, dup=0, too_small=0, failed=0, timeouts=0, skipped_host=0
    )
    counts["tripped_hosts"] = []
    counts["queries_sent"] = [q for _t, q in list(queries)[: max(0, int(max_searches))]]
    store.folder.mkdir(parents=True, exist_ok=True)
    workers = clamp_workers(workers)
    run_q = list(queries)[: max(0, int(max_searches))]
    lock = threading.Lock()
    tripped: set[str] = set()  # only the source-order pass below adds to it
    span: dict[str, float] = {"search_s": 0.0}  # + dl_first / dl_last / search_last once they happen

    def download(url: str) -> _Download | str:
        with lock:
            if url_host(url) in tripped:
                return "skipped"
            span.setdefault("dl_first", time.perf_counter())
        try:
            return _download(get, url)
        finally:
            with lock:
                span["dl_last"] = time.perf_counter()

    t_fetch = time.perf_counter()
    n_search = max(1, min(int(search_workers), len(run_q) or 1))
    with (
        ThreadPoolExecutor(max_workers=workers, thread_name_prefix="fetch") as pool,
        ThreadPoolExecutor(max_workers=n_search, thread_name_prefix="search") as spool,
    ):

        def search(q: str):
            t0 = time.perf_counter()
            try:
                results = [r for r in client.search(q) if r.is_valid]
            finally:
                t1 = time.perf_counter()
                with lock:
                    span["search_s"] += t1 - t0
                    span["search_last"] = t1
            todo = results[:per_query]
            # downloads start now, without waiting for the other searches
            return results, todo, [pool.submit(download, r.url) for r in todo]

        searches = []
        for _theme, q in run_q:  # submitted (and recorded) in query order
            if stats is not None:
                stats.record_search(q)
            searches.append(spool.submit(search, q))
        counts["searches"] = len(searches)

        fails: dict[str, int] = {}
        for k, ((theme, q), sf) in enumerate(zip(run_q, searches, strict=True), start=1):
            results, todo, futs = sf.result()
            if on_search:
                on_search(k, max_searches, q, len(results))
            counts["results"] += len(results)
            for r, fut in zip(todo, futs, strict=True):
                host = url_host(r.url)
                if host in tripped:
                    fut.cancel()  # queued -> never starts; in flight -> its result is discarded
                    counts["skipped_host"] += 1
                    continue
                dl = fut.result()
                if not isinstance(dl, _Download):
                    counts["failed"] += 1
                    if dl == "timeout":
                        counts["timeouts"] += 1
                    fails[host] = fails.get(host, 0) + 1
                    if host_fail_limit > 0 and fails[host] >= host_fail_limit:
                        with lock:
                            tripped.add(host)
                        counts["tripped_hosts"].append(host)
                        print(
                            f"host fail-fast: {host} failed {fails[host]} times in a row; "
                            "skipping its remaining URLs this run"
                        )
                    continue
                fails[host] = 0
                if min(dl.width, dl.height) < min_short_side:
                    counts["too_small"] += 1
                    continue
                sha = hashlib.sha1(dl.data).hexdigest()
                if sha in store.hashes:
                    counts["dup"] += 1
                    continue
                ext = {"jpeg": "jpg"}.get(dl.fmt, dl.fmt)
                cid = sha[:12]
                fname = f"{cid}.{ext}"
                (store.folder / fname).write_bytes(dl.data)
                store.hashes.add(sha)
                store.items[cid] = asdict(
                    Candidate(cid, fname, sha, q, theme, r.url, r.title, r.page_url, dl.width, dl.height)
                )
                counts["downloaded"] += 1
    store.save()
    errs = getattr(client, "errors", None)
    counts["search_errors"] = list(errs) if isinstance(errs, list) else []
    fetch_s = time.perf_counter() - t_fetch
    search_s = span["search_s"]
    search_wall = span["search_last"] - t_fetch if "search_last" in span else 0.0
    download_s = span["dl_last"] - span["dl_first"] if "dl_last" in span else 0.0
    counts["timing"] = {
        "serpapi_s": round(search_s, 3),  # sum of the individual search calls (as before)
        "serpapi_wall_s": round(search_wall, 3),  # start of the fetch -> last search returned
        "download_s": round(download_s, 3),  # first download started -> last download finished
        "fetch_s": round(fetch_s, 3),
        "download_workers": workers,
        "search_workers": n_search,
        "host_fail_limit": host_fail_limit,
    }
    print(
        f"timing: serpapi {search_s:.2f}s summed, {search_wall:.2f}s wall ({counts['searches']} searches, "
        f"{n_search} at once); download {download_s:.2f}s with {workers} workers "
        f"(downloaded={counts['downloaded']} failed={counts['failed']} timeouts={counts['timeouts']} "
        f"skipped_host={counts['skipped_host']}); fetch {fetch_s:.2f}s"
    )
    return counts


def make_client(
    api_key: str | None = None, fixture: Path | None = None, tbs: str | None = None
) -> SearchClient:
    if fixture:
        return FixtureClient(fixture)
    key = api_key or os.getenv("SERPAPI_KEY") or os.getenv("SerpAPI")
    if not key:
        raise RuntimeError(
            "SERPAPI_KEY not set (put it in .env) - or pass --fixture to replay recorded responses"
        )
    return SerpApiClient(key, tbs=tbs)

"""Phone review flow: numbered backlog sheets for one theme, answered by the user's numbers (Telegram).

`review-sheet` ranks a theme's backlog (pending candidates + nsfw auto-rejects re-checked under the theme's
`theme_overrides`) against the user's manual keeps (and away from their manual rejects), writes a numbered
5-column contact sheet + review_order.json into out/review_flow/<sheet_id>/, records it in
out/review_flow/state.json and stages a copy of the JPEG where the Hermes gateway may deliver it
(`MEDIA:<path>`). `--next` returns the open sheet instead of ranking again.

`review-reply` turns the user's reply ("drop 14 25", "keep 1-6 9", "keep all", "none") into manual
decisions for that sheet, applies them through `review.apply_decisions(..., override_auto_rejected=True)`,
retrains the taste model, marks the sheet answered and appends an entry to docs/picks_log.md.

Offline by design: nothing here searches, downloads or reads an API key. Embeddings and text prompts
come from caches first; CLIP is only loaded when something is genuinely missing.
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import json
import os
import re
import shutil
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..discover import overlay as OV
from ..discover.fetch import CandidateStore
from ..discover.queries import QueryStats
from ..discover.score import embed_readable, is_readable_image, load_scores
from ..paths import Paths, load_yaml
from . import exemplars as EX
from .embcache import EmbCache
from .index import Library

FLOW = "review_flow"
RECHECK_REASONS = ("nsfw",)  # scoring auto-reject reasons re-checked under the theme's own rules
# (overlay drops, status auto_rejected + reason overlay_*, are never re-checked: see `pool_status`)
OVERLAY_BADGE = "TEXT?"  # corner badge on cells the overlay filter flagged (possible baked-in text)
ORANGE = (255, 140, 0)
DEFAULT_N = 30
COLS, CELL, PAD, HEAD = 5, 384, 8, 90  # same layout as out/gym_round4/sheet_01.jpg
YELLOW = (255, 230, 0)


class FlowError(Exception):
    """Bad input / refused action. exit_code 2 = bad input, 1 = could not run."""

    def __init__(self, code: str, message: str, exit_code: int = 2):
        super().__init__(message)
        self.code, self.message, self.exit_code = code, message, exit_code


# -- one CLIP job at a time ---------------------------------------------------------------------------


def lock_path(out_dir: Path) -> Path:
    return Path(out_dir) / FLOW / ".lock"


@contextlib.contextmanager
def clip_lock(out_dir: Path, what: str = "") -> Iterator[None]:
    """Exclusive, non-blocking flock on out/review_flow/.lock (POSIX; a no-op where fcntl is missing).

    Raises FlowError(code "busy", exit 1) when another job from this repo holds it."""
    from .. import flock as FLOCK

    p = lock_path(out_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    fh = open(p, "a+")  # noqa: SIM115 - held for the whole block
    try:
        try:
            FLOCK.flock(fh.fileno(), FLOCK.LOCK_EX | FLOCK.LOCK_NB)
        except OSError:
            fh.seek(0)
            holder = fh.read().strip() or "another process"
            raise FlowError(
                "busy",
                f"another CLIP job from this repo is running ({holder}; lock {p}); try again later.",
                1,
            ) from None
        fh.seek(0)
        fh.truncate()
        fh.write(f"pid {os.getpid()} {what}".strip())
        fh.flush()
        try:
            yield
        finally:
            fh.seek(0)
            fh.truncate()
            fh.flush()
            FLOCK.flock(fh.fileno(), FLOCK.LOCK_UN)
    finally:
        fh.close()


# -- embedder that answers from caches before loading CLIP ---------------------------------------------


class CachedEmbedder:
    """Wraps a lazily created embedder; text prompts and images by path are cached in one npz.

    Keys: `t|<model>|<prompt>` and `i|<model>|<abs path>|<size>|<mtime_ns>`. `factory()` (e.g. CLIP) is
    only called when something is not cached, so repeated review runs stay model-free.
    """

    def __init__(self, factory: Callable[[], object], cache_path: Path, model_key: str):
        self._factory, self._inner = factory, None
        self.cache = EmbCache(cache_path)
        self.model_key = model_key
        self.computed = 0

    def _get(self):
        if self._inner is None:
            self._inner = self._factory()
        return self._inner

    def _img_key(self, p: Path) -> str | None:
        try:
            st = Path(p).stat()
            return f"i|{self.model_key}|{Path(p).resolve()}|{st.st_size}|{st.st_mtime_ns}"
        except OSError:
            return None

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        keys = [f"t|{self.model_key}|{t}" for t in texts]
        todo = [i for i, k in enumerate(keys) if k not in self.cache.emb]
        if todo:
            new = self._get().embed_texts([texts[i] for i in todo])
            self.cache.put([keys[i] for i in todo], np.asarray(new))
            self.computed += len(todo)
        return np.stack([self.cache.emb[k] for k in keys]) if keys else np.zeros((0, 1), np.float32)

    def embed_paths(self, paths: Sequence[Path]) -> tuple[np.ndarray, list[int]]:
        keys = [self._img_key(Path(p)) for p in paths]
        rows = {i: self.cache.emb[k] for i, k in enumerate(keys) if k is not None and k in self.cache.emb}
        # missing / unreadable files never get an embedding: drop them BEFORE loading the model for them
        todo = [i for i in range(len(paths)) if i not in rows and is_readable_image(Path(paths[i]))]
        if todo:
            emb, ok = embed_readable(self._get(), [Path(paths[i]) for i in todo])
            put_k, put_e = [], []
            for j, e in zip(ok, emb, strict=True):
                i = todo[j]
                rows[i] = np.asarray(e, np.float32)
                k = keys[i]
                if k is not None:
                    put_k.append(k)
                    put_e.append(rows[i])
            if put_k:
                self.cache.put(put_k, np.stack(put_e))
            self.computed += len(ok)
        ok_idx = sorted(rows)
        if not ok_idx:
            return np.zeros((0, 1), np.float32), []
        return np.stack([rows[i] for i in ok_idx]), ok_idx

    def embed_images(self, paths: Sequence[Path]) -> np.ndarray:
        emb, ok = self.embed_paths(paths)
        if len(ok) != len(paths):
            from ..discover.score import UnreadableImagesError

            bad = [Path(paths[i]) for i in range(len(paths)) if i not in set(ok)]
            raise UnreadableImagesError(bad)
        return emb


# -- reply parsing -------------------------------------------------------------------------------------


def parse_list(text: str) -> list[int] | None:
    """'14 25', '#14, #25', '3-6 and 9', '1 - 6' -> sorted unique numbers; 'none' -> None.

    Raises FlowError (exit 2) for anything else, so a typo never applies a guess."""
    t = (text or "").strip().lower()
    if t in ("none", "nothing", "-"):
        return None
    if not t:
        raise FlowError("bad_numbers", "empty number list (use `none` for no numbers)")
    t = re.sub(r"\band\b|&|\+", " ", t)
    t = t.replace("#", " ").replace(";", ",")
    t = re.sub(r"\s*(?:-|–|\bto\b)\s*", "-", t)  # "3 - 6" / "3 to 6" -> "3-6"
    out: set[int] = set()
    for part in re.split(r"[,\s]+", t.strip()):
        if not part:
            continue
        m = re.fullmatch(r"(\d+)(?:-(\d+))?", part)
        if not m:
            raise FlowError("bad_numbers", f"cannot read {part!r} as a sheet number or range (e.g. 3-6)")
        a, b = int(m.group(1)), int(m.group(2) or m.group(1))
        if a > b:
            a, b = b, a
        out.update(range(a, b + 1))
    if not out:
        raise FlowError("bad_numbers", f"no numbers in {text!r}")
    return sorted(out)


# -- state ---------------------------------------------------------------------------------------------


def _utcnow() -> _dt.datetime:
    return _dt.datetime.now(_dt.UTC)


def _iso(t: _dt.datetime) -> str:
    return t.astimezone(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


class State:
    """out/review_flow/state.json: {"sheets": [{id, theme, ids, status open|answered, created, ...}]}."""

    def __init__(self, flow_dir: Path):
        self.path = Path(flow_dir) / "state.json"
        self.data: dict = {"sheets": []}
        if self.path.exists():
            self.data = json.loads(self.path.read_text())
            self.data.setdefault("sheets", [])

    @property
    def sheets(self) -> list[dict]:
        return self.data["sheets"]

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1))
        tmp.replace(self.path)

    def get(self, sheet_id: str) -> dict | None:
        return next((s for s in self.sheets if s["id"] == sheet_id), None)

    def open_sheets(self, theme: str | None = None) -> list[dict]:
        """Open sheets, newest first."""
        out = [s for s in self.sheets if s["status"] == "open" and (theme is None or s["theme"] == theme)]
        return sorted(out, key=lambda s: (s["created"], self.sheets.index(s)), reverse=True)

    def shown_ids(self, include_open: bool = True) -> set[str]:
        return {i for s in self.sheets if include_open or s["status"] != "open" for i in s["ids"]}

    def new_id(self, theme: str, now: _dt.datetime) -> str:
        base = f"{theme}-{now.astimezone(_dt.UTC).strftime('%Y%m%d-%H%M')}"
        sid, n = base, 2
        while self.get(sid):
            sid, n = f"{base}-{n}", n + 1
        return sid


# -- staging for the Telegram gateway ------------------------------------------------------------------


def default_stage_dir() -> Path | None:
    """Hermes' image cache, a root its gateway always delivers `MEDIA:` files from (no config change).

    `$HERMES_HOME` (default ~/.hermes): the legacy `image_cache/` if it holds files, else `cache/images/`
    (the same choice as Hermes' get_hermes_dir). None when there is no Hermes home on this machine."""
    home = Path(os.environ.get("HERMES_HOME") or Path.home() / ".hermes").expanduser()
    if not home.is_dir():
        return None
    legacy = home / "image_cache"
    with contextlib.suppress(OSError):
        if legacy.is_dir() and any(legacy.iterdir()):
            return legacy
    return home / "cache" / "images"


def stage(sheet_jpg: Path, sheet_id: str, stage_dir: Path | None) -> Path:
    """Copy the sheet to <stage_dir>/review_<sheet_id>.jpg (fresh mtime) and return its absolute path;
    without a stage dir the sheet itself is the media path."""
    if stage_dir is None:
        return Path(sheet_jpg).resolve()
    d = Path(stage_dir).expanduser()
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    dest = d / f"review_{sheet_id}.jpg"
    shutil.copyfile(sheet_jpg, dest)
    return dest.resolve()


# -- the sheet image -----------------------------------------------------------------------------------


def _font(size: int):
    for name in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "DejaVuSans-Bold.ttf",
        "arialbd.ttf",
    ):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def build_sheet(
    cells: Sequence[tuple[Path, str]],
    out_path: Path,
    title: str,
    cols: int = COLS,
    first: int = 1,
    badges: Sequence[str | None] | None = None,
) -> tuple[int, int]:
    """Numbered phone sheet (round-4 layout): cell n = (image, corner label), big yellow number top-left.
    Numbers start at `first` (clips harvest pages continue the count: page 2 starts at 36). `badges[k]`
    (optional) = an orange badge in the top-right corner of cell k (e.g. TEXT? for overlay-flagged images).

    Returns the image size. Unreadable images become a dark placeholder (the caller skips them earlier)."""
    rows = max(1, -(-len(cells) // cols))
    big, small, head = _font(84), _font(28), _font(46)
    w, h = cols * (CELL + PAD) + PAD, HEAD + rows * (CELL + PAD) + PAD
    sheet = Image.new("RGB", (w, h), (15, 15, 15))
    d = ImageDraw.Draw(sheet)
    d.text((PAD * 2, 20), title, fill=YELLOW, font=head)
    for k, (path, label) in enumerate(cells):
        n = first + k
        x, y = PAD + (k % cols) * (CELL + PAD), HEAD + PAD + (k // cols) * (CELL + PAD)
        try:
            with Image.open(path) as im:
                im.seek(0)
                im = im.convert("RGB")
        except Exception:
            im = Image.new("RGB", (CELL, CELL), (60, 0, 60))
        im.thumbnail((CELL, CELL))
        sheet.paste(im, (x + (CELL - im.width) // 2, y + (CELL - im.height) // 2))
        tb = d.textbbox((0, 0), str(n), font=big)
        d.rectangle([x, y, x + tb[2] - tb[0] + 24, y + tb[3] - tb[1] + 24], fill=YELLOW)
        d.text((x + 12 - tb[0], y + 12 - tb[1]), str(n), fill=(0, 0, 0), font=big)
        badge = badges[k] if badges and k < len(badges) else None
        if badge:
            bb = d.textbbox((0, 0), badge, font=head)
            bw = bb[2] - bb[0] + 20
            d.rectangle([x + CELL - bw, y, x + CELL, y + bb[3] - bb[1] + 20], fill=ORANGE)
            d.text((x + CELL - bw + 10 - bb[0], y + 10 - bb[1]), badge, fill=(0, 0, 0), font=head)
        if label:
            label = _fit_label(d, label, small, CELL - 16)
            ob = d.textbbox((0, 0), label, font=small)
            d.rectangle([x + CELL - (ob[2] - ob[0]) - 16, y + CELL - 44, x + CELL, y + CELL], fill=(0, 0, 0))
            d.text((x + CELL - (ob[2] - ob[0]) - 8, y + CELL - 40), label, fill=(255, 255, 255), font=small)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=88)
    return sheet.size


def _fit_label(d: ImageDraw.ImageDraw, label: str, font, max_w: int) -> str:
    """Shorten the label (keeping a trailing ' *') until it fits inside its cell in pixels."""
    star = " *" if label.endswith(" *") else ""
    body = label[: len(label) - len(star)].rstrip("…")
    text = label
    while body and d.textbbox((0, 0), text, font=font)[2] > max_w:
        body = body[:-1].rstrip()
        text = body + "…" + star
    return text


def _label(query: str, rescued: bool, width: int = 22) -> str:
    q = re.sub(r"\s+(19|20)\d\d$", "", (query or "?").strip())  # the year adds nothing on a phone
    q = q if len(q) <= width else q[: width - 1].rstrip() + "…"
    return q + (" *" if rescued else "")


# -- shared loading ------------------------------------------------------------------------------------


def _side_caches(out_dir: Path) -> list[dict[str, np.ndarray]]:
    """Read-only embedding caches left by earlier rounds (out/*/emb_cache.npz, out/*/*/emb_cache.npz)."""
    files = sorted({*Path(out_dir).glob("*/emb_cache.npz"), *Path(out_dir).glob("*/*/emb_cache.npz")})
    return [EX.load_npz_cache(f) for f in files]


class _Repo:
    def __init__(self, root: Path, out_dir: Path, embedder_factory: Callable[[], object]):
        self.paths = Paths(Path(root))
        self.out = Path(out_dir)
        self.flow = self.out / FLOW
        self.store = CandidateStore(self.paths.candidates)
        self.lib = Library(self.paths.library)
        self.cfg = load_yaml(self.paths.config / "scoring.yaml")
        sp = self.paths.candidates / "scores.json"
        self.scores = load_scores(sp) if sp.exists() else []
        self.by_id = {s.id: s for s in self.scores}
        model_key = f"{self.cfg.get('model', 'ViT-B-32')}/{self.cfg.get('pretrained', 'laion2b_s34b_b79k')}"
        self.embedder = CachedEmbedder(embedder_factory, self.flow / "embed_cache.npz", model_key)
        self.cand_cache = EmbCache(self.paths.candidates / "emb_cache.npz")
        lib_emb, lib_ids = self.lib.embeddings()
        self.sources = [dict(zip(lib_ids, lib_emb, strict=True)), dict(self.cand_cache.emb)]
        self.sources += _side_caches(self.out)

    def cand_path(self, cid: str) -> Path:
        return self.store.folder / self.store.items[cid]["file"]

    def embeddings(
        self, ids: Sequence[str], paths: Sequence[Path]
    ) -> tuple[list[str], np.ndarray, list[str]]:
        """Caches first; ids found only in a side cache are copied into media/candidates/emb_cache.npz."""
        found, emb, missing = EX.gather_embeddings(ids, paths, self.sources, self.embedder, self.cand_cache)
        promote = [i for i, k in enumerate(found) if k not in self.cand_cache.emb and k in self.store.items]
        if promote:
            self.cand_cache.put([found[i] for i in promote], emb[promote])
        return found, emb, missing

    def manual_keeps(self, theme: str) -> list[str]:
        return EX.exemplar_ids(self.lib, [theme], manual_only=True)


# -- review-sheet --------------------------------------------------------------------------------------


def _summary_text(sheet: dict) -> str:
    p = sheet["pool"]
    return (
        f"sheet {sheet['id']}: {sheet['count']} images ({sheet['rescues']} NSFW rescues, marked *), "
        f"ranked vs {sheet['keeps']} keeps / {sheet['rejects']} rejects (reject weight "
        f"{sheet['reject_weight']}). Pool: "
        f"{p['pending']} pending + {p['nsfw_rechecks']} nsfw re-checks, {p['missing_skipped']} missing files "
        f"skipped, {p['already_shown']} already shown, {p['ranked']} ranked, {p['vetoed']} vetoed."
    )


def caption(sheet: dict) -> str:
    """Short phone caption for the sheet (no hook text, no invented content)."""
    resc = f", {sheet['rescues']} NSFW rescues marked *" if sheet["rescues"] else ""
    if sheet.get("overlay_flagged"):
        resc += f", {sheet['overlay_flagged']} marked {OVERLAY_BADGE} (possible baked-in text)"
    if sheet.get("ranking") == "taste":
        resc += ", best first by your taste"
    if sheet.get("taste_hidden"):
        resc += f" ({sheet['taste_hidden']} obvious misses hidden, not deleted)"
    return (
        f"{sheet['theme']} sheet {sheet['id']}: {sheet['count']} images{resc}. Reply: keep 1,2,3 (only "
        f"those) or drop 14 25 (all but those), keep all / none; add `sheet {sheet['id']}` "
        "when several are open."
    )


def pool_status(candidate: dict, scoring_reason: str | None) -> str:
    """Where a candidate stands for an official sheet's pool.

    pending (no status, no scoring reject) / rescue (no status, scoring reject in RECHECK_REASONS) /
    nsfw_recheck (auto_rejected for a RECHECK_REASONS reason) -> in the pool; auto_rejected_at_scoring,
    overlay_dropped (the overlay filter dropped it: never rescued, even when it also had an nsfw score) and
    decided (any other status) -> out. Overlay-flagged candidates have no status, so they stay in.
    """
    status = candidate.get("status")
    if status in (None, "", "auto_rejected") and OV.is_overlay_drop(candidate):
        return "overlay_dropped"
    if not status:
        if scoring_reason and scoring_reason not in RECHECK_REASONS:
            return "auto_rejected_at_scoring"
        return "rescue" if scoring_reason else "pending"
    if status == "auto_rejected" and scoring_reason in RECHECK_REASONS:
        return "nsfw_recheck"
    return "decided"


def exemplar_themes(paths: Paths, theme: str) -> list[str]:
    """themes.yaml `exemplar_themes` of `theme` (keeps borrowed while the theme has none of its own)."""
    try:
        t = (load_yaml(paths.config / "themes.yaml").get("themes") or {}).get(theme) or {}
    except (OSError, ValueError):
        return []
    return [str(x) for x in t.get("exemplar_themes") or [] if str(x) != theme]


def hidden_list(root: Path, out_dir: Path, theme: str, embedder_factory: Callable[[], object]) -> dict:
    """Pending candidates of `theme` the taste scorer hides from sheets right now (p_keep < hide_below), best
    first. Read-only: nothing is decided. `review-sheet --fresh --include-hidden` shows them on a sheet."""
    from . import taste as T

    repo = _Repo(Path(root), Path(out_dir), embedder_factory)
    tcfg = T.ScorerConfig.from_scoring(repo.cfg)
    scorer = T.TasteScorer.load(repo.paths.library / T.SCORER_NAME)
    if scorer is None:
        raise FlowError(
            "no_taste_model", "no taste scorer yet (run: python -m music_slideshow taste train)", 1
        )
    hide_below, _ak = scorer.thresholds(tcfg)
    own = len(repo.manual_keeps(theme))
    if own < tcfg.hide_min_theme_keeps:
        note = f"cold start: {own} own keeps < {tcfg.hide_min_theme_keeps}, nothing is hidden"
        return {"theme": theme, "hide_below": hide_below, "pending": 0, "hidden": [], "no_embedding": [],
                "note": note}  # fmt: skip
    shown = State(Path(out_dir) / FLOW).shown_ids(include_open=True)

    def in_pool(cid: str, c: dict) -> bool:  # the same pool rules as make_sheet
        sc = repo.by_id.get(cid)
        return pool_status(c, sc.reject_reason if sc else None) in ("pending", "rescue", "nsfw_recheck")

    ids = sorted(
        cid
        for cid, c in repo.store.items.items()
        if c.get("theme_hint") == theme and cid not in shown and in_pool(cid, c)
    )
    found, emb, missing = repo.embeddings(ids, [repo.cand_path(i) for i in ids])
    p = scorer.prob(emb) if found else np.zeros(0)
    rows = sorted(
        (
            {
                "id": cid,
                "p_keep": round(float(v), 4),
                "file": str(repo.cand_path(cid)),
                "query": repo.store.items[cid].get("query", ""),
            }  # fmt: skip
            for cid, v in zip(found, p, strict=True)
            if v < hide_below
        ),
        key=lambda r: (-r["p_keep"], r["id"]),
    )
    return {
        "theme": theme,
        "hide_below": hide_below,
        "pending": len(ids),
        "hidden": rows,
        "no_embedding": missing,
    }


def make_sheet(
    root: Path,
    out_dir: Path,
    theme: str,
    embedder_factory: Callable[[], object],
    n: int = DEFAULT_N,
    reject_weight: float = EX.REJECT_WEIGHT,
    fresh: bool = False,
    reshow: bool = False,
    stage_dir: Path | None = None,
    now: _dt.datetime | None = None,
    log: Callable[[str], None] = print,
    include_hidden: bool = False,
) -> dict:
    """Return the open sheet for `theme` (default) or build a new one. See the module docstring.

    MC-33: with a taste scorer (library/taste_scorer.npz, `taste.enabled`) the pool is ordered best-first
    by its p_keep (exemplar score = tie-break) and pending items under `hide_below` are left off the sheet
    (recorded as `taste.hidden` on the candidate, still pending, never deleted; `include_hidden` shows them
    again). `taste.auto_keep: true` (default false) auto-keeps items at/above `auto_keep_above`
    (label_source auto, never a training label). A theme with no keeps of its own borrows the keeps of its
    themes.yaml `exemplar_themes` for the exemplar tie-break / near-duplicate check (or needs a scorer)."""
    if reshow and not fresh:
        raise FlowError("bad_args", "--reshow only works together with --fresh")
    if n < 1 or n > 60:
        raise FlowError("bad_args", "--n must be 1-60")
    flow = Path(out_dir) / FLOW
    state = State(flow)
    if not fresh:
        open_ = state.open_sheets(theme)
        if open_:
            s = open_[0]
            sheet_jpg = Path(root) / s["sheet"]
            if not sheet_jpg.is_file():
                raise FlowError("sheet_missing", f"open sheet {s['id']} has no image at {sheet_jpg}", 1)
            s["media_path"] = str(stage(sheet_jpg, s["id"], stage_dir))
            state.save()
            log(f"open sheet {s['id']} is still waiting for your numbers (not ranked again)")
            return {**s, "reused": True}

    repo = _Repo(Path(root), Path(out_dir), embedder_factory)
    from . import taste as T

    tcfg = T.ScorerConfig.from_scoring(repo.cfg)
    scorer = T.TasteScorer.load(repo.paths.library / T.SCORER_NAME) if tcfg.enabled else None
    keeps = repo.manual_keeps(theme)
    ex_themes = [theme]
    if not keeps:
        fallback = exemplar_themes(repo.paths, theme)
        if fallback:
            keeps, ex_themes = EX.exemplar_ids(repo.lib, fallback, manual_only=True), fallback
    if keeps:
        ex_found, ex_emb, ex_missing = repo.embeddings(keeps, [repo.lib.path_of(i) for i in keeps])
    else:
        ex_found, ex_emb, ex_missing = [], np.zeros((0, 1), np.float32), []
    if not ex_found and scorer is None:
        raise FlowError("no_exemplars", f"no manual keeps tagged {theme} with an embedding")
    shown = state.shown_ids(include_open=not reshow)

    counts: Counter = Counter()
    pool: list[str] = []
    missing_ids: list[str] = []
    rescued: set[str] = set()
    for cid, c in repo.store.items.items():
        if c.get("theme_hint") != theme:
            continue
        scored = repo.by_id.get(cid)
        kind = pool_status(c, scored.reject_reason if scored else None)
        if kind == "overlay_dropped":
            counts["overlay_dropped"] += 1
            continue
        if kind in ("pending", "auto_rejected_at_scoring", "rescue"):
            counts["pending"] += 1
        if kind == "auto_rejected_at_scoring":
            counts["auto_rejected_at_scoring"] += 1
            continue
        if kind == "nsfw_recheck":
            counts["nsfw_rechecks"] += 1
        if kind in ("rescue", "nsfw_recheck"):
            rescued.add(cid)
        elif kind != "pending":
            continue
        if cid in shown:
            counts["already_shown"] += 1
            continue
        if not is_readable_image(repo.cand_path(cid)):
            counts["missing_skipped"] += 1
            missing_ids.append(cid)
            continue
        pool.append(cid)
    found, emb, no_emb = repo.embeddings(pool, [repo.cand_path(i) for i in pool])
    counts["no_embedding"] = len(no_emb)
    flags, redo = EX.theme_flags(
        found,
        emb,
        {cid: repo.by_id[cid].flags for cid in found if cid in repo.by_id},
        repo.cfg,
        theme,
        repo.embedder.embed_texts,
    )
    rej_all = EX.manual_reject_ids(repo.lib, repo.store.items, theme)
    rej_ids, rej_emb, rej_missing = repo.embeddings(rej_all, [repo.cand_path(i) for i in rej_all])

    p_keep: dict[str, float] | None = None
    hidden: list[str] = []
    hide_below, ak = (None, None)
    own_keeps = len(repo.manual_keeps(theme))
    hide_note = ""
    if scorer is not None and len(found):
        hide_below, ak = scorer.thresholds(tcfg)
        p_keep = {cid: float(v) for cid, v in zip(found, scorer.prob(emb), strict=True)}
        hiding = not include_hidden and own_keeps >= tcfg.hide_min_theme_keeps
        if not hiding and not include_hidden:
            hide_note = (
                f"cold start: {theme} has {own_keeps} own keeps < taste.hide_min_theme_keeps "
                f"{tcfg.hide_min_theme_keeps}, nothing hidden"
            )
            log(f"taste: {hide_note} (still ordered best-first)")
        stamp = _iso(now or _utcnow())
        for cid in found:
            is_hidden = hiding and p_keep[cid] < hide_below
            repo.store.items[cid]["taste"] = {
                "p_keep": round(p_keep[cid], 4),
                "hidden": is_hidden,
                "at": stamp,
            }
            if is_hidden:
                hidden.append(cid)
        if hidden:
            keep_rows = [i for i, cid in enumerate(found) if cid not in set(hidden)]
            found, emb = [found[i] for i in keep_rows], emb[keep_rows]
        repo.store.save()
    counts["taste_hidden"] = len(hidden)

    def rank(w: float):
        return EX.rank_by_exemplars(
            found, emb, ex_found, ex_emb, flags, repo.cfg, theme=theme, rej_ids=rej_ids, rej_emb=rej_emb,
            reject_weight=w, order_scores=p_keep,
        )  # fmt: skip

    accepted, vetoed = rank(reject_weight)
    auto_kept: list[str] = []
    if p_keep is not None and tcfg.auto_keep and ak is not None:
        auto_kept = [r.id for r in accepted if p_keep[r.id] >= ak]
        if auto_kept:
            from . import review as RV

            dec = {cid: {"action": "keep", "tags": [theme], "auto": True} for cid in auto_kept}
            stats = QueryStats(repo.paths.library / "query_stats.json")
            RV.apply_decisions(dec, repo.store, repo.scores, repo.lib, stats, None)
            repo.store.save()
            repo.lib.save()
            stats.save()
            accepted = [r for r in accepted if r.id not in set(auto_kept)]
            log(
                f"taste auto_keep ON: {len(auto_kept)} kept automatically (p_keep >= {ak}; label_source auto)"
            )
    w0_top = [r.id for r in rank(0.0)[0][:n]] if reject_weight else [r.id for r in accepted[:n]]
    top = accepted[:n]
    if not top:
        raise FlowError("empty_pool", f"nothing left to show for {theme} ({dict(counts)})", 1)
    counts.update(ranked=len(accepted), vetoed=len(vetoed))
    for k in ("pending", "nsfw_rechecks", "already_shown", "missing_skipped", "auto_rejected_at_scoring"):
        counts.setdefault(k, 0)
    flagged = [r.id for r in top if OV.is_overlay_flagged(repo.store.items[r.id])]

    t = now or _utcnow()
    sid = state.new_id(theme, t)
    sdir = flow / sid
    sdir.mkdir(parents=True, exist_ok=True)
    order, meta, cells = {}, {}, []
    for num, r in enumerate(top, 1):
        c = repo.store.items[r.id]
        is_resc = r.id in rescued
        sc = repo.by_id.get(r.id)
        order[str(num)] = r.id
        meta[str(num)] = {
            "id": r.id,
            "score": r.score,
            "top_k_sim": r.top_k_sim,
            "centroid_sim": r.centroid_sim,
            "reject_sim": r.reject_sim,
            "nearest_keep": r.nearest_exemplar,
            "nearest_reject": r.nearest_reject,
            "query": c.get("query", ""),
            "rescued": is_resc,
            "status_before": c.get("status"),
            "file": str(repo.cand_path(r.id)),
            "theme_nudity_prob": round(r.flags.get("nsfw", 0.0), 4) if "nsfw" in redo else None,
            "old_nsfw_prob": round(sc.flags.get("nsfw", 0.0), 4) if sc and "nsfw" in sc.flags else None,
            "overlay_flagged": r.id in flagged,
            "overlay": c.get("overlay"),
            "p_keep": None if p_keep is None else round(p_keep[r.id], 4),
        }
        cells.append((repo.cand_path(r.id), _label(c.get("query", ""), is_resc)))
    if p_keep is not None:
        title = f"{theme.upper()} #1-{len(top)}: best first (your taste)   * = rescue"
    else:
        title = f"{theme.upper()} #1-{len(top)}: most like your {len(ex_found)} keeps   * = rescue"
    if flagged:
        title += f"   {OVERLAY_BADGE} = text"
    sheet_jpg = sdir / "sheet.jpg"
    size = build_sheet(
        cells, sheet_jpg, title, badges=[OVERLAY_BADGE if r.id in flagged else None for r in top]
    )
    (sdir / "review_order.json").write_text(json.dumps(order, indent=1))
    (sdir / "review_order_meta.json").write_text(json.dumps(meta, indent=1))
    vet_why = Counter(r.reject_reason for r in vetoed)
    ranking = {
        "method": (
            "order = taste scorer p_keep (library/taste_scorer.npz), tie-break = exemplar score; "
            if p_keep is not None
            else ""
        )
        + "score = 0.5*mean top-3 cos to keeps + 0.5*centroid cos - W*mean top-3 cos to rejects",
        "exemplar_themes": ex_themes,
        "taste": None
        if p_keep is None
        else {
            "hide_below": hide_below,
            "auto_keep_above": ak,
            "auto_keep": tcfg.auto_keep,
            "auto_kept": auto_kept,
            "include_hidden": include_hidden,
            "hide_note": hide_note,
            "own_keeps": own_keeps,
            "model_trained_at": scorer.meta.get("trained_at") if scorer else None,
        },
        "hidden": [
            {"id": i, "p_keep": round((p_keep or {})[i], 4)}
            for i in sorted(hidden, key=lambda i: -(p_keep or {})[i])
        ],
        "reject_weight": reject_weight,
        "theme_recomputed_flags": redo,
        "keeps": ex_found,
        "rejects": rej_ids,
        "top_w0": w0_top,
        "ranked": [r.to_dict() for r in accepted[:300]],
        "vetoed": [{"id": r.id, "reason": r.reject_reason, "near_dup_of": r.near_dup_of} for r in vetoed],
        "missing_skipped_ids": missing_ids,
    }
    (sdir / "ranking.json").write_text(json.dumps(ranking, indent=1))
    rel = os.path.relpath(sdir, Path(root))
    sheet = {
        "id": sid,
        "theme": theme,
        "ids": list(order.values()),
        "status": "open",
        "created": _iso(t),
        "dir": rel,
        "sheet": os.path.join(rel, "sheet.jpg"),
        "count": len(top),
        "rescues": sum(m["rescued"] for m in meta.values()),
        "overlay_flagged": len(flagged),
        "keeps": len(ex_found),
        "keeps_missing": len(ex_missing),
        "rejects": len(rej_ids),
        "rejects_missing": len(rej_missing),
        "reject_weight": reject_weight,
        "w0_overlap": len(set(w0_top) & set(order.values())),
        "pool": {k: int(v) for k, v in counts.items()},
        "vetoed_by": {str(k): v for k, v in vet_why.items()},
        "query_mix": dict(Counter(m["query"] for m in meta.values()).most_common()),
        "ranking": "taste" if p_keep is not None else "exemplars",
        "exemplar_themes": ex_themes,
        "taste_hidden": len(hidden),
        "hide_below": hide_below,
        "hide_note": hide_note,
        "auto_keep": bool(p_keep is not None and tcfg.auto_keep),
        "auto_kept": len(auto_kept),
        "clip_calls": repo.embedder.computed,
        "image_size": list(size),
    }
    sheet["media_path"] = str(stage(sheet_jpg, sid, stage_dir))
    (sdir / "sheet.json").write_text(json.dumps(sheet, indent=1))
    state.sheets.append(sheet)
    state.save()
    log(_summary_text(sheet))
    return {**sheet, "reused": False}


# -- review-reply --------------------------------------------------------------------------------------


def resolve_sheet(state: State, sheet: str) -> dict:
    if sheet in ("latest", "", None):
        open_ = state.open_sheets()
        if not open_:
            raise FlowError("no_open_sheet", "there is no open review sheet (run review-sheet first)")
        return open_[0]
    s = state.get(sheet)
    if not s:
        known = ", ".join(x["id"] for x in state.sheets[-5:]) or "none"
        raise FlowError("unknown_sheet", f"no sheet {sheet!r} (recent: {known})")
    return s


def plan_reply(
    sheet: dict, order: dict[str, str], drop: str | None, keep: str | None
) -> tuple[list[int], list[int]]:
    """(numbers to keep, numbers to reject) for `--drop LIST` / `--keep LIST` (`none` allowed)."""
    if (drop is None) == (keep is None):
        raise FlowError("bad_args", "give exactly one of --drop LIST or --keep LIST")
    nums = sorted(int(k) for k in order)
    listed = parse_list(drop if drop is not None else keep or "")
    listed = listed or []
    unknown = [x for x in listed if str(x) not in order]
    if unknown:
        raise FlowError(
            "bad_numbers",
            f"sheet {sheet['id']} has numbers 1-{len(nums)}; not on it: {', '.join(map(str, unknown))}. "
            "Nothing was applied.",
        )
    if drop is not None:
        rej = listed
        kept = [x for x in nums if x not in set(rej)]
    else:
        kept = listed
        rej = [x for x in nums if x not in set(kept)]
    return kept, rej


def _picks_entry(sheet: dict, meta: dict, kept: list[int], rej: list[int], res: dict, before: int, after: int,
                 how: str, day: str) -> str:  # fmt: skip
    n = sheet["count"]

    def ids(nums: list[int]) -> str:
        return ", ".join(f"#{x} `{meta[str(x)]['id']}`" for x in nums) or "none"

    rej_lines = "".join(f'\n  - #{x} `{meta[str(x)]["id"]}` query "{meta[str(x)]["query"]}"' for x in rej)
    return (
        f"\n## Review flow {sheet['id']} {sheet['theme']}, {day}\n"
        f"- Sheet: `{sheet['sheet']}` ({n} images, {sheet['rescues']} nsfw rescues marked *), mapping "
        f"`{sheet['dir']}/review_order.json`; ranked vs {sheet['keeps']} keeps, reject weight "
        f"{sheet['reject_weight']}.\n"
        f"- Reply (the user, via Hermes): `{how}`.\n"
        f"- Kept {len(kept)} (tagged `{sheet['theme']}`, manual): {ids(kept)}\n"
        f"- Rejected {len(rej)} (reason manual):{rej_lines if rej else ' none'}\n"
        f"- Hit rate: {len(kept)}/{n}. {sheet['theme']} manual keeps: {before} -> {after}.\n"
        f"- Applied with `review-reply --sheet {sheet['id']} {how}` -> kept {res['kept']}, rejected "
        f"{res['rejected']}, skipped {res['skipped']}, overridden {res['overridden']}.\n"
    )


def retrain_scorer(repo: _Repo, log: Callable[[str], None] = print) -> dict | None:
    """Rebuild the MC-33 taste scorer from the labels as they are now (after a sheet was applied). Never fails
    the reply: an error is logged and returned."""
    from . import taste as T
    from . import taste_flow as TF

    if not T.ScorerConfig.from_scoring(repo.cfg).enabled:
        return None
    try:
        r = TF.train(repo.paths.root, repo.out, lambda: repo.embedder, repo=repo, log=log)
    except Exception as e:  # noqa: BLE001 - the user's answer is already applied
        log(f"WARNING: taste scorer not retrained: {type(e).__name__}: {e}")
        return {"trained": False, "error": f"{type(e).__name__}: {e}"}
    if not r.get("trained"):
        return {"trained": False, "reason": r.get("reason")}
    return {"trained": True, "keeps": r["n_pos"], "rejects": r["n_neg"], "hide_below": r["hide_below"]}


def reply(
    root: Path,
    out_dir: Path,
    sheet: str,
    embedder_factory: Callable[[], object],
    drop: str | None = None,
    keep: str | None = None,
    dry_run: bool = False,
    now: _dt.datetime | None = None,
    log: Callable[[str], None] = print,
) -> dict:
    flow = Path(out_dir) / FLOW
    state = State(flow)
    s = resolve_sheet(state, sheet)
    if s["status"] == "answered":
        raise FlowError(
            "already_answered",
            f"sheet {s['id']} was already answered on {s.get('answered', '?')}; nothing applied",
        )
    sdir = Path(root) / s["dir"]
    order = json.loads((sdir / "review_order.json").read_text())
    meta = json.loads((sdir / "review_order_meta.json").read_text())
    kept, rej = plan_reply(s, order, drop, keep)
    how = f'--drop "{drop}"' if drop is not None else f'--keep "{keep}"'
    store = CandidateStore(Paths(Path(root)).candidates)
    status = {x: (store.items.get(order[str(x)]) or {}).get("status") for x in kept + rej}
    blocked = {x: st for x, st in status.items() if st not in (None, "auto_rejected")}
    plan = {
        "sheet_id": s["id"],
        "theme": s["theme"],
        "keep": kept,
        "reject": rej,
        "keep_ids": [order[str(x)] for x in kept],
        "reject_ids": [order[str(x)] for x in rej],
        "already_decided": {str(k): v for k, v in blocked.items()},
        "overrides_auto_rejected": sum(st == "auto_rejected" for st in status.values()),
    }
    if dry_run:
        log(
            f"dry run, nothing applied: sheet {s['id']} -> keep {len(kept)} {kept}, reject {len(rej)} {rej}"
            + (f"; already decided (would be skipped): {plan['already_decided']}" if blocked else "")
        )
        return {**plan, "dry_run": True, "applied": False}

    from . import review as RV
    from . import triage as TR

    repo = _Repo(Path(root), Path(out_dir), embedder_factory)
    theme = s["theme"]
    before = len(repo.manual_keeps(theme))
    dec: dict[str, dict] = {order[str(x)]: {"action": "keep", "tags": [theme]} for x in kept}
    dec.update({order[str(x)]: {"action": "reject"} for x in rej})
    keep_ids = [order[str(x)] for x in kept if order[str(x)] in repo.store.items]
    found, emb, _ = repo.embeddings(keep_ids, [repo.cand_path(i) for i in keep_ids])
    embs = dict(zip(found, emb, strict=True))
    stats = QueryStats(repo.paths.library / "query_stats.json")
    (sdir / "decisions.json").write_text(json.dumps(dec, indent=1))
    res = RV.apply_decisions(dec, repo.store, repo.scores, repo.lib, stats, embs, override_auto_rejected=True)
    ctx = TR.make_context(repo.paths, repo.embedder)
    model = TR.retrain(ctx, repo.lib, repo.store)
    scorer_info = retrain_scorer(repo, log)
    after = len(repo.manual_keeps(theme))
    t = now or _utcnow()
    result = {
        **plan,
        "dry_run": False,
        "applied": True,
        "how": how,
        "result": res,
        "keeps_before": before,
        "keeps_after": after,
        "hit_rate": f"{len(kept)}/{s['count']}",
        "taste_model": None if model is None else {"keeps": model.n_pos, "rejects": model.n_neg},
        "taste_scorer": scorer_info,
        "answered": _iso(t),
        "clip_calls": repo.embedder.computed,
    }
    (sdir / "result.json").write_text(json.dumps(result, indent=1))
    s.update(status="answered", answered=_iso(t), reply=how, kept=len(kept), rejected=len(rej))
    state.save()
    picks = repo.paths.root / "docs" / "picks_log.md"
    picks.parent.mkdir(parents=True, exist_ok=True)
    with picks.open("a", encoding="utf-8") as f:
        f.write(_picks_entry(s, meta, kept, rej, res, before, after, how, t.date().isoformat()))
    tm = f" Taste model retrained on {model.n_pos} keeps / {model.n_neg} rejects." if model else ""
    skipped = f" {res['skipped']} were already decided and skipped." if res["skipped"] else ""
    result["summary"] = (
        f"Applied sheet {s['id']}: kept {res['kept']}, rejected {res['rejected']} (hit rate {len(kept)}/"
        f"{s['count']}).{skipped} {theme} keeps: {before} -> {after}.{tm} The next sheet ranks against the "
        f'new keeps and away from the rejects. Say "next sheet" for more.'
    )
    (sdir / "result.json").write_text(json.dumps(result, indent=1))
    log(result["summary"])
    return result

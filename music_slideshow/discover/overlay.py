"""Overlay filter (MC-30): baked-in captions / text, site watermarks, signatures and credit lines, camera or
phone LCD UI, and poster / album typography. CPU only, no CLIP.

Backbone: the PP-OCRv4 DB text detector + CRNN recogniser ONNX models that ship inside the
`rapidocr-onnxruntime` wheel (nothing is downloaded at run time), run with onnxruntime, one thread per
worker process. Each image is decoded at reduced size (`det_side`, default 640 px long side), the detector
finds text boxes, the `rec_boxes` largest boxes are read, and `classify` turns the boxes into three
evidence channels (each 0..1):

- `site_mark`: a web domain / URL (`site_mark_score`, drop level by default: KenRockwell.com,
  asiatravelbug.blogspot.com) or a credit line: (c), "all rights reserved", "photography", an e-mail
  (`credit_score`, flag level: photographers' credits are common on kept images).
- `camera_ui`: on-screen camera / phone values and menus weigh 1 point per kind (EV value, f-number,
  shutter, ISO value, file number) or 0.75 per screen word (BACK/NEXT, Picture Quality, Color Mode,
  Adobe RGB ...); printed body buttons (MENU, DISP, FUNC ...) weigh 0.15 and megapixels / dates / times
  0.25, so a product shot of a camera body is not UI. Score = points / `ui_full_points`.
- `baked_text`: readable words that are not camera brand / spec print. Drop level (`text_drop_score`): at
  least `text_band_letters_drop` letters in the top / bottom bands (captions, titles, posters) or a
  readable text area >= `text_area_drop` of the image. Flag level (`text_flag_score`): a shorter line in
  the bands, a longer text anywhere, or one large typography line (`text_height_flag`).

score = max channel. Three-way decision (`decide`): score >= `drop` -> "drop", >= `flag` -> "flagged",
else "keep". Reject reasons (status `auto_rejected`): overlay_site_mark, overlay_camera_ui, overlay_text.
Unreadable images are never dropped (decision keep + `error`).
"""

from __future__ import annotations

import multiprocessing as mp
import re
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

DECISIONS = ("keep", "flagged", "drop")
CHANNELS = ("site_mark", "camera_ui", "baked_text")
REJECT_REASONS = {
    "site_mark": "overlay_site_mark",
    "camera_ui": "overlay_camera_ui",
    "baked_text": "overlay_text",
}
REC_SIDE = 1280  # long side of the copy the text lines are cropped from (recogniser input)
DET_MODEL = "ch_PP-OCRv4_det_infer.onnx"
REC_MODEL = "ch_PP-OCRv4_rec_infer.onnx"


@dataclass
class OverlayConfig:
    """`overlay:` in config/scoring.yaml. See OVERLAY_REPORT / AGENTS.md for what each knob does."""

    enabled: bool = True
    workers: int = 2  # processes, one onnx thread each (discover keeps CLIP loaded, so 2 there)
    det_side: int = 640  # long side (px) fed to the text detector
    rec_boxes: int = 10  # read at most this many (largest) text boxes per image
    min_conf: float = 0.8  # recogniser confidence for a text line to count as evidence
    drop: float = 0.8  # score >= drop -> drop (auto_rejected, hidden from official sheets)
    flag: float = 0.45  # score >= flag -> flagged (stays on the sheet, marked TEXT?)
    site_mark_score: float = 0.85  # web domain / URL
    credit_score: float = 0.6  # (c) / all rights reserved / photography / e-mail
    ui_full_points: float = 3.0  # camera_ui score = UI points / this (capped at 1)
    text_band: float = 0.22  # top / bottom band (fraction of the height) where captions live
    text_band_letters_drop: int = 40
    text_area_drop: float = 0.25
    text_band_letters_flag: int = 12
    text_letters_flag: int = 24
    text_height_flag: float = 0.06  # tallest readable line / image height
    text_drop_score: float = 0.9
    text_flag_score: float = 0.6
    det_thresh: float = 0.3  # DB detector pixel threshold
    det_box_thresh: float = 0.5  # mean detector probability inside a box

    @classmethod
    def from_scoring(cls, scoring: Mapping | None) -> OverlayConfig:
        raw = dict((scoring or {}).get("overlay") or {})
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(raw) - known)
        if unknown:
            raise ValueError(f"unknown overlay config key(s): {', '.join(unknown)}")
        cfg = cls(**raw)
        if not 0 < cfg.flag <= cfg.drop:
            raise ValueError(f"overlay thresholds need 0 < flag ({cfg.flag}) <= drop ({cfg.drop})")
        return cfg


@dataclass
class TextBox:
    """One detected text line. Coordinates are fractions of the image (0..1); `height` is the line height
    as a fraction of the image height. `text` / `conf` are empty / 0 when the line was not read."""

    x0: float
    y0: float
    x1: float
    y1: float
    height: float
    det_score: float = 1.0
    text: str = ""
    conf: float = 0.0

    @property
    def area(self) -> float:
        return max(0.0, self.x1 - self.x0) * max(0.0, self.y1 - self.y0)

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2


@dataclass
class Verdict:
    decision: str  # keep | flagged | drop
    score: float
    reason: str | None  # winning channel (None when nothing was found)
    channels: dict[str, float]
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass
class OverlayResult:
    id: str
    decision: str
    score: float
    reason: str | None
    channels: dict[str, float] = field(default_factory=dict)
    evidence: dict[str, Any] = field(default_factory=dict)
    texts: list[str] = field(default_factory=list)
    n_boxes: int = 0
    seconds: float = 0.0
    error: str | None = None

    @property
    def reject_reason(self) -> str | None:
        return REJECT_REASONS.get(self.reason or "") if self.decision == "drop" else None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["score"] = round(self.score, 4)
        d["channels"] = {k: round(v, 4) for k, v in self.channels.items()}
        d["seconds"] = round(self.seconds, 3)
        return d

    def record(self) -> dict:
        """What is stored on the candidate (`candidate["overlay"]`)."""
        return {
            "decision": self.decision,
            "score": round(self.score, 4),
            "reason": self.reason,
            "reject_reason": self.reject_reason,
            "channels": {k: round(v, 4) for k, v in self.channels.items()},
            "texts": self.texts[:6],
            "boxes": self.n_boxes,
        }


# -- the three-way decision (pure; no model) ------------------------------------------------------------

DOMAIN = re.compile(
    r"(https?:|www\.|[a-z0-9][\w-]{2,}\.(com|net|org|info|biz|ua|ru|de|uk|fr|it|nl|pl|cn|jp|tv|us|ca|au|me|io)"
    r"\b|blogspot|wordpress)",
    re.I,
)
EMAIL = re.compile(r"\S@\S+\.\w+")
CREDIT = re.compile(r"(©|\(c\)|copyright|all ?rights ?reserved|photography|photo ?by|images\b)", re.I)
UI_STRONG = (
    ("iso", re.compile(r"IS[O0]\s?\d{2,4}", re.I)),
    ("fnum", re.compile(r"(?<![A-Za-z])f\s?/?\d{1,2}(\.\d)?(?![\d,])")),
    ("shutter", re.compile(r"(?<![\d.,/])1/\d{2,4}(?![\d,/])|\d\.\d\"|\bsec\b", re.I)),
    ("ev", re.compile(r"(?<![\d,.])[-+]\d\.\d(?![\d,])")),
    ("fileno", re.compile(r"(?<![\d-])\d{3}-\d{4}(?![\d-])")),
)
UI_SCREEN = re.compile(
    r"BACK/?NEXT|DISPLAY|Picture ?Quality|Picture ?Size|Color ?Mode|AF ?Control|Adobe ?RGB|sRGB|Capture|"
    r"Natural ?Color|Fine ?JPG|Setup|Playback|Self-?timer",
    re.I,
)
UI_WEAK = (
    ("button", re.compile(r"\b(MENU|DISP\.?|FUNC|HOME|SET|AUTO|OK)\b", re.I), 0.15),
    ("mp", re.compile(r"\d{1,2}(\.\d)?\s?MP?\b"), 0.25),
    ("time", re.compile(r"(?<!\d)\d{1,2}:\d{2}(?!\d)"), 0.25),
    ("date", re.compile(r"\d{2,4}/\d{1,2}/'?\d{1,4}|\d{1,2}/\d{1,2}/\d{2}"), 0.25),
)
UI_SCREEN_POINTS = 0.75
# printed on camera / phone bodies and lenses: never evidence of a baked-in caption
BRAND = re.compile(
    r"sony|cyber|shot|zeiss|vario|tessar|sonnar|elmar|summicron|canon|nikon|nikkor|kodak|nokia|olympus|"
    r"panasonic|lumix|leica|fuji|samsung|pentax|ricoh|casio|exilim|minolta|konica|powershot|ixus|coolpix|"
    r"easyshare|exmor|optical|zoom|mega|pixel|steady|lens|avchd|\bhd\b|movie|wide|stereo|on/?off|motorola|"
    r"ericsson|blackberry|iphone",
    re.I,
)


def _letters(t: str) -> int:
    return sum(c.isalpha() for c in t)


def decide(score: float, cfg: OverlayConfig) -> str:
    """Three-way decision: "drop" (score >= cfg.drop), "flagged" (>= cfg.flag) or "keep"."""
    if score >= cfg.drop:
        return "drop"
    if score >= cfg.flag:
        return "flagged"
    return "keep"


def ui_points(texts: Iterable[str]) -> tuple[float, list[str]]:
    hits: set[str] = set()
    pts = 0.0
    for t in texts:
        for kind, rx in UI_STRONG:
            if kind not in hits and rx.search(t):
                hits.add(kind)
                pts += 1.0
        for m in UI_SCREEN.finditer(t):
            key = "screen:" + re.sub(r"\s+", "", m.group(0).lower())
            if key not in hits:
                hits.add(key)
                pts += UI_SCREEN_POINTS
        for kind, rx, w in UI_WEAK:
            for m in rx.finditer(t):
                key = f"{kind}:{m.group(0).lower()}"
                if key not in hits:
                    hits.add(key)
                    pts += w
    return pts, sorted(hits)


def classify(boxes: Sequence[TextBox], cfg: OverlayConfig) -> Verdict:
    """Boxes of one image -> Verdict (decision, score, winning channel, per-channel scores, evidence)."""
    read = [b for b in boxes if b.text and b.conf >= cfg.min_conf]
    texts = [b.text for b in read]
    domains = [t for t in texts if DOMAIN.search(t) and not EMAIL.search(t)]
    credits = [t for t in texts if CREDIT.search(t) or EMAIL.search(t)]
    site = cfg.site_mark_score if domains else (cfg.credit_score if credits else 0.0)

    pts, hits = ui_points(texts)
    ui = min(1.0, pts / cfg.ui_full_points) if cfg.ui_full_points > 0 else 0.0

    words = [
        b for b in read if _letters(b.text) >= 3 and not BRAND.search(b.text) and not DOMAIN.search(b.text)
    ]
    letters = sum(_letters(b.text) for b in words)
    band = sum(_letters(b.text) for b in words if b.cy < cfg.text_band or b.cy > 1 - cfg.text_band)
    area = sum(b.area for b in words)
    tallest = max((b.height for b in words), default=0.0)
    if band >= cfg.text_band_letters_drop or area >= cfg.text_area_drop:
        text = cfg.text_drop_score
    elif (
        band >= cfg.text_band_letters_flag
        or letters >= cfg.text_letters_flag
        or tallest >= cfg.text_height_flag
    ):
        text = cfg.text_flag_score
    else:
        text = 0.0

    channels = {"site_mark": site, "camera_ui": ui, "baked_text": text}
    reason = max(CHANNELS, key=lambda k: channels[k])
    score = channels[reason]
    evidence = {
        "domains": domains,
        "credits": credits,
        "ui": hits,
        "ui_points": round(pts, 3),
        "letters": letters,
        "band_letters": band,
        "text_area": round(area, 4),
        "tallest": round(tallest, 4),
    }
    return Verdict(decide(score, cfg), score, reason if score > 0 else None, channels, evidence)


# -- the text detector / recogniser (ONNX, CPU) ---------------------------------------------------------


def model_dir() -> Path:
    """The ONNX models bundled in the rapidocr-onnxruntime wheel (ImportError if it is not installed)."""
    import rapidocr_onnxruntime  # noqa: F401  (only to locate the files)

    return Path(rapidocr_onnxruntime.__file__).resolve().parent / "models"


def available() -> bool:
    try:
        d = model_dir()
        import onnxruntime  # noqa: F401
    except Exception:
        return False
    return (d / DET_MODEL).is_file() and (d / REC_MODEL).is_file()


def _order_points(pts: np.ndarray) -> np.ndarray:
    """Corners as top-left, top-right, bottom-right, bottom-left (the recogniser reads left to right)."""
    pts = pts[np.argsort(pts[:, 0])]
    left, right = pts[:2], pts[2:]
    left, right = left[np.argsort(left[:, 1])], right[np.argsort(right[:, 1])]
    return np.array([left[0], right[0], right[1], left[1]], np.float32)


def _crop(img: np.ndarray, pts: np.ndarray) -> np.ndarray:
    import cv2

    pts = _order_points(pts)
    w = int(max(np.linalg.norm(pts[0] - pts[1]), np.linalg.norm(pts[2] - pts[3]), 2))
    h = int(max(np.linalg.norm(pts[0] - pts[3]), np.linalg.norm(pts[1] - pts[2]), 2))
    m = cv2.getPerspectiveTransform(pts, np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32))
    return cv2.warpPerspective(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_CUBIC)


def load_image(path: Path, side: int) -> np.ndarray:
    """RGB array with long side <= `side` (JPEG draft decode, so big files stay cheap)."""
    with Image.open(path) as im:
        im.seek(0)
        im.draft("RGB", (side, side))
        im = im.convert("RGB")
        if max(im.size) > side:
            im.thumbnail((side, side), Image.Resampling.BILINEAR)
        return np.asarray(im)


class OcrEngine:
    """DB text detector + CRNN recogniser on CPU. One instance per process; `threads` onnx threads."""

    def __init__(self, cfg: OverlayConfig, threads: int = 1, models: Path | None = None):
        import onnxruntime as ort
        from rapidocr_onnxruntime.ch_ppocr_rec.text_recognize import TextRecognizer

        d = Path(models) if models else model_dir()
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.log_severity_level = 3
        self.cfg = cfg
        self.det = ort.InferenceSession(str(d / DET_MODEL), so, providers=["CPUExecutionProvider"])
        self.det_input = self.det.get_inputs()[0].name
        self.rec = TextRecognizer(
            {
                "model_path": str(d / REC_MODEL),
                "intra_op_num_threads": threads,
                "inter_op_num_threads": 1,
                "rec_batch_num": 6,
                "rec_img_shape": [3, 48, 320],
            }
        )

    def _prob_map(self, rgb: np.ndarray) -> tuple[np.ndarray, int, int]:
        h, w = rgb.shape[:2]
        s = self.cfg.det_side / max(h, w)
        sw, sh = max(32, int(round(w * s / 32)) * 32), max(32, int(round(h * s / 32)) * 32)
        a = np.asarray(Image.fromarray(rgb).resize((sw, sh), Image.Resampling.BILINEAR), np.float32)
        x = ((a / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)[None]
        return self.det.run(None, {self.det_input: x})[0][0, 0], sw, sh

    def _boxes(self, pm: np.ndarray) -> list[tuple[np.ndarray, float]]:
        import cv2

        bm = cv2.dilate((pm > self.cfg.det_thresh).astype(np.uint8), np.ones((2, 2), np.uint8))
        contours, _ = cv2.findContours(bm, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for c in contours[:1000]:
            if len(c) < 4:
                continue
            x, y, w, h = cv2.boundingRect(c)
            mask = np.zeros((h, w), np.uint8)
            cv2.fillPoly(mask, [c - [x, y]], 1)
            score = float(cv2.mean(pm[y : y + h, x : x + w], mask)[0])
            if score < self.cfg.det_box_thresh:
                continue
            (cx, cy), (rw, rh), ang = cv2.minAreaRect(c)
            if min(rw, rh) < 3:
                continue
            grow = rw * rh * 1.6 / (2 * (rw + rh))  # DB "unclip"
            rw, rh = rw + 2 * grow, rh + 2 * grow
            if min(rw, rh) < 5:
                continue
            out.append((cv2.boxPoints(((cx, cy), (rw, rh), ang)), score))
        return out

    def read(self, path: Path) -> list[TextBox]:
        big = load_image(Path(path), max(REC_SIDE, self.cfg.det_side))
        pm, sw, sh = self._prob_map(big)
        found = self._boxes(pm)
        boxes = []
        for pts, score in found:
            xs, ys = pts[:, 0] / sw, pts[:, 1] / sh
            d01 = np.linalg.norm((pts[0] - pts[1]) / [sw, sh] * [1, sh / sw])
            d12 = np.linalg.norm((pts[1] - pts[2]) / [sw, sh] * [1, sh / sw])
            short = min(d01, d12) * sw / sh  # line height in image-height units
            boxes.append(
                TextBox(
                    float(xs.min().clip(0, 1)),
                    float(ys.min().clip(0, 1)),
                    float(xs.max().clip(0, 1)),
                    float(ys.max().clip(0, 1)),
                    float(short),
                    score,
                )
            )
        order = sorted(range(len(boxes)), key=lambda i: -boxes[i].area)[: self.cfg.rec_boxes]
        if order:
            scale = np.array([big.shape[1] / sw, big.shape[0] / sh], np.float32)
            crops = [_crop(big, found[i][0] * scale) for i in order]
            ins = [c if c.shape[0] < 1.5 * c.shape[1] else np.ascontiguousarray(np.rot90(c)) for c in crops]
            vertical = [k for k, c in enumerate(crops) if c.shape[0] >= 1.5 * c.shape[1]]
            ins += [np.ascontiguousarray(np.rot90(crops[k], 3)) for k in vertical]  # the other reading way
            res = list(self.rec(ins)[0])
            for j, k in enumerate(vertical):
                if res[len(crops) + j][1] > res[k][1]:
                    res[k] = res[len(crops) + j]
            for i, (text, conf) in zip(order, res[: len(crops)], strict=True):
                boxes[i].text, boxes[i].conf = str(text), float(conf)
        return boxes


Detector = Callable[[Path], list[TextBox]]

_WORKER: dict[str, Any] = {}


def _init_worker(cfg: dict) -> None:
    _WORKER["engine"] = OcrEngine(OverlayConfig(**cfg), threads=1)


def _texts(boxes: Sequence[TextBox], cfg: OverlayConfig) -> list[str]:
    read = sorted((b for b in boxes if b.text and b.conf >= cfg.min_conf), key=lambda b: -b.area)
    return [b.text for b in read]


def inspect(cid: str, path: Path, detector: Detector, cfg: OverlayConfig) -> OverlayResult:
    t = time.perf_counter()
    try:
        boxes = detector(Path(path))
    except Exception as e:  # unreadable / broken file: never dropped
        return OverlayResult(cid, "keep", 0.0, None, error=f"{type(e).__name__}: {e}"[:200])
    v = classify(boxes, cfg)
    return OverlayResult(
        cid,
        v.decision,
        v.score,
        v.reason,
        v.channels,
        v.evidence,
        _texts(boxes, cfg),
        len(boxes),
        time.perf_counter() - t,
    )


def _scan_one(job: tuple[str, str, dict]) -> OverlayResult:
    cid, path, cfg = job
    return inspect(cid, Path(path), _WORKER["engine"].read, OverlayConfig(**cfg))


def scan(
    items: Sequence[tuple[str, Path]],
    cfg: OverlayConfig,
    workers: int | None = None,
    detector: Detector | None = None,
) -> list[OverlayResult]:
    """Inspect (id, path) pairs; results come back in input order.

    `detector` (tests) runs in-process. Otherwise the ONNX engine runs in `workers` spawned processes
    (1 onnx thread each; in-process for 1 worker or a handful of images). Peak RAM is about 250 MB per
    worker; images are decoded at <= 1280 px one at a time.
    """
    if not items:
        return []
    if detector is not None:
        return [inspect(cid, p, detector, cfg) for cid, p in items]
    n = max(1, int(workers if workers is not None else cfg.workers))
    if n == 1 or len(items) < 4:
        engine = OcrEngine(cfg, threads=n)
        return [inspect(cid, p, engine.read, cfg) for cid, p in items]
    c = asdict(cfg)
    jobs = [(cid, str(p), c) for cid, p in items]
    with mp.get_context("spawn").Pool(min(n, len(items)), initializer=_init_worker, initargs=(c,)) as pool:
        return list(pool.imap(_scan_one, jobs, chunksize=2))


def summarize(results: Sequence[OverlayResult]) -> dict:
    dec = Counter(r.decision for r in results)
    return {
        "scanned": len(results),
        **{d: dec.get(d, 0) for d in DECISIONS},
        "errors": sum(1 for r in results if r.error),
        "drop_by_reason": dict(Counter(r.reason for r in results if r.decision == "drop")),
        "flagged_by_reason": dict(Counter(r.reason for r in results if r.decision == "flagged")),
    }


# -- store helpers (discover / overlay-scan --apply / review sheets) ------------------------------------


def is_overlay_drop(candidate: Mapping) -> bool:
    """True if the overlay pass dropped this candidate (it never returns to an official sheet)."""
    ov = candidate.get("overlay") or {}
    return ov.get("decision") == "drop" or str(candidate.get("auto_reason") or "").startswith("overlay_")


def is_overlay_flagged(candidate: Mapping) -> bool:
    return (candidate.get("overlay") or {}).get("decision") == "flagged"


def apply_results(
    results: Sequence[OverlayResult],
    items: dict[str, dict],
    lib=None,
    stats=None,
    taste: Mapping[str, float] | None = None,
    protected: Iterable[str] = (),
) -> dict[str, int]:
    """Write the pass into the candidate store (`items` = CandidateStore.items; caller saves).

    Only candidates WITHOUT a status are touched: kept / rejected / auto_rejected (and anything else) are
    never overwritten, and ids in `protected` (e.g. on an open review sheet) are skipped. drop ->
    status auto_rejected + `auto_reason` + an auto entry in the library rejection log; flagged / keep ->
    status unchanged. Every touched candidate gets `overlay` = OverlayResult.record().
    """
    prot = set(protected)
    res = Counter({"dropped": 0, "flagged": 0, "kept": 0, "skipped_status": 0, "skipped_protected": 0})
    for r in results:
        c = items.get(r.id)
        if c is None:
            continue
        if r.id in prot:
            res["skipped_protected"] += 1
            continue
        if c.get("status"):
            res["skipped_status"] += 1
            continue
        c["overlay"] = r.record()
        if r.decision == "drop" and r.reject_reason:
            c["status"] = "auto_rejected"
            c["auto_reason"] = r.reject_reason
            if lib is not None:
                lib.log_rejection(
                    r.id, r.reject_reason, (taste or {}).get(r.id, 0.0), c.get("query", ""), auto=True
                )
            if stats is not None and c.get("query"):
                stats.record_shown(c["query"])
            res["dropped"] += 1
        elif r.decision == "flagged":
            res["flagged"] += 1
        else:
            res["kept"] += 1
    return dict(res)


# -- evaluation against a human visual pass (read-only) -------------------------------------------------


def evaluate(
    filter_log: Mapping,
    paths: Mapping[str, Path],
    cfg: OverlayConfig,
    workers: int | None = None,
    detector: Detector | None = None,
) -> dict:
    """Classify the gold set of a filter log (`visual_dropped_ids` = drop, `kept_ids` = keep) and score it.

    `paths` maps id -> image file. Never writes anything; returns {"summary", "rows"}.
    """
    gold_reason = {d["id"]: d.get("reason", "") for d in filter_log.get("visual_dropped_ids") or []}
    keep_ids = [i for i in filter_log.get("kept_ids") or [] if i not in gold_reason]
    ids = list(gold_reason) + keep_ids
    missing = [i for i in ids if i not in paths or not Path(paths[i]).is_file()]
    todo = [(i, Path(paths[i])) for i in ids if i not in set(missing)]
    t = time.perf_counter()
    results = scan(todo, cfg, workers=workers, detector=detector)
    wall = time.perf_counter() - t
    rows = []
    for r in results:
        gold = "drop" if r.id in gold_reason else "keep"
        rows.append(
            {
                "id": r.id,
                "gold": gold,
                "gold_reason": gold_reason.get(r.id),
                "predicted": r.decision,
                "score": round(r.score, 4),
                "reason": r.reason,
                "reject_reason": r.reject_reason,
                "channels": {k: round(v, 4) for k, v in r.channels.items()},
                "texts": r.texts[:6],
                "evidence": r.evidence,
                "n_boxes": r.n_boxes,
                "error": r.error,
            }
        )
    pos = [x for x in rows if x["gold"] == "drop"]
    neg = [x for x in rows if x["gold"] == "keep"]

    def n(rs: list[dict], pred: str) -> int:
        return sum(1 for x in rs if x["predicted"] == pred)

    p_drop, p_flag, n_drop, n_flag = n(pos, "drop"), n(pos, "flagged"), n(neg, "drop"), n(neg, "flagged")
    summary = {
        "images": len(rows),
        "positives": len(pos),
        "negatives": len(neg),
        "missing_files": missing,
        "wall_seconds": round(wall, 2),
        "images_per_second": round(len(rows) / wall, 2) if wall > 0 else None,
        "workers": workers if workers is not None else cfg.workers,
        "config": asdict(cfg),
        "drop_recall": round(p_drop / len(pos), 4) if pos else None,
        "positives_dropped": p_drop,
        "positives_flagged": p_flag,
        "positives_kept": n(pos, "keep"),
        "combined_recall": round((p_drop + p_flag) / len(pos), 4) if pos else None,
        "negatives_dropped": n_drop,
        "negatives_flagged": n_flag,
        "negatives_kept": n(neg, "keep"),
        "drop_precision": round(p_drop / (p_drop + n_drop), 4) if p_drop + n_drop else None,
        "misses": [{"id": x["id"], "gold_reason": x["gold_reason"]} for x in pos if x["predicted"] == "keep"],
        "false_drops": [
            {"id": x["id"], "reason": x["reason"], "texts": x["texts"]}
            for x in neg
            if x["predicted"] == "drop"
        ],
        "caught_by_reason": dict(Counter(x["reason"] for x in pos if x["predicted"] != "keep")),
        "negative_flags_by_reason": dict(Counter(x["reason"] for x in neg if x["predicted"] == "flagged")),
        "errors": sum(1 for x in rows if x["error"]),
    }
    return {"summary": summary, "rows": rows}

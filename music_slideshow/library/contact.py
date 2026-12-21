"""Chat-friendly review: numbered contact sheets (12 per sheet, 4x3) + decision-text parser."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .triage import TriageItem

COLS, ROWS = 4, 3
CELL_W, CELL_H, BAR = 400, 290, 40
BUCKET_COLOR = {"auto_keep": (80, 200, 80), "auto_reject": (230, 80, 80), "ask_user": (240, 200, 60)}


def _font(size: int):
    for name in ("DejaVuSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def _fit(path: Path) -> Image.Image:
    try:
        with Image.open(path) as im:
            im.seek(0)
            rgb = im.convert("RGB")
    except Exception:
        rgb = Image.new("RGB", (CELL_W, CELL_H), (60, 0, 60))
    rgb.thumbnail((CELL_W - 6, CELL_H - BAR - 6))
    return rgb


def write_contact_sheets(
    items: Sequence[TriageItem],
    image_path,
    out_dir: Path,
    per_sheet: int = COLS * ROWS,
    start: int = 1,
    numbers: dict[str, int] | None = None,
) -> tuple[list[Path], dict[str, str]]:
    """Write sheet_01.jpg ... (items in display order) and review_order.json {number: id}.

    `image_path(id) -> Path`. Numbers run continuously from `start` unless `numbers` {id: n} is given
    (stable numbering, see `assign_numbers`).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("sheet_*.jpg"):
        old.unlink()
    big, small = _font(64), _font(20)
    order: dict[str, str] = {}
    files: list[Path] = []
    for si, off in enumerate(range(0, len(items), per_sheet), 1):
        chunk = items[off : off + per_sheet]
        sheet = Image.new("RGB", (COLS * CELL_W, ROWS * CELL_H), (17, 17, 17))
        d = ImageDraw.Draw(sheet)
        for k, it in enumerate(chunk):
            num = numbers[it.id] if numbers else start + off + k
            order[str(num)] = it.id
            x, y = (k % COLS) * CELL_W, (k // COLS) * CELL_H
            d.rectangle(
                [x + 2, y + 2, x + CELL_W - 3, y + CELL_H - 3], outline=BUCKET_COLOR.get(it.bucket), width=3
            )
            im = _fit(image_path(it.id))
            sheet.paste(im, (x + (CELL_W - im.width) // 2, y + 3 + (CELL_H - BAR - 6 - im.height) // 2))
            d.text(
                (x + 10, y + 4), str(num), font=big, fill=(255, 235, 0), stroke_width=4, stroke_fill=(0, 0, 0)
            )
            theme = "+".join(it.suggested) or "?"
            label = f"{theme} | {it.bucket.replace('_', ' ')} {it.p_keep:.2f}"
            d.text((x + 8, y + CELL_H - BAR + 6), label, font=small, fill=(235, 235, 235))
        f = out_dir / f"sheet_{si:02d}.jpg"
        sheet.save(f, quality=85)
        files.append(f)
    (out_dir / "review_order.json").write_text(json.dumps(order, indent=1))
    return files, order


def assign_numbers(ids: Sequence[str], state_file: Path) -> dict[str, int]:
    """Stable id -> number map persisted in `state_file`; an image keeps its number across `--sheet` runs.

    New ids get fresh numbers above everything ever assigned (numbers are never reused). Ids that are no
    longer pending (decided) are dropped from the map but do not free their number.
    """
    state_file = Path(state_file)
    state: dict = {"next": 1, "ids": {}}
    if state_file.exists():
        state = json.loads(state_file.read_text())
    known: dict[str, int] = state["ids"]
    nxt = int(state["next"])
    out: dict[str, int] = {}
    for i in ids:
        if i not in known:
            known[i] = nxt
            nxt += 1
        out[i] = known[i]
    state = {"next": nxt, "ids": {i: n for i, n in known.items() if i in out}}
    state_file.parent.mkdir(parents=True, exist_ok=True)
    state_file.write_text(json.dumps(state, indent=1))
    return out


# -- "keep all except 21, 39" / "keep 1-12,15" / "reject 3,7" / "5=boy_racer"
_RETAG = re.compile(r"^(\d+)\s*=\s*([A-Za-z][A-Za-z _\-+]*)$")


class NumberSyntaxError(ValueError):
    pass


def _nums(text: str, n_max: int, valid: set[int] | None = None) -> set[int]:
    out: set[int] = set()
    for part in re.split(r"[,\s]+", text.strip()):
        if not part:
            continue
        m = re.fullmatch(r"(\d+)(?:\s*-\s*(\d+))?", part)
        if not m:
            raise NumberSyntaxError(f"cannot read {part!r} as a number or range")
        a = int(m.group(1))
        b = int(m.group(2) or a)
        if a > b:
            a, b = b, a
        if a < 1 or b > n_max:
            raise NumberSyntaxError(f"{part} is outside 1-{n_max}")
        # a range over numbers that were decided meanwhile skips the gaps; a single absent number stays
        # (it is reported as an error later)
        out.update(r for r in range(a, b + 1) if valid is None or a == b or r in valid)
    return out


def _theme(text: str, themes: Sequence[str]) -> list[str]:
    names = []
    for t in re.split(r"\+", text):
        key = re.sub(r"[\s\-]+", "_", t.strip().lower())
        if key not in themes:
            raise NumberSyntaxError(f"unknown theme {t.strip()!r} (known: {', '.join(themes)})")
        names.append(key)
    return names


def parse_numbers(
    text: str, n_max: int, themes: Sequence[str], valid: set[int] | None = None
) -> dict[int, dict]:
    """Parse the phone-friendly decision text into {number: {action, tags?}}.

    Clauses are separated by ';' or newlines, items by ','/spaces. `keep all except 21,39` keeps everything
    but 21 and 39 (those two are left UNDECIDED, not rejected: say `reject 21,39` to reject them). An explicit
    keep/reject always beats an `all` clause; a number both kept and rejected explicitly is an error.
    `N=theme[+theme]` re-tags N (only meaningful for kept images).
    """
    keep: set[int] = set()
    reject: set[int] = set()
    all_keep: set[int] = set()
    all_reject: set[int] = set()
    retag: dict[int, list[str]] = {}
    everything = set(range(1, n_max + 1)) if valid is None else set(valid)

    def flush(verb: str | None, all_flag: bool, listed: set[int], excepted: set[int]) -> None:
        """Close one `keep|reject ...` segment; `except` removes numbers from that segment."""
        if verb is None:
            return
        if all_flag:
            (all_keep if verb == "keep" else all_reject).update(everything - excepted)
        else:
            (keep if verb == "keep" else reject).update(listed - excepted)

    for clause in re.split(r"[;\n]", text):
        verb: str | None = None
        mode = "list"  # becomes "except" after the word `except`
        all_flag = False
        listed: set[int] = set()
        excepted: set[int] = set()
        for tok in clause.split(","):
            tok = tok.strip()
            if not tok:
                continue
            rt = _RETAG.match(tok)
            if rt:
                n = int(rt.group(1))
                if not 1 <= n <= n_max:
                    raise NumberSyntaxError(f"{n} is outside 1-{n_max}")
                retag[n] = _theme(rt.group(2), themes)
                continue
            m = re.match(r"^(keep|reject)\b\s*(.*)$", tok, re.I)
            if m:
                flush(verb, all_flag, listed, excepted)
                verb, rest = m.group(1).lower(), m.group(2).strip()
                mode, all_flag, listed, excepted = "list", False, set(), set()
            else:
                rest = tok
                if verb is None:
                    raise NumberSyntaxError(f"expected 'keep' or 'reject' before {tok!r}")
            parts = re.split(r"\bexcept\b", rest, maxsplit=1, flags=re.I)
            head = parts[0].strip()
            if mode == "list":
                if head.lower().startswith("all"):
                    all_flag, head = True, head[3:].strip()
                nums = _nums(head, n_max, valid)
                if all_flag and nums:
                    raise NumberSyntaxError(f"unexpected numbers after 'all' in {tok!r}")
                listed |= nums
            else:
                excepted |= _nums(head, n_max, valid)
            if len(parts) == 2:
                mode = "except"
                excepted |= _nums(parts[1], n_max, valid)
        flush(verb, all_flag, listed, excepted)
    both = keep & reject
    if both:
        raise NumberSyntaxError(f"{sorted(both)} are both kept and rejected")
    final_keep = keep | (all_keep - reject)
    final_reject = reject | (all_reject - keep)
    if final_keep & final_reject:
        raise NumberSyntaxError(f"{sorted(final_keep & final_reject)} are both kept and rejected")
    dec: dict[int, dict] = {n: {"action": "keep"} for n in sorted(final_keep)}
    dec.update({n: {"action": "reject"} for n in sorted(final_reject)})
    for n, tags in retag.items():
        if n not in final_keep:
            raise NumberSyntaxError(
                f"{n}={'+'.join(tags)}: re-tag only applies to kept images; {n} is not kept"
            )
        dec[n]["tags"] = tags
    return dec


def numbers_to_decisions(
    text: str, order: dict[str, str], themes: Sequence[str]
) -> tuple[dict[str, dict], list[str]]:
    """Map the parsed numbers to {id: decision}; second value = warnings (e.g. retag of a non-kept number)."""
    n_max = max((int(k) for k in order), default=0)
    parsed = parse_numbers(text, n_max, themes, valid={int(k) for k in order})
    missing = [n for n in parsed if str(n) not in order]
    if missing:
        raise NumberSyntaxError(f"numbers {missing} are not in review_order.json")
    dec = {order[str(n)]: d for n, d in parsed.items()}
    left = len(order) - len(parsed)
    return dec, [f"{left} of {len(order)} numbers left undecided"] if left else []

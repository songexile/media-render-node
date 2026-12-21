"""niches: reversible pause of a niche (image theme + its footage vibe) for AUTO picking (user, 6 Dec 2026).

A niche is paused with `paused: true` on its entry in config/themes.yaml, under `themes:` and/or `vibes:`.
A paused name also pauses its links: a vibe is paused when its own entry or any of its `aliases` that is a
paused theme key is paused (gym <-> gym_aesthetic), and then every alias counts as paused too. A style
(styles/*.yaml) whose `themes` are ALL paused is a paused style (dark_gym).

While paused nothing auto-picks it: `themes --themes auto` (clip-led), `variants` (planner palette),
make-song's no-theme pool, and `tg remind` / `tg status` ("post this one first"). Asking for it by name
(`--themes gym`, `--style dark_gym`) is refused with "paused; unpause first". Nothing is deleted or hidden:
images, clips, tags, moments, sheets and the picker stay as they are; review-sheet still works.

Toggle: edit the yaml, or `niches pause|unpause NAME` / `niches list`, or Telegram `pause gym` /
`unpause gym` / `paused` through `tg msg`. The yaml is edited line by line (comments kept); unpause removes
exactly the line pause added, so a pause + unpause round trip leaves the file byte-identical.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

THEMES_FILE = "themes.yaml"
FLAG = "paused"


class NicheError(Exception):
    """Unknown niche / unreadable config. Nothing applied. exit_code 2."""

    def __init__(self, message: str, exit_code: int = 2):
        super().__init__(message)
        self.message, self.exit_code = message, exit_code


@dataclass(frozen=True)
class Paused:
    themes: frozenset[str] = frozenset()  # image theme keys (incl. ones paused through a vibe alias)
    vibes: frozenset[str] = frozenset()  # footage vibe names
    names: frozenset[str] = frozenset()  # every paused word: themes, vibes, vibe aliases
    styles: frozenset[str] = frozenset()  # styles whose themes are all paused

    def __bool__(self) -> bool:
        return bool(self.names)

    def has(self, word: str | None) -> bool:
        return bool(word) and _norm(str(word)) in self.names

    def any_part(self, text: str | None) -> bool:
        """A theme field like `gym_aesthetic+night_city` / `a,b` is paused when any part is."""
        return any(self.has(p) for p in re.split(r"[+,;\s]+", text or "") if p)


@dataclass
class Target:
    word: str  # canonical niche name (the vibe when there is one: gym_aesthetic / lifting -> gym)
    themes: list[str] = field(default_factory=list)
    vibes: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        return ", ".join([*(f"theme {t}" for t in self.themes), *(f"vibe {v}" for v in self.vibes)])


def _norm(word: str) -> str:
    from .vibes import norm_word

    return norm_word(word)


def _doc(config_dir: Path) -> dict[str, Any]:
    from .paths import load_yaml

    p = Path(config_dir) / THEMES_FILE
    if not p.is_file():
        return {}
    return load_yaml(p) or {}


def _entries(doc: Mapping[str, Any], block: str) -> dict[str, dict]:
    return {str(k): (v if isinstance(v, dict) else {}) for k, v in (doc.get(block) or {}).items()}


def load(config_dir: Path, styles_root: Path | None = None) -> Paused:
    """The paused set from config/themes.yaml (missing file = nothing paused)."""
    doc = _doc(config_dir)
    themes, vibes = _entries(doc, "themes"), _entries(doc, "vibes")
    names = {k for k, v in themes.items() if v.get(FLAG) is True}
    names |= {k for k, v in vibes.items() if v.get(FLAG) is True}
    for name, v in vibes.items():
        aliases = {_norm(str(a)) for a in v.get("aliases") or ()}
        if name in names or aliases & names:
            names |= {name} | aliases
    p_themes = frozenset(t for t in themes if t in names)
    p_vibes = frozenset(v for v in vibes if v in names)
    styles: set[str] = set()
    if names:
        root = Path(styles_root) if styles_root else Path(config_dir).parent
        styles = paused_styles(names, root)
    return Paused(p_themes, p_vibes, frozenset(names), frozenset(styles))


def paused_styles(names: Iterable[str], root: Path) -> set[str]:
    from . import styles as ST

    names = set(names)
    out: set[str] = set()
    for sname, path in ST.list_styles(root).items():
        try:
            st = ST.load_style(path)
        except Exception:  # a broken style is not this module's business
            continue
        if style_paused(st.themes, names):
            out.add(sname)
    return out


def style_paused(style_themes: Iterable[str], names: Iterable[str]) -> bool:
    th, nm = list(style_themes or ()), set(names)
    return bool(th) and all(_norm(t) in nm for t in th)


def unpause_hint(word: str) -> str:
    return f"python -m music_slideshow niches unpause {word}  (or Telegram: unpause {word})"


def refusal(word: str, what: str = "niche") -> str:
    return f"{what} {word} is paused (user, 6 Dec 2026); unpause first: {unpause_hint(word)}"


def resolve(config_dir: Path, word: str) -> Target:
    """A typed niche (theme key, vibe or vibe alias) -> the theme / vibe entries to flag. Unknown = error."""
    doc = _doc(config_dir)
    themes, vibes = _entries(doc, "themes"), _entries(doc, "vibes")
    w = _norm(word)
    if not w:
        raise NicheError("no niche named. Nothing applied.")
    vibe = w if w in vibes else None
    if vibe is None:
        vibe = next(
            (n for n, v in vibes.items() if w in {_norm(str(a)) for a in v.get("aliases") or ()}), None
        )
    th: list[str] = []
    if w in themes:
        th.append(w)
    if vibe:
        for t in [vibe, *(_norm(str(a)) for a in vibes[vibe].get("aliases") or ())]:
            if t in themes and t not in th:
                th.append(t)
    if not th and not vibe:
        known = sorted(set(themes) | set(vibes))
        raise NicheError(f"unknown niche {word.strip()!r}; known: {', '.join(known)}. Nothing applied.")
    return Target(vibe or th[0], th, [vibe] if vibe else [])  # canonical name: the vibe, else the theme


# -- line-based yaml edit (keeps every comment) -------------------------------------------------------------

_KEY_RX = re.compile(r"^(\s*)([A-Za-z0-9_\-\"']+):\s*(#.*)?$")


def _block_range(lines: list[str], block: str) -> tuple[int, int] | None:
    start = next((i for i, ln in enumerate(lines) if re.match(rf"^{re.escape(block)}:\s*(#.*)?$", ln)), None)
    if start is None:
        return None
    end = len(lines)
    for j in range(start + 1, len(lines)):
        ln = lines[j]
        if ln.strip() and not ln.startswith((" ", "\t", "#")):
            end = j
            break
    return start + 1, end


def _entry_range(lines: list[str], block: str, key: str) -> tuple[int, int, str] | None:
    """(key line, end, child indent) of `key:` inside the top-level `block:`."""
    br = _block_range(lines, block)
    if br is None:
        return None
    lo, hi = br
    indent = None
    for i in range(lo, hi):
        m = _KEY_RX.match(lines[i])
        if not m or lines[i].lstrip().startswith("#"):
            continue
        if indent is None:
            indent = m.group(1)
        if m.group(1) == indent and m.group(2).strip("\"'") == key:
            end = hi
            for j in range(i + 1, hi):
                ln = lines[j]
                if ln.strip() and not ln.lstrip().startswith("#"):
                    lead = len(ln) - len(ln.lstrip())
                    if lead <= len(indent):
                        end = j
                        break
            child = indent + "  "
            for j in range(i + 1, end):
                ln = lines[j]
                if ln.strip() and not ln.lstrip().startswith("#"):
                    child = ln[: len(ln) - len(ln.lstrip())]
                    break
            return i, end, child
    return None


PAUSE_LINE = "{indent}paused: true  # niches pause (user); undo: niches unpause {word}\n"


def set_flag_text(text: str, block: str, key: str, paused: bool, word: str) -> str:
    lines = text.splitlines(keepends=True)
    er = _entry_range(lines, block, key)
    if er is None:
        raise NicheError(f"{block}.{key} not found in {THEMES_FILE}. Nothing applied.")
    i, end, child = er
    flag_rx = re.compile(rf"^{re.escape(child)}{FLAG}:\s*")
    at = next((j for j in range(i + 1, end) if flag_rx.match(lines[j])), None)
    if paused:
        new = PAUSE_LINE.format(indent=child, word=word)
        if at is not None:
            lines[at] = new
        else:
            lines.insert(i + 1, new)
    elif at is not None:
        del lines[at]
    return "".join(lines)


def set_paused(config_dir: Path, word: str, paused: bool, dry_run: bool = False) -> dict:
    """Flag (or unflag) every theme / vibe entry the word resolves to. Verified by re-reading the yaml; on
    any mismatch the original file is kept. Returns {word, themes, vibes, changed, paused}."""
    import yaml

    path = Path(config_dir) / THEMES_FILE
    if not path.is_file():
        raise NicheError(f"{path} not found. Nothing applied.")
    tgt = resolve(config_dir, word)
    before = load(config_dir)
    old = path.read_text(encoding="utf-8")
    text = old
    for t in tgt.themes:
        text = set_flag_text(text, "themes", t, paused, tgt.word)
    for v in tgt.vibes:
        text = set_flag_text(text, "vibes", v, paused, tgt.word)
    doc = yaml.safe_load(text) or {}
    for block, keys in (("themes", tgt.themes), ("vibes", tgt.vibes)):
        for k in keys:
            got = bool(((doc.get(block) or {}).get(k) or {}).get(FLAG))
            if got != paused:
                raise NicheError(f"could not set {block}.{k} paused={paused}; {path} left unchanged.", 1)
    changed = text != old
    if changed and not dry_run:
        tmp = path.with_suffix(".yaml.tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
    after = load(config_dir) if not dry_run else before
    return {
        "word": tgt.word,
        "themes": tgt.themes,
        "vibes": tgt.vibes,
        "paused": paused,
        "changed": changed,
        "dry_run": dry_run,
        "now_paused": sorted(after.names),
        "paused_styles": sorted(after.styles),
    }


def listing(config_dir: Path) -> dict:
    doc = _doc(config_dir)
    p = load(config_dir)
    themes, vibes = list(_entries(doc, "themes")), list(_entries(doc, "vibes"))
    return {
        "paused_themes": sorted(p.themes),
        "paused_vibes": sorted(p.vibes),
        "paused_styles": sorted(p.styles),
        "active_themes": [t for t in themes if t not in p.names],
        "active_vibes": [v for v in vibes if v not in p.names],
    }


def listing_text(info: Mapping[str, Any]) -> str:
    if not (info["paused_themes"] or info["paused_vibes"]):
        return "Nothing is paused. Every niche can be auto-picked."
    out = [
        "Paused (never auto-picked for renders or the daily reminder; library, tags and sheets untouched):",
        f"  themes: {', '.join(info['paused_themes']) or '-'}",
        f"  vibes:  {', '.join(info['paused_vibes']) or '-'}",
    ]
    if info["paused_styles"]:
        out.append(f"  styles: {', '.join(info['paused_styles'])}")
    first = (info["paused_vibes"] or info["paused_themes"])[0]
    out.append(f"Unpause: {unpause_hint(first)}")
    return "\n".join(out)

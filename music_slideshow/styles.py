"""Pluggable looks: `styles/<name>.yaml` (or any yaml path) set the defaults of a render as DATA.

A style may define: fit, motion, captions, cut_mode (+ every_n_beats, cut_every, min_gap_beats),
hook.text_style, loudness, themes (library tag hints), opener taste rules, and an optional `grade`
(CPU ffmpeg colour look). Omitted keys inherit the engine defaults.
A style NEVER carries hook text (that is only ever the user's `--hook-text` / `hook_text:`).

Precedence: CLI flags > keys the project YAML sets itself > style > engine defaults.
Adding a look = adding a yaml file; no code changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .config import (
    CUT_MODES,
    DROP_CUTS,
    FITS,
    HOOK_TEXT_STYLES,
    MOTIONS,
    ConfigError,
    OpenerRules,
    ProjectConfig,
)
from .grade import Grade, GradeError, parse_grade

STYLES_DIR = "styles"
DEFAULT_STYLE = "default"
NONE_STYLE = "none"
BUILTIN_SIGNALS = {"people", "neon", "motion", "static", "empty_skyline", "device_only"}
TOP_KEYS = {
    "name",
    "description",
    "fit",
    "motion",
    "captions",
    "cut_mode",
    "every_n_beats",
    "cut_every",
    "min_gap_beats",
    "drop_cuts",
    "hook",
    "loudness",
    "themes",
    "opener",
    "grade",
}
LOUDNESS_KEYS = ("target_lufs", "intro_lufs", "true_peak_db")


@dataclass
class Style:
    name: str
    path: Path | None = None
    description: str = ""
    settings: dict[str, Any] = field(default_factory=dict)  # ProjectConfig attr -> value (only what is set)
    hook_text_style: str | None = None
    loudness: dict[str, Any] = field(default_factory=dict)  # target_lufs/intro_lufs (None = off)/true_peak_db
    themes: list[str] = field(default_factory=list)
    opener: OpenerRules = field(default_factory=OpenerRules)
    grade: Grade | None = None


def _search_dirs(root: Path | None) -> list[Path]:
    dirs = [
        (Path(root) if root else Path.cwd()) / STYLES_DIR,
        Path(__file__).resolve().parent.parent / STYLES_DIR,
    ]
    out: list[Path] = []
    for d in dirs:
        if d not in out:
            out.append(d)
    return out


def list_styles(root: Path | None = None) -> dict[str, Path]:
    """name -> file for every styles/*.yaml (the working dir first, then the repo's own)."""
    found: dict[str, Path] = {}
    for d in _search_dirs(root):
        for f in sorted(d.glob("*.y*ml")):
            if f.suffix in (".yaml", ".yml"):
                found.setdefault(f.stem, f)
    return found


def resolve_style(arg: str | None, root: Path | None = None) -> Style | None:
    """A style by name or path. None/"" = the `default` style (engine defaults when that file is absent);
    `none` = raw engine defaults, no style. Unknown name = ConfigError listing what exists."""
    if arg is not None and not isinstance(arg, str):
        raise ConfigError(f"style must be a name or a yaml path (got {arg!r})")
    token = (arg or "").strip()
    if token.lower() == NONE_STYLE:
        return None
    avail = list_styles(root)
    if not token:
        return load_style(avail[DEFAULT_STYLE]) if DEFAULT_STYLE in avail else None
    if token.endswith((".yaml", ".yml")) or "/" in token or "\\" in token:
        p = Path(token)
        if not p.is_absolute():
            p = (Path(root) if root else Path.cwd()) / p
        if not p.is_file():
            raise ConfigError(f"style file not found: {token}")
        return load_style(p)
    if token not in avail:
        have = ", ".join(sorted(avail)) or "(none: no styles/ folder found)"
        raise ConfigError(
            f"unknown style {token!r}; available in {STYLES_DIR}/: {have} "
            "(or pass a path to a .yaml, or `none`)"
        )
    return load_style(avail[token])


def label(style: Style | None) -> str:
    return style.name if style else NONE_STYLE


def _num_map(raw: Any, where: str) -> dict[str, float]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{where} must be a mapping of signal: weight")
    out: dict[str, float] = {}
    for k, v in raw.items():
        try:
            w = float(v)
        except (TypeError, ValueError):
            raise ConfigError(f"{where}.{k} must be a number (got {v!r})") from None
        if w < 0:
            raise ConfigError(f"{where}.{k} must be >= 0 (penalise is subtracted for you)")
        out[str(k)] = w
    return out


def _scoring_groups(path: Path) -> set[str]:
    for d in (Path.cwd() / "config", Path(__file__).resolve().parent.parent / "config"):
        f = d / "scoring.yaml"
        if f.is_file():
            try:
                return set((yaml.safe_load(f.read_text(encoding="utf-8")) or {}).get("zero_shot", {}))
            except yaml.YAMLError:
                return set()
    return set()


def _opener(raw: Any, path: Path) -> OpenerRules:
    if raw is None:
        return OpenerRules()
    if not isinstance(raw, dict):
        raise ConfigError(f"{path.name}: opener must be a mapping")
    unknown = set(raw) - {"rank", "penalise", "image_scale", "groups"}
    if unknown:
        raise ConfigError(f"{path.name}: unknown opener keys {sorted(unknown)}")
    groups: dict[str, dict[str, list[str]]] = {}
    for g, spec in (raw.get("groups") or {}).items():
        if (
            not isinstance(spec, dict)
            or not spec.get("positive")
            or not isinstance(spec.get("negative", []), list)
            or not isinstance(spec["positive"], list)
        ):
            raise ConfigError(
                f"{path.name}: opener.groups.{g} needs `positive:` (and optional `negative:`) prompt lists"
            )
        groups[str(g)] = {
            "positive": [str(x) for x in spec["positive"]],
            "negative": [str(x) for x in spec.get("negative") or []],
        }
    rules = OpenerRules(
        rank=_num_map(raw.get("rank"), f"{path.name}: opener.rank"),
        penalise=_num_map(raw.get("penalise"), f"{path.name}: opener.penalise"),
        groups=groups,
    )
    if raw.get("image_scale") is not None:
        try:
            rules.image_scale = float(raw["image_scale"])
        except (TypeError, ValueError):
            raise ConfigError(f"{path.name}: opener.image_scale must be a number") from None
    known = BUILTIN_SIGNALS | set(groups) | _scoring_groups(path)
    bad = sorted(k for k in {*rules.rank, *rules.penalise} if k not in known and not k.startswith("setting:"))
    if bad:
        raise ConfigError(
            f"{path.name}: unknown opener signal(s) {bad}; use {sorted(BUILTIN_SIGNALS)}, `setting:<name>`, "
            "a group from config/scoring.yaml zero_shot, or define it under opener.groups"
        )
    return rules


def load_style(path: Path | str) -> Style:
    from .loudness import parse_target

    path = Path(path)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as e:
        raise ConfigError(f"cannot read style {path}: {e}") from None
    if not isinstance(raw, dict):
        raise ConfigError(f"style {path.name} must be a mapping")
    unknown = set(raw) - TOP_KEYS
    if unknown:
        raise ConfigError(f"{path.name}: unknown style keys {sorted(unknown)}; allowed: {sorted(TOP_KEYS)}")
    st = Style(name=path.stem, path=path, description=str(raw.get("description") or ""))
    if raw.get("drop_cuts") is False:
        raw["drop_cuts"] = "off"
    for key, allowed in (
        ("fit", FITS),
        ("motion", MOTIONS),
        ("cut_mode", CUT_MODES),
        ("drop_cuts", DROP_CUTS),
    ):
        if key in raw:
            if raw[key] not in allowed:
                raise ConfigError(f"{path.name}: {key} must be one of {allowed} (got {raw[key]!r})")
            st.settings[key] = raw[key]
    if "captions" in raw:
        st.settings["captions"] = bool(raw["captions"])
    if "every_n_beats" in raw:
        st.settings["every_n_beats"] = int(raw["every_n_beats"])
    if "min_gap_beats" in raw:
        st.settings["min_gap_beats"] = float(raw["min_gap_beats"])
    if "cut_every" in raw:
        from .config import parse_cut_every

        try:
            st.settings["cut_every"] = parse_cut_every(raw["cut_every"])
        except ConfigError as e:
            raise ConfigError(f"{path.name}: {e}") from None
    hook = raw.get("hook") or {}
    if not isinstance(hook, dict):
        raise ConfigError(f"{path.name}: hook must be a mapping")
    if set(hook) - {"text_style"}:
        raise ConfigError(
            f"{path.name}: a style only sets hook.text_style; hook TEXT comes from you "
            "(--hook-text), never a style"
        )
    if "text_style" in hook:
        if hook["text_style"] not in HOOK_TEXT_STYLES:
            raise ConfigError(f"{path.name}: hook.text_style must be one of {HOOK_TEXT_STYLES}")
        st.hook_text_style = hook["text_style"]
    ld = raw.get("loudness")
    if isinstance(ld, str) or ld is False:
        if ld is False or str(ld).lower() == "off":
            st.loudness = {"target_lufs": None, "intro_lufs": None}
        else:
            raise ConfigError(f"{path.name}: loudness must be `off` or a mapping")
    elif ld is not None:
        if not isinstance(ld, dict) or set(ld) - set(LOUDNESS_KEYS):
            raise ConfigError(f"{path.name}: loudness takes {LOUDNESS_KEYS} (or `off`)")
        for k, v in ld.items():
            st.loudness[k] = float(v) if k == "true_peak_db" else parse_target(v)
    themes = raw.get("themes") or []
    if not isinstance(themes, list) or not all(isinstance(t, str) for t in themes):
        raise ConfigError(f"{path.name}: themes must be a list of theme tag names")
    st.themes = list(themes)
    st.opener = _opener(raw.get("opener"), path)
    if "grade" in raw:
        try:
            st.grade = parse_grade(raw.get("grade"), f"{path.name}: grade")
        except GradeError as e:
            raise ConfigError(str(e)) from None
    return st


def apply_style(cfg: ProjectConfig, style: Style | None, root: Path | None = None) -> ProjectConfig:
    """Fill `cfg` from the style, except for keys the project YAML set (`cfg.explicit`). In place."""
    del root
    cfg.style = label(style) if style else ""
    if style is None:
        return cfg
    ex = cfg.explicit
    for k, v in style.settings.items():
        if k not in ex:
            setattr(cfg, k, v)
    if style.hook_text_style and "hook_text_style" not in ex:
        cfg.hook.text_style = style.hook_text_style
    for k, v in style.loudness.items():
        if k not in ex:
            setattr(cfg, k, v)
    if style.themes and "themes" not in ex:
        cfg.themes = list(style.themes)
    cfg.opener_rules = style.opener
    if "grade" not in ex:
        cfg.grade = style.grade
    return cfg


def all_groups(root: Path | None = None) -> dict[str, dict[str, list[str]]]:
    """Inline CLIP groups defined by any style file (for `library backfill-flags`)."""
    out: dict[str, dict[str, list[str]]] = {}
    for f in list_styles(root).values():
        try:
            out.update(load_style(f).opener.groups)
        except ConfigError:
            continue
    return out

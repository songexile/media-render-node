"""doctor: can this machine render, and where is the library thin?

Checks are `ok | warn | fail`. Only a missing REQUIRED tool/module (ffmpeg, the render Python packages,
Python < 3.12) fails, which makes the command exit 1; everything else (yt-dlp, CLIP/torch, empty folders,
thin library areas) is a warning with the fix. The library gap report counts usable stills per style and
per theme tag (the same pool rule as make-song, minimum DEFAULT_MIN_SHOTS) and, when
media/clips/index.json exists, clips per tag.
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from . import cliplib as CLB
from . import styles as ST
from .config import ConfigError
from .paths import Paths, load_yaml

MIN_STILLS = 12  # = song.DEFAULT_MIN_SHOTS (make-song's --min-shots default)
MIN_CLIPS = 3  # documented default: fewer indexed clips than this per area = thin (clips are optional)
REQUIRED_MODULES = ("numpy", "PIL", "librosa", "soundfile", "yaml", "cv2", "tqdm")
PY_MIN = (3, 12)


def check(name: str, status: str, detail: str, fix: str = "") -> dict[str, str]:
    return {"name": name, "status": status, "detail": detail, **({"fix": fix} if fix else {})}


def _has(mod: str) -> bool:
    try:
        return importlib.util.find_spec(mod) is not None
    except (ImportError, ValueError):
        return False


def tool_checks() -> list[dict[str, str]]:
    out = []
    from .render import ffmpeg_exe

    try:
        exe = ffmpeg_exe()
        r = subprocess.run([exe, "-version"], capture_output=True, text=True, timeout=30)
        first = (r.stdout.splitlines() or ["ffmpeg"])[0]
        via = "PATH" if shutil.which("ffmpeg") else "imageio-ffmpeg fallback"
        out.append(check("ffmpeg", "ok" if r.returncode == 0 else "fail", f"{first} ({via}: {exe})"))
    except Exception as e:
        out.append(
            check("ffmpeg", "fail", f"not found ({e})", "apt install ffmpeg (or pip install imageio-ffmpeg)")
        )
    out.append(
        check("ffprobe", "ok", shutil.which("ffprobe") or "")
        if shutil.which("ffprobe")
        else check(
            "ffprobe", "warn", "not on PATH (clips are probed through ffmpeg instead)", "apt install ffmpeg"
        )
    )
    yt = shutil.which("yt-dlp") or ("python -m yt_dlp" if _has("yt_dlp") else "")
    out.append(
        check("yt-dlp", "ok", yt)
        if yt
        else check("yt-dlp", "warn", "missing: only `clips grab` needs it", "pip install yt-dlp")
    )
    return out


def python_checks() -> list[dict[str, str]]:
    v = sys.version_info
    out = [
        check(
            "python",
            "ok" if (v.major, v.minor) >= PY_MIN else "fail",
            f"{v.major}.{v.minor}.{v.micro} ({sys.executable})",
            "" if (v.major, v.minor) >= PY_MIN else "Python 3.12+ is required",
        )
    ]
    venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    out.append(
        check("venv", "ok", sys.prefix)
        if venv
        else check(
            "venv", "warn", "not running inside a virtualenv", "python3 -m venv .venv && . .venv/bin/activate"
        )
    )
    missing = [m for m in REQUIRED_MODULES if not _has(m)]
    out.append(
        check("render packages", "fail", f"missing: {', '.join(missing)}", "pip install -r requirements.txt")
        if missing
        else check("render packages", "ok", ", ".join(REQUIRED_MODULES))
    )
    for mod, label in (("torch", "torch"), ("open_clip", "open_clip")):
        out.append(
            check(label, "ok", "installed")
            if _has(mod)
            else check(
                label,
                "warn",
                "not installed: fine for rendering, needed for discover / review / library scans",
                "bash scripts/install_ubuntu.sh (CPU torch) or pip install -r requirements-clip.txt",
            )
        )
    return out


def path_checks(root: Path) -> list[dict[str, str]]:
    p = Paths(root)
    out = []
    for label, d, hint in (
        ("library/", p.library, "run discover + review, or import-data"),
        ("media/clips/", p.media / "clips", "optional; `clips grab` or drop clips in"),
        ("styles/", root / ST.STYLES_DIR, "needed for --style / make-song"),
        ("audio/", root / "audio", "put your song files here"),
    ):
        n = len(list(d.glob("*"))) if d.is_dir() else 0
        if label == "styles/":
            n = len(ST.list_styles(root))
        out.append(
            check(label, "ok", f"{d} ({n} entries)")
            if d.is_dir() and n
            else check(label, "warn", f"{d} {'is empty' if d.is_dir() else 'does not exist'}", hint)
        )
    o = p.out
    try:
        o.mkdir(parents=True, exist_ok=True)
        probe = o / ".doctor-write-test"
        probe.write_text("x")
        probe.unlink()
        out.append(check("out/", "ok", f"{o} (writable)"))
    except OSError as e:
        out.append(check("out/", "fail", f"{o} not writable ({e})", "fix permissions on out/"))
    return out


def _all_themes(root: Path) -> list[str]:
    try:
        return list(load_yaml(Paths(root).config / "themes.yaml").get("themes") or {})
    except OSError:
        return []


def gap_report(root: Path, min_stills: int = MIN_STILLS, min_clips: int = MIN_CLIPS) -> dict[str, Any]:
    """Usable stills + clips per style and per tag, thin areas flagged."""
    from .library.index import Library
    from .song import style_pool

    p = Paths(root)
    lib = Library(p.library)
    usable = {i: r for i, r in lib.images.items() if not r.get("synthetic")}
    tag_counts: dict[str, int] = {}
    for r in usable.values():
        for t in r.get("tags", ()):
            tag_counts[t] = tag_counts.get(t, 0) + 1
    clips_dir = p.media / "clips"
    idx = CLB.load_index(clips_dir)
    tags = CLB.load_tags(clips_dir) if idx else {}
    recs = [CLB.effective(r, tags.get(n)) for n, r in idx.items() if not tags.get(n, {}).get("avoid")]
    still_floor = CLB.MOTION_REF * CLB.NO_MOTION
    clip_tags: dict[str, int] = {
        "any": len(recs),
        "has_person": sum(1 for r in recs if r.get("has_person")),
        "moving": sum(1 for r in recs if float(r.get("motion_first_0_5s") or 0) >= still_floor),
        "neon": sum(1 for r in recs if float(r.get("neon") or 0) >= 0.5),
    }
    for r in recs:
        if r.get("setting"):
            key = f"setting:{r['setting']}"
            clip_tags[key] = clip_tags.get(key, 0) + 1
    styles: list[dict[str, Any]] = []
    thin: list[str] = []
    for name, path in sorted(ST.list_styles(root).items()):
        try:
            st = ST.load_style(path)
        except ConfigError as e:
            styles.append({"style": name, "error": str(e)})
            thin.append(f"style {name}: cannot load ({e})")
            continue
        stills = len(style_pool(lib, st.themes))
        wanted = [k.split(":", 1)[1] for k in st.opener.rank if k.startswith("setting:")]
        row: dict[str, Any] = {
            "style": name,
            "themes": list(st.themes) or ["(any)"],
            "stills": stills,
            "required": min_stills,
            "stills_thin": stills < min_stills,
            "per_theme": {t: tag_counts.get(t, 0) for t in st.themes},
            "clips_for_settings": {s: clip_tags.get(f"setting:{s}", 0) for s in wanted},
        }
        if row["stills_thin"]:
            thin.append(f"style {name}: {stills}/{min_stills} stills (make-song would skip it)")
        for t, n in row["per_theme"].items():
            if n < min_stills:
                thin.append(f"theme {t} (style {name}): {n}/{min_stills} stills")
        if idx and clip_tags["any"] < min_clips:
            row["clips_thin"] = True
        styles.append(row)
    if idx and clip_tags["any"] < min_clips:
        thin.append(f"clips: {clip_tags['any']}/{min_clips} indexed (optional; `clips grab` adds more)")
    themes = {t: tag_counts.get(t, 0) for t in sorted({*_all_themes(root), *tag_counts})}
    for t, n in themes.items():
        if n == 0:
            thin.append(f"theme {t}: no approved images")
    return {
        "min_stills": min_stills,
        "min_clips": min_clips,
        "stills_total": len(usable),
        "styles": styles,
        "themes": themes,
        "clips": {"indexed": bool(idx), "tags": clip_tags},
        "thin": sorted(dict.fromkeys(thin)),
    }


def run(root: Path) -> dict[str, Any]:
    checks = [*tool_checks(), *python_checks(), *path_checks(root)]
    gaps = gap_report(root)
    failed = [c for c in checks if c["status"] == "fail"]
    return {
        "ok": not failed,
        "can_render": not failed,
        "failed": [c["name"] for c in failed],
        "checks": checks,
        "gaps": gaps,
    }


def format_report(rep: dict[str, Any]) -> str:
    mark = {"ok": "ok  ", "warn": "WARN", "fail": "FAIL"}
    lines = ["checks:"]
    for c in rep["checks"]:
        lines.append(f"  [{mark[c['status']]}] {c['name']}: {c['detail']}")
        if c.get("fix") and c["status"] != "ok":
            lines.append(f"         fix: {c['fix']}")
    g = rep["gaps"]
    lines += [
        "",
        f"library gap report ({g['stills_total']} usable stills; need {g['min_stills']} per style):",
    ]
    for s in g["styles"]:
        if "error" in s:
            lines.append(f"  {s['style']}: ERROR {s['error']}")
            continue
        flag = "  <- THIN" if s["stills_thin"] else ""
        per = ", ".join(f"{t}={n}" for t, n in s["per_theme"].items())
        lines.append(
            f"  style {s['style']}: {s['stills']} stills [{', '.join(s['themes'])}]{flag}"
            + (f" ({per})" if per else "")
        )
    lines.append("  tags: " + (", ".join(f"{t}={n}" for t, n in g["themes"].items()) or "(none)"))
    ct = g["clips"]
    lines.append(
        "  clips: "
        + (
            ", ".join(f"{k}={v}" for k, v in ct["tags"].items())
            if ct["indexed"]
            else "no media/clips/index.json"
        )
    )
    lines += ["", ("thin areas:" if g["thin"] else "no thin areas.")] + [f"  - {t}" for t in g["thin"]]
    lines.append("")
    lines.append(
        "can render: yes" if rep["can_render"] else f"can render: NO (fix: {', '.join(rep['failed'])})"
    )
    return "\n".join(lines)

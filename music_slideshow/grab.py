"""clips grab: download ONE time section of a video with yt-dlp into media/clips/, then index + tag it.

Times are SECONDS of the video. The CLI takes `SEC`, `M:SS` or `H:MM:SS` (so `0:23` is 23 seconds, never
23 minutes) and always hands yt-dlp the section as `*START-END` in plain seconds (`*23-53`); the colon form
is never passed through, because yt-dlp reads a bare `00:23:00`-style value as hours/minutes. Only that
section is downloaded (`--download-sections`), never the whole video.
"""

from __future__ import annotations

import math
import re
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from . import cliplib as CLB
from .config import ConfigError

MAX_SECTION = 600.0  # one grab is a short clip, not a film (also the cliplib scan limit)
_YES = {"yes", "true", "1", "on"}
_NO = {"no", "false", "0", "off"}
FORMAT = "bv*[height<=1080]+ba/b[height<=1080]/b"
_ID_RES = (
    re.compile(r"[?&]v=([\w-]{6,})"),
    re.compile(r"youtu\.be/([\w-]{6,})"),
    re.compile(r"/(?:shorts|embed|live|v)/([\w-]{6,})"),
)


class GrabError(Exception):
    """A grab failed. `code` is the CLI error code; `exit_code` 2 = bad input, 1 = failed run/tool."""

    def __init__(self, code: str, message: str, exit_code: int = 2):
        super().__init__(message)
        self.code, self.message, self.exit_code = code, message, exit_code


def parse_time(text: str, what: str = "time") -> float:
    """`23`, `23.5`, `0:23`, `1:05`, `1:02:03` -> seconds. Colon fields after the first must be < 60."""
    s = str(text).strip()
    if not s or s.startswith("-") or s.startswith("*"):
        raise GrabError("bad_time", f"--{what} must be seconds or M:SS (got {text!r})")
    parts = s.split(":")
    if len(parts) > 3:
        raise GrabError("bad_time", f"--{what} must be seconds, M:SS or H:MM:SS (got {text!r})")
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        raise GrabError("bad_time", f"--{what} must be seconds or M:SS (got {text!r})") from None
    if any(not math.isfinite(n) or n < 0 for n in nums) or any(n >= 60 for n in nums[1:]):
        raise GrabError("bad_time", f"--{what} {text!r}: minutes/seconds after the first colon must be 0-59")
    sec = 0.0
    for n in nums:
        sec = sec * 60 + n
    return round(sec, 3)


def validate_range(start: float, end: float) -> None:
    if end <= start:
        raise GrabError("bad_range", f"--from ({start:g}s) must be before --to ({end:g}s): empty section")
    if end - start > MAX_SECTION:
        raise GrabError("bad_range", f"section is {end - start:g}s; grab at most {MAX_SECTION:g}s at a time")


def section_arg(start: float, end: float) -> str:
    """yt-dlp --download-sections value: `*START-END`, both in plain seconds."""
    return f"*{start:g}-{end:g}"


def video_id(url: str) -> str | None:
    for rx in _ID_RES:
        m = rx.search(url)
        if m:
            return m.group(1)
    return None


def clip_stem(vid: str, start: float, end: float) -> str:
    return f"{re.sub(r'[^A-Za-z0-9_-]', '_', vid)}_{start:g}-{end:g}"


def find_ytdlp() -> list[str]:
    exe = shutil.which("yt-dlp")
    if exe:
        return [exe]
    import importlib.util

    if importlib.util.find_spec("yt_dlp") is not None:
        return [sys.executable, "-m", "yt_dlp"]
    raise GrabError(
        "ytdlp_missing", "yt-dlp is not installed (pip install yt-dlp, or bash scripts/install_ubuntu.sh)", 1
    )


def find_ffmpeg() -> str:
    from .render import ffmpeg_exe

    try:
        return ffmpeg_exe()
    except Exception:
        raise GrabError(
            "ffmpeg_missing", "ffmpeg is not installed (apt install ffmpeg, or put it on PATH)", 1
        ) from None


def parse_tags(items: Sequence[str] | None) -> dict[str, Any]:
    """`--tags has_person=yes neon=0.8 setting=alley` -> validated cliplib manual tags."""
    raw: dict[str, Any] = {}
    for it in items or []:
        if "=" not in it:
            raise GrabError(
                "bad_tags", f"--tags wants key=value (got {it!r}); keys: {', '.join(CLB.TAG_KEYS)}"
            )
        k, v = it.split("=", 1)
        k = k.strip()
        if k not in CLB.TAG_KEYS:
            raise GrabError("bad_tags", f"unknown tag {k!r}; keys: {', '.join(CLB.TAG_KEYS)}")
        low = v.strip().lower()
        if k in ("has_person", "avoid"):
            if low not in _YES | _NO:
                raise GrabError("bad_tags", f"{k} must be yes/no (got {v!r})")
            raw[k] = low in _YES
        else:
            raw[k] = v.strip()
    try:
        return CLB._clean_tags("clip", raw, "--tags")
    except ConfigError as e:
        raise GrabError("bad_tags", str(e)) from None


def write_sidecar(clip: Path, tags: dict[str, Any]) -> Path:
    """`<clip>.tags.yaml` (cliplib applies it at read time, over the auto tags). Existing keys are merged."""
    side = clip.with_name(clip.name + ".tags.yaml")
    cur: dict[str, Any] = {}
    if side.is_file():
        loaded = yaml.safe_load(side.read_text(encoding="utf-8")) or {}
        cur = dict(loaded) if isinstance(loaded, dict) else {}
    cur.update(tags)
    side.write_text(yaml.safe_dump(cur, sort_keys=True), encoding="utf-8")
    return side


@dataclass
class GrabResult:
    file: Path
    start: float
    end: float
    section: str
    downloaded: bool
    duration: float = 0.0
    sidecar: Path | None = None
    tags: dict[str, Any] | None = None


def download(
    url: str, start: float, end: float, out_dir: Path, force: bool = False, log=print
) -> tuple[Path, bool]:
    """Fetch just [start, end] s. Returns (file, downloaded); an existing file of the same name is reused
    unless `force`. Raises GrabError."""
    if not re.match(r"https?://", url):
        raise GrabError("bad_url", f"URL must start with http:// or https:// (got {url!r})")
    validate_range(start, end)
    ytdlp = find_ytdlp()
    ffmpeg = find_ffmpeg()
    out_dir = Path(out_dir)
    vid = video_id(url)
    if vid and not force:
        for ext in (".mp4", ".mkv", ".webm", ".mov"):
            have = out_dir / f"{clip_stem(vid, start, end)}{ext}"
            if have.is_file() and have.stat().st_size > 0:
                log(f"already have {have.name} (use --force to download again)")
                return have, False
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = clip_stem(vid, start, end) if vid else f"%(id)s_{start:g}-{end:g}"
    cmd = [
        *ytdlp,
        "--no-playlist",
        "--no-warnings",
        "--download-sections",
        section_arg(start, end),
        "--force-keyframes-at-cuts",
        "-f",
        FORMAT,
        "--merge-output-format",
        "mp4",
        "--ffmpeg-location",
        ffmpeg,
        "--no-simulate",
        "--print",
        "after_move:filepath",
        "-o",
        str(out_dir / f"{stem}.%(ext)s"),
        url,
    ]
    log(f"yt-dlp section {section_arg(start, end)} of {url}")
    r = run_ytdlp(cmd)
    if r.returncode != 0:
        tail = (r.stderr or "").strip().splitlines()[-3:]
        raise GrabError("ytdlp_failed", "yt-dlp failed: " + (" | ".join(tail) or f"exit {r.returncode}"), 1)
    out = next((Path(ln.strip()) for ln in reversed((r.stdout or "").splitlines()) if ln.strip()), None)
    if out is None or not out.is_file():
        pat = f"*_{start:g}-{end:g}.*" if not vid else f"{clip_stem(vid, start, end)}.*"
        found = sorted(out_dir.glob(pat), key=lambda p: p.stat().st_mtime)
        out = found[-1] if found else None
    if out is None or not out.is_file() or out.stat().st_size == 0:
        raise GrabError(
            "empty_section", "yt-dlp produced no file for that section (is the range inside the video?)", 1
        )
    return out, True


def run_ytdlp(cmd: list[str]) -> subprocess.CompletedProcess:
    """The single subprocess call to yt-dlp (tests replace it)."""
    return subprocess.run(cmd, capture_output=True, text=True, timeout=1800)

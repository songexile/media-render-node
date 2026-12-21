"""Video clip mixing: probe user-supplied clips, trim to a shot, fit to 9:16, decode muted frames via ffmpeg.

Clips are plain files in a folder (default `media/clips/`) or listed in the project YAML. Sourcing clips
(downloading, searching) is NOT part of this tool and comes later; the user drops files in themselves.
The clip's own audio is always dropped: the song is the only soundtrack.

In-point rule (v1, deterministic): seeded uniform start inside the part of the clip that still leaves
the whole shot, so the same seed always picks the same window. Clips shorter than the shot loop.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CLIP_EXTS = (".mp4", ".mov", ".webm", ".mkv", ".m4v", ".avi")


@dataclass(frozen=True)
class ClipInfo:
    path: Path
    duration: float
    width: int
    height: int
    fps: float


def _ffmpeg() -> str:
    from .render import ffmpeg_exe

    return ffmpeg_exe()


def _probe_ffprobe(path: Path, exe: str) -> ClipInfo | None:
    out = subprocess.run(
        [
            exe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,duration:format=duration",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        timeout=60,
    )
    if out.returncode != 0:
        return None
    d = json.loads(out.stdout or b"{}")
    streams = d.get("streams") or []
    if not streams:
        return None
    s = streams[0]
    num, _, den = str(s.get("r_frame_rate", "0/1")).partition("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 0.0
    dur = s.get("duration")
    if dur in (None, "N/A"):
        dur = (d.get("format") or {}).get("duration")
    return ClipInfo(path, float(dur or 0), int(s["width"]), int(s["height"]), fps)


def _probe_ffmpeg(path: Path) -> ClipInfo | None:
    """Fallback when ffprobe is not installed (imageio-ffmpeg only ships ffmpeg): parse `ffmpeg -i`."""
    r = subprocess.run([_ffmpeg(), "-hide_banner", "-i", str(path)], capture_output=True, timeout=60)
    txt = r.stderr.decode(errors="replace")
    dm = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.?\d*)", txt)
    vm = re.search(r"Video:.*?,\s*(\d{2,5})x(\d{2,5})", txt)
    if not dm or not vm:
        return None
    fm = re.search(r"([\d.]+)\s*fps", txt)
    dur = int(dm[1]) * 3600 + int(dm[2]) * 60 + float(dm[3])
    return ClipInfo(path, dur, int(vm[1]), int(vm[2]), float(fm[1]) if fm else 0.0)


def probe_clip(path: Path) -> ClipInfo | None:
    """ClipInfo or None when unreadable / no video stream / zero length."""
    try:
        exe = shutil.which("ffprobe")
        info = _probe_ffprobe(path, exe) if exe else _probe_ffmpeg(path)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError):
        return None
    if info is None or info.duration <= 0.05 or info.width < 2 or info.height < 2:
        return None
    return info


def find_clip_files(sources: list[Path]) -> list[Path]:
    """Files from folders (non-recursive) and/or explicit paths, sorted, de-duplicated. Missing = nothing."""
    out: list[Path] = []
    for s in sources:
        if s.is_dir():
            out.extend(p for p in sorted(s.iterdir()) if p.suffix.lower() in CLIP_EXTS)
        elif s.is_file():
            out.append(s)
    return list(dict.fromkeys(out))


def load_clips(sources: list[Path]) -> list[ClipInfo]:
    """Probe every clip; unreadable files are skipped with a warning on stderr (never an error)."""
    infos: list[ClipInfo] = []
    for f in find_clip_files(sources):
        info = probe_clip(f)
        if info is None:
            print(f"WARNING: skipping unreadable clip {f}", file=sys.stderr)
        else:
            infos.append(info)
    return infos


def pick_in_point(duration: float, need: float, seed: int) -> float:
    """Deterministic in-point (s): seeded uniform in [0, duration - need]; 0 if the clip is too short."""
    room = duration - need
    if room <= 0.05:
        return 0.0
    return round(float(np.random.default_rng([seed, 4242]).uniform(0, room)), 3)


REUSE_GAP = 3  # a clip is not reused within this many clip picks when another clip is free


def spread_sources(
    slots: Sequence[int],
    paths: Sequence[Path],
    order: Sequence[int],
    fixed: dict[int, Path] | None = None,
    gap: int = REUSE_GAP,
    wrap_last: int | None = None,
) -> dict[int, Path]:
    """Clip source per clip shot (`slots` = timeline shot indices). Few clips may repeat, but spread out:
    each pick is the least-used clip that is not one of the last `gap` picks and not the clip of the
    neighbouring shot (shot i-1; with `wrap_last` = index of the loop's last shot, shot 0 too) whenever
    another clip is free; ties follow the seeded `order` (so with plenty of clips this is plain round
    robin). `fixed` pins slots (the opener) before anything else is chosen."""
    fixed = dict(fixed or {})
    rank = {paths[j]: k for k, j in enumerate(order)}
    used = {p: 0 for p in paths}
    out: dict[int, Path] = {}
    recent: list[Path] = []
    g = max(0, min(gap, len(paths) - 1))
    for i in sorted(set(slots) | set(fixed)):
        if i in fixed:
            pick = fixed[i]
        else:
            near = {out[j] for j in (i - 1,) if j in out}
            if wrap_last is not None and i == wrap_last and 0 in out:
                near.add(out[0])
            banned = near | (set(recent[-g:]) if g else set())
            pool = [p for p in paths if p not in banned] or [p for p in paths if p not in near] or list(paths)
            pick = min(pool, key=lambda p: (used[p], rank[p]))
        out[i] = pick
        used[pick] = used.get(pick, 0) + 1
        recent.append(pick)
    return {i: p for i, p in out.items() if i in set(slots) | set(fixed)}


def assign_windows(
    duration: float,
    needs: list[float],
    floor: float = 0.0,
    blocked: Sequence[tuple[float, float]] = (),
) -> list[float]:
    """In-points (s) for shots that share ONE source clip, in timeline order: sequential, non-overlapping
    windows that advance through the footage (first at 0, each next one starts where the last ended).
    If the next shot no longer fits in the remaining footage, wrap back to 0 (windows then overlap only
    because the source is exhausted); a shot longer than the clip starts at 0 (ffmpeg loops it).
    `floor` = footage already used (the ambient intro): windows start there and wrap back to it, not to 0,
    whenever a window fits after it. `blocked` = spans (a, b) already taken (the auto-picked opener):
    windows skip past them while the footage allows."""
    out: list[float] = []
    cursor = floor

    def skip(c: float, need: float) -> float:
        for _ in range(len(blocked) + 1):  # jump past every blocked span the window would touch
            hit = next((b for a, b in blocked if c < b - 1e-6 and c + need > a + 1e-6), None)
            if hit is None:
                return c
            c = hit
        return c

    for need in needs:
        cursor = skip(cursor, need)
        if cursor + need > duration + 0.05:
            cursor = skip(floor if floor + need <= duration + 0.05 else 0.0, need)
            if cursor + need > duration + 0.05:  # no free gap left: reuse footage from the start
                cursor = floor if floor + need <= duration + 0.05 else 0.0
        out.append(round(cursor, 3))
        cursor += need
    return out


def video_filter(layout: str, w: int, h: int, fps: int) -> str:
    """ffmpeg -vf chain: constant fps, then fit to exactly w x h. Layouts match the stills:
    framed = whole clip over a blurred fill (fit blur), full = cover + centre-crop (fit crop),
    stretch = non-uniform scale (fit stretch)."""
    head = f"fps={fps},"
    if layout == "stretch":
        body = f"scale={w}:{h},setsar=1"
    elif layout == "full":
        body = f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},setsar=1"
    else:
        body = (
            f"split=2[a][b];[a]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},"
            f"scale={max(2, w // 8)}:{max(2, h // 8)},boxblur=3:1,scale={w}:{h},eq=brightness=-0.05[bg];"
            f"[b]scale={w}:{h}:force_original_aspect_ratio=decrease[fg];"
            "[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1"
        )
    return head + body + ",format=rgb24"


def clip_command(
    path: Path,
    in_point: float,
    n_frames: int,
    src_duration: float,
    layout: str,
    w: int,
    h: int,
    fps: int,
) -> list[str]:
    """ffmpeg argv that writes exactly `n_frames` raw rgb24 frames of the trimmed, fitted, MUTED clip."""
    loop = ["-stream_loop", "-1"] if src_duration < n_frames / fps + in_point else []
    return [
        _ffmpeg(),
        "-v",
        "error",
        *loop,
        "-ss",
        f"{in_point:.3f}",
        "-i",
        str(path),
        "-an",  # the song is the only audio
        "-vf",
        video_filter(layout, w, h, fps),
        "-frames:v",
        str(n_frames),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]


class ClipStream:
    """Sequential frame reader over one trimmed clip segment (a live ffmpeg pipe). Holds the last frame if the
    decoder ends early."""

    def __init__(self, cmd: list[str], w: int, h: int):
        self.w, self.h = w, h
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.last: np.ndarray | None = None

    def read(self) -> np.ndarray:
        n = self.w * self.h * 3
        buf = b""
        if self.proc.stdout is not None:
            buf = self.proc.stdout.read(n)
        if len(buf) == n:
            self.last = np.frombuffer(buf, np.uint8).reshape(self.h, self.w, 3)
        elif self.last is None:
            self.last = np.zeros((self.h, self.w, 3), np.uint8)
        return self.last

    def close(self) -> None:
        if self.proc.stdout is not None:
            self.proc.stdout.close()
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait()

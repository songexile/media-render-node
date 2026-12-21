"""Beat-alignment check: do the cuts of a render land on detected beats?

Two levels:
* plan level: each planned cut, quantised to the frame it will appear on, vs the nearest beat;
* video level: decode the rendered MP4, find hard cuts (frame-to-frame jumps) and compare
  their times to the beats.
Tolerance is one frame (1/fps).
"""

from __future__ import annotations

import math
import re
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .audio import beats as B
from .render import cut_frame, ffmpeg_exe


@dataclass
class AlignmentReport:
    fps: int
    cuts: list[float]  # segment-relative cut times being checked (excluding 0)
    offsets: list[float] = field(default_factory=list)  # cut - nearest beat, seconds
    tolerance: float = 0.0
    expected: int | None = None  # planned cut count (video check only)

    @property
    def worst(self) -> float:
        return max((abs(o) for o in self.offsets), default=0.0)

    @property
    def ok(self) -> bool:
        return bool(self.cuts) and self.worst <= self.tolerance


def _nearest_offsets(
    cuts: Sequence[float], beats_rel: Sequence[float], half_until: float = 0.0, subdiv: int = 2
) -> list[float]:
    """Offset of each cut to the nearest beat; cuts before `half_until` (fast / flash intro) may sit on the
    `subdiv` grid (2 = half-beats, 4 = quarter-beats)."""
    arr = np.asarray(beats_rel, dtype=float)
    half = arr
    if len(arr) > 1:
        fr = np.arange(subdiv)[None, :] / subdiv
        half = np.sort(((arr[:-1, None] * (1 - fr)) + arr[1:, None] * fr).ravel())
    out = []
    for c in cuts:
        g = half if c < half_until - 1e-9 else arr
        out.append(float(c - g[np.argmin(np.abs(g - c))]) if len(g) else math.inf)
    return out


def check_plan(
    cuts: Sequence[float], a: B.Analysis, start: float, fps: int, fast_intro: float = 0.0, subdiv: int = 2
) -> AlignmentReport:
    """Planned cuts (segment-relative, first is 0.0) vs beats, at frame resolution."""
    beats_rel = [b - start for b in a.beats]
    shown = [cut_frame(c, fps) / fps for c in cuts[1:]]  # the frame a cut appears on (nearest frame)
    tol = 1.0 / fps + 1e-6
    return AlignmentReport(fps, shown, _nearest_offsets(shown, beats_rel, fast_intro, subdiv), tol)


def detect_video_cuts(video: Path, threshold: float = 12.0, size: tuple = (72, 128)) -> tuple:
    """Return (fps, cut_times) from the decoded video using mean abs frame difference."""
    w, h = size
    fps = _probe_fps(video)
    cmd = [
        ffmpeg_exe(),
        "-loglevel",
        "error",
        "-i",
        str(video),
        "-an",
        "-vf",
        f"scale={w}:{h}",
        "-pix_fmt",
        "gray",
        "-f",
        "rawvideo",
        "-",
    ]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, h, w).astype(np.float32)
    diffs = np.abs(np.diff(frames, axis=0)).mean(axis=(1, 2))
    idx = [i + 1 for i, d in enumerate(diffs) if d > threshold]
    return fps, [i / fps for i in idx]


def _probe_fps(video: Path) -> int:
    """Frame rate from `ffmpeg -i` stderr (works with the bundled imageio ffmpeg: no ffprobe needed)."""
    proc = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", str(video)], capture_output=True, text=True)
    m = re.search(r"(\d+(?:\.\d+)?) fps", proc.stderr)
    if not m:
        raise RuntimeError(f"could not read the frame rate of {video}")
    return round(float(m.group(1)))


def check_video(
    video: Path,
    a: B.Analysis,
    start: float,
    expected_cuts: Sequence[float] | None = None,
    fast_intro: float = 0.0,
    subdiv: int = 2,
    intro: float = 0.0,
) -> AlignmentReport:
    """Hard cuts found in the rendered video vs beats; also compares the count to the plan.
    `intro` = ambient intro seconds: the video is shifted by it (cuts inside the intro and the clip -> song
    join are not beat cuts and are dropped; the rest become song-relative)."""
    fps, found = detect_video_cuts(video)
    if intro > 0:
        found = [t - intro for t in found if t > intro + 0.5 / fps]
    beats_rel = [b - start for b in a.beats]
    rep = AlignmentReport(
        fps, found, _nearest_offsets(found, beats_rel, fast_intro, subdiv), 1.0 / fps + 1e-6
    )
    if expected_cuts is not None:
        rep.expected = len(expected_cuts) - 1
        missing = rep.expected - len(found)
        # Extra cut, or >10% of planned cuts invisible: fail. A few cuts between near-identical
        # images legitimately show no change.
        if missing < 0 or missing > 0.1 * rep.expected:
            rep.offsets.append(math.inf)
    return rep


def format_report(label: str, rep: AlignmentReport) -> str:
    verdict = "OK" if rep.ok else "FAIL"
    return (
        f"{label}: {verdict}  {len(rep.cuts)} cuts, worst offset to nearest beat "
        f"{rep.worst * 1000:.1f} ms (tolerance {rep.tolerance * 1000:.1f} ms = 1 frame @ {rep.fps} fps)"
    )

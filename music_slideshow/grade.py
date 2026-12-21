"""Style color grades, applied as a CPU ffmpeg filtergraph.

The grade runs on the finished 9:16 frames at encode time (`-vf` on the rawvideo pipe)
and can also be applied to a still. No CUDA / hardware filters. Grain is optional and
non-deterministic (ffmpeg `noise`); colour + vignette are deterministic.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PRESETS = ("valencia_xpro",)
# CLI / flag names: none/off disable the grade; the others all select the Valencia / X-Pro look.
GRADE_FLAGS = ("none", "off", "valencia", "xpro", "valencia_xpro")
_FLAG_TO_PRESET = {
    "none": None,
    "off": None,
    "valencia": "valencia_xpro",
    "xpro": "valencia_xpro",
    "valencia_xpro": "valencia_xpro",
}

# Warm Valencia / X-Pro II: lifted blacks, warm highlights, slightly faded contrast, modest vignette.
_CURVES = "r='0/0.09 0.55/0.58 1/1':g='0/0.07 0.5/0.52 1/0.98':b='0/0.11 0.5/0.47 1/0.90'"
_EQ = "contrast=0.90:brightness=0.015:saturation=1.12:gamma=1.04"
_COLORBALANCE = "rs=0.03:bs=-0.02:rh=0.06:bh=-0.04"
_VIGNETTE_ANGLE = "PI/5"  # ffmpeg default is also PI/5; used when vignette == 1


class GradeError(ValueError):
    pass


@dataclass(frozen=True)
class Grade:
    """A CPU ffmpeg look. `grain` is the ffmpeg `noise` alls value (0 = off). `vignette` is 0..2
    (0 = off, 1 = PI/5)."""

    preset: str = "valencia_xpro"
    grain: float = 6.0
    vignette: float = 1.0

    def video_filter(self, *, grain: float | None = None, output: str = "yuv420p") -> str:
        g = self.grain if grain is None else grain
        parts = [
            "format=gbrp",
            f"curves={_CURVES}",
            f"eq={_EQ}",
            f"colorbalance={_COLORBALANCE}",
        ]
        if self.vignette > 0:
            # angle goes towards 0 as strength rises slightly; 1.0 -> PI/5, 2.0 -> PI/4
            if abs(self.vignette - 1.0) < 1e-9:
                angle = _VIGNETTE_ANGLE
            else:
                # PI / (5.5 - 1.5 * v) stays in a gentle range for v in (0, 2]
                angle = f"PI/{5.5 - 1.5 * self.vignette:.3g}"
            parts.append(f"vignette=angle={angle}:mode=forward")
        if g > 0:
            parts.append(f"noise=alls={g:g}:allf=t+u")
        if output:
            parts.append(f"format={output}")
        return ",".join(parts)


def parse_grade(raw: Any, where: str = "grade") -> Grade | None:
    """`off` / false / None -> no grade. A mapping may set preset, grain, vignette."""
    if raw is None or raw is False or (isinstance(raw, str) and raw.strip().lower() == "off"):
        return None
    if not isinstance(raw, dict):
        raise GradeError(f"{where} must be `off` or a mapping (got {raw!r})")
    unknown = set(raw) - {"preset", "grain", "vignette"}
    if unknown:
        raise GradeError(f"{where}: unknown keys {sorted(unknown)}; allowed: preset, grain, vignette")
    preset = str(raw.get("preset") or "valencia_xpro")
    if preset not in PRESETS:
        raise GradeError(f"{where}: unknown preset {preset!r}; available: {', '.join(PRESETS)}")
    grain, vignette = 6.0, 1.0
    if "grain" in raw:
        try:
            grain = float(raw["grain"])
        except (TypeError, ValueError):
            raise GradeError(f"{where}.grain must be a number (got {raw['grain']!r})") from None
        if grain < 0:
            raise GradeError(f"{where}.grain must be >= 0")
    if "vignette" in raw:
        try:
            vignette = float(raw["vignette"])
        except (TypeError, ValueError):
            raise GradeError(f"{where}.vignette must be a number (got {raw['vignette']!r})") from None
        if vignette < 0:
            raise GradeError(f"{where}.vignette must be >= 0")
    return Grade(preset=preset, grain=grain, vignette=vignette)


def parse_grade_flag(raw: str) -> Grade | None:
    """CLI `--grade NAME`: none/off -> no grade; valencia, xpro, valencia_xpro -> the same 2012 look."""
    if not isinstance(raw, str) or not raw.strip():
        raise GradeError("--grade needs one of: " + ", ".join(GRADE_FLAGS))
    key = raw.strip().lower().replace("-", "_")
    if key not in _FLAG_TO_PRESET:
        raise GradeError(f"unknown --grade {raw!r}; available: {', '.join(GRADE_FLAGS)}")
    preset = _FLAG_TO_PRESET[key]
    return None if preset is None else Grade(preset=preset)


def apply_to_image(
    src: Path,
    dest: Path,
    grade: Grade,
    *,
    grain: float | None = None,
    ffmpeg: str | None = None,
) -> Path:
    """Run the grade on a still and write `dest` (suffix decides the encoder). CPU ffmpeg only."""
    exe = ffmpeg or shutil.which("ffmpeg")
    if not exe:
        raise GradeError("ffmpeg not found")
    dest.parent.mkdir(parents=True, exist_ok=True)
    vf = grade.video_filter(grain=grain, output="rgb24")
    subprocess.run(
        [exe, "-y", "-v", "error", "-i", str(src), "-vf", vf, str(dest)],
        check=True,
        capture_output=True,
    )
    return dest

"""Typed configuration loaded from YAML, validated, with defaults."""

from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .grade import Grade, GradeError, parse_grade

CUT_MODES = ("onsets", "beats", "every_n_beats")
CUT_EVERY = ("", "1", "2", "4", "auto")  # "" = off (cut_mode decides); N = every N beats from beat 1
CUT_EVERY_FAST_BPM = 140.0  # cut_every auto: every beat below this tempo, every 2 beats at/above it
FIRST_CUT_MAX_BEATS = 1.0  # a still opener is cut by beat 2 at the latest (no lingering first image)
LOOP_SEAMS = ("cut", "hero")  # loop picture seam: hard cut on the bar line | closing hero + dissolve
LAYOUTS = ("full", "framed")
FITS = ("blur", "stretch", "crop")
MOTIONS = ("none", "kenburns")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp")

PRESETS: dict[str, dict[str, Any]] = {
    "reel": dict(width=1080, height=1920, fps=30, x264_preset="veryfast", crf=24),
    "preview": dict(width=540, height=960, fps=30, x264_preset="ultrafast", crf=28),
}


class ConfigError(ValueError):
    pass


@dataclass
class LookConfig:
    """Era photo look + camcorder motion. Defaults tuned from references/NOTES.md.

    USER DIRECTIVE: everything here is OFF by default (clean images, plain cuts). The three
    master switches below turn the code paths on; the numeric tunables only matter then.
    """

    era_look: bool = False  # grade, flash blow-out, JPEG crunch
    camcorder: bool = False  # handheld shake, stutter, scanlines, grain
    push_in: bool = False  # very slow smooth zoom (alone, no shake)
    saturation: float = 1.15
    saturation_jitter: float = 0.2
    contrast: float = 1.12
    flash_prob: float = 0.35
    flash_strength: float = 0.5
    jpeg_quality_min: int = 30
    jpeg_quality_max: int = 55
    grain: float = 4.0  # sigma in 0-255 units
    zoom_amount: float = 0.08  # max extra zoom over a shot (camcorder)
    push_in_amount: float = 0.04  # push_in only: gentler than camcorder zoom
    shake: float = 0.004  # fraction of frame width
    stutter_prob: float = 0.15  # chance a shot is rendered at low fps
    stutter_fps: int = 12
    scanline_prob: float = 0.3
    scanline_strength: float = 0.10


@dataclass
class HookConfig:
    """Opening-hook options. Everything is OFF by default (existing projects render as before).

    `text` is ALWAYS written by the user (`hook_text:` / `--hook-text`); nothing here ever invents it, and
    the `hook` preset never sets it.
    """

    best_first: bool = False  # shot 1 = the top-scoring image of the pool
    fast_intro: float = 0.0  # seconds of half-beat cuts at the start (0 = off)
    push_in_first: bool = False  # slow push-in on shot 1 only
    text: str = ""  # user-supplied overlay (see text_mode)
    text_style: str = "normal"  # normal | big (larger, dark band, top third)
    text_mode: str = "intro"  # intro = first HOOK_TEXT_SECONDS only | full = the whole video
    flash_intro: bool = False  # hero 1 beat, burst of quarter-beat shots, then the beat (opt-in)
    flash_burst: int = 4  # shots in the burst (3-6)

    def any_on(self) -> bool:
        return bool(
            self.best_first or self.fast_intro > 0 or self.push_in_first or self.text or self.flash_intro
        )

    def options(self) -> str:
        """Compact label of the options in use (log.csv `hook_opts`); text itself is not repeated there."""
        parts = []
        if self.best_first:
            parts.append("best_first")
        if self.fast_intro > 0:
            parts.append(f"fast_intro={self.fast_intro:g}")
        if self.push_in_first:
            parts.append("push_in_first")
        if self.flash_intro:
            parts.append("flash_intro")
        if self.text:
            parts.append("hook_text" + ("=full" if self.text_mode == "full" else ""))
        return "+".join(parts) or "none"


HOOK_TEXT_MODES = ("intro", "full")
HOOK_TEXT_STYLES = ("normal", "big")
DROP_CUTS = ("off", "half_beat")
DROP_BARS = 1  # window of drop_cuts: this many bars from the (downbeat-snapped) start
HOOK_PRESET_FAST_INTRO = 2.0
HOOK_TEXT_SECONDS = 2.0
HOOK_TEXT_MAX = 120
LENGTH_MIN, LENGTH_MAX = 7.0, 20.0
LOOP_LENGTH_MIN = 2.0  # a grid-exact 2-bar loop (6.6 s at 72 bpm, 3.3 s at 144) may be under LENGTH_MIN
SNAP_MODES = ("downbeat", "beat", "off")
AMBIENT_INTRO_MAX = 20.0
LUFS_RANGE = (-30.0, 0.0)
TRUE_PEAK_RANGE = (-3.0, 0.0)


TITLE_STYLES = (
    "wmm2007",
)  # title card presets (`--title-style`); wmm2007 = Movie Maker "Two-Line Title, Fly Out"
TITLE_LOFI = ("none", "light", "heavy")  # title card compression look (card frames only, never the body)
TITLE_DURATION = 4.0  # default card seconds (the reference card)
TITLE_MIN = 1.5  # shorter cards scale the fade / hold / fly clock; below this the fly-out has no room
TITLE_MAX = 15.0
TITLE_TEXT_MAX = 120


@dataclass
class TitleCardConfig:
    """Opt-in title card before the first shot (`--title-card TEXT`). `text` / `sub` are ALWAYS the user's
    own words; nothing in the code invents, completes or defaults them. `snap`: None = auto (snap the
    duration to whole beats when a beat grid is in use), True / False = forced."""

    text: str
    sub: str = ""
    style: str = "wmm2007"
    duration: float = TITLE_DURATION
    lofi: str = "heavy"
    snap: bool | None = None

    def validate(self) -> TitleCardConfig:
        if not isinstance(self.text, str) or not self.text.strip():
            raise ConfigError("title card text must be your own non-empty words (--title-card TEXT)")
        for name, v in (("title card text", self.text), ("title sub", self.sub)):
            if not isinstance(v, str) or len(v) > TITLE_TEXT_MAX:
                raise ConfigError(f"{name} must be a string of at most {TITLE_TEXT_MAX} characters")
        if self.style not in TITLE_STYLES:
            raise ConfigError(f"title style must be one of {TITLE_STYLES} (got {self.style!r})")
        if self.lofi not in TITLE_LOFI:
            raise ConfigError(f"title lofi must be one of {TITLE_LOFI} (got {self.lofi!r})")
        if not (TITLE_MIN <= self.duration <= TITLE_MAX):
            raise ConfigError(f"title duration must be {TITLE_MIN:g}-{TITLE_MAX:g} s (got {self.duration})")
        return self


def hook_preset(base: HookConfig | None = None) -> HookConfig:
    """The --hook / `hook: true` bundle: best_first + fast_intro (2 s). Never adds text. push_in_first is
    RETIRED from the bundle (user motion-sickness rule: no zoom / Ken Burns / shake); it stays reachable
    only as its own explicit flag (--push-in-first / `hook: {push_in_first: true}`)."""
    h = dataclasses.replace(base) if base else HookConfig()
    h.best_first = True
    h.fast_intro = h.fast_intro or HOOK_PRESET_FAST_INTRO
    return h


@dataclass
class OpenerRules:
    """Taste for the opener, as DATA (from the active style; empty = no opinion).

    `rank` / `penalise` map a signal name to a positive weight (penalise is subtracted). Signals: people,
    neon, motion, static, empty_skyline, device_only, `setting:<name>` (clip settings) or any CLIP group
    stored in a library record's `flags` (`groups` defines extra ones). Clip windows are scored in these
    units; library images use `image_scale` x the same weights on top of the taste score.
    """

    rank: dict[str, float] = field(default_factory=dict)
    penalise: dict[str, float] = field(default_factory=dict)
    image_scale: float = 0.08
    groups: dict[str, dict[str, list[str]]] = field(default_factory=dict)

    def weights(self) -> dict[str, float]:
        w = dict(self.rank)
        for k, v in self.penalise.items():
            w[k] = w.get(k, 0.0) - v
        return w

    def __bool__(self) -> bool:
        return bool(self.rank or self.penalise)


@dataclass
class ProjectConfig:
    track: Path
    title: str = ""
    artist: str = ""
    bpm: float | None = None  # per-track override (skips detection)
    expected_bpm: float | None = None  # only used by check-beats to report detected vs expected
    bpm_min: float = 60.0  # octave correction folds detected tempo into [bpm_min, bpm_max]
    bpm_max: float = 140.0
    start: float = 0.0  # seconds into the track; `start: auto` in YAML sets start_auto instead
    start_auto: bool = False  # pick the best drop on a downbeat (see hook.resolve_timing)
    start_token: str = (
        ""  # drop1 / drop2 / loop1 / loop2 ... resolved against the beat grid (hook.resolve_timing)
    )
    start_snap: str = (
        "downbeat"  # numeric start: snap to the nearest grid downbeat | beat | off (keep the raw number)
    )
    loop: bool = False  # whole bars, audio wraps sample-continuously into the start (see loop_seam)
    loop_seam: str = "cut"  # cut = last shot ends on the bar line = video end, replay starts on a fresh cut;
    # hero = old seam (last shot repeats shot 1 + 0.15 s picture dissolve)
    length: float = 15.0
    seed: int = 1
    images: Path = Path("media/images")
    cut_mode: str = "beats"
    every_n_beats: int = 2
    cut_every: str = ""  # "" (off: cut_mode decides) | 1 | 2 | 4 | auto (1 below 140 BPM, 2 at 140+)
    min_gap_beats: float = 0.5
    fit: str = "blur"  # blur (blurred fill) | stretch (non-uniform fill) | crop (cover + centre-crop)
    layouts: list[str] = field(default_factory=lambda: list(LAYOUTS))
    motion: str = "none"  # none (stills stay still) | kenburns (subtle push-in/pan on stills; opt-in)
    clips: list[Path] = field(default_factory=lambda: [Path("media/clips")])  # folders and/or clip files
    clips_ratio: float = 0.0  # fraction of shots that are video clips (0 = none; needs clips present)
    clip_opener: bool = False  # shot 1 is a clip whenever any clip is available
    drop_cuts: str = "off"  # off | half_beat: half-beat cuts for the first bar after `start` (style opt-in)
    ambient_intro: float = 0.0  # seconds of a clip WITH its own audio before the song comes in (0 = off)
    target_lufs: float | None = -14.0  # song section integrated loudness (LUFS); None = leave levels alone
    intro_lufs: float | None = -17.0  # ambient-intro clip audio loudness (LUFS); None = leave it alone
    true_peak_db: float = -1.0  # true-peak ceiling (dBTP) of the limiter
    variants: int = 5
    preset: str = "reel"
    themes: list[str] = field(default_factory=list)
    captions: bool = False  # write <date>_caption.txt (off: user directive)
    name: str = ""
    style: str = ""  # active style name ("" = none); see styles.py
    explicit: frozenset[str] = frozenset()  # keys the project YAML set itself (a style never overrides them)
    opener_rules: OpenerRules = field(default_factory=OpenerRules)  # from the style
    look: LookConfig = field(default_factory=LookConfig)
    hook: HookConfig = field(default_factory=HookConfig)
    grade: Grade | None = None  # optional CPU ffmpeg colour look (styles/insta_2012)
    title_card: TitleCardConfig | None = None  # opt-in title card before shot 1 (None = off, the default)

    @property
    def bpm_range(self) -> tuple[float, float]:
        return (self.bpm_min, self.bpm_max)

    def validate(self) -> ProjectConfig:
        # a loop (--loop / loopN) may be a grid-exact 2-bar window under LENGTH_MIN; hook.resolve_timing then
        # checks it against the grid (loop lengths that are not 2/4/8 bars are moved into LENGTH_MIN..MAX)
        lo = LOOP_LENGTH_MIN if (self.loop or self.start_token.startswith("loop")) else LENGTH_MIN
        if not (lo <= self.length <= LENGTH_MAX):
            raise ConfigError(f"length must be {lo:g}-{LENGTH_MAX:g} s (got {self.length})")
        if self.start_snap not in SNAP_MODES:
            raise ConfigError(f"snap must be one of {SNAP_MODES} (got {self.start_snap!r})")
        h = self.hook
        if not (0 <= h.fast_intro <= self.length):
            raise ConfigError(f"hook.fast_intro must be 0-{self.length:g} s (got {h.fast_intro})")
        if not isinstance(h.text, str) or len(h.text) > HOOK_TEXT_MAX:
            raise ConfigError(f"hook text must be a string of at most {HOOK_TEXT_MAX} characters")
        if h.text_mode not in HOOK_TEXT_MODES:
            raise ConfigError(f"hook_text_mode must be one of {HOOK_TEXT_MODES} (got {h.text_mode!r})")
        if h.text_style not in HOOK_TEXT_STYLES:
            raise ConfigError(f"hook_text_style must be one of {HOOK_TEXT_STYLES} (got {h.text_style!r})")
        if not (3 <= h.flash_burst <= 6):
            raise ConfigError(f"hook.flash_burst must be 3-6 (got {h.flash_burst})")
        if self.drop_cuts not in DROP_CUTS:
            raise ConfigError(f"drop_cuts must be one of {DROP_CUTS} (got {self.drop_cuts!r})")
        if self.start < 0:
            raise ConfigError("start must be >= 0")
        if self.bpm is not None and not (30 <= self.bpm <= 300):
            raise ConfigError(f"bpm out of range: {self.bpm}")
        if not (0 < self.bpm_min and 2 * self.bpm_min <= self.bpm_max):
            raise ConfigError("need bpm_max >= 2 * bpm_min (so every tempo has an octave in range)")
        if self.cut_mode not in CUT_MODES:
            raise ConfigError(f"cut_mode must be one of {CUT_MODES}")
        if self.cut_every not in CUT_EVERY:
            raise ConfigError(f"cut_every must be 1, 2, 4 or auto (got {self.cut_every!r})")
        if self.loop_seam not in LOOP_SEAMS:
            raise ConfigError(f"loop_seam must be one of {LOOP_SEAMS} (got {self.loop_seam!r})")
        if self.every_n_beats < 1:
            raise ConfigError("every_n_beats must be >= 1")
        if self.min_gap_beats < 0:
            raise ConfigError("min_gap_beats must be >= 0")
        if self.fit not in FITS:
            raise ConfigError(f"fit must be one of {FITS}")
        bad = [x for x in self.layouts if x not in LAYOUTS]
        if bad or not self.layouts:
            raise ConfigError(f"layouts must be a non-empty subset of {LAYOUTS}")
        if self.motion not in MOTIONS:
            raise ConfigError(f"motion must be one of {MOTIONS} (got {self.motion!r})")
        if not (0.0 <= self.clips_ratio <= 1.0):
            raise ConfigError(f"clips_ratio must be 0-1 (got {self.clips_ratio})")
        if not (0.0 <= self.ambient_intro <= AMBIENT_INTRO_MAX):
            raise ConfigError(
                f"ambient_intro must be 0 (off) to {AMBIENT_INTRO_MAX:g} s (got {self.ambient_intro})"
            )
        for name, v in (("target_lufs", self.target_lufs), ("intro_lufs", self.intro_lufs)):
            if v is not None and not (LUFS_RANGE[0] <= v <= LUFS_RANGE[1]):
                raise ConfigError(
                    f"{name} must be {LUFS_RANGE[0]:g}..{LUFS_RANGE[1]:g} LUFS or off (got {v})"
                )
        if not (TRUE_PEAK_RANGE[0] <= self.true_peak_db <= TRUE_PEAK_RANGE[1]):
            raise ConfigError(
                f"true_peak_db must be {TRUE_PEAK_RANGE[0]:g}..{TRUE_PEAK_RANGE[1]:g} dBTP "
                f"(got {self.true_peak_db})"
            )
        if self.variants < 1:
            raise ConfigError("variants must be >= 1")
        if self.preset not in PRESETS:
            raise ConfigError(f"preset must be one of {tuple(PRESETS)}")
        if self.title_card is not None:
            self.title_card.validate()
            if self.ambient_intro > 0:
                raise ConfigError(
                    "a title card cannot be combined with an ambient intro (both open the reel)"
                )
        return self


def parse_cut_every(value: Any) -> str:
    """YAML/CLI cut_every: 1, 2, 4, `auto`, or off/none/0 (-> "")."""
    if value in (None, False, 0, "0", "off", "none", ""):
        return ""
    v = str(value).strip().lower()
    if v not in CUT_EVERY:
        raise ConfigError(f"cut_every must be 1, 2, 4 or auto (got {value!r})")
    return v


def cut_every_beats(cut_every: str, bpm: float) -> int:
    """Beats per cut for a cut_every setting (0 = off). auto: 1 below CUT_EVERY_FAST_BPM, else 2."""
    if not cut_every:
        return 0
    if cut_every == "auto":
        return 2 if bpm >= CUT_EVERY_FAST_BPM - 1e-6 else 1
    return int(cut_every)


def _look_from(d: dict[str, Any] | None) -> LookConfig:
    d = d or {}
    names = {f.name for f in dataclasses.fields(LookConfig)}
    unknown = set(d) - names
    if unknown:
        raise ConfigError(f"unknown look keys: {sorted(unknown)}")
    return LookConfig(**d)


def parse_start(value: Any) -> tuple[float, bool]:
    """YAML/CLI start: a number (seconds) or the string `auto`. Returns (seconds, auto)."""
    if isinstance(value, str) and value.strip().lower() == "auto":
        return 0.0, True
    try:
        return float(value), False
    except (TypeError, ValueError):
        raise ConfigError(f"start must be a number of seconds or 'auto' (got {value!r})") from None


_TOKEN = re.compile(r"^(drop|loop)(\d+)$")


def parse_start_spec(value: Any) -> tuple[float, bool, str]:
    """YAML/CLI start: seconds, `auto`, or a grid token (`drop1`, `drop2`, `loop1`, ...).
    Returns (seconds, auto, token); a token needs the beat grid and is resolved by hook.resolve_timing."""
    if isinstance(value, str):
        m = _TOKEN.match(value.strip().lower())
        if m:
            if int(m.group(2)) < 1:
                raise ConfigError(f"start token {value!r} must be numbered from 1 (drop1, loop1, ...)")
            return 0.0, False, f"{m.group(1)}{int(m.group(2))}"
    sec, auto = parse_start(value)
    return sec, auto, ""


def _hook_from(raw: dict[str, Any]) -> HookConfig:
    """`hook:` is true (preset), false, or a mapping; `preset_hook: true` is the same as `hook: true`;
    `hook_text:` is the user's overlay text."""
    spec = raw.pop("hook", None)
    preset = bool(raw.pop("preset_hook", False))
    text = raw.pop("hook_text", None)
    text_mode = raw.pop("hook_text_mode", None)
    text_style = raw.pop("hook_text_style", None)
    flash = raw.pop("flash_intro", None)
    fields = {
        "best_first",
        "fast_intro",
        "push_in_first",
        "text",
        "text_mode",
        "text_style",
        "flash_intro",
        "flash_burst",
    }
    if isinstance(spec, bool) or spec is None:
        preset = preset or bool(spec)
        spec = {}
    if not isinstance(spec, dict):
        raise ConfigError("hook must be true/false or a mapping")
    unknown = set(spec) - fields
    if unknown:
        raise ConfigError(f"unknown hook keys: {sorted(unknown)}")
    h = hook_preset() if preset else HookConfig()
    try:
        for k, v in spec.items():
            setattr(h, k, float(v) if k == "fast_intro" else int(v) if k == "flash_burst" else v)
    except (TypeError, ValueError):
        raise ConfigError("hook.fast_intro / hook.flash_burst must be numbers") from None
    if text is not None:
        h.text = str(text)
    if text_mode is not None:
        h.text_mode = str(text_mode)
    if text_style is not None:
        h.text_style = str(text_style)
    if flash is not None:
        h.flash_intro = bool(flash)
    if h.text is None:
        h.text = ""
    return h


def load_project(path: Path | str, root: Path | None = None, style: str | None = None) -> ProjectConfig:
    """Load a projects/<track>.yaml. Relative paths resolve against `root` (default: cwd).

    `style` (a name or yaml path; `none` = raw engine defaults) beats the YAML's `style:` key; with neither
    the `default` style applies. Keys the YAML sets itself always beat the style (see styles.apply_style)."""
    path = Path(path)
    root = Path(root) if root else Path.cwd()
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except FileNotFoundError:
        raise ConfigError(f"project file not found: {path}") from None
    if not isinstance(raw, dict):
        raise ConfigError("project YAML must be a mapping")
    if "track" not in raw:
        raise ConfigError("project YAML needs a 'track' path")
    raw = dict(raw)
    explicit = set(raw)
    if isinstance(raw.get("hook"), dict) and "text_style" in raw["hook"]:
        explicit.add("hook_text_style")
    style_name = raw.pop("style", None)
    if style_name is not None and not isinstance(style_name, str):
        raise ConfigError(f"style must be a style name or path (got {style_name!r})")
    look = _look_from(raw.pop("look", None))
    hook = _hook_from(raw)
    try:
        grade = parse_grade(raw.pop("grade", None), "grade")
    except GradeError as e:
        raise ConfigError(str(e)) from None
    start_auto, start_token = False, ""
    if "start" in raw:
        raw["start"], start_auto, start_token = parse_start_spec(raw["start"])
    if "snap" in raw:
        snap = raw.pop("snap")  # YAML reads a bare `off` as false
        raw["start_snap"] = "off" if snap in (False, None) else str(snap).lower()
    names = {f.name for f in dataclasses.fields(ProjectConfig)} - {
        "start_auto",
        "start_token",
        "style",
        "explicit",
        "opener_rules",
    }
    unknown = set(raw) - names
    if unknown:
        raise ConfigError(f"unknown keys: {sorted(unknown)}")
    raw["track"] = Path(raw["track"])
    if "images" in raw:
        raw["images"] = Path(raw["images"])
    if "clips" in raw:
        c = raw["clips"]
        raw["clips"] = [Path(x) for x in (c if isinstance(c, list) else [c])]
    if raw.get("clips_ratio") is not None:
        raw["clips_ratio"] = float(raw["clips_ratio"])
    if "clip_opener" in raw:
        raw["clip_opener"] = bool(raw["clip_opener"])
    if "drop_cuts" in raw and raw["drop_cuts"] in (False, None):
        raw["drop_cuts"] = "off"  # YAML reads a bare `off` as false
    if "length" in raw:
        raw["length"] = float(raw["length"])
    if "cut_every" in raw:
        raw["cut_every"] = parse_cut_every(raw["cut_every"])
    if raw.get("ambient_intro") is not None:
        try:
            raw["ambient_intro"] = float(raw["ambient_intro"])
        except (TypeError, ValueError):
            raise ConfigError(
                f"ambient_intro must be a number of seconds (got {raw['ambient_intro']!r})"
            ) from None
    from .loudness import parse_target

    for k in ("target_lufs", "intro_lufs"):
        if k in raw:
            raw[k] = parse_target(raw[k])
    if raw.get("true_peak_db") is not None:
        try:
            raw["true_peak_db"] = float(raw["true_peak_db"])
        except (TypeError, ValueError):
            raise ConfigError(f"true_peak_db must be a number (got {raw['true_peak_db']!r})") from None
    for k in ("bpm", "expected_bpm", "bpm_min", "bpm_max"):
        if raw.get(k) is not None:
            raw[k] = float(raw[k])
    cfg = ProjectConfig(
        look=look,
        hook=hook,
        grade=grade,
        start_auto=start_auto,
        start_token=start_token,
        explicit=frozenset(explicit),
        **raw,
    )
    from . import styles as ST

    resolved = ST.resolve_style(style or style_name, root)
    from . import niches as NI

    if resolved is not None and resolved.themes:
        paused = NI.load(root / "config", root)
        if NI.style_paused(resolved.themes, paused.names):
            raise ConfigError(NI.refusal(ST.label(resolved), "style"))
    ST.apply_style(cfg, resolved)
    if not cfg.name:
        cfg.name = path.stem
    if not cfg.title:
        cfg.title = cfg.track.stem
    cfg.clips = [c if c.is_absolute() else root / c for c in cfg.clips]
    for attr in ("track", "images"):
        p = getattr(cfg, attr)
        if not p.is_absolute():
            setattr(cfg, attr, root / p)
    return cfg.validate()

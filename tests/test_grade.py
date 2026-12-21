"""CPU ffmpeg Valencia / X-Pro grade used by the insta_2012 style."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from music_slideshow.config import ConfigError, load_project
from music_slideshow.grade import Grade, GradeError, apply_to_image, parse_grade, parse_grade_flag

FF = shutil.which("ffmpeg")
pytestmark = pytest.mark.skipif(FF is None, reason="ffmpeg not available")

REPO = Path(__file__).resolve().parents[1]


def _project(tmp_path: Path, body: str = "") -> Path:
    (tmp_path / "a.wav").write_bytes(b"x")
    p = tmp_path / "p.yaml"
    p.write_text(f"track: a.wav\n{body}")
    return p


def _chart(path: Path) -> None:
    """Dark-left, mid-grey, warm-highlight-right chart (640x480)."""
    arr = np.zeros((480, 640, 3), dtype=np.uint8)
    arr[:, :200] = (12, 14, 28)
    arr[:, 200:440] = (90, 110, 130)
    arr[:, 440:] = (230, 220, 200)
    Image.fromarray(arr).save(path, quality=95)


def _mean(path: Path, box: tuple[int, int, int, int]) -> np.ndarray:
    x0, x1, y0, y1 = box
    return np.asarray(Image.open(path), dtype=np.float32)[y0:y1, x0:x1].mean(axis=(0, 1))


def test_parse_grade_off_and_bad() -> None:
    assert parse_grade(None) is None
    assert parse_grade(False) is None
    assert parse_grade("off") is None
    with pytest.raises(Exception, match="unknown preset"):
        parse_grade({"preset": "neon"})
    with pytest.raises(Exception, match="unknown keys"):
        parse_grade({"cuda": True})


def test_vf_is_cpu_only_and_has_the_look() -> None:
    vf = Grade().video_filter(grain=0)
    assert "cuda" not in vf and "npp" not in vf and "hwupload" not in vf
    for token in ("curves=", "eq=", "colorbalance=", "vignette="):
        assert token in vf
    assert "noise=" not in vf
    assert "noise=alls=6" in Grade().video_filter()


def test_grade_lifts_blacks_warms_highlights_and_vignettes(tmp_path: Path) -> None:
    src, dest = tmp_path / "before.jpg", tmp_path / "after.jpg"
    _chart(src)
    apply_to_image(src, dest, Grade(), grain=0, ffmpeg=FF)
    dark_b, dark_a = _mean(src, (40, 120, 200, 280)), _mean(dest, (40, 120, 200, 280))
    hi_b, hi_a = _mean(src, (480, 540, 200, 280)), _mean(dest, (480, 540, 200, 280))
    corner_a = _mean(dest, (0, 30, 0, 30))
    # faded blacks: near-black interior lifts
    assert float(dark_a.mean()) >= float(dark_b.mean()) + 10
    # warmer highlights: R-B gap grows
    assert float(hi_a[0] - hi_a[2]) >= float(hi_b[0] - hi_b[2]) + 10
    # vignette: same original tone is darker in the corner than the interior
    assert float(corner_a.mean()) < float(dark_a.mean()) - 5


def test_insta_2012_style_sets_grade_and_keeps_still_cuts(tmp_path: Path) -> None:
    cfg = load_project(_project(tmp_path), root=tmp_path, style="insta_2012")
    assert cfg.style == "insta_2012"
    assert (cfg.fit, cfg.motion, cfg.captions, cfg.cut_mode) == ("stretch", "none", False, "beats")
    assert cfg.hook.text == "" and cfg.hook.text_style == "big"
    assert cfg.themes == ["insta_2012"]
    assert cfg.grade is not None and cfg.grade.preset == "valencia_xpro" and cfg.grade.grain == 6
    assert not (cfg.look.era_look or cfg.look.camcorder or cfg.look.push_in)
    assert load_project(_project(tmp_path), root=tmp_path).grade is None  # default style: no grade


def test_project_can_turn_grade_off(tmp_path: Path) -> None:
    cfg = load_project(_project(tmp_path, "grade: off\n"), root=tmp_path, style="insta_2012")
    assert cfg.grade is None and cfg.fit == "stretch"


def test_bad_grade_in_a_style(tmp_path: Path) -> None:
    f = tmp_path / "s.yaml"
    f.write_text("grade:\n  preset: nope\n")
    from music_slideshow import styles as ST

    with pytest.raises(ConfigError, match="unknown preset"):
        ST.load_style(f)


def test_parse_grade_flag_aliases() -> None:
    assert parse_grade_flag("none") is None and parse_grade_flag("off") is None
    for name in ("valencia", "xpro", "valencia_xpro", "Valencia", "valencia-xpro"):
        g = parse_grade_flag(name)
        assert g is not None and g.preset == "valencia_xpro" and g.grain == 6
    with pytest.raises(GradeError, match="unknown"):
        parse_grade_flag("neon")


def test_grade_flag_exists_and_is_off_by_default() -> None:
    from music_slideshow.cli import build_parser

    for argv in (
        ["render", "p.yaml"],
        ["make", "p.yaml"],
        ["make-song", "s.mp3"],
        ["variants", "--song", "s.mp3"],
    ):
        a = build_parser().parse_args(argv)
        assert a.grade is None
        a = build_parser().parse_args([*argv, "--grade", "valencia"])
        assert a.grade == "valencia"
        a = build_parser().parse_args([*argv, "--grade", "none"])
        assert a.grade == "none"


def test_grade_flag_overrides_style(tmp_path: Path) -> None:
    from music_slideshow.cli import _apply_hook_args, build_parser

    # flag off wins over insta_2012's baked-in grade
    cfg = load_project(_project(tmp_path), root=tmp_path, style="insta_2012")
    assert cfg.grade is not None and cfg.grade.preset == "valencia_xpro"
    _apply_hook_args(cfg, build_parser().parse_args(["render", "p.yaml", "--grade", "none"]))
    assert cfg.grade is None
    # flag on applies the same look to a style that has no grade
    cfg = load_project(_project(tmp_path), root=tmp_path)  # default style: no grade
    assert cfg.grade is None
    _apply_hook_args(cfg, build_parser().parse_args(["render", "p.yaml", "--grade", "xpro"]))
    assert cfg.grade is not None and cfg.grade.preset == "valencia_xpro"

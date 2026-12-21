"""doctor: machine checks + library gap report (styles / tags, thin areas)."""

import json
import shutil

import numpy as np
import pytest
from PIL import Image

from music_slideshow import doctor as DR
from music_slideshow.cli import main
from music_slideshow.library.index import Library


@pytest.fixture()
def box(tmp_path, monkeypatch):
    """cwd = tmp with styles/, a library of 14 night_city + 2 gym_aesthetic images and a clip index."""
    monkeypatch.chdir(tmp_path)
    src = tmp_path / "src.jpg"
    Image.fromarray((np.random.default_rng(0).random((60, 80, 3)) * 255).astype(np.uint8)).save(src)
    lib = Library(tmp_path / "library")
    for t, n in (("night_city", 14), ("gym_aesthetic", 2)):
        for k in range(n):
            lib.add_image(src, f"{t}_{k}", [t], 0.5, {"query": "q"})
    lib.add_image(src, "fake", ["night_city"], 0.5, {"query": "demo"})  # synthetic: never counted
    lib.save()
    (tmp_path / "styles").mkdir()
    (tmp_path / "styles" / "night.yaml").write_text("themes: [night_city]\n")
    (tmp_path / "styles" / "gym.yaml").write_text(
        "themes: [gym_aesthetic]\nopener:\n  rank: {setting:gym: 1}\n"
    )
    return tmp_path


def run(capsys, *argv):
    code = main(["--json", "doctor", *argv])
    return code, json.loads(capsys.readouterr().out)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not available")
def test_doctor_succeeds_here(box, capsys):
    code, out = run(capsys)
    assert code == 0 and out["ok"] and out["can_render"] and out["failed"] == []
    names = {c["name"]: c["status"] for c in out["checks"]}
    assert names["ffmpeg"] == "ok" and names["python"] == "ok" and "yt-dlp" in names and "torch" in names
    assert names["audio/"] == "warn"  # missing folders only warn


def test_gap_report_lists_styles_and_flags_thin_theme(box, capsys):
    _, out = run(capsys)
    rows = {s["style"]: s for s in out["gaps"]["styles"]}
    assert {"night", "gym", "default", "nomad_night", "dark_gym"} <= set(rows)  # cwd + the repo's own styles/
    assert rows["dark_gym"]["stills"] == 2 and rows["dark_gym"]["stills_thin"]
    assert rows["night"]["stills"] == 14 and not rows["night"]["stills_thin"]  # synthetic one not counted
    assert rows["gym"]["stills"] == 2 and rows["gym"]["stills_thin"] and rows["gym"]["required"] == 12
    assert out["gaps"]["themes"]["night_city"] == 14 and out["gaps"]["themes"]["gym_aesthetic"] == 2
    thin = "\n".join(out["gaps"]["thin"])
    assert "style gym: 2/12" in thin and "theme gym_aesthetic (style gym): 2/12" in thin
    assert "style night" not in thin
    assert out["gaps"]["clips"]["indexed"] is False


def test_clip_tags_counted_when_index_exists(box):
    from music_slideshow import cliplib as CLB

    d = box / "media" / "clips"
    rec = {"file": "a.mp4", "has_person": True, "neon": 0.8, "motion_first_0_5s": 0.1, "setting": "gym"}
    CLB.save_index(d, {"a.mp4": rec, "b.mp4": {**rec, "has_person": False, "setting": "alley"}})
    (d / "b.mp4.tags.yaml").write_text("avoid: true\n")
    g = DR.gap_report(box)
    assert g["clips"]["tags"]["any"] == 1 and g["clips"]["tags"]["has_person"] == 1
    assert g["clips"]["tags"]["setting:gym"] == 1 and "setting:alley" not in g["clips"]["tags"]
    gym = next(s for s in g["styles"] if s["style"] == "gym")
    assert gym["clips_for_settings"] == {"gym": 1}
    assert any(t.startswith("clips: 1/3") for t in g["thin"])


def test_missing_ffmpeg_exits_nonzero(box, capsys, monkeypatch):
    monkeypatch.setattr("music_slideshow.render.ffmpeg_exe", lambda: (_ for _ in ()).throw(ImportError("no")))
    code, out = run(capsys)
    assert code == 1 and out["ok"] is False and "ffmpeg" in out["failed"]

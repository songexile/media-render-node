"""make-song: song -> N variants per style from a tiny fake library (preview encodes / dry runs stay fast)."""

import csv
import json
import shutil

import numpy as np
import pytest
from PIL import Image

from music_slideshow import make as MK
from music_slideshow.cli import main
from music_slideshow.library.index import Library

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not available")


@pytest.fixture()
def box(tmp_path, click_wav, monkeypatch):
    """cwd = tmp with a song, a library (14 night_city + 2 gym_aesthetic) and a custom style `foo`."""
    monkeypatch.chdir(tmp_path)
    shutil.copy(click_wav, tmp_path / "song.wav")
    lib = Library(tmp_path / "library")
    src = tmp_path / "src.jpg"
    Image.fromarray((np.random.default_rng(0).random((90, 120, 3)) * 255).astype(np.uint8)).save(src)
    for t, n in (("night_city", 14), ("gym_aesthetic", 2)):
        for k in range(n):
            lib.add_image(src, f"{t}_{k}", [t], 0.5, {"query": "q"})
    lib.save()
    (tmp_path / "styles").mkdir()
    (tmp_path / "styles" / "foo.yaml").write_text("themes: [night_city]\nfit: crop\n")
    return tmp_path


def run(capsys, *argv):
    code = main(["--json", *argv])
    cap = capsys.readouterr()
    return code, json.loads(cap.out), cap.err


COMMON = ["make-song", "song.wav", "--length", "8", "--start", "4", "--snap", "off", "--preview"]


def test_layout_variants_hook_text_and_skip(box, capsys):
    code, out, err = run(
        capsys,
        *COMMON,
        "--styles",
        "nomad_night,foo,dark_gym",
        "--variants",
        "2",
        "--hook-text",
        "shared line",
        "--hook-text-for",
        "nomad_night=nomad line",
    )
    assert code == 0 and out["ok"] and out["styles"] == ["nomad_night", "foo", "dark_gym"]
    rows = out["results"]
    rendered = [r for r in rows if r["status"] == "rendered"]
    assert len(rendered) == 4 and out["skipped"] == ["dark_gym"]
    for r in rendered:
        p = box / r["path"]
        assert p.exists() and p.parent == box / "out" / "song" / r["style"]
        assert p.name.startswith(f"song_{r['style']}_") and p.name.endswith("_preview.mp4")
        assert r["start"] == 4.0 and r["duration"] == pytest.approx(8, abs=0.1)
    assert {(r["style"], r["variant"]) for r in rendered} == {
        (s, v) for s in ("nomad_night", "foo") for v in (1, 2)
    }
    text = {r["style"]: r["hook_text"] for r in rows}
    assert text["nomad_night"] == "nomad line"  # per-style beats shared
    assert text["foo"] == "shared line"  # shared fallback
    skip = next(r for r in rows if r["style"] == "dark_gym")
    assert (skip["found"], skip["required"], skip["variant"]) == (2, 12, None) and "need 12" in skip["reason"]
    assert "WARNING: skipping style dark_gym" in err and "skipped" in err  # table + warning on stderr
    assert out["options"]["nomad_night"]["fit"] == "stretch" and out["options"]["foo"]["fit"] == "crop"
    assert not (box / "out" / "log.csv").exists()  # previews are not logged


def test_no_hook_text_unless_supplied(box, capsys):
    _, out, _ = run(
        capsys, *COMMON, "--styles", "nomad_night,foo", "--hook-text-for", "foo=only foo", "--dry-run"
    )
    t = {r["style"]: r["hook_text"] for r in out["results"]}
    assert t == {"nomad_night": "", "foo": "only foo"}  # nomad gets nothing, nothing copied across
    _, out, _ = run(capsys, *COMMON, "--styles", "nomad_night,foo", "--dry-run")
    assert {r["hook_text"] for r in out["results"]} == {""}


def test_log_rows_per_file(box, capsys):
    code, out, _ = run(
        capsys,
        "make-song",
        "song.wav",
        "--length",
        "7",
        "--start",
        "4",
        "--styles",
        "foo",
        "--hook-text",
        "hey",
    )
    assert code == 0
    rows = list(csv.DictReader(open(box / "out" / "log.csv")))
    assert list(rows[0]) == MK.LOG_COLUMNS and len(rows) == 1
    assert rows[0]["style"] == "foo" and rows[0]["variant_files"] == out["outputs"][0]
    assert rows[0]["variant_id"].startswith("song-foo-") and rows[0]["variant_id"].endswith("-v1")
    assert "style=foo" in rows[0]["hook_opts"] and "hey" not in open(box / "out" / "log.csv").read()
    assert (box / "out" / ".cache").exists()  # beat analysis cached


def test_default_style_when_omitted_and_start_modes(box, capsys):
    code, out, _ = run(capsys, "make-song", "song.wav", "--length", "8", "--dry-run")
    assert code == 0 and out["styles"] == ["default"]
    r = out["results"][0]
    assert r["status"] == "planned" and r["start_source"] == "auto" and r["found"] == 16  # no hints = all
    _, out, _ = run(
        capsys, "make-song", "song.wav", "--length", "8", "--start", "5", "--snap", "off", "--dry-run"
    )
    r = out["results"][0]
    assert r["start"] == 5.0 and r["start_source"] == "manual"


def test_errors_exit_2(box, capsys):
    code, out, _ = run(capsys, "make-song", "missing.mp3")
    assert code == 2 and out["error"]["code"] == "no_song"
    code, out, _ = run(capsys, "make-song", "song.wav", "--styles", "nope")
    assert code == 2 and "unknown style" in out["error"]["message"]
    code, out, _ = run(capsys, "make-song", "song.wav", "--styles", "foo", "--hook-text-for", "gym=x")
    assert code == 2 and "not one of the requested styles" in out["error"]["message"]
    code, out, _ = run(capsys, "make-song", "song.wav", "--hook-text-for", "no-equals")
    assert code == 2


def test_every_style_skipped_exits_1(box, capsys):
    code, out, _ = run(capsys, *COMMON, "--styles", "dark_gym", "--dry-run")
    assert code == 1 and out["error"]["code"] == "all_styles_skipped" and out["skipped"] == ["dark_gym"]
    code, out, _ = run(capsys, *COMMON, "--styles", "dark_gym", "--dry-run", "--min-shots", "2")
    assert code == 0 and out["results"][0]["status"] == "planned"  # enough shots once the bar is lowered

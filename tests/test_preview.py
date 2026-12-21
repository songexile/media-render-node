"""Preview sheet + cover frames: synthetic clips for the unit tests, tiny --preview renders for make-song."""

import json
import shutil
import subprocess

import numpy as np
import pytest
from PIL import Image

from music_slideshow import preview as PV
from music_slideshow.cli import main
from music_slideshow.library.index import Library
from music_slideshow.visuals import text as T

FF = shutil.which("ffmpeg")
pytestmark = pytest.mark.skipif(FF is None, reason="ffmpeg not available")


def solid(path, colour, seconds=3, size="270x480"):
    subprocess.run(
        [FF, "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c={colour}:s={size}:r=10:d={seconds}"]
        + ["-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)],
        check=True,
    )
    return path


def white_in_box(img: Image.Image, text: str, style: str = "normal") -> int:
    _, (x, y, w, h) = T.text_layer(text, img.width, img.height, style)
    a = np.asarray(img.convert("RGB"))[y : y + h, x : x + w]
    return int((a.min(axis=2) > 235).sum())


def test_sheet_has_one_thumb_per_reel(tmp_path):
    colours = ["0xcc2222", "0x22cc22", "0x2222cc", "0xcccc22", "0x22cccc"]
    reels = [PV.Reel(solid(tmp_path / f"r{i}.mp4", c), f"reel {i}") for i, c in enumerate(colours)]
    out = PV.contact_sheet(reels, tmp_path / "sheet" / PV.SHEET_NAME)
    assert out and out.exists() and out.name == "preview_sheet.jpg"
    cols, rows, w, h = PV.sheet_layout(5)
    assert (cols, rows) == (4, 2)
    im = Image.open(out).convert("RGB")
    assert im.size == (w, h)
    for i, c in enumerate(colours):
        x, y = PV.thumb_origin(i, cols)
        px = np.array(im.getpixel((x + PV.THUMB[0] // 2, y + PV.THUMB[1] // 2)), float)
        want = np.array([int(c[2:4], 16), int(c[4:6], 16), int(c[6:8], 16)], float)
        assert np.abs(px - want).max() < 40, (i, px, want)  # that cell shows reel i's first frame
    x, y = PV.thumb_origin(5, cols)  # no sixth reel: the cell stays background
    assert np.abs(np.array(im.getpixel((x + 50, y + 50))) - np.array(PV.BG)).max() < 6


def noisy_after_flat(path, flat=3, noisy=2):
    g = (
        f"color=c=0x101830:s=270x480:r=10:d={flat}[a];"
        f"color=c=0x101830:s=270x480:r=10:d={noisy},noise=alls=40:allf=t[b];[a][b]concat=n=2:v=1:a=0[o]"
    )
    subprocess.run(
        [FF, "-v", "error", "-y", "-filter_complex", g, "-map", "[o]", "-c:v", "libx264", str(path)],
        check=True,
    )
    return path


def test_cover_has_hook_text_only_when_set(tmp_path):
    v = noisy_after_flat(tmp_path / "r.mp4")  # sharpest frames come after the 2 s intro text window
    plain = PV.make_cover(PV.Reel(v), tmp_path / "plain.jpg", 5.0)
    assert plain and white_in_box(Image.open(plain), "HELLO there") < 5
    c = PV.make_cover(PV.Reel(v, hook_text="HELLO there"), tmp_path / "intro.jpg", 5.0)
    assert c and white_in_box(Image.open(c), "HELLO there") > 30  # text composited onto the chosen frame
    big = PV.make_cover(PV.Reel(v, hook_text="HELLO there", text_style="big"), tmp_path / "big.jpg", 5.0)
    assert big and white_in_box(Image.open(big), "HELLO there", "big") > 30
    # a frame inside the text window already carries the text in a real render: never composited twice
    full = PV.make_cover(PV.Reel(v, hook_text="HELLO there", text_mode="full"), tmp_path / "full.jpg", 5.0)
    assert full and white_in_box(Image.open(full), "HELLO there") < 5


def test_cover_prefers_the_sharp_frame_after_the_opener(tmp_path):
    flat = "color=c=0x303030:s=270x480:r=10:d=2"
    detail = "testsrc2=s=270x480:r=10:d=2"
    out = tmp_path / "m.mp4"
    subprocess.run(
        [FF, "-v", "error", "-y", "-filter_complex", f"{flat}[a];{detail}[b];[a][b]concat=n=2:v=1:a=0[o]"]
        + ["-map", "[o]", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out)],
        check=True,
    )
    cover = PV.make_cover(PV.Reel(out), tmp_path / "c.jpg", 4.0)
    assert (
        cover and np.asarray(Image.open(cover).convert("L")).std() > 30
    )  # the detailed half, not the flat one


@pytest.fixture()
def box(tmp_path, click_wav, monkeypatch):
    monkeypatch.chdir(tmp_path)
    shutil.copy(click_wav, tmp_path / "song.wav")
    lib = Library(tmp_path / "library")
    src = tmp_path / "src.jpg"
    Image.new("RGB", (120, 90), (16, 24, 48)).save(src)  # flat dark blue: no white pixels unless text
    for t in ("night_city", "gym_aesthetic"):
        for k in range(14):
            lib.add_image(src, f"{t}_{k}", [t], 0.5, {"query": "q"})
    lib.save()
    return tmp_path


def run(capsys, *argv):
    code = main(["--json", "make-song", "song.wav", "--length", "8", "--start", "4", "--preview", *argv])
    cap = capsys.readouterr()
    return code, json.loads(cap.out)


def test_make_song_writes_sheet_and_covers(box, capsys):
    code, out = run(
        capsys,
        "--styles",
        "nomad_night,dark_gym",
        "--variants",
        "2",
        "--hook-text-for",
        "nomad_night=LINE one",
    )
    assert code == 0
    sheet = box / out["preview_sheet"]
    assert sheet.name == "preview_sheet.jpg" and sheet.parent == box / "out" / "song"
    assert Image.open(sheet).size == PV.sheet_layout(4)[2:]  # 4 reels, 4 thumbs
    rows = [r for r in out["results"] if r["status"] == "rendered"]
    assert len(rows) == 4
    for r in rows:
        cover = box / r["cover"]
        assert cover.exists() and cover.parent == (box / r["path"]).parent
        assert cover.name == (box / r["path"]).stem + "_cover.jpg"
        n_white = white_in_box(Image.open(cover), "LINE one", "big")
        assert (n_white > 30) == (r["style"] == "nomad_night"), (r["style"], n_white)  # text only where set


def test_no_preview_skips_everything(box, capsys):
    code, out = run(capsys, "--styles", "nomad_night", "--no-preview")
    assert code == 0 and out["preview_sheet"] is None
    assert not list((box / "out").rglob("*.jpg")) and out["results"][0]["cover"] == ""

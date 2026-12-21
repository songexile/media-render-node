"""clips harvest / harvest-keep: tiny lavfi fixture videos, offline (no SMB, no network, no CLIP model)."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml
from PIL import Image
from test_cliplib import SCORING, ClipFake

from music_slideshow import clips as CL
from music_slideshow import clips_harvest as HV
from music_slideshow.cli import main

FF = shutil.which("ffmpeg")
pytestmark = pytest.mark.skipif(FF is None, reason="ffmpeg not available")
ENC = ["-c:v", "libx264", "-pix_fmt", "yuv420p"]

MOVING = "testsrc2=s=160x120:r=25:d={d}"
OTHER = "mandelbrot=s=160x120:r=25,trim=duration={d},setpts=PTS-STARTPTS,format=yuv420p"
BLACK = "color=c=black:s=160x120:r=25:d={d}"
STATIC = "color=c=0x2222aa:s=160x120:r=25:d={d}"
# old-YouTube look: low-res, heavy grain, blown out; static content but grain changes every frame
GRAINY = "color=c=0x808070:s=96x72:r=15:d={d},noise=alls=40:allf=t+u"
BLOWN = "color=c=0xfafaf0:s=128x96:r=25:d={d},noise=alls=12:allf=t"


def make(path: Path, *parts: tuple[str, float]) -> Path:
    """Concatenate lavfi sources (hard cuts between them) into one mp4."""
    graph = ";".join(
        f"{g.format(d=d)},scale=160:120,setsar=1,format=yuv420p[p{i}]" for i, (g, d) in enumerate(parts)
    )
    labels = "".join(f"[p{i}]" for i in range(len(parts)))
    graph += f";{labels}concat=n={len(parts)}:v=1:a=0[o]"
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [FF, "-v", "error", "-y", "-filter_complex", graph, "-map", "[o]", *ENC, str(path)], check=True
    )
    return path


def plan(path: Path) -> dict:
    info = CL.probe_clip(path)
    assert info is not None
    return HV.plan_source(path, info, HV.SCENE_THRESHOLD, 1.0, 3.0)


# ------------------------------------------------------------------ pure


def test_scene_fragments_are_merged():
    assert HV.scenes_from_cuts([], 10.0) == [(0.0, 10.0)]
    assert HV.scenes_from_cuts([4.0], 8.0) == [(0.0, 4.0), (4.0, 8.0)]
    # 4.0 -> 4.2 is a 0.2 s flash: merged into the previous scene
    assert HV.scenes_from_cuts([4.0, 4.2], 8.0) == [(0.0, 4.2), (4.2, 8.0)]
    # a short first and a short last fragment are absorbed too
    assert HV.scenes_from_cuts([0.3, 7.8], 8.0) == [(0.0, 8.0)]


def test_number_grammar_and_unknown_numbers():
    doc = {"moments": [{"n": n, "page": 1 if n <= 3 else 2} for n in range(1, 6)]}
    assert HV.choose(doc, "#1, 3-4", None) == [1, 3, 4]
    assert HV.choose(doc, "none", None) == []
    assert HV.choose(doc, None, "2 and 5") == [1, 3, 4]
    assert HV.choose(doc, None, "none") == [1, 2, 3, 4, 5]
    assert HV.choose(doc, None, "4", page=2) == [5]
    with pytest.raises(HV.HarvestError) as e:
        HV.choose(doc, "1 9", None)
    assert e.value.exit_code == 2
    with pytest.raises(HV.HarvestError):
        HV.choose(doc, "1", None, page=2)  # 1 is not on page 2
    with pytest.raises(HV.HarvestError):
        HV.choose(doc, "1", "2")


def test_pages_of_35_numbers_continue(tmp_path, monkeypatch):
    img = tmp_path / "t.jpg"
    Image.new("RGB", (64, 48), (200, 50, 50)).save(img)
    ms = [{"n": n, "thumb": str(img), "source": "a.mp4", "start": 1.0} for n in range(1, 38)]
    sheets = HV.build_sheets(tmp_path, ms, "dump")
    assert [s.name for s in sheets] == ["sheet_01.jpg", "sheet_02.jpg"]
    # 35 per page: 7 rows of 5 on page 1, 1 row on page 2
    assert Image.open(sheets[0]).height > 3 * Image.open(sheets[1]).height


# ------------------------------------------------------------------ media


def test_hard_cut_gives_two_scenes_one_moment_each(tmp_path):
    p = plan(make(tmp_path / "cut.mp4", (MOVING, 4.0), (OTHER, 4.0)))
    sc = p["scenes"]
    assert len(sc) == 2
    assert abs(sc[0]["scene_end"] - 4.0) < 0.2
    for s in sc:
        assert "drop" not in s
        assert 1.0 <= s["end"] - s["start"] <= 3.0 + 1e-6
        assert s["scene_start"] - 1e-6 <= s["start"] and s["end"] <= s["scene_end"] + 1e-6


def test_black_part_is_dropped_moving_part_kept(tmp_path):
    p = plan(make(tmp_path / "blk.mp4", (BLACK, 3.0), (MOVING, 3.0)))
    drops = [s.get("drop") for s in p["scenes"]]
    assert drops.count("black") == 1
    kept = [s for s in p["scenes"] if "drop" not in s]
    assert len(kept) == 1 and kept[0]["start"] >= 2.9


def test_all_black_and_static_clips_are_dropped_and_counted(tmp_path):
    src = tmp_path / "src"
    make(src / "a_black.mp4", (BLACK, 3.0))
    make(src / "b_static.mp4", (STATIC, 3.0))
    res = HV.harvest(src, tmp_path / "out", log=lambda m: None)
    assert res["videos"] == 2 and res["moments"] == 0
    assert res["dropped_black"] == 1 and res["dropped_static"] == 1


def test_grainy_lowres_and_blown_out_are_kept(tmp_path):
    src = tmp_path / "src"
    make(src / "grainy.mp4", (GRAINY, 3.0))
    make(src / "blown.mp4", (BLOWN, 3.0))
    lowres = src / "lowres.mp4"
    subprocess.run(
        [FF, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=64x48:r=12:d=3", *ENC, str(lowres)],
        check=True,
    )
    res = HV.harvest(src, tmp_path / "out", log=lambda m: None)
    assert res["moments"] == 3, res
    assert res["dropped_black"] == res["dropped_static"] == 0


def test_short_scene_kept_whole(tmp_path):
    # 0.7 s moving clip: shorter than --min-sec 1, not static/black -> one short moment (the whole scene)
    p = plan(make(tmp_path / "short.mp4", (MOVING, 0.7)))
    (s,) = p["scenes"]
    assert "drop" not in s and s["short"] and s["end"] - s["start"] < 1.0


# ------------------------------------------------------------------ CLI


@pytest.fixture()
def box(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "scoring.yaml").write_text(yaml.safe_dump(SCORING))
    (tmp_path / "docs").mkdir()
    monkeypatch.setattr("music_slideshow.cli._embedder", lambda paths: ClipFake())
    src = tmp_path / "media" / "clips_raw" / "dump"
    make(src / "a_cut.mp4", (MOVING, 4.0), (OTHER, 4.0))
    make(src / "b_grainy.mp4", (GRAINY, 3.0))
    make(src / "c_static.mp4", (STATIC, 2.0))
    (src / "._a_cut.mp4").write_bytes(b"\0" * 4096)  # macOS AppleDouble junk
    return tmp_path, src


def cli(capsys, *argv):
    code = main(["--json", "clips", *argv])
    return code, json.loads(capsys.readouterr().out)


def test_cli_harvest_sheet_sidecar(box, capsys):
    root, src = box
    code, r = cli(capsys, "harvest", "--src", str(src))
    assert code == 0 and r["ok"]
    assert r["videos"] == 3 and r["skipped_appledouble"] == 1  # the ._ file is never opened
    assert r["moments"] == 3 and r["dropped_static"] == 1 and r["scenes"] == 4
    assert r["sidecar"] == str(Path("out") / "dump" / "moments.json")
    assert r["sheets"] == [str(Path("out") / "dump" / "sheet_01.jpg")]
    assert Path(r["sheets"][0]).is_file() and Path(r["log"]).is_file()
    doc = json.loads(Path(r["sidecar"]).read_text())
    assert doc["settings"]["quality_scoring"] == "none"
    assert [m["n"] for m in doc["moments"]] == [1, 2, 3]
    m1, m2, m3 = doc["moments"]
    assert m1["source"] == m2["source"] == "a_cut.mp4" and m3["source"] == "b_grainy.mp4"
    assert m2["start"] >= 3.9  # second scene of the cut clip
    for m in doc["moments"]:
        assert set(m) >= {"source", "start", "end", "duration", "width", "height", "moment_file"}
        mf = Path(m["moment_file"])
        assert mf.is_file()
        info = CL.probe_clip(mf)
        assert info is not None and abs(info.duration - m["duration"]) < 0.25
        assert (m["width"], m["height"]) == (info.width, info.height)
    assert not any("._" in m["source"] for m in doc["moments"])


def test_cli_limit_bounds_the_run(box, capsys):
    root, src = box
    code, r = cli(capsys, "harvest", "--src", str(src), "--limit", "1", "--out", "out/lim")
    assert code == 0 and r["videos"] == 1 and r["moments"] == 2
    assert {m["source"] for m in json.loads(Path(r["sidecar"]).read_text())["moments"]} == {"a_cut.mp4"}


def test_cli_harvest_keep(box, capsys):
    root, src = box
    assert cli(capsys, "harvest", "--src", str(src))[0] == 0
    clips = root / "media" / "clips"

    code, r = cli(capsys, "harvest-keep", "--sheet", "latest", "--keep", "1 3", "--dry-run")
    assert code == 0 and r["dry_run"] and len(r["copied"]) == 2
    assert not clips.exists() or not any(clips.iterdir())

    code, r = cli(capsys, "harvest-keep", "--keep", "2 9")
    assert code == 2 and r["error"]["code"] == "bad_numbers"
    assert not clips.exists() or not any(clips.iterdir())

    code, r = cli(capsys, "harvest-keep", "--sheet", "latest", "--keep", "#1, 3")
    assert code == 0 and r["kept_numbers"] == [1, 3] and r["scanned"]
    names = sorted(p.name for p in clips.glob("*.mp4"))
    doc = json.loads((root / "out" / "dump" / "moments.json").read_text())
    assert names == sorted(Path(doc["moments"][i]["moment_file"]).name for i in (0, 2))
    idx = json.loads((clips / "index.json").read_text())["clips"]
    assert sorted(idx) == names  # registered in the clip index, nothing rejected
    assert "Clips harvest keep" in (root / "docs" / "picks_log.md").read_text()

    code, r = cli(capsys, "harvest-keep", "--sidecar", "out/dump/moments.json", "--drop", "1", "--no-scan")
    assert code == 0 and r["kept_numbers"] == [2, 3] and len(r["copied"]) == 1 and r["already"]
    assert len(list(clips.glob("*.mp4"))) == 3


def test_one_changing_frame_is_not_static():
    """A screen recording that sits still except for one dialog popping up is kept (max, not mean)."""
    import numpy as np

    n = 60
    diff = np.zeros(n, np.float32)
    diff[30] = 0.01  # one frame changes
    an = HV.Analysis(6.0, [], np.full(n, 120.0, np.float32), np.full(n, 200.0, np.float32), diff)
    w = HV.pick_window(an, 0.0, 6.0, 1.0, 3.0)
    assert "drop" not in w and w["start"] <= 3.0 <= w["end"]
    an.diff[:] = 0.0
    assert HV.pick_window(an, 0.0, 6.0, 1.0, 3.0) == {"drop": "static"}

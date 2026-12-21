"""clips grab: yt-dlp is mocked (no network); a synthetic ffmpeg clip stands in for the downloaded section."""

import json
import shutil
from pathlib import Path

import pytest
from test_cliplib import MOVING_RED, SCORING, ClipFake, lavfi_clip

from music_slideshow import cliplib as CLB
from music_slideshow import grab as GR
from music_slideshow.cli import main

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not available")
URL = "https://www.youtube.com/watch?v=abcDEF12345"


@pytest.fixture()
def box(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config").mkdir()
    import yaml

    (tmp_path / "config" / "scoring.yaml").write_text(yaml.safe_dump(SCORING))
    monkeypatch.setattr("music_slideshow.cli._embedder", lambda paths: ClipFake())
    monkeypatch.setattr(GR, "find_ytdlp", lambda: ["yt-dlp"])
    calls: list[list[str]] = []

    class R:
        returncode, stderr = 0, ""

        def __init__(self, out):
            self.stdout = out

    def fake(cmd):
        calls.append(cmd)
        template = cmd[cmd.index("-o") + 1]
        path = Path(template.replace("%(ext)s", "mp4"))
        lavfi_clip(path, MOVING_RED, 3)  # the "downloaded section"
        return R(str(path) + "\n")

    monkeypatch.setattr(GR, "run_ytdlp", fake)
    return tmp_path, calls


def run(capsys, *argv):
    code = main(["--json", "clips", "grab", *argv])
    cap = capsys.readouterr()
    return code, json.loads(cap.out)


@pytest.mark.parametrize(
    "text,sec",
    [("23", 23), ("0:23", 23), ("00:23", 23), ("1:05", 65), ("1:02:03", 3723), ("23.5", 23.5)],
)
def test_times_are_seconds_not_minutes(text, sec):
    assert GR.parse_time(text) == sec


@pytest.mark.parametrize("bad", ["", "abc", "-3", "0:75", "1:2:3:4", "*23", "nan", "inf"])
def test_bad_times(bad):
    with pytest.raises(GR.GrabError):
        GR.parse_time(bad)


def test_section_is_plain_seconds_and_only_the_section(box, capsys):
    tmp, calls = box
    code, out = run(capsys, URL, "--from", "0:23", "--to", "0:53")
    assert code == 0 and out["ok"]
    cmd = calls[0]
    assert cmd[cmd.index("--download-sections") + 1] == "*23-53"  # 23 s, not 23 min
    assert not any("00:23" in c or "0:23" in c for c in cmd)
    assert out["section"] == "*23-53" and out["start"] == 23 and out["end"] == 53
    assert "--no-playlist" in cmd
    assert Path(out["file"]).name == "abcDEF12345_23-53.mp4"
    assert (tmp / "media" / "clips" / "abcDEF12345_23-53.mp4").is_file()
    code, out = run(capsys, URL, "--from", "1:05", "--to", "1:35")
    assert calls[-1][calls[-1].index("--download-sections") + 1] == "*65-95"


def test_scanned_and_tagged_automatically(box, capsys):
    tmp, _ = box
    code, out = run(capsys, URL, "--from", "5", "--to", "35")
    assert code == 0 and out["scanned"] is True
    idx = CLB.load_index(tmp / "media" / "clips")
    rec = idx["abcDEF12345_5-35.mp4"]
    assert rec["has_person"] is True and rec["motion_first_0_5s"] > 0.005  # moving red = "person" in the fake
    assert set(out["effective"]) == {"has_person", "motion_first_0_5s", "neon", "setting", "energy"}
    assert not (tmp / "media" / "clips" / "abcDEF12345_5-35.mp4.tags.yaml").exists()


def test_manual_tags_win_over_auto(box, capsys):
    tmp, _ = box
    code, out = run(
        capsys, URL, "--from", "5", "--to", "35", "--tags", "has_person=no", "setting=alley", "neon=0.9"
    )
    assert code == 0
    d = tmp / "media" / "clips"
    name = "abcDEF12345_5-35.mp4"
    assert CLB.load_index(d)[name]["has_person"] is True  # auto said person...
    eff = CLB.effective(CLB.load_index(d)[name], CLB.load_tags(d)[name])
    assert eff["has_person"] is False and eff["setting"] == "alley" and eff["neon"] == 0.9  # ...tags win
    assert out["effective"]["has_person"] is False and out["effective"]["setting"] == "alley"


@pytest.mark.parametrize(
    "args",
    [
        ["--from", "0:53", "--to", "0:23"],  # from > to
        ["--from", "0:30", "--to", "0:30"],  # empty section
        ["--from", "x", "--to", "0:30"],  # not a time
        ["--from", "0:10", "--to", "0:30", "--tags", "bogus=1"],
        ["--from", "0:10", "--to", "0:30", "--tags", "has_person=maybe"],
        ["--from", "0:00", "--to", "30:00"],  # absurdly long
    ],
)
def test_invalid_input_exits_2_and_downloads_nothing(box, capsys, args):
    _, calls = box
    code, out = run(capsys, URL, *args)
    assert code == 2 and out["ok"] is False and calls == []


def test_bad_url(box, capsys):
    _, calls = box
    code, out = run(capsys, "not-a-url", "--from", "1", "--to", "5")
    assert code == 2 and out["error"]["code"] == "bad_url" and calls == []


def test_missing_tools_are_clear_errors(box, capsys, monkeypatch):
    def none():
        raise GR.GrabError("ytdlp_missing", "yt-dlp is not installed (pip install yt-dlp)", 1)

    monkeypatch.setattr(GR, "find_ytdlp", none)
    code, out = run(capsys, URL, "--from", "1", "--to", "5")
    assert code == 1 and out["error"]["code"] == "ytdlp_missing" and "yt-dlp" in out["error"]["message"]

    monkeypatch.setattr(GR, "find_ytdlp", lambda: ["yt-dlp"])
    monkeypatch.setattr("music_slideshow.render.ffmpeg_exe", lambda: (_ for _ in ()).throw(ImportError("x")))
    code, out = run(capsys, URL, "--from", "1", "--to", "5")
    assert code == 1 and out["error"]["code"] == "ffmpeg_missing"


def test_existing_file_reused_and_ytdlp_failure(box, capsys, monkeypatch):
    _, calls = box
    run(capsys, URL, "--from", "5", "--to", "35")
    code, out = run(capsys, URL, "--from", "5", "--to", "35")
    assert code == 0 and out["downloaded"] is False and len(calls) == 1

    class Fail:
        returncode, stdout, stderr = 1, "", "ERROR: video unavailable"

    monkeypatch.setattr(GR, "run_ytdlp", lambda cmd: Fail())
    code, out = run(capsys, URL, "--from", "6", "--to", "36")
    assert code == 1 and out["error"]["code"] == "ytdlp_failed" and "unavailable" in out["error"]["message"]


def test_no_scan_skips_clip(box, capsys, monkeypatch):
    tmp, _ = box
    monkeypatch.setattr("music_slideshow.cli._embedder", lambda p: (_ for _ in ()).throw(AssertionError))
    code, out = run(capsys, URL, "--from", "5", "--to", "35", "--no-scan")
    assert code == 0 and out["scanned"] is False and not (tmp / "media/clips/index.json").exists()

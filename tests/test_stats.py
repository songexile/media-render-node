"""stats add / report: numbers are the user's; joined to log.csv by variant_id / path / basename."""

import csv
import json

import pytest

from music_slideshow import make as MK
from music_slideshow import stats as ST
from music_slideshow.cli import main


def log_row(vid, path, opener, style, opts):
    return {
        "date": "2026-11-24",
        "track": "song",
        "variant_files": path,
        "variant_id": vid,
        "opener": opener,
        "style": style,
        "hook_opts": opts,
    }


@pytest.fixture()
def out(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    d = tmp_path / "out"
    MK.append_log(
        d / "log.csv", log_row("song-a-v1", "out/song/a/one.mp4", "flash", "nomad_night", "flash_intro+len=8")
    )
    MK.append_log(
        d / "log.csv",
        log_row("song-b-v1", "out/song/b/two.mp4", "ambient", "dark_gym", "ambient_intro=3+len=12"),
    )
    MK.append_log(d / "log.csv", log_row("song-c-v1", "out/song/c/one.mp4", "", "", "len=12"))
    return d


def run(capsys, *argv):
    code = main(["--json", *argv])
    return code, json.loads(capsys.readouterr().out)


def test_empty_report_is_clear(out, capsys):
    code, res = run(capsys, "stats", "report")
    assert code == 0 and res["n"] == 0 and res["rankings"] == {}
    assert main(["stats", "report"]) == 0
    assert "no stats yet" in capsys.readouterr().out


def test_report_ranks_better_watch_and_skip_first(out, capsys):
    run(
        capsys,
        "stats",
        "add",
        "song-a-v1",
        "--views",
        "1000",
        "--watch",
        "4.5",
        "--skip",
        "40",
        "--likes",
        "50",
    )
    run(
        capsys,
        "stats",
        "add",
        "out/song/b/two.mp4",
        "--views",
        "800",
        "--watch",
        "7.5",
        "--skip",
        "22",
        "--likes",
        "80",
    )
    code, res = run(capsys, "stats", "report")
    assert code == 0 and res["n"] == 2
    rk = res["rankings"]
    assert [g["label"] for g in rk["opener"]] == ["ambient", "flash"]
    assert [g["label"] for g in rk["style"]] == ["dark_gym", "nomad_night"]
    assert [g["label"] for g in rk["length"]] == ["12s", "8s"]
    top = rk["opener"][0]
    assert top["mean_watch"] == 7.5 and top["mean_skip"] == 22 and top["like_rate"] == pytest.approx(0.1)
    # only rows with stats count; the third reel has none
    assert sum(g["n"] for g in rk["opener"]) == 2


def test_skip_breaks_a_watch_tie(out, capsys):
    run(capsys, "stats", "add", "song-a-v1", "--watch", "5", "--skip", "50")
    run(capsys, "stats", "add", "song-b-v1", "--watch", "5", "--skip", "30")
    _, res = run(capsys, "stats", "report")
    assert [g["label"] for g in res["rankings"]["opener"]] == ["ambient", "flash"]


def test_match_by_id_path_basename_and_merge(out, capsys, tmp_path):
    assert run(capsys, "stats", "add", "song-b-v1", "--views", "10")[0] == 0
    assert (
        run(capsys, "stats", "add", str(tmp_path / "out/song/b/two.mp4"), "--watch", "6")[0] == 0
    )  # abs path
    assert run(capsys, "stats", "add", "two.mp4", "--likes", "2")[0] == 0  # basename
    rows = list(csv.DictReader(open(out / "stats.csv")))
    assert len(rows) == 1 and (rows[0]["views"], rows[0]["watch"], rows[0]["likes"]) == ("10", "6", "2")


def test_unknown_ambiguous_and_bad_values(out, capsys):
    code, res = run(capsys, "stats", "add", "nope-v9", "--views", "5")
    assert code == 2 and res["error"]["code"] == "unknown_reel" and "song-c-v1" in res["error"]["message"]
    code, res = run(capsys, "stats", "add", "one.mp4", "--views", "5")  # a/one.mp4 and c/one.mp4
    assert code == 2 and res["error"]["code"] == "ambiguous_reel"
    assert run(capsys, "stats", "add", "song-a-v1")[1]["error"]["code"] == "no_metrics"
    assert run(capsys, "stats", "add", "song-a-v1", "--skip", "140")[1]["error"]["code"] == "bad_value"
    assert run(capsys, "stats", "add", "song-a-v1", "--views", "-1")[1]["error"]["code"] == "bad_value"
    assert not (out / "stats.csv").exists()  # nothing was written for any failure


def test_old_log_layout_still_links(tmp_path, monkeypatch, capsys):
    """A 16-column log (before `style`) migrates in place on the next append and keeps its rows linkable."""
    monkeypatch.chdir(tmp_path)
    d = tmp_path / "out"
    d.mkdir()
    with open(d / "log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MK.NO_STYLE_COLUMNS)
        w.writeheader()
        w.writerow(
            {
                "variant_files": "out/x/old.mp4",
                "variant_id": "old-v1",
                "opener": "flash",
                "hook_opts": "style=nomad_night+len=9",
            }
        )
    MK.append_log(d / "log.csv", log_row("new-v1", "out/x/new.mp4", "", "dark_gym", "len=7"))
    assert [r.variant_id for r in ST.reels(d)] == ["old-v1", "new-v1"]
    assert run(capsys, "stats", "add", "old.mp4", "--views", "3")[0] == 0
    old = next(r for r in ST.joined(d) if r["variant_id"] == "old-v1")
    assert (old["style"], old["opener"], old["length"]) == ("nomad_night", "flash", "9s")

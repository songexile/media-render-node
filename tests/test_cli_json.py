import json

import pytest

from music_slideshow.cli import main


@pytest.fixture()
def project(tmp_path, click_wav, image_dir, monkeypatch):
    monkeypatch.chdir(tmp_path)
    p = tmp_path / "song.yaml"
    p.write_text(
        f"track: {click_wav}\nimages: {image_dir}\nstart: 1\nlength: 10\nbpm: 120\n"
        "cut_mode: beats\nmin_gap_beats: 2\nvariants: 1\n"
    )
    return p


def run(capsys, *argv):
    code = main(list(argv))
    cap = capsys.readouterr()
    return code, cap.out, cap.err


def one_json(out):
    obj = json.loads(out)  # stdout must be exactly one JSON document
    assert isinstance(obj, dict)
    return obj


def test_beats_json(project, capsys):
    code, out, err = run(capsys, "--out", "o", "beats", str(project), "--json")
    obj = one_json(out)
    assert code == 0 and obj["ok"] is True and obj["command"] == "beats"
    assert obj["bpm"] == 120 and obj["cuts"][0] == 0.0 and obj["n_cuts"] == len(obj["cuts"])
    assert "BPM" in err  # human log went to stderr


def test_global_json_flag_position(project, capsys):
    code, out, _ = run(capsys, "--json", "--out", "o", "beats", str(project))
    assert code == 0 and one_json(out)["ok"]


def test_human_mode_unchanged(project, capsys):
    code, out, _ = run(capsys, "--out", "o", "beats", str(project))
    assert code == 0 and out.startswith("track:")


def test_render_json(project, capsys, tmp_path):
    code, out, _ = run(
        capsys, "--out", str(tmp_path / "o"), "render", str(project), "--preview", "--json", "--best-first"
    )
    obj = one_json(out)
    assert code == 0 and len(obj["outputs"]) == 1 and obj["seed"] == 1
    v = obj["variants"][0]
    assert v["cuts"][0] == 0.0 and len(v["images"]) == len(v["cuts"]) and v["seed"] == 2
    assert obj["options"]["hook"]["best_first"] is True and obj["options"]["label"].startswith("best_first")
    assert obj["bpm"] == 120


def test_check_beats_ok(project, capsys):
    code, out, _ = run(capsys, "--out", "o", "check-beats", str(project), "--json", "--cut-mode", "beats")
    obj = one_json(out)
    assert code == 0 and obj["plan"]["ok"] is True and obj["video"] is None


def test_bad_project_exit_2(tmp_path, capsys):
    code, out, err = run(capsys, "beats", str(tmp_path / "nope.yaml"), "--json")
    obj = one_json(out)
    assert code == 2 and obj["ok"] is False and obj["error"]["code"] == "config_error"
    assert "not found" in obj["error"]["message"] and "config error" in err


def test_bad_arguments_exit_2_json(capsys):
    code, out, _ = run(capsys, "beats", "--json", "--nope")
    obj = one_json(out)
    assert code == 2 and obj["error"]["code"] == "bad_args"


def test_discover_refuses_without_live(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    code, out, _ = run(capsys, "discover", "--json")
    obj = one_json(out)
    assert code == 2 and obj["error"]["code"] == "live_not_requested"


def test_library_json(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    code, out, _ = run(capsys, "library", "--json")
    obj = one_json(out)
    assert code == 0 and obj["approved"] == 0 and obj["themes"] == {}


def test_render_no_images_exit_2(project, capsys, tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    code, out, _ = run(capsys, "render", str(project), "--images", str(empty), "--json")
    assert code == 2 and one_json(out)["error"]["code"] == "no_images"


def test_every_command_accepts_json():
    from music_slideshow.cli import build_parser

    p = build_parser()
    for cmd in (
        "beats x",
        "check-beats x",
        "render x",
        "discover",
        "review",
        "make x",
        "queries suggest",
        "library",
    ):
        ns = p.parse_args([*cmd.split(), "--json"])
        assert ns.json_sub is True


def test_check_beats_failed_check_exit_1(tmp_path, click_wav, image_dir, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    p = tmp_path / "bad.yaml"
    p.write_text(f"track: {click_wav}\nimages: {image_dir}\nexpected_bpm: 80\n")
    code, out, _ = run(capsys, "--out", "o", "check-beats", str(p), "--json")
    obj = one_json(out)
    assert code == 1 and obj["ok"] is False and obj["error"]["code"] == "check_failed"
    assert obj["warnings"] and obj["bpm_expected"] == 80


def test_make_json(project, tmp_path, capsys, monkeypatch):
    from test_make import fake_library

    fake_library(tmp_path, per=30)
    code, out, _ = run(capsys, "--out", str(tmp_path / "o"), "make", str(project), "--preview", "--json")
    obj = one_json(out)
    assert code == 0 and obj["theme"] and len(obj["outputs"]) == 1 and obj["image_ids"]
    assert obj["variants"][0]["cuts"] and obj["options"]["label"] == "len=10"
    assert isinstance(obj["warnings"], list)

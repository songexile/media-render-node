from pathlib import Path

import pytest

from music_slideshow.config import ConfigError, load_project


def write(tmp_path, body):
    p = tmp_path / "p.yaml"
    p.write_text(body)
    return p


def test_defaults(tmp_path):
    cfg = load_project(write(tmp_path, "track: a.mp3\n"), root=tmp_path)
    assert cfg.length == 15 and cfg.variants == 5 and cfg.name == "p"
    assert cfg.track == tmp_path / "a.mp3"


@pytest.mark.parametrize(
    "body",
    [
        "track: a.mp3\nlength: 40\n",
        "track: a.mp3\ncut_mode: nope\n",
        "track: a.mp3\nbogus: 1\n",
        "length: 12\n",
        "track: a.mp3\nlayouts: [diag]\n",
        "track: a.mp3\nbpm: 5\n",
        "track: a.mp3\nlook: {nope: 1}\n",
        "track: a.mp3\npreset: x\n",
    ],
)
def test_invalid(tmp_path, body):
    with pytest.raises(ConfigError):
        load_project(write(tmp_path, body), root=tmp_path)


def test_clean_defaults():
    from music_slideshow.config import LookConfig, ProjectConfig

    look = LookConfig()
    assert not (look.era_look or look.camcorder or look.push_in)
    cfg = ProjectConfig(track=Path("x.mp3"))
    assert cfg.cut_mode == "beats" and cfg.captions is False
    assert (cfg.bpm_min, cfg.bpm_max) == (60.0, 140.0)


def test_bpm_range_validation():
    from music_slideshow.config import ConfigError, ProjectConfig

    with pytest.raises(ConfigError):
        ProjectConfig(track=Path("x.mp3"), bpm_min=100, bpm_max=150).validate()


@pytest.mark.parametrize("length", [7, 8, 9.5, 10, 15, 20])
def test_length_range_accepts_7_to_20(tmp_path, length):
    assert load_project(write(tmp_path, f"track: a.mp3\nlength: {length}\n"), root=tmp_path).length == length


@pytest.mark.parametrize("length", [0, 6.9, 20.5, 40])
def test_length_range_rejects_outside(tmp_path, length):
    with pytest.raises(ConfigError, match="7-20"):
        load_project(write(tmp_path, f"track: a.mp3\nlength: {length}\n"), root=tmp_path)

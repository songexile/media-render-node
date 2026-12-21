"""drop_cuts: half-beat cuts for the first bar after the start; OFF unless the style enables it."""

from pathlib import Path

import pytest
from test_beats import make_analysis

from music_slideshow import check as C
from music_slideshow import hook as HK
from music_slideshow.cli import main
from music_slideshow.config import ConfigError, load_project

REPO = Path(__file__).resolve().parents[1]


def cfg_with(tmp_path, style, extra=""):
    (tmp_path / "a.wav").write_bytes(b"x")
    p = tmp_path / "p.yaml"
    p.write_text(f"track: a.wav\nlength: 10\nstart: 4\nmin_gap_beats: 0.5\n{extra}")
    return load_project(p, root=tmp_path, style=style).validate()


def test_only_nomad_night_enables_it(tmp_path):
    assert cfg_with(tmp_path, "nomad_night").drop_cuts == "half_beat"
    for s in ("default", "dark_gym", "none"):
        assert cfg_with(tmp_path, s).drop_cuts == "off"


def test_default_cut_list_unchanged_and_nomad_tighter(tmp_path):
    a = make_analysis(120)  # beat 0.5 s, bar 2 s
    plain = HK.cuts_for(cfg_with(tmp_path, "default"), a)
    nomad = HK.cuts_for(cfg_with(tmp_path, "nomad_night"), a)
    off = HK.cuts_for(cfg_with(tmp_path, "nomad_night", "drop_cuts: off\n"), a)
    assert off == plain  # explicit project key beats the style
    in_bar = lambda cs: [c for c in cs if c < 2.0 - 1e-9]  # noqa: E731
    assert len(in_bar(nomad)) > len(in_bar(plain))
    assert in_bar(nomad) == pytest.approx([0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75], abs=0.02)
    assert [c for c in nomad if c >= 2.0] == [c for c in plain if c >= 2.0]  # after the bar: same beats


def test_cuts_stay_on_half_beat_grid_and_check_passes(tmp_path):
    a = make_analysis(120)
    cfg = cfg_with(tmp_path, "nomad_night")
    cuts = HK.cuts_for(cfg, a)
    until, subdiv = HK.fine_window(cfg, a)
    assert (until, subdiv) == (pytest.approx(2.0), 2)
    assert C.check_plan(cuts, a, cfg.start, 30, until, subdiv).ok


def test_cli_override_and_bad_value(tmp_path, monkeypatch):
    (tmp_path / "a.wav").write_bytes(b"x")
    (tmp_path / "p.yaml").write_text("track: a.wav\ndrop_cuts: sideways\n")
    with pytest.raises(ConfigError):
        load_project(tmp_path / "p.yaml", root=tmp_path).validate()
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as e:
        main(["beats", "p.yaml", "--drop-cuts", "bogus"])
    assert e.value.code == 2

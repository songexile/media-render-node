"""Pluggable styles: styles/*.yaml set looks as data; flags and project keys beat them."""

import argparse
from pathlib import Path

import numpy as np
import pytest
from fakes import FakeEmbedder

from music_slideshow import cli
from music_slideshow import cliplib as CLB
from music_slideshow import hook as HK
from music_slideshow import styles as ST
from music_slideshow.cli import main
from music_slideshow.config import ConfigError, load_project
from music_slideshow.library import flags as FL

REPO = Path(__file__).resolve().parents[1]


def project(tmp_path, body=""):
    (tmp_path / "a.wav").write_bytes(b"x")
    p = tmp_path / "p.yaml"
    p.write_text(f"track: a.wav\n{body}")
    return p


def load(tmp_path, body="", style=None):
    return load_project(project(tmp_path, body), root=tmp_path, style=style)


def test_no_style_is_the_neutral_default(tmp_path):
    c = load(tmp_path)
    assert c.style == "default"
    assert (c.fit, c.motion, c.captions, c.cut_mode) == ("blur", "none", False, "beats")
    assert c.hook.text == "" and c.hook.text_style == "normal" and c.themes == []
    assert (c.target_lufs, c.intro_lufs, c.true_peak_db) == (-14.0, -17.0, -1.0)
    assert not c.opener_rules  # no people/neon boost, no skyline penalty
    flags = {"people": 1.0, "neon": 1.0, "empty_skyline": 1.0}
    assert HK.boosted_score(0.5, flags, c.opener_rules) == 0.5
    w = {"t": 0.0, "motion": 0.1, "person": 1.0, "neon": 1.0, "empty_skyline": 0.0}
    assert CLB.window_score(w, {"_tagged": []}, c.opener_rules) == 0.0


def test_nomad_night(tmp_path):
    c = load(tmp_path, style="nomad_night")
    assert c.style == "nomad_night" and c.fit == "stretch" and c.motion == "none" and not c.captions
    assert c.hook.text_style == "big" and c.hook.text == "" and c.cut_mode == "beats"
    assert c.themes == ["night_city", "nomad_travel"]
    r = c.opener_rules
    assert r.rank["people"] > 0 and r.rank["neon"] > 0 and r.rank["motion"] > 0
    assert r.penalise["empty_skyline"] > 0 and r.penalise["device_only"] > 0
    people = HK.boosted_score(0.5, {"people": 1.0, "neon": 1.0}, r)
    skyline = HK.boosted_score(0.6, {"empty_skyline": 1.0}, r)
    assert people > 0.5 and skyline < 0.6 and people > skyline
    moving = {"t": 4.0, "motion": 0.1, "person": 1.0, "neon": 0.5, "empty_skyline": 0.0}
    sky = {"t": 0.0, "motion": 0.0, "person": 0.0, "neon": 0.0, "empty_skyline": 1.0}
    rec = {"_tagged": []}
    assert CLB.window_score(moving, rec, r) > CLB.window_score(sky, rec, r)


def test_dark_gym(tmp_path):
    c = load(tmp_path, style="dark_gym")
    assert c.themes == ["gym_aesthetic"] and c.fit == "stretch" and c.hook.text_style == "big"
    assert c.hook.text == ""
    r = c.opener_rules
    assert r.rank["people"] > 0 and "dark_gym" in r.groups and r.penalise["empty_room"] > 0
    gym = {"t": 4.0, "motion": 0.1, "person": 1.0, "neon": 0.0, "empty_skyline": 0.0}
    rec_gym = {"_tagged": [], "setting": "gym", "setting_probs": {"gym": 0.9}}
    rec_other = {"_tagged": [], "setting": "alley", "setting_probs": {"gym": 0.0}}
    assert CLB.window_score(gym, rec_gym, r) > CLB.window_score(gym, rec_other, r)
    assert HK.boosted_score(0.5, {"dark_gym": 1.0}, r) > HK.boosted_score(0.5, {"empty_room": 1.0}, r)


def test_flags_extra_groups_from_styles():
    groups = ST.all_groups(REPO)
    assert "dark_gym" in groups
    out = FL.compute_flags(
        np.ones((2, 8), np.float32), {"zero_shot": {}}, FakeEmbedder(), extra={"dark_gym": groups["dark_gym"]}
    )
    assert set(out[0]) == {"dark_gym"}


def test_new_style_is_just_a_yaml(tmp_path, monkeypatch):
    (tmp_path / "styles").mkdir()
    (tmp_path / "styles" / "foo.yaml").write_text(
        "fit: crop\nmotion: kenburns\ncaptions: true\nthemes: [boy_racer]\n"
        "loudness: off\nopener:\n  rank: {people: 2}\n"
    )
    monkeypatch.chdir(tmp_path)
    assert "foo" in ST.list_styles(tmp_path)
    c = load(tmp_path, style="foo")
    assert (c.style, c.fit, c.motion, c.captions) == ("foo", "crop", "kenburns", True)
    assert c.themes == ["boy_racer"] and c.target_lufs is None and c.opener_rules.rank == {"people": 2.0}
    by_path = load(tmp_path, style=str(tmp_path / "styles" / "foo.yaml"))
    assert by_path.style == "foo"
    in_yaml = load(tmp_path, "style: foo\n")  # project key
    assert in_yaml.style == "foo" and in_yaml.fit == "crop"
    assert load(tmp_path, "style: foo\n", style="nomad_night").style == "nomad_night"  # CLI beats yaml


def test_none_style_is_raw_engine_defaults(tmp_path):
    c = load(tmp_path, style="none")
    assert c.style == "" and c.fit == "blur" and not c.opener_rules and c.themes == []


def test_explicit_keys_and_flags_override(tmp_path):
    c = load(
        tmp_path, "fit: blur\nhook_text_style: normal\nthemes: [boy_racer]\ntarget_lufs: off\n", "nomad_night"
    )
    assert c.fit == "blur" and c.hook.text_style == "normal" and c.themes == ["boy_racer"]
    assert c.target_lufs is None and c.motion == "none"
    ns = argparse.Namespace(style="nomad_night", hook_text_style=None)
    assert cli._project(str(project(tmp_path)), fit="crop", args=ns).fit == "crop"  # --fit wins
    ns = argparse.Namespace(style="nomad_night", hook_text_style="normal")
    assert cli._project(str(project(tmp_path)), args=ns).hook.text_style == "normal"
    assert load(tmp_path, style="nomad_night").fit == "stretch"


def test_hook_text_never_comes_from_a_style(tmp_path):
    for s in ("default", "nomad_night", "dark_gym", "insta_2012", "none"):
        assert load(tmp_path, style=s).hook.text == ""
    bad = tmp_path / "bad.yaml"
    bad.write_text("hook:\n  text: invented line\n")
    with pytest.raises(ConfigError, match="hook TEXT comes from you"):
        ST.load_style(bad)
    ns = argparse.Namespace(style="nomad_night", hook_text="mine")
    assert cli._project(str(project(tmp_path)), args=ns).hook.text == "mine"


def test_unknown_style_lists_the_files(tmp_path, capsys):
    with pytest.raises(ConfigError, match="unknown style 'nope'.*dark_gym.*default.*nomad_night"):
        load(tmp_path, style="nope")
    assert main(["--json", "beats", str(project(tmp_path)), "--style", "nope"]) == 2
    assert "nomad_night" in capsys.readouterr().out


def test_bad_style_files(tmp_path):
    for body, msg in [
        ("colour: red\n", "unknown style keys"),
        ("fit: zoom\n", "fit must be"),
        ("opener:\n  rank: {sparkle: 1}\n", "unknown opener signal"),
        ("opener:\n  penalise: {people: -1}\n", ">= 0"),
        ("hook:\n  text_style: huge\n", "text_style"),
    ]:
        f = tmp_path / "s.yaml"
        f.write_text(body)
        with pytest.raises(ConfigError, match=msg):
            ST.load_style(f)

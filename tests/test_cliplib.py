import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from test_beats import make_analysis
from test_render import cfg_for

from music_slideshow import cliplib as CLB
from music_slideshow import clips as CL
from music_slideshow import render as R
from music_slideshow import styles as ST
from music_slideshow.cli import main
from music_slideshow.visuals.media import list_images

NOMAD = ST.load_style(Path(__file__).resolve().parents[1] / "styles" / "nomad_night.yaml").opener
FF = shutil.which("ffmpeg")
pytestmark = pytest.mark.skipif(FF is None, reason="ffmpeg not available")

# keyword space: the fake image embedding is colour-driven, prompts are one-hot keywords
KEYS = ["PERSON", "EMPTY", "NEON", "DAY", "SKY", "BUSY", "ALLEY", "GYM"]
SCORING = {
    "zero_shot": {
        "people": {"positive": ["PERSON"], "negative": ["EMPTY"]},
        "neon": {"positive": ["NEON"], "negative": ["DAY"]},
        "empty_skyline": {"positive": ["SKY"], "negative": ["BUSY"]},
    },
    "clips": {"settings": {"alley": ["ALLEY"], "gym": ["GYM"]}},
}


class ClipFake:
    """Red image = person, blue = neon, green = empty skyline; setting prompts are neutral-ish."""

    def embed_images(self, paths):
        out = []
        for p in paths:
            r, g, b = np.asarray(Image.open(p).convert("RGB"), np.float32).reshape(-1, 3).mean(axis=0) / 255
            v = np.array([r, 1 - r, b, 1 - b, g, 1 - g, 0.2 + 0.5 * b, 0.2 + 0.5 * r], np.float32)
            out.append(v / np.linalg.norm(v))
        return np.stack(out)

    def embed_texts(self, texts):
        return np.stack([np.eye(len(KEYS), dtype=np.float32)[KEYS.index(t)] for t in texts])


MOVING_RED = (
    "color=c=0xdd2222:s=160x120:r=25:d={d}[bg];color=c=white:s=24x24:r=25:d={d}[sq];"
    "[bg][sq]overlay=x='mod(t*70,130)':y=40"
)
STATIC_BLUE = "color=c=0x2222aa:s=160x120:r=25:d={d}"
ENC = ["-c:v", "libx264", "-pix_fmt", "yuv420p"]


def lavfi_clip(path, graph, seconds):
    subprocess.run(
        [FF, "-v", "error", "-y", "-filter_complex", graph.format(d=seconds) + "[o]", "-map", "[o]"]
        + [*ENC, "-t", str(seconds), str(path)],
        check=True,
    )
    return path


def static_then_moving(path, still=5.0, move=7.0):
    g = f"{STATIC_BLUE.format(d=still)}[a];{MOVING_RED.format(d=move)}[b];[a][b]concat=n=2:v=1:a=0[o]"
    subprocess.run(
        [FF, "-v", "error", "-y", "-filter_complex", g, "-map", "[o]", *ENC, str(path)], check=True
    )
    return path


@pytest.fixture()
def cdir(tmp_path):
    d = tmp_path / "clips"
    d.mkdir()
    return d


def test_motion_moving_vs_static(tmp_path):
    mv = lavfi_clip(tmp_path / "m.mp4", MOVING_RED, 3)
    st = lavfi_clip(tmp_path / "s.mp4", STATIC_BLUE, 3)
    m, s = CLB.motion_curve(mv, 3), CLB.motion_curve(st, 3)
    assert CLB.window_motion(m, 0) > 0.005 and CLB.window_motion(s, 0) < 1e-4
    assert CLB.window_motion(m, 0) > 20 * CLB.window_motion(s, 0)


def test_scan_writes_index_and_is_incremental(cdir):
    static_then_moving(cdir / "a.mp4")
    lavfi_clip(cdir / "b.mp4", STATIC_BLUE, 4)
    (cdir / "bad.mp4").write_bytes(b"nope")
    logs = []
    res = CLB.scan(cdir, ClipFake(), SCORING, log=logs.append)
    assert (res["found"], res["scanned"], res["skipped"]) == (3, 2, 0) and res["unreadable"] == ["bad.mp4"]
    idx = json.loads((cdir / "index.json").read_text())["clips"]
    a = idx["a.mp4"]
    for k in (
        "has_person",
        "motion_first_0_5s",
        "energy",
        "neon",
        "setting",
        "duration",
        "mtime",
        "size",
        "frames_sampled",
        "windows",
    ):
        assert k in a
    assert a["frames_sampled"] >= 3 and a["duration"] == pytest.approx(12, abs=0.2)
    assert a["setting"] in ("alley", "gym") and a["neon"] > 0
    assert idx["b.mp4"]["motion_first_0_5s"] < 1e-3 and idx["b.mp4"]["has_person"] is False
    ts = [w["t"] for w in a["windows"]]
    assert ts[0] == 0.0 and ts == sorted(ts)
    w0, w_last = a["windows"][0], a["windows"][-1]
    assert w_last["motion"] > 10 * w0["motion"] and w_last["person"] > w0["person"]
    again = CLB.scan(cdir, ClipFake(), SCORING, log=logs.append)
    assert (again["scanned"], again["skipped"]) == (0, 2)  # unchanged = skipped
    assert CLB.scan(cdir, ClipFake(), SCORING, force=True, log=logs.append)["scanned"] == 2
    (cdir / "b.mp4").unlink()
    assert CLB.scan(cdir, ClipFake(), SCORING, log=logs.append)["removed"] == ["b.mp4"]


def test_scan_empty_dir(cdir):
    res = CLB.scan(cdir, ClipFake(), SCORING)
    assert res["found"] == 0 and res["index"] is None and not (cdir / "index.json").exists()


def test_cli_scan(tmp_path, cdir, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("music_slideshow.cli._embedder", lambda paths: ClipFake())
    cfgdir = tmp_path / "config"
    cfgdir.mkdir()
    import yaml

    (cfgdir / "scoring.yaml").write_text(yaml.safe_dump(SCORING))
    assert (
        main(["--json", "library", "clips", "scan", "--clips", str(cdir)]) == 0
    )  # empty folder: clear no-op
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] and out["found"] == 0
    assert main(["--json", "library", "clips", "scan", "--clips", str(tmp_path / "missing")]) == 2
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "no_clips_dir"
    lavfi_clip(cdir / "m.mp4", MOVING_RED, 3)
    assert main(["--json", "library", "clips", "scan", "--clips", str(cdir)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["scanned"] == 1 and (cdir / "index.json").exists()
    assert main(["library", "clips"]) == 2  # usage error is reported, not a crash


def test_tag_overrides_win(cdir):
    static_then_moving(cdir / "a.mp4")
    CLB.scan(cdir, ClipFake(), SCORING, log=lambda m: None)
    raw = CLB.load_index(cdir)["a.mp4"]
    assert "person_prob" in raw
    (cdir / "tags.yaml").write_text("a.mp4:\n  has_person: false\n  setting: gym\n  neon: 0.9\n")
    t = CLB.load_tags(cdir)["a.mp4"]
    eff = CLB.effective(raw, t)
    assert eff["has_person"] is False and eff["setting"] == "gym" and eff["neon"] == 0.9
    (cdir / "a.mp4.tags.yaml").write_text("setting: alley\n")  # sidecar beats tags.yaml
    t = CLB.load_tags(cdir)["a.mp4"]
    assert CLB.effective(raw, t)["setting"] == "alley" and t["has_person"] is False
    # the override changes the ranking: with a forced "no person" the person term vanishes
    w = raw["windows"][-1]
    assert CLB.window_score(w, CLB.effective(raw, t), NOMAD) < CLB.window_score(
        w, CLB.effective(raw, {}), NOMAD
    )


def test_opener_prefers_moving_person_window(cdir):
    static_then_moving(cdir / "a.mp4")
    CLB.scan(cdir, ClipFake(), SCORING, log=lambda m: None)
    infos = CL.load_clips([cdir])
    ranked = CLB.rank_windows(infos, 1.0, rules=NOMAD)
    assert ranked[0][2] >= 4.0 and ranked[0][0] > ranked[-1][0]
    path, t = CLB.pick_opener(infos, 1.0, NOMAD) or (None, -1)
    assert path == cdir / "a.mp4" and t >= 4.0
    static_t0 = next(r for r in ranked if r[2] == 0.0)
    assert static_t0[0] < ranked[0][0] - 1.0  # static blue window is penalised
    (cdir / "a.mp4.tags.yaml").write_text("opener_in: 1.5\n")  # explicit in-point wins
    assert CLB.pick_opener(infos, 1.0, NOMAD) == (cdir / "a.mp4", 1.5)
    (cdir / "a.mp4.tags.yaml").write_text("avoid: true\n")
    assert CLB.pick_opener(infos, 1.0, NOMAD) is None


def test_no_index_falls_back(cdir):
    lavfi_clip(cdir / "a.mp4", MOVING_RED, 4)
    assert CLB.pick_opener(CL.load_clips([cdir]), 1.0) is None


def test_build_plan_uses_picked_window_and_skips_it(cdir, tmp_path, click_wav, image_dir):
    static_then_moving(cdir / "a.mp4")
    CLB.scan(cdir, ClipFake(), SCORING, log=lambda m: None)
    infos = CL.load_clips([cdir])
    cfg = cfg_for(
        click_wav, image_dir, length=8, start=2, min_gap_beats=2, cut_mode="beats", clips=[cdir],
        clip_opener=True, clips_ratio=1.0, opener_rules=NOMAD,
    )  # fmt: skip
    plan = R.build_plan(cfg, make_analysis(120), list_images(image_dir), 3, clips=infos)
    s0 = plan.shots[0]
    assert s0.clip == cdir / "a.mp4" and s0.clip_in >= 4.0  # not in-point 0
    span = (s0.clip_in, s0.clip_in + s0.end - s0.start)
    for s in plan.shots[1:]:
        if s.clip is not None:
            assert s.clip_in + (s.end - s.start) <= span[0] + 1e-6 or s.clip_in >= span[1] - 1e-6
    # same plan without an index keeps the old behaviour (hero window at 0)
    (cdir / "index.json").unlink()
    p0 = R.build_plan(cfg, make_analysis(120), list_images(image_dir), 3, clips=infos)
    assert p0.shots[0].clip_in == 0.0


def test_assign_windows_blocked():
    w = CL.assign_windows(10.0, [2.0, 2.0, 2.0], blocked=[(0.0, 2.0)])
    assert w == [2.0, 4.0, 6.0]
    w = CL.assign_windows(10.0, [2.0, 2.0], blocked=[(3.0, 5.0)])
    assert w == [0.0, 5.0]
    assert CL.assign_windows(10.0, [2.0, 2.0]) == [0.0, 2.0]  # unchanged without blocks

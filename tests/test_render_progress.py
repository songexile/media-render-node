"""Live render progress: the JSON file (progress.py), --quiet / --progress-file on variants / render / make,
and the clips picker's GET /api/progress + /out/*.mp4 serving. Offline (server on 127.0.0.1:0)."""

import http.client
import json
import os
import shutil
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from music_slideshow import clips_harvest as HV
from music_slideshow import clips_picker as PK
from music_slideshow import progress as PG
from music_slideshow.cli import build_parser, main
from music_slideshow.library.index import Library

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not available")
SECRET = b"TOP-SECRET-DO-NOT-LEAK"
FIELDS = {
    "job_id",
    "command",
    "song",
    "variant",
    "of",
    "variant_id",
    "stage",
    "percent",
    "eta_seconds",
    "started_at",
    "updated_at",
    "done",
    "error",
    "file",
    "variants",
}


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


# ------------------------------------------------------------------------------------ progress.py


def test_progress_file_fields_and_frame_updates(tmp_path):
    path = tmp_path / "progress" / "current.json"
    clk = Clock()
    tr = PG.RenderProgress(path, "variants", quiet=True, clock=clk)
    assert not path.exists()  # nothing written before start()
    tr.start("audio/song.mp3")
    d = json.loads(path.read_text())
    assert FIELDS <= set(d) and d["stage"] == "analysing" and d["done"] is False
    assert d["command"] == "variants" and d["song"] == "audio/song.mp3" and d["job_id"].endswith("-variants")
    assert d["started_at"].endswith("Z") and d["error"] is None
    tr.plan(["v01", "v02"], ["out/s/variants/v01.mp4", "out/s/variants/v02.mp4"])
    tr.variant_event("start", 1, "out/s/variants/v01.mp4")
    d = json.loads(path.read_text())
    assert (d["stage"], d["variant"], d["of"], d["variant_id"]) == ("rendering", 1, 2, "v01")
    assert d["file"] == "out/s/variants/v01.mp4" and d["percent"] == 0

    clk.t += 1.0
    tr.frame(60, 100)  # callback from render_plan: 60 % of variant 1 = 30 % of the job
    d = json.loads(path.read_text())
    assert d["variant_percent"] == 60 and d["percent"] == 30 and d["variants"][0]["percent"] == 60
    assert d["eta_seconds"] == round(1.0 * 70 / 30)

    clk.t += 0.01  # throttled: within min_interval nothing is rewritten
    tr.frame(90, 100)
    assert json.loads(path.read_text())["variant_percent"] == 60
    clk.t += 1.0
    tr.frame(90, 100)
    assert json.loads(path.read_text())["variant_percent"] == 90

    tr.variant_event("done", 1, "out/s/variants/v01.mp4")
    d = json.loads(path.read_text())
    assert d["variants"][0] == {"id": "v01", "percent": 100, "done": True, "file": "out/s/variants/v01.mp4"}
    assert d["percent"] == 50
    tr.variant_event("start", 2, "out/s/variants/v02.mp4")
    tr.frame(15, 100)
    tr.variant_event("done", 2, "out/s/variants/v02.mp4")
    tr.finish()
    d = json.loads(path.read_text())
    assert d["done"] is True and d["stage"] == "done" and d["percent"] == 100 and d["error"] is None
    assert all(v["done"] and v["percent"] == 100 for v in d["variants"])
    assert sorted(p.name for p in path.parent.iterdir()) == ["current.json"]  # no temp files left


def test_atomic_write_keeps_the_old_file_on_failure(tmp_path, monkeypatch):
    path = tmp_path / "current.json"
    PG.atomic_write_json(path, {"a": 1})

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        PG.atomic_write_json(path, {"a": 2})
    assert json.loads(path.read_text()) == {"a": 1}
    assert [p.name for p in tmp_path.iterdir()] == ["current.json"]
    # the tracker never raises into the render: one warning, the job goes on
    tr = PG.RenderProgress(path, "render", quiet=True)
    tr.start("x.wav")
    tr.frame(1, 2)


def test_crash_writes_error_and_done(tmp_path):
    path = tmp_path / "current.json"
    with pytest.raises(RuntimeError):
        with PG.RenderProgress(path, "render", quiet=True) as tr:
            tr.start("x.wav")
            tr.variant_event("start", 1, "out/a.mp4")
            raise RuntimeError("ffmpeg failed: boom")
    d = json.loads(path.read_text())
    assert d["done"] is True and d["stage"] == "error" and "ffmpeg failed: boom" in d["error"]
    # an error before start() (bad input) leaves the previous job untouched
    with pytest.raises(ValueError):
        with PG.RenderProgress(path, "variants", quiet=True):
            raise ValueError("bad")
    assert json.loads(path.read_text())["job_id"] == d["job_id"]


def test_read_progress_stale_flag(tmp_path):
    path = tmp_path / "current.json"
    assert PG.read_progress(path) is None
    path.write_text("{not json")
    assert PG.read_progress(path) is None
    tr = PG.RenderProgress(path, "variants", quiet=True)
    tr.start("x.wav")
    assert PG.read_progress(path)["stale"] is False
    assert PG.read_progress(path, now=time.time() + 60)["stale"] is True
    tr.finish()
    assert PG.read_progress(path, now=time.time() + 600)["stale"] is False  # finished jobs never go stale


def test_terminal_bar_on_stderr_and_quiet(tmp_path, capsys):
    tr = PG.RenderProgress(tmp_path / "p.json", "variants")
    tr.start("x.wav")
    tr.plan(["v01", "v02"])
    tr.variant_event("start", 1)
    tr.frame(50, 100)
    tr.finish()
    cap = capsys.readouterr()
    assert cap.out == "" and "v01 (1/2)" in cap.err
    q = PG.RenderProgress(tmp_path / "q.json", "variants", quiet=True)
    q.start("x.wav")
    q.variant_event("start", 1)
    q.frame(50, 100)
    q.finish()
    cap = capsys.readouterr()
    assert cap.out == "" and cap.err == ""
    assert json.loads((tmp_path / "q.json").read_text())["done"] is True


# ------------------------------------------------------------------------------------ CLI


@pytest.mark.parametrize(
    "argv",
    [["variants", "--song", "x.wav"], ["render", "p.yaml"], ["make", "p.yaml"]],
)
def test_quiet_and_progress_file_flags_parse(argv):
    a = build_parser().parse_args([*argv, "--quiet", "--progress-file", "pf.json"])
    assert a.quiet is True and a.progress_file == "pf.json"
    a = build_parser().parse_args(argv)
    assert a.quiet is False and a.progress_file is None


@pytest.fixture()
def box(tmp_path, click_wav, monkeypatch):
    """cwd = tmp: a click song and a library with 4 night_city images."""
    monkeypatch.chdir(tmp_path)
    shutil.copy(click_wav, tmp_path / "song.wav")
    lib = Library(tmp_path / "library")
    rng = np.random.default_rng(0)
    for k in range(4):
        src = tmp_path / f"n{k}.jpg"
        Image.fromarray((rng.random((90, 120, 3)) * 255).astype(np.uint8)).save(src)
        lib.add_image(src, f"night_city_{k}", ["night_city"], 0.5, {"query": "q"})
    lib.save()
    return tmp_path


TINY = ["variants", "--song", "song.wav", "--duration", "3", "--preview", "--min-shots", "3"]
TINY += ["--themes", "night_city", "--count", "1"]


def test_dry_run_never_touches_the_progress_file(box, capsys):
    pf = box / "out" / "progress" / "current.json"
    code = main(["--json", *TINY, "--dry-run", "--quiet"])
    cap = capsys.readouterr()
    assert code == 0 and json.loads(cap.out)["ok"]
    assert not pf.exists()


@needs_ffmpeg
def test_tiny_variants_render_ends_done_100(box, capsys):
    code = main(["--json", *TINY, "--quiet"])
    cap = capsys.readouterr()
    out = json.loads(cap.out)  # stdout is still exactly one JSON object
    assert code == 0 and out["count"] == 1
    assert "%|" not in cap.err and "v01 (1/1)" not in cap.err  # --quiet: no tqdm bar anywhere
    d = json.loads((box / "out" / "progress" / "current.json").read_text())
    assert d["done"] is True and d["percent"] == 100 and d["stage"] == "done" and d["error"] is None
    assert d["command"] == "variants" and d["song"] == "song.wav" and d["of"] == 1
    assert d["variants"] == [
        {"id": "v01", "percent": 100, "done": True, "file": str(Path("out/song/variants/v01.mp4"))}
    ]
    assert d["manifest"].endswith("manifest.json")
    # custom path + the bar on stderr when not quiet
    code = main(["--json", *TINY, "--progress-file", "pf/p.json"])
    cap = capsys.readouterr()
    assert code == 0 and json.loads(cap.out)["ok"] and "v01 (1/1)" in cap.err
    assert json.loads((box / "pf" / "p.json").read_text())["done"] is True


def test_missing_song_does_not_start_a_job(box, capsys):
    code = main(["--json", "variants", "--song", "nope.wav", "--quiet"])
    capsys.readouterr()
    assert code == 2 and not (box / "out" / "progress").exists()


# ------------------------------------------------------------------------------------ picker


@pytest.fixture()
def picker(tmp_path):
    """out/dump harvest (1 moment) + a finished render out/song/variants/v01.mp4 + secrets outside out/."""
    out = tmp_path / "out"
    root = out / "dump"
    (root / "moments").mkdir(parents=True)
    mf = root / "moments" / "m1.mp4"
    mf.write_bytes(b"moment")
    side = root / "moments.json"
    side.write_text(
        json.dumps(
            {
                "kind": HV.KIND,
                "moments": [{"n": 1, "page": 1, "source": "a.mp4", "moment_file": str(mf), "thumb": None}],
            }
        )
    )
    vdir = out / "song" / "variants"
    vdir.mkdir(parents=True)
    (vdir / "v01.mp4").write_bytes(bytes(range(256)) * 4)  # 1024 bytes
    (vdir / "manifest.json").write_text('{"x": 1}')
    (out / ".cache").mkdir()
    (out / ".cache" / "hidden.mp4").write_bytes(SECRET)
    (out / "notes.txt").write_bytes(SECRET)
    (tmp_path / "secret.mp4").write_bytes(SECRET)
    (tmp_path / ".env").write_bytes(SECRET)
    (out / "evil.mp4").symlink_to(tmp_path / "secret.mp4")
    state = PK.PickerState(side, tmp_path / "clips", log=lambda s: None, out_root=out)
    srv = PK.make_server(state, "127.0.0.1", 0)
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t.start()
    try:
        yield srv.server_address[1], state, tmp_path
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(5)


def req(port, method, path, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request(method, path, headers=headers or {})
    r = c.getresponse()
    out = r.status, dict(r.getheaders()), r.read()
    c.close()
    return out


def test_api_progress_idle_when_missing(picker):
    port, state, tmp = picker
    assert state.progress_path == (tmp / "out" / "progress" / "current.json").resolve()
    st, hd, body = req(port, "GET", "/api/progress")
    d = json.loads(body)
    assert st == 200 and hd["Cache-Control"] == "no-store"
    assert d == {"ok": True, "idle": True, "job": None, "message": "No render running."}
    st, _, body = req(port, "GET", "/")
    assert st == 200 and b"data-renders-panel" in body and b"/api/progress" in body


def test_api_progress_returns_the_job_with_urls(picker, monkeypatch):
    port, state, tmp = picker
    monkeypatch.chdir(tmp)  # progress files carry paths relative to the repo root
    tr = PG.RenderProgress(state.progress_path, "variants", quiet=True, min_interval=0)
    tr.start("audio/song.mp3")
    tr.plan(["v01", "v02"], ["out/song/variants/v01.mp4", "out/song/variants/v02.mp4"])
    tr.variant_event("start", 1, "out/song/variants/v01.mp4")
    tr.variant_event("done", 1, "out/song/variants/v01.mp4")
    tr.variant_event("start", 2, "out/song/variants/v02.mp4")
    tr.frame(30, 100)
    st, _, body = req(port, "GET", "/api/progress")
    d = json.loads(body)
    assert st == 200 and d["idle"] is False and d["job"]["stage"] == "rendering"
    job = d["job"]
    assert job["variant"] == 2 and job["of"] == 2 and job["percent"] == 65 and job["stale"] is False
    assert job["variants"][0]["url"] == "/out/song/variants/v01.mp4"
    assert job["variants"][1]["url"] is None  # still encoding: no link yet
    st, hd, body = req(port, "GET", job["variants"][0]["url"])
    assert st == 200 and hd["Content-Type"] == "video/mp4" and len(body) == 1024
    assert hd["Cache-Control"] == "no-store"
    st, hd, body = req(port, "GET", "/out/song/variants/v01.mp4", {"Range": "bytes=0-9"})
    assert st == 206 and body == bytes(range(10)) and hd["Content-Range"] == "bytes 0-9/1024"
    assert req(port, "HEAD", "/out/song/variants/v01.mp4")[1]["Content-Length"] == "1024"
    tr.finish()
    d = json.loads(req(port, "GET", "/api/progress")[2])
    assert d["idle"] is True and d["job"]["done"] is True
    # a file outside out/ in the JSON never gets a URL
    assert state.file_url(str(tmp / "secret.mp4")) is None
    assert state.file_url("out/../secret.mp4") is None
    assert state.file_url("out/evil.mp4") is None
    assert state.file_url(None) is None
    # harvest moments still use their own URL; the harvest allow-list still works
    assert state.file_url("out/dump/moments/m1.mp4") == "/out/dump/moments/m1.mp4"
    assert req(port, "GET", "/moments/m1.mp4")[0] == 200


@pytest.mark.parametrize(
    "path",
    [
        "/out/../secret.mp4",
        "/out/..%2fsecret.mp4",
        "/out/%2e%2e/secret.mp4",
        "/out/song/../../secret.mp4",
        "/out/song/variants/..%2f..%2f..%2fsecret.mp4",
        "/out//etc/passwd",
        "/out/%2fetc%2fpasswd",
        "/out/evil.mp4",  # symlink out of out/
        "/out/.cache/hidden.mp4",  # dot folders are never served
        "/out/notes.txt",  # inside out/ but not an mp4
        "/out/song/variants/manifest.json",
        "/out/song/variants/v01.mp4%00.jpg",
        "/out/..%5csecret.mp4",
        "/out/../.env",
        "/out/",
        "/.env",
        "/secret.mp4",
    ],
)
def test_out_traversal_is_refused(picker, path):
    port, _, _ = picker
    st, _, body = req(port, "GET", path)
    assert st in (400, 404)
    assert SECRET not in body and b"root:" not in body and b'{"x": 1}' not in body


def test_progress_is_read_only(picker):
    port, _, _ = picker
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("POST", "/api/progress", body=b"{}", headers={"Content-Type": "application/json"})
    r = c.getresponse()
    assert r.status == 404
    c.close()

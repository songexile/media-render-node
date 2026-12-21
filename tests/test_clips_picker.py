"""clips picker: the LAN page for harvest moments. Offline: a fake harvest dir, a server on 127.0.0.1:0."""

import http.client
import json
import threading

import pytest

from music_slideshow import clips_harvest as HV
from music_slideshow import clips_picker as PK
from music_slideshow.cli import _needs_clip_lock, build_parser, main

SECRET = b"TOP-SECRET-DO-NOT-LEAK"


@pytest.fixture()
def harvest(tmp_path):
    """out/dump with 3 moments (bytes only: the server never decodes), thumbs, a sheet and junk files."""
    root = tmp_path / "out" / "dump"
    (root / "moments").mkdir(parents=True)
    (root / "thumbs").mkdir()
    moments = []
    for n in (1, 2, 3):
        mf = root / "moments" / f"m{n}.mp4"
        mf.write_bytes(bytes(range(256)) * 4 + bytes([n]))  # 1025 bytes
        th = root / "thumbs" / f"m{n}.jpg"
        th.write_bytes(b"\xff\xd8thumb" + bytes([n]))
        moments.append(
            {
                "source": "a.mp4" if n < 3 else "b.mp4",
                "start": 1.0 * n,
                "end": 1.0 * n + 2,
                "duration": 2.0,
                "width": 160,
                "height": 120,
                "moment_file": str(mf),
                "thumb": str(th),
                "short": False,
                "n": n,
                "page": 1,
            }
        )
    side = root / "moments.json"
    side.write_text(json.dumps({"kind": HV.KIND, "moments": moments}))
    (root / "sheet_01.jpg").write_bytes(b"\xff\xd8sheet")
    (root / "harvest.log").write_text("log stays private")
    (tmp_path / "secret.txt").write_bytes(SECRET)
    (root / "moments" / "evil.mp4").symlink_to(tmp_path / "secret.txt")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "picks_log.md").write_text("# picks\n")
    return tmp_path, side


@pytest.fixture()
def server(harvest):
    tmp, side = harvest
    state = PK.PickerState(side, tmp / "clips", picks_log=tmp / "docs" / "picks_log.md", log=lambda s: None)
    srv = PK.make_server(state, "127.0.0.1", 0)
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t.start()
    try:
        yield srv.server_address[1], state, tmp
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(5)


def req(port, method, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    h = dict(headers or {})
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        h.setdefault("Content-Type", "application/json")
    c.request(method, path, body=data, headers=h)
    r = c.getresponse()
    out = r.status, dict(r.getheaders()), r.read()
    c.close()
    return out


def test_page_and_moments_payload(server):
    port, state, _ = server
    st, hd, body = req(port, "GET", "/")
    assert st == 200 and hd["Content-Type"].startswith("text/html")
    assert b"Clips picker" in body and b"data-picker-grid" in body
    assert b'preload = "none"' in body and b'loading = "lazy"' in body
    st, _, body = req(port, "GET", "/api/moments")
    d = json.loads(body)
    assert st == 200 and d["total"] == 3 and [m["n"] for m in d["moments"]] == [1, 2, 3]
    assert d["moments"][0]["video"] == "/moments/m1.mp4" and d["moments"][0]["thumb"] == "/thumbs/m1.jpg"
    assert d["sources"] == [{"source": "a.mp4", "count": 2}, {"source": "b.mp4", "count": 1}]
    assert d["picks"]["kept"] == []
    (state.root / "thumbs" / "m3.jpg").unlink()  # a harvest thumb that was never written
    assert json.loads(req(port, "GET", "/api/moments")[2])["moments"][2]["thumb"] is None


def test_harvest_files_are_served(server):
    port, _, tmp = server
    st, hd, body = req(port, "GET", "/thumbs/m2.jpg")
    assert st == 200 and hd["Content-Type"] == "image/jpeg" and body.endswith(b"\x02")
    st, hd, body = req(port, "GET", "/moments/m1.mp4")
    assert st == 200 and hd["Content-Type"] == "video/mp4" and hd["Accept-Ranges"] == "bytes"
    assert len(body) == 1025
    assert req(port, "GET", "/sheet_01.jpg")[0] == 200
    assert req(port, "HEAD", "/moments/m1.mp4")[1]["Content-Length"] == "1025"


@pytest.mark.parametrize(
    "path",
    [
        "/moments/../../secret.txt",
        "/moments/..%2f..%2fsecret.txt",
        "/moments/%2e%2e/%2e%2e/secret.txt",
        "/thumbs/..%5c..%5csecret.txt",
        "/../../../etc/passwd",
        "//etc/passwd",
        "/etc/passwd",
        "/%2fetc%2fpasswd",
        "/moments//etc/passwd",
        "/moments/evil.mp4",  # symlink that escapes the harvest dir
        "/harvest.log",  # inside the dir but not allow-listed
        "/moments/m1.mp4%00.jpg",
        "/.env",
    ],
)
def test_traversal_is_refused(server, path):
    port, _, _ = server
    st, _, body = req(port, "GET", path)
    assert st in (400, 404)
    assert SECRET not in body and b"root:" not in body and b"log stays private" not in body


def test_range_request_gives_206(server):
    port, _, _ = server
    st, hd, body = req(port, "GET", "/moments/m1.mp4", headers={"Range": "bytes=0-10"})
    assert st == 206 and len(body) == 11 and body == bytes(range(11))
    assert hd["Content-Range"] == "bytes 0-10/1025" and hd["Accept-Ranges"] == "bytes"
    st, hd, body = req(port, "GET", "/moments/m1.mp4", headers={"Range": "bytes=1020-"})
    assert st == 206 and len(body) == 5 and hd["Content-Range"] == "bytes 1020-1024/1025"
    st, hd, body = req(port, "GET", "/moments/m1.mp4", headers={"Range": "bytes=-3"})
    assert st == 206 and body == bytes([254, 255, 1])
    st, hd, _ = req(port, "GET", "/moments/m1.mp4", headers={"Range": "bytes=5000-"})
    assert st == 416 and hd["Content-Range"] == "bytes */1025"


def test_picks_api_persists_and_validates(server):
    port, state, _ = server
    st, _, body = req(port, "PUT", "/api/picks", {"kept": [3, 1]})
    assert st == 200 and json.loads(body)["kept"] == [1, 3]
    saved = json.loads(state.picks_path.read_text())
    assert saved["kept"] == [1, 3] and saved["updated"].endswith("Z")
    assert state.picks_path == state.root / "picks.json"
    st, _, body = req(port, "POST", "/api/picks", {"add": [2], "remove": [1]})
    assert st == 200 and json.loads(body)["kept"] == [2, 3]
    assert json.loads(req(port, "GET", "/api/picks")[2])["kept"] == [2, 3]

    before = state.picks_path.read_bytes()
    for bad in ({"kept": [2, 99]}, {"add": [0]}, {"kept": ["2"]}, {"kept": [True]}, {}):
        st, _, body = req(port, "PUT", "/api/picks", bad)
        assert st == 400, bad
    assert json.loads(body)["ok"] is False
    st, _, body = req(port, "PUT", "/api/picks", {"kept": [2, 99]})
    assert b"99" in body
    assert state.picks_path.read_bytes() == before  # unknown numbers: nothing written
    # not JSON / cross-site: refused, nothing written
    assert req(port, "POST", "/api/picks", headers={"Content-Type": "text/plain"})[0] == 415
    st, _, _ = req(port, "POST", "/api/picks", {"add": [1]}, headers={"Origin": "http://evil.example"})
    assert st == 403 and state.picks_path.read_bytes() == before
    assert not list(state.root.glob(".picks.json.*"))  # no temp files left


def test_save_dry_run_then_real_copy(server, monkeypatch):
    port, state, tmp = server
    calls = []
    real = HV.keep_moments

    def spy(*a, **k):
        calls.append((a, k))
        return real(*a, **k)

    monkeypatch.setattr(HV, "keep_moments", spy)
    clips = tmp / "clips"
    req(port, "PUT", "/api/picks", {"kept": [1, 3]})

    st, _, body = req(port, "POST", "/api/save", {"dry_run": True})
    d = json.loads(body)
    assert st == 200 and d["dry_run"] and d["kept_numbers"] == [1, 3]
    assert d["copied"] == ["m1.mp4", "m3.mp4"] and not clips.exists()
    a, _ = calls[-1]
    assert a[2] == "1 3" and a[3] is None and a[5] is True  # keep grammar, no drop, dry_run
    assert "Clips harvest keep" not in (tmp / "docs" / "picks_log.md").read_text()

    st, _, body = req(port, "POST", "/api/save", {"dry_run": False})
    d = json.loads(body)
    assert st == 200 and not d["dry_run"] and d["scanned"] is False and "library clips scan" in d["note"]
    assert sorted(p.name for p in clips.iterdir()) == ["m1.mp4", "m3.mp4"]
    assert (clips / "m1.mp4").read_bytes() == (state.root / "moments" / "m1.mp4").read_bytes()
    log = (tmp / "docs" / "picks_log.md").read_text()
    assert "Clips harvest keep" in log and "#1 a.mp4" in log and "#3 b.mp4" in log
    assert (state.root / "keeps.json").is_file()
    d = json.loads(req(port, "POST", "/api/save", {"dry_run": False})[2])
    assert d["copied"] == [] and d["already"] == ["m1.mp4", "m3.mp4"]


def test_empty_keep_list_copies_nothing(server):
    port, state, tmp = server
    req(port, "PUT", "/api/picks", {"kept": []})
    for dry in (True, False):
        st, _, body = req(port, "POST", "/api/save", {"dry_run": dry})
        assert st == 400 and json.loads(body)["error"]["code"] == "empty"
    assert not (tmp / "clips").exists()
    assert not (state.root / "keeps.json").exists()


def test_missing_moment_file_is_an_error_nothing_copied(server):
    port, state, tmp = server
    (state.root / "moments" / "m2.mp4").unlink()
    req(port, "PUT", "/api/picks", {"kept": [1, 2]})
    st, _, body = req(port, "POST", "/api/save", {"dry_run": False})
    assert st == 500 and json.loads(body)["error"]["code"] == "missing_moment"
    assert not (tmp / "clips").exists()


def test_cli_picker_wiring(harvest, monkeypatch, capsys):
    tmp, side = harvest
    monkeypatch.chdir(tmp)
    seen = {}

    def fake_run(state, host, port, token=""):
        seen.update(state=state, host=host, port=port, token=token)

    monkeypatch.setattr(PK, "run_server", fake_run)
    assert main(["clips", "picker", "--host", "0.0.0.0", "--port", "8799"]) == 0
    assert seen["host"] == "0.0.0.0" and seen["port"] == 8799
    assert seen["state"].side.resolve() == side.resolve()
    assert seen["state"].clips_dir == tmp / "media" / "clips"
    args = build_parser().parse_args(["clips", "picker"])
    assert (args.host, args.port) == ("127.0.0.1", 8765)
    assert not _needs_clip_lock(args)  # the server never holds the CLIP lock
    assert main(["clips", "picker", "--sheet", "nope"]) == 2

"""Infra additions: picker health/auth, systemd units, cleanup and backup scripts."""

from __future__ import annotations

import http.client
import json
import threading
from pathlib import Path

from music_slideshow import clips_harvest as HV
from music_slideshow import clips_picker as PK

REPO = Path(__file__).resolve().parents[1]


def _harvest(tmp_path: Path) -> Path:
    moments = tmp_path / "moments"
    moments.mkdir()
    (moments / "m1.mp4").write_bytes(b"fake")
    side = tmp_path / "moments.json"
    side.write_text(
        json.dumps(
            {
                "kind": HV.KIND,
                "moments": [
                    {
                        "n": 1,
                        "moment_file": str(moments / "m1.mp4"),
                        "source": "a.mp4",
                        "start": 0,
                        "end": 1,
                        "duration": 1,
                        "width": 160,
                        "height": 120,
                        "thumb": "",
                        "short": False,
                        "page": 1,
                    }
                ],
            }
        )
    )
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "picks_log.md").write_text("# picks\n")
    return side


def _serve(state, token=""):
    srv = PK.make_server(state, "127.0.0.1", 0, token=token)
    thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    return srv, thread


def _get(port, path, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.request("GET", path, headers=headers or {})
    resp = conn.getresponse()
    body = resp.read()
    conn.close()
    return resp.status, body


def test_healthz_and_optional_bearer_token(tmp_path):
    side = _harvest(tmp_path)
    state = PK.PickerState(side, tmp_path / "clips", picks_log=tmp_path / "docs" / "picks_log.md")
    srv, thread = _serve(state, token="secret-token")
    try:
        port = srv.server_address[1]
        status, body = _get(port, "/healthz")
        assert status == 200 and json.loads(body)["ok"] is True
        status, _ = _get(port, "/api/picks")
        assert status == 401
        status, body = _get(port, "/api/picks", {"Authorization": "Bearer secret-token"})
        assert status == 200 and json.loads(body)["ok"] is True
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(5)


def test_systemd_units_cap_memory_and_cpu():
    picker = (REPO / "systemd" / "music-slideshow-picker.service").read_text()
    queue = (REPO / "systemd" / "music-slideshow-queue.service").read_text()
    assert "MemoryMax=512M" in picker and "CPUQuota=100%" in picker
    assert "MemoryMax=3G" in queue and "CPUQuota=350%" in queue
    assert (REPO / "systemd" / "music-slideshow-watchdog.timer").is_file()
    assert (REPO / "systemd" / "logrotate-music-slideshow").is_file()
    assert (REPO / "systemd" / "journald-music-slideshow.conf").is_file()


def test_cleanup_and_backup_scripts_exist():
    cleanup = (REPO / "scripts" / "cleanup_out.sh").read_text()
    backup = (REPO / "scripts" / "backup_export.sh").read_text()
    assert "MS_OUT_KEEP_DAYS" in cleanup and "--dry-run" in cleanup
    assert "export-data" in backup and "MS_BACKUP_KEEP" in backup

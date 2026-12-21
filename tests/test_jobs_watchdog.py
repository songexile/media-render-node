"""MC-27 part 0: job queue + auto-resume watchdog (fakes only: no claude / tmux / Telegram / crontab)."""

from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
from pathlib import Path

import pytest

from music_slideshow import jobs as J
from music_slideshow.cli import main

REPO = Path(__file__).resolve().parents[1]
UTC = dt.UTC
NOW = dt.datetime(2026, 12, 5, 14, 0, tzinfo=UTC)  # = Sun 6 Dec 03:00 NZDT


# ------------------------------------------------------------------ reset parser


@pytest.mark.parametrize(
    "line,expect",
    [
        ("You've hit your 5-hour limit · resets 5:30pm (UTC)", dt.datetime(2026, 12, 5, 17, 30, tzinfo=UTC)),
        # 1pm UTC already passed at 14:00 -> tomorrow
        ("You've hit your limit · resets 1pm (UTC)", dt.datetime(2026, 12, 6, 13, 0, tzinfo=UTC)),
        # 3am NZ (NZDT, UTC+13) = 14:00 UTC the day before; now is exactly 3am NZ -> next day
        (
            "You've hit your limit · resets 3am (Pacific/Auckland)",
            dt.datetime(2026, 12, 6, 14, 0, tzinfo=UTC),
        ),
        ("usage limit reached · resets 4am (Pacific/Auckland)", dt.datetime(2026, 12, 5, 15, 0, tzinfo=UTC)),
        ("Claude usage limit reached|1765000000", dt.datetime.fromtimestamp(1765000000, UTC)),
        ("hit your limit, resets 12am (UTC)", dt.datetime(2026, 12, 6, 0, 0, tzinfo=UTC)),
        ("hit your limit, resets 12pm (UTC)", dt.datetime(2026, 12, 6, 12, 0, tzinfo=UTC)),
        (
            "hit your weekly limit · resets Dec 7, 3pm (Europe/Berlin)",
            dt.datetime(2026, 12, 7, 14, 0, tzinfo=UTC),
        ),
        ("usage limit · resets 18:45", dt.datetime(2026, 12, 5, 18, 45, tzinfo=UTC)),
    ],
)
def test_parse_reset_formats(line, expect):
    assert J.limit_line("x\n" + line + "\n") == line
    got, ok = J.parse_reset(line, NOW)
    assert ok and got == expect


def test_parse_reset_fallback_and_bad_tz():
    got, ok = J.parse_reset("You've hit your usage limit, try later", NOW)
    assert not ok and got == NOW + dt.timedelta(minutes=60)
    got, ok = J.parse_reset("limit reached · resets 6pm (Mars/Olympus)", NOW)
    assert ok and got == dt.datetime(2026, 12, 5, 18, 0, tzinfo=UTC)  # unknown tz -> UTC
    assert J.limit_line("all good\nwrote DONE.txt\n") is None


# ------------------------------------------------------------------ fixtures


class FakeProbes(J.Probes):
    def __init__(self, pids=(), tmux=(), sessions=()):
        super().__init__(
            pid_alive=lambda p: p in set(pids),
            tmux_alive=lambda n: n in set(tmux),
            claude_alive=lambda s: s in set(sessions),
        )


def _setup(tmp_path, **extra):
    (tmp_path / "PROMPT.md").write_text("do the thing")
    store = J.Store(tmp_path)
    job = store.add("j1", "PROMPT.md", "DONE.txt", "sess-1", now=NOW, **extra)
    launched: list[tuple[str, str]] = []
    notes: list[str] = []
    wd = J.Watchdog(
        store, FakeProbes(), lambda n, line: launched.append((n, line)), notes.append, log=lambda m: None
    )
    return store, job, wd, launched, notes


def test_fresh_job_starts_then_alive_means_no_action(tmp_path):
    store, job, wd, launched, notes = _setup(tmp_path)
    res = wd.tick(NOW)
    assert res[0]["action"] == "started" and len(launched) == 1
    name, line = launched[0]
    assert name == "job-j1" and "--session-id sess-1" in line and "--resume" not in line
    assert "--dangerously-skip-permissions" in line and "--max-turns 200" in line and "PATH=" in line
    j = store.get("j1")
    assert j.status == "running" and j.attempts == 1 and j.started and j.last_log.endswith("run_1.log")
    wd.probes = FakeProbes(tmux=["job-j1"])
    res = wd.tick(NOW + dt.timedelta(minutes=15))
    assert res[0]["action"] == "alive" and len(launched) == 1 and notes == []


def test_runner_alive_blocks_resume(tmp_path):
    """The bootstrap runner (pid file / tmux mc27b) owns the job while it lives: never a double resume."""
    store, job, wd, launched, notes = _setup(
        tmp_path, runner_pid_file="runner.pid", tmux_session="mc27b", log_glob="claude_run_*.txt",
        started=True,
        status="running",
    )  # fmt: skip
    (tmp_path / "runner.pid").write_text("4242\n")
    (tmp_path / "claude_run_1.txt").write_text("You've hit your 5-hour limit · resets 5:30pm (UTC)\n")
    wd.probes = FakeProbes(pids=[4242])
    assert wd.tick(NOW)[0]["action"] == "alive"
    wd.probes = FakeProbes(tmux=["mc27b"])
    assert wd.tick(NOW)[0]["action"] == "alive"
    wd.probes = FakeProbes(sessions=["sess-1"])
    assert wd.tick(NOW)[0]["action"] == "alive"
    assert launched == [] and notes == []


def test_limit_pause_resume_done_cycle(tmp_path):
    store, job, wd, launched, notes = _setup(
        tmp_path, log_glob="claude_run_*.txt", started=True, status="running"
    )
    (tmp_path / "claude_run_1.txt").write_text(
        "working...\nYou've hit your 5-hour limit · resets 5:30pm (UTC)\n"
    )
    res = wd.tick(NOW)
    j = store.get("j1")
    assert res[0]["action"] == "paused_limit" and j.status == "paused_limit"
    assert j.resume_at == "2026-12-05T17:32:00Z"  # reset + 2 min slack
    assert len(notes) == 1 and "paused" in notes[0] and "NZ" in notes[0]
    wd.tick(NOW + dt.timedelta(minutes=15))  # still waiting: no 2nd notice, no launch
    assert len(notes) == 1 and launched == [] and store.get("j1").status == "paused_limit"
    res = wd.tick(dt.datetime(2026, 12, 5, 17, 45, tzinfo=UTC))
    assert res[0]["action"] == "resumed"
    name, line = launched[0]
    assert "--resume sess-1" in line and "Continue job j1" in line
    assert any("resumed" in n for n in notes)
    (tmp_path / "DONE.txt").write_text("ok")
    res = wd.tick(dt.datetime(2026, 12, 5, 18, 0, tzinfo=UTC))
    assert res[0]["action"] == "done" and store.get("j1").status == "done"
    assert any("finished" in n for n in notes)
    n = len(notes)
    assert wd.tick(dt.datetime(2026, 12, 5, 18, 15, tzinfo=UTC)) == [] and len(notes) == n  # done = inactive


def test_crash_retry_with_backoff_then_failed_at_cap(tmp_path):
    store, job, wd, launched, notes = _setup(tmp_path, max_attempts=3)
    t = NOW
    assert wd.tick(t)[0]["action"] == "started"
    for _ in range(2):
        t += dt.timedelta(minutes=15)
        (tmp_path / store.get("j1").last_log).write_text("crashed: segfault\n")
        assert wd.tick(t)[0]["action"] == "retry_wait"
        j = store.get("j1")
        assert j.status == "queued" and J.parse_iso(j.resume_at) > t
        t = J.parse_iso(j.resume_at) + dt.timedelta(seconds=1)
        assert wd.tick(t)[0]["action"] == "resumed"
    assert store.get("j1").attempts == 3 and len(launched) == 3
    (tmp_path / store.get("j1").last_log).write_text("crashed again\n")
    assert wd.tick(t + dt.timedelta(minutes=15))[0]["action"] == "failed"
    assert store.get("j1").status == "failed" and any("failed" in n for n in notes)
    assert wd.tick(t + dt.timedelta(hours=1)) == []  # failed = inactive, nothing more


def test_stopped_job_is_left_alone(tmp_path):
    store, job, wd, launched, notes = _setup(tmp_path)
    j = store.get("j1")
    j.status = "stopped"
    store.save(j)
    assert wd.tick(NOW) == [] and launched == []


def test_lock_prevents_overlap(tmp_path):
    d = tmp_path / "jobs"
    with J.watchdog_lock(d):
        with pytest.raises(J.Busy):
            with J.watchdog_lock(d):
                pass
    with J.watchdog_lock(d):  # released again
        pass


def test_launch_failure_is_retried(tmp_path):
    store, job, wd, launched, notes = _setup(tmp_path)

    def boom(name, line):
        raise OSError("no tmux")

    wd.launch = boom
    assert wd.tick(NOW)[0]["action"] == "launch_failed"
    assert store.get("j1").status == "queued" and store.get("j1").resume_at


def test_notifier_failure_never_stops_the_watchdog(tmp_path):
    store, job, wd, launched, notes = _setup(tmp_path, started=True, status="running", log_glob="l*.txt")
    (tmp_path / "l1.txt").write_text("usage limit reached|1765000000\n")

    def bad(text):
        raise RuntimeError("telegram down")

    wd.notify = bad
    assert wd.tick(NOW)[0]["action"] == "paused_limit"


# ------------------------------------------------------------------ CLI


def test_cli_add_list_stop_resume_and_watchdog_no_launch(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "P.md").write_text("prompt")
    assert main(["jobs", "add", "--id", "x1", "--prompt", "P.md", "--done-marker", "D.txt", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["job"]["status"] == "queued" and out["job"]["session_id"]
    assert main(["jobs", "add", "--id", "x1", "--prompt", "P.md", "--done-marker", "D.txt"]) == 2
    capsys.readouterr()
    assert main(["jobs", "watchdog", "--no-launch", "--dry-run-telegram", "--json"]) == 0
    res = json.loads(capsys.readouterr().out)["results"]
    assert res[0]["id"] == "x1" and res[0]["status"] == "running"
    assert "(no-launch) would start tmux job-x1" in (tmp_path / "out/jobs/watchdog.log").read_text()
    assert main(["jobs", "stop", "x1"]) == 0
    assert main(["jobs", "list", "--json"]) == 0
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["jobs"][0]["status"] == "stopped"
    assert main(["jobs", "resume", "x1", "--reset-attempts"]) == 0
    assert main(["jobs", "status", "x1", "--json"]) == 0
    j = json.loads(capsys.readouterr().out.splitlines()[-1])["job"]
    assert j["status"] == "paused_limit" and j["attempts"] == 0


# ------------------------------------------------------------------ cron installer (fake crontab)


@pytest.fixture()
def fake_crontab(tmp_path):
    store = tmp_path / "crontab.txt"
    exe = tmp_path / "fakecrontab"
    exe.write_text(
        "#!/usr/bin/env bash\n"
        f'F="{store}"\n'
        'if [ "$1" = "-l" ]; then\n'
        '  [ -f "$F" ] || { echo "no crontab" >&2; exit 1; }; cat "$F"; exit 0\n'
        "fi\n"
        'if [ "$1" = "-" ]; then cat > "$F"; exit 0; fi\n'
        "exit 9\n"
    )
    exe.chmod(0o755)
    return exe, store


def _cron(exe: Path, *args: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "CRONTAB_CMD": str(exe)}
    return subprocess.run(
        ["bash", str(REPO / "scripts/install_watchdog_cron.sh"), *args],
        env=env,
        capture_output=True,
        text=True,
    )


def test_watchdog_cron_installer_idempotent_and_removable(fake_crontab):
    exe, store = fake_crontab
    other = [
        "0 5,6 * * * cd x && tg remind # music_slideshow tg remind (MC-27a)",
        "@reboot picker # autostart",
    ]
    store.write_text("\n".join(other) + "\n")
    r = _cron(exe)
    assert r.returncode == 0 and "installed:" in r.stdout
    lines = store.read_text().splitlines()
    mine = [x for x in lines if "jobs watchdog (MC-27)" in x]
    assert len(mine) == 1 and mine[0].startswith("*/15 * * * * ") and "scripts/watchdog.sh" in mine[0]
    assert lines[:2] == other
    assert "already installed" in _cron(exe).stdout and store.read_text().splitlines() == lines
    assert _cron(exe, "--remove").returncode == 0 and store.read_text().splitlines() == other
    assert "nothing changed" in _cron(exe, "--remove").stdout


@pytest.mark.parametrize(
    "script,marker,start",
    [
        ("install_ig_cron.sh", "ig pull (MC-27)", "7 */6 * * * "),
        ("install_queue_cron.sh", "queue fill (MC-27)", "0 14,15 * * * "),
    ],
)
def test_ig_and_queue_cron_installers(fake_crontab, script, marker, start):
    exe, store = fake_crontab
    other = ["0 5,6 * * * cd x && tg remind # music_slideshow tg remind (MC-27a)"]
    store.write_text("\n".join(other) + "\n")
    env = {**os.environ, "CRONTAB_CMD": str(exe)}

    def run(*a):
        return subprocess.run(
            ["bash", str(REPO / "scripts" / script), *a], env=env, capture_output=True, text=True
        )

    assert run().returncode == 0
    lines = store.read_text().splitlines()
    mine = [x for x in lines if marker in x]
    assert len(mine) == 1 and mine[0].startswith(start) and lines[0] == other[0]
    if "queue" in script:
        assert "nice -n 15" in mine[0] and "--at-nz-hour 3" in mine[0]
    assert "already installed" in run().stdout
    assert run("--remove").returncode == 0 and store.read_text().splitlines() == other

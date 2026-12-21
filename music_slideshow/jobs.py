"""Overnight jobs + auto-resume watchdog (MC-27 part 0).

A job = one long Claude Code run (a prompt file, a fixed session id, a done marker). The watchdog runs from
the user crontab every 15 minutes (`scripts/watchdog.sh`, installed by `scripts/install_watchdog_cron.sh`) and
keeps every queued / running job moving even when Claude hits its usage limit while the user sleeps:

* done marker exists                         -> status done, Telegram "done" (once).
* the job is alive (its runner pid, its tmux session or a claude process carrying its session id)
                                             -> nothing (never a second copy; the bootstrap runner of a job
                                                handles its own limits while it lives).
* the newest log shows a usage-limit line    -> paused_limit + resume_at (parsed reset time + slack; fallback
                                                now + 60 min), Telegram "paused until <NZ time>"
                                                (once per reset).
* paused_limit and now >= resume_at          -> resume THE SAME session in a detached tmux session
                                                (`claude -p <continue prompt> --resume <session id> ...`),
                                                Telegram "resumed".
* died without limit line and without marker -> retry with backoff (status queued + resume_at), at most
                                                `max_attempts` (6) launches in total, then failed + Telegram.
* stopped                                    -> never touched (`jobs stop ID`).

State: one JSON per job in out/jobs/<id>.json (atomic writes); launches log to out/jobs/<id>/run_<n>.log;
watchdog lines to out/jobs/watchdog.log. Only one watchdog run at a time (fcntl lock out/jobs/.watchdog.lock;
a second run exits at once). Everything external (clock, process probes, launcher, notifier) is injectable,
so the tests never start claude, tmux or Telegram. No secret is read or written here.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import re
import shlex
import subprocess
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from . import flock as FLOCK

NZ = ZoneInfo("Pacific/Auckland")
STATUSES = ("queued", "running", "paused_limit", "done", "failed", "stopped")
ACTIVE = ("queued", "running", "paused_limit")
JOBS_DIR = Path("out") / "jobs"
LOCK_NAME = ".watchdog.lock"


def default_claude_bin() -> str:
    """Claude Code binary: $MS_CLAUDE_BIN, else $HOME/.local/bin/claude when present, else `claude`."""
    env = os.environ.get("MS_CLAUDE_BIN", "").strip()
    if env:
        return env
    candidate = Path.home() / ".local" / "bin" / "claude"
    return str(candidate) if candidate.is_file() else "claude"


CLAUDE_BIN = default_claude_bin()
MAX_ATTEMPTS = 6
RESUME_SLACK_MIN = 2
FALLBACK_WAIT_MIN = 60
BACKOFF_MIN = (2, 5, 10, 20, 40, 60)
DEFAULT_MAX_TURNS = 200
CONTINUE_PROMPT = (
    "Continue job {id} from where you stopped. Read {progress} and {prompt}, do not redo finished parts, "
    "keep "
    "all hard rules, and write {done} last only when everything is done."
)
LIMIT_RX = re.compile(
    r"(hit your .{0,40}limit|usage limit|limit reached|rate limit reached|out of (extra )?usage)", re.I
)
EPOCH_RX = re.compile(r"\|\s*(\d{10})\b")
RESET_RX = re.compile(
    r"resets?\s+(?:at\s+)?(?:(\w{3,9})\s+(\d{1,2}),?\s+)?(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\s*(?:\(([^)]+)\))?",
    re.I,
)
MONTHS = {m: i for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split(), 1)}


class JobError(Exception):
    def __init__(self, message: str, exit_code: int = 2):
        super().__init__(message)
        self.message, self.exit_code = message, exit_code


def now_utc() -> _dt.datetime:
    return _dt.datetime.now(_dt.UTC)


def iso(t: _dt.datetime | None) -> str | None:
    return t.astimezone(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ") if t else None


def parse_iso(s: str | None) -> _dt.datetime | None:
    if not s:
        return None
    try:
        t = _dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=_dt.UTC)


def nz_label(t: _dt.datetime) -> str:
    return t.astimezone(NZ).strftime("%a %d %b %H:%M NZ")


# ------------------------------------------------------------------ usage-limit lines


def limit_line(text: str) -> str | None:
    """The LAST usage-limit line of a log (None = no limit hit)."""
    hit = None
    for line in text.splitlines():
        if LIMIT_RX.search(line):
            hit = line.strip()
    return hit


def parse_reset(
    line: str, now: _dt.datetime, fallback_min: int = FALLBACK_WAIT_MIN
) -> tuple[_dt.datetime, bool]:
    """(reset time in UTC, parsed?) from a limit line. Handles `usage limit reached|<epoch>`, `resets 5:30pm
    (UTC)`, `resets 3am (Pacific/Auckland)`, `resets Dec 6, 3pm (Europe/Berlin)`; no timezone = UTC; a clock
    time already past today rolls over to the next day. Unreadable = now + fallback_min (parsed False)."""
    m = EPOCH_RX.search(line)
    if m:
        return _dt.datetime.fromtimestamp(int(m.group(1)), _dt.UTC), True
    m = RESET_RX.search(line)
    if not m:
        return now + _dt.timedelta(minutes=fallback_min), False
    mon, day, h_s, mi_s, ap, tzname = m.groups()
    h, mi = int(h_s), int(mi_s or 0)
    ap = (ap or "").lower()
    if ap == "pm" and h != 12:
        h += 12
    if ap == "am" and h == 12:
        h = 0
    if h > 23 or mi > 59:
        return now + _dt.timedelta(minutes=fallback_min), False
    tz: _dt.tzinfo = _dt.UTC
    if tzname and tzname.strip().upper() not in ("UTC", "GMT", "Z"):
        try:
            tz = ZoneInfo(tzname.strip())
        except (ZoneInfoNotFoundError, ValueError):
            tz = _dt.UTC
    loc = now.astimezone(tz)
    if mon and day and mon[:3].lower() in MONTHS:
        try:
            t = loc.replace(
                month=MONTHS[mon[:3].lower()], day=int(day), hour=h, minute=mi, second=0, microsecond=0
            )
        except ValueError:
            return now + _dt.timedelta(minutes=fallback_min), False
        if t < loc - _dt.timedelta(days=180):  # Jan reset seen in Dec
            t = t.replace(year=t.year + 1)
    else:
        t = loc.replace(hour=h, minute=mi, second=0, microsecond=0)
        if t <= loc:
            t += _dt.timedelta(days=1)
    return t.astimezone(_dt.UTC), True


# ------------------------------------------------------------------ job records


@dataclass
class Job:
    id: str
    prompt: str
    session_id: str
    done_marker: str
    status: str = "queued"
    cwd: str = ""
    resume_at: str | None = None
    attempts: int = 0
    max_attempts: int = MAX_ATTEMPTS
    last_log: str | None = None
    log_glob: str | None = None  # where an external runner writes its claude logs (newest = last log)
    runner_pid_file: str | None = None
    tmux_session: str | None = None
    progress_file: str | None = None
    max_turns: int = DEFAULT_MAX_TURNS
    started: bool = False  # the session exists (first launch done or created by a runner)
    reason: str = ""
    notices: list[str] = field(default_factory=list)
    history: list[dict] = field(default_factory=list)
    created: str = ""
    updated: str = ""

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Job:
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in known})


class Store:
    def __init__(self, root: Path, jobs_dir: Path | None = None):
        self.root = Path(root)
        self.dir = Path(jobs_dir) if jobs_dir else self.root / JOBS_DIR

    def path(self, job_id: str) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", job_id or ""):
            raise JobError(f"bad job id {job_id!r} (letters, digits, _ . - only)")
        return self.dir / f"{job_id}.json"

    def get(self, job_id: str) -> Job:
        p = self.path(job_id)
        if not p.is_file():
            raise JobError(f"no job {job_id!r} in {self.dir}")
        return Job.from_dict(json.loads(p.read_text()))

    def all(self) -> list[Job]:
        out = []
        for p in sorted(self.dir.glob("*.json")):
            try:
                out.append(Job.from_dict(json.loads(p.read_text())))
            except (OSError, ValueError, TypeError):
                continue
        return out

    def save(self, job: Job, now: _dt.datetime | None = None) -> None:
        job.updated = iso(now or now_utc()) or ""
        p = self.path(job.id)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(job.to_dict(), indent=1))
        os.replace(tmp, p)

    def add(
        self,
        job_id: str,
        prompt: str,
        done_marker: str,
        session_id: str | None = None,
        *,
        started: bool = False,
        status: str = "queued",
        now: _dt.datetime | None = None,
        **extra: Any,
    ) -> Job:
        if self.path(job_id).exists():
            raise JobError(f"job {job_id!r} already exists (jobs status {job_id})")
        if not (self.root / prompt).is_file() and not Path(prompt).is_file():
            raise JobError(f"prompt file not found: {prompt}")
        if status not in STATUSES:
            raise JobError(f"bad status {status!r}")
        t = iso(now or now_utc()) or ""
        job = Job(
            job_id,
            prompt,
            session_id or str(uuid.uuid4()),
            done_marker,
            status=status,
            started=started,
            cwd=str(self.root),
            created=t,
            **extra,
        )
        job.history.append({"at": t, "event": "added", "status": status})
        self.save(job, now)
        return job


# ------------------------------------------------------------------ probes (real ones; tests pass fakes)


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def tmux_alive(name: str) -> bool:
    try:
        r = subprocess.run(["tmux", "has-session", "-t", f"={name}"], capture_output=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return False
    return r.returncode == 0


def claude_alive(session_id: str) -> bool:
    """A process whose command line carries the session id (claude --resume / --session-id)."""
    for d in Path("/proc").glob("[0-9]*"):
        try:
            cmd = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
        except OSError:
            continue
        if session_id in cmd and "claude" in cmd:
            return True
    return False


@dataclass
class Probes:
    pid_alive: Callable[[int], bool] = pid_alive
    tmux_alive: Callable[[str], bool] = tmux_alive
    claude_alive: Callable[[str], bool] = claude_alive


def alive(job: Job, root: Path, probes: Probes) -> str:
    """'' = not alive, else what is alive (runner pid N / tmux NAME / claude session)."""
    if job.runner_pid_file:
        p = Path(root) / job.runner_pid_file
        try:
            pid = int(p.read_text().strip())
        except (OSError, ValueError):
            pid = 0
        if pid and probes.pid_alive(pid):
            return f"runner pid {pid}"
    for name in dict.fromkeys(x for x in (job.tmux_session, tmux_name(job)) if x):
        if probes.tmux_alive(name):
            return f"tmux {name}"
    if job.session_id and probes.claude_alive(job.session_id):
        return "claude session process"
    return ""


def tmux_name(job: Job) -> str:
    return f"job-{job.id}"


def newest_log(job: Job, root: Path) -> Path | None:
    cands: list[Path] = []
    if job.last_log:
        p = Path(root) / job.last_log
        if p.is_file():
            cands.append(p)
    if job.log_glob:
        cands += [p for p in Path(root).glob(job.log_glob) if p.is_file()]
    return max(cands, key=lambda p: (p.stat().st_mtime, str(p))) if cands else None


def tail(p: Path, n: int = 64 * 1024) -> str:
    with open(p, "rb") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(max(0, size - n))
        return f.read().decode("utf-8", "replace")


# ------------------------------------------------------------------ launching


def continue_prompt(job: Job) -> str:
    return CONTINUE_PROMPT.format(
        id=job.id,
        prompt=job.prompt,
        done=job.done_marker,
        progress=job.progress_file or "your progress notes",
    )


def claude_argv(job: Job, claude_bin: str, resume: bool, root: Path) -> list[str]:
    if resume:
        head = [claude_bin, "-p", continue_prompt(job), "--resume", job.session_id]
    else:
        text = (Path(root) / job.prompt).read_text() if (Path(root) / job.prompt).is_file() else job.prompt
        head = [claude_bin, "-p", text, "--session-id", job.session_id]
    return head + [
        "--dangerously-skip-permissions",
        "--max-turns",
        str(job.max_turns),
        "--output-format",
        "text",
    ]


def shell_line(job: Job, argv: list[str], log: Path, root: Path) -> str:
    home = os.environ.get("HOME") or str(Path.home())
    env = "export HOME=" + shlex.quote(home)
    path = os.environ.get("MS_JOB_PATH") or f"{home}/.local/bin:/usr/local/bin:/usr/bin:/bin"
    env += " PATH=" + shlex.quote(path)
    return f"{env}; cd {shlex.quote(str(root))} && {shlex.join(argv)} >> {shlex.quote(str(log))} 2>&1"


def tmux_launch(name: str, line: str) -> None:
    subprocess.run(["tmux", "new-session", "-d", "-s", name, "bash", "-lc", line], check=True, timeout=30)


# ------------------------------------------------------------------ the watchdog


Notifier = Callable[[str], None]


@dataclass
class Watchdog:
    store: Store
    probes: Probes = field(default_factory=Probes)
    launch: Callable[[str, str], None] = tmux_launch
    notify: Notifier = lambda text: None  # noqa: E731
    claude_bin: str = CLAUDE_BIN
    slack_min: int = RESUME_SLACK_MIN
    log: Callable[[str], None] = print

    @property
    def root(self) -> Path:
        return self.store.root

    def _notice(self, job: Job, key: str, text: str) -> None:
        """Send a Telegram notice once per key (keys kept on the job)."""
        if key in job.notices:
            return
        job.notices.append(key)
        try:
            self.notify(text)
        except Exception as e:  # a Telegram hiccup never stops the watchdog
            self.log(f"{job.id}: notice failed: {type(e).__name__}")

    def _event(self, job: Job, now: _dt.datetime, event: str, **kw: Any) -> None:
        job.history.append({"at": iso(now), "event": event, **kw})
        job.history = job.history[-60:]
        self.log(f"{job.id}: {event} " + " ".join(f"{k}={v}" for k, v in kw.items()))

    def tick(self, now: _dt.datetime | None = None) -> list[dict]:
        now = now or now_utc()
        out = []
        for job in self.store.all():
            if job.status not in ACTIVE:
                continue
            before = job.status
            action = self.step(job, now)
            self.store.save(job, now)
            out.append({"id": job.id, "from": before, "status": job.status, "action": action})
        return out

    def step(self, job: Job, now: _dt.datetime) -> str:
        root = self.root
        if (root / job.done_marker).exists():
            job.status, job.resume_at, job.reason = "done", None, "done marker found"
            self._event(job, now, "done")
            self._notice(job, "done", f"Job {job.id} finished (done marker {job.done_marker}).")
            return "done"
        what = alive(job, root, self.probes)
        if what:
            if job.status != "running":
                self._event(job, now, "alive", what=what)
            job.status, job.reason = "running", f"alive: {what}"
            return "alive"
        if job.status == "running" or (job.status == "queued" and job.started and not job.resume_at):
            return self._stopped(job, now)
        due = parse_iso(job.resume_at)
        if due is not None and now < due:
            return "waiting"
        return self._launch(job, now)

    def _stopped(self, job: Job, now: _dt.datetime) -> str:
        """The run is gone and not done: a usage limit (pause until reset) or a failure (retry / give up)."""
        log = newest_log(job, self.root)
        line = limit_line(tail(log)) if log else None
        if line:
            reset, parsed = parse_reset(line, now)
            due = reset + _dt.timedelta(minutes=self.slack_min)
            job.status, job.resume_at = "paused_limit", iso(due)
            job.reason = f"usage limit ({'parsed' if parsed else 'unparsed, fallback'}): {line[:160]}"
            job.last_log = (
                str(log.relative_to(self.root)) if log and log.is_relative_to(self.root) else job.last_log
            )
            self._event(job, now, "paused_limit", resume_at=job.resume_at, parsed=parsed)
            self._notice(
                job,
                f"paused:{job.resume_at}",
                f"Job {job.id} paused (Claude usage limit). Auto-resuming at {nz_label(due)}.",
            )
            return "paused_limit"
        if job.attempts >= job.max_attempts:
            job.status, job.resume_at = "failed", None
            job.reason = f"stopped {job.attempts} times without a limit line or the done marker"
            self._event(job, now, "failed", attempts=job.attempts)
            self._notice(
                job,
                "failed",
                f"Job {job.id} failed after {job.attempts} attempts, needs a look (jobs status {job.id}).",
            )
            return "failed"
        wait = BACKOFF_MIN[min(job.attempts, len(BACKOFF_MIN) - 1)]
        job.status, job.resume_at = "queued", iso(now + _dt.timedelta(minutes=wait))
        job.reason = f"died without limit line / done marker; retry in {wait} min"
        self._event(job, now, "retry_wait", minutes=wait, attempts=job.attempts)
        return "retry_wait"

    def _launch(self, job: Job, now: _dt.datetime) -> str:
        if job.attempts >= job.max_attempts:
            job.status, job.resume_at = "failed", None
            job.reason = f"attempt cap {job.max_attempts} reached"
            self._event(job, now, "failed", attempts=job.attempts)
            self._notice(job, "failed", f"Job {job.id} failed after {job.attempts} attempts, needs a look.")
            return "failed"
        resume = bool(job.started)
        job.attempts += 1
        run_dir = self.store.dir / job.id
        run_dir.mkdir(parents=True, exist_ok=True)
        log = run_dir / f"run_{job.attempts}.log"
        argv = claude_argv(job, self.claude_bin, resume, self.root)
        line = shell_line(job, argv, log, self.root)
        was_paused = job.status == "paused_limit"
        try:
            self.launch(tmux_name(job), line)
        except Exception as e:
            job.status = "queued"
            job.resume_at = iso(now + _dt.timedelta(minutes=BACKOFF_MIN[0]))
            job.reason = f"launch failed: {type(e).__name__}"
            self._event(job, now, "launch_failed", error=type(e).__name__)
            return "launch_failed"
        job.status, job.resume_at, job.started = "running", None, True
        job.last_log = str(log.relative_to(self.root)) if log.is_relative_to(self.root) else str(log)
        job.reason = f"{'resumed' if resume else 'started'} in tmux {tmux_name(job)} (attempt {job.attempts})"
        self._event(job, now, "resumed" if resume else "started", attempt=job.attempts, tmux=tmux_name(job))
        if was_paused or resume:
            self._notice(job, f"resumed:{job.attempts}", f"Job {job.id} resumed (attempt {job.attempts}).")
        return "resumed" if resume else "started"


# ------------------------------------------------------------------ lock + CLI helpers


class Busy(Exception):
    pass


@contextmanager
def watchdog_lock(jobs_dir: Path) -> Iterator[None]:
    """Non-blocking exclusive lock; a second watchdog run raises Busy (cron runs never overlap)."""
    jobs_dir.mkdir(parents=True, exist_ok=True)
    f = open(jobs_dir / LOCK_NAME, "a+")
    try:
        try:
            FLOCK.flock(f.fileno(), FLOCK.LOCK_EX | FLOCK.LOCK_NB)
        except BlockingIOError:
            raise Busy(str(jobs_dir / LOCK_NAME)) from None
        yield
    finally:
        try:
            FLOCK.flock(f.fileno(), FLOCK.LOCK_UN)
        finally:
            f.close()


def telegram_notifier(dry_run: bool, log: Callable[[str], None]) -> Notifier:
    """Real notices go through telegram_io (allowed chat only, token never printed); dry run = log only."""

    def send(text: str) -> None:
        if dry_run:
            log(f"[telegram dry run, not sent] {text}")
            return
        from .optional import load

        TG = load("telegram_io")
        if TG is None:
            log("telegram: module not installed; notice not sent")
            return

        try:
            TG.make_sender().send_text(text)
        except TG.TgError as e:
            log(f"telegram: {e.message}")

    return send


def summary_line(job: Job) -> str:
    due = parse_iso(job.resume_at)
    when = f", resume at {nz_label(due)}" if due else ""
    return f"{job.id}: {job.status} (attempts {job.attempts}/{job.max_attempts}{when}) {job.reason}".rstrip()

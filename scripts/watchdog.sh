#!/usr/bin/env bash
# MC-27 overnight-job watchdog: one pass over out/jobs/*.json (see music_slideshow/jobs.py).
# Run by the user crontab every 15 min (scripts/install_watchdog_cron.sh) or the systemd timer.
# Cron has a minimal PATH and sometimes an empty HOME, so both are set here before Python starts.
#   MS_JOB_PATH    PATH for this process and for the job shell (default: $HOME/.local/bin plus system bins)
#   MS_CLAUDE_BIN  Claude Code binary (default: $HOME/.local/bin/claude when that file exists, else `claude`)
# The python side takes a non-blocking lock (out/jobs/.watchdog.lock): runs never overlap.
#   bash scripts/watchdog.sh                       # real pass (Telegram notices on)
#   bash scripts/watchdog.sh --dry-run-telegram    # notices only logged
# Extra args go to `jobs watchdog` (e.g. --claude-bin FAKE for a simulation). Log: out/jobs/watchdog.log
set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -z "${HOME:-}" ]; then
  HOME="$(getent passwd "$(id -un)" 2>/dev/null | awk -F: '{print $6}')"
  if [ -z "${HOME:-}" ]; then
    echo "watchdog: HOME is unset and the account home could not be resolved" >&2
    exit 1
  fi
  export HOME
fi
export PATH="${MS_JOB_PATH:-$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin}"
cd "$REPO" || exit 1
mkdir -p out/jobs
PY="${WATCHDOG_PYTHON:-$REPO/.venv/bin/python}"
exec nice -n 10 "$PY" -m music_slideshow jobs watchdog "$@" >> out/jobs/watchdog_cron.log 2>&1

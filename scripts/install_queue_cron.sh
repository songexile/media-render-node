#!/usr/bin/env bash
# MC-27 always-ready queue refill: ONE marked line in the current user's crontab, nightly 03:00 NZ time.
#
#   bash scripts/install_queue_cron.sh            # add / replace
#   bash scripts/install_queue_cron.sh --remove   # uninstall (other crontab lines kept)
#   bash scripts/install_queue_cron.sh --show     # print what would be installed, change nothing
#
# No CRON_TZ on this cron: the line runs at both UTC hours that can be 03:00 in Pacific/Auckland (14 and 15 UTC)
# and `queue fill --at-nz-hour 3` does nothing at the wrong one. Low priority (nice -n 15), one render at a time;
# a no-op when the buffer is full; skipped while another heavy job of this repo runs. Log: out/queue/cron.log.
# Idempotent; no sudo / systemd. Tests use CRONTAB_CMD=fake.
set -euo pipefail

MARKER="# music_slideshow queue fill (MC-27)"
MODE=install
while [ $# -gt 0 ]; do
    case "$1" in
        --remove|--uninstall) MODE=remove; shift ;;
        --show) MODE=show; shift ;;
        -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
CRONTAB_CMD="${CRONTAB_CMD:-crontab}"
if ! command -v "$CRONTAB_CMD" >/dev/null 2>&1; then
    echo "crontab is not installed on this machine: not installing anything" >&2
    exit 1
fi
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${QUEUE_PYTHON:-$REPO/.venv/bin/python}"
LINE="0 14,15 * * * cd $REPO && mkdir -p out/queue && nice -n 15 $PY -m music_slideshow queue fill --at-nz-hour 3 >> out/queue/cron.log 2>&1 $MARKER"

current="$("$CRONTAB_CMD" -l 2>/dev/null || true)"
kept="$(printf '%s\n' "$current" | grep -vF -- "$MARKER" || true)"
case "$MODE" in
    show) echo "would install: $LINE" ;;
    remove)
        if [ "$kept" = "$current" ]; then echo "no queue fill line in the crontab; nothing changed"; exit 0; fi
        if [ -n "$kept" ]; then printf '%s\n' "$kept" | "$CRONTAB_CMD" -; else printf '' | "$CRONTAB_CMD" -; fi
        echo "removed the queue fill line; other crontab lines kept"
        ;;
    install)
        if printf '%s\n' "$current" | grep -qxF -- "$LINE"; then echo "already installed (unchanged): $LINE"; exit 0; fi
        { if [ -n "$kept" ]; then printf '%s\n' "$kept"; fi; printf '%s\n' "$LINE"; } | "$CRONTAB_CMD" -
        echo "installed: $LINE"
        ;;
esac

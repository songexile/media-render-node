#!/usr/bin/env bash
# Daily "post this one first" Telegram reminder (MC-27a): ONE marked line in the current user's crontab.
#
#   bash scripts/install_reminder_cron.sh              # add / replace (default 18:00 NZ time)
#   bash scripts/install_reminder_cron.sh --hour 19    # change the time: same command with another hour
#   bash scripts/install_reminder_cron.sh --remove     # take it out again
#   bash scripts/install_reminder_cron.sh --show       # print what would be installed, change nothing
#
# Idempotent: only the line ending in the marker below is ever added / replaced / removed; every other
# crontab line is kept as it is. No sudo, no systemd. This cron (Debian/Ubuntu cron 3.0) has no CRON_TZ, so
# the line runs at BOTH UTC hours that can be H:00 in Pacific/Auckland (NZDT = UTC+13, NZST = UTC+12) and
# `tg remind --at-nz-hour H` does nothing at the wrong one; the reminder itself sends at most once per NZ day.
# Tests point CRONTAB_CMD at a fake crontab (never the real one).
set -euo pipefail

MARKER="# music_slideshow tg remind (MC-27a)"
HOUR=18
MODE=install
while [ $# -gt 0 ]; do
    case "$1" in
        --hour) HOUR="$2"; shift 2 ;;
        --remove) MODE=remove; shift ;;
        --show) MODE=show; shift ;;
        -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
case "$HOUR" in
    ''|*[!0-9]*) echo "--hour must be 0-23" >&2; exit 2 ;;
esac
if [ "$HOUR" -gt 23 ]; then echo "--hour must be 0-23" >&2; exit 2; fi

CRONTAB_CMD="${CRONTAB_CMD:-crontab}"
if ! command -v "$CRONTAB_CMD" >/dev/null 2>&1; then
    echo "crontab is not installed on this machine: not installing anything (report it, do not install cron)" >&2
    exit 1
fi

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${REMINDER_PYTHON:-$REPO/.venv/bin/python}"
UTC_A=$(( (HOUR - 13 + 24) % 24 ))   # NZDT (summer)
UTC_B=$(( (HOUR - 12 + 24) % 24 ))   # NZST (winter)
LINE="0 $UTC_A,$UTC_B * * * cd $REPO && mkdir -p out/posting && $PY -m music_slideshow tg remind --at-nz-hour $HOUR >> out/posting/cron.log 2>&1 $MARKER"

current="$("$CRONTAB_CMD" -l 2>/dev/null || true)"
kept="$(printf '%s\n' "$current" | grep -vF -- "$MARKER" || true)"   # every other line, exactly as it was

case "$MODE" in
    show)
        echo "would install: $LINE"
        exit 0
        ;;
    remove)
        if [ "$kept" = "$current" ]; then
            echo "no reminder line in the crontab; nothing changed"
            exit 0
        fi
        if [ -n "$kept" ]; then printf '%s\n' "$kept" | "$CRONTAB_CMD" -; else printf '' | "$CRONTAB_CMD" -; fi
        echo "removed the reminder line; other crontab lines kept"
        ;;
    install)
        if printf '%s\n' "$current" | grep -qxF -- "$LINE"; then
            echo "already installed (unchanged): $LINE"
            exit 0
        fi
        { if [ -n "$kept" ]; then printf '%s\n' "$kept"; fi; printf '%s\n' "$LINE"; } | "$CRONTAB_CMD" -
        echo "installed: $LINE"
        echo "= ${HOUR}:00 Pacific/Auckland daily (UTC hours $UTC_A and $UTC_B, the wrong one is a no-op)"
        ;;
esac

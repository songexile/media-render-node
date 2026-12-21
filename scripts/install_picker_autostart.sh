#!/usr/bin/env bash
# Clips picker autostart after a reboot of render-node (MC-32): ONE marked @reboot line in the current user's crontab.
#
#   bash scripts/install_picker_autostart.sh            # add (or replace) the @reboot line
#   bash scripts/install_picker_autostart.sh --remove   # take it out again
#   bash scripts/install_picker_autostart.sh --show     # print the line that would be installed, change nothing
#   crontab -l | grep 'picker autostart'                # check it is there
#
# The line waits SLEEP s after boot (network up), cds to the repo and starts the picker with the venv python,
# logging to out/picker.log. Bind address: $PICKER_HOST (default 127.0.0.1). Set PICKER_HOST=0.0.0.0 only on a
# trusted LAN, and set MS_PICKER_TOKEN when the page is reachable from other machines.
# It first checks 127.0.0.1:PORT: if something already listens there (a picker started by hand), it starts
# nothing, so there is never a second instance. Idempotent: only the line ending in the marker below is ever
# added / replaced / removed; every other crontab line (e.g. the 18:00 tg remind line) is kept exactly as it
# is. No sudo, no systemd, no rc.local. Tests point CRONTAB_CMD at a fake crontab (never the real one).
set -euo pipefail

MARKER="# music_slideshow clips picker autostart (MC-32)"
PORT=8765
SLEEP=45
MODE=install
while [ $# -gt 0 ]; do
    case "$1" in
        --remove) MODE=remove; shift ;;
        --show) MODE=show; shift ;;
        --port) PORT="$2"; shift 2 ;;
        --sleep) SLEEP="$2"; shift 2 ;;
        -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
for v in "$PORT" "$SLEEP"; do
    case "$v" in ''|*[!0-9]*) echo "--port / --sleep must be whole numbers" >&2; exit 2 ;; esac
done

CRONTAB_CMD="${CRONTAB_CMD:-crontab}"
if ! command -v "$CRONTAB_CMD" >/dev/null 2>&1; then
    echo "crontab is not installed on this machine: not installing anything (report it, do not install cron)" >&2
    exit 1
fi

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PICKER_PYTHON:-$REPO/.venv/bin/python}"
CHECK="$PY -c 'import socket,sys; sys.exit(0 if socket.socket().connect_ex((\"127.0.0.1\", $PORT)) else 1)'"
HOST="${PICKER_HOST:-127.0.0.1}"
LINE="@reboot sleep $SLEEP && cd $REPO && $CHECK && PYTHONUNBUFFERED=1 $PY -m music_slideshow clips picker --host $HOST --port $PORT >> out/picker.log 2>&1 $MARKER"

current="$("$CRONTAB_CMD" -l 2>/dev/null || true)"
kept="$(printf '%s\n' "$current" | grep -vF -- "$MARKER" || true)"   # every other line, exactly as it was

case "$MODE" in
    show)
        echo "would install: $LINE"
        ;;
    remove)
        if [ "$kept" = "$current" ]; then
            echo "no picker autostart line in the crontab; nothing changed"
            exit 0
        fi
        if [ -n "$kept" ]; then printf '%s\n' "$kept" | "$CRONTAB_CMD" -; else printf '' | "$CRONTAB_CMD" -; fi
        echo "removed the picker autostart line; other crontab lines kept"
        ;;
    install)
        if printf '%s\n' "$current" | grep -qxF -- "$LINE"; then
            echo "already installed (unchanged): $LINE"
            exit 0
        fi
        { if [ -n "$kept" ]; then printf '%s\n' "$kept"; fi; printf '%s\n' "$LINE"; } | "$CRONTAB_CMD" -
        echo "installed: $LINE"
        echo "= after a reboot the picker starts on $HOST:$PORT (log: $REPO/out/picker.log) unless one already listens"
        ;;
esac

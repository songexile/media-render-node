#!/usr/bin/env bash
# MC-27 overnight-job watchdog: ONE marked line in the current user's crontab (every 15 minutes).
#
#   bash scripts/install_watchdog_cron.sh            # add / replace
#   bash scripts/install_watchdog_cron.sh --remove   # uninstall (other crontab lines kept)
#   bash scripts/install_watchdog_cron.sh --show     # print what would be installed, change nothing
#
# Idempotent: only the line ending in the marker below is added / replaced / removed; every other crontab line
# (the 18:00 reminder, the picker @reboot line ...) is kept exactly as it is. No sudo, no systemd.
# Tests point CRONTAB_CMD at a fake crontab (never the real one).
set -euo pipefail

MARKER="# music_slideshow jobs watchdog (MC-27)"
MODE=install
while [ $# -gt 0 ]; do
    case "$1" in
        --remove|--uninstall) MODE=remove; shift ;;
        --show) MODE=show; shift ;;
        -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

CRONTAB_CMD="${CRONTAB_CMD:-crontab}"
if ! command -v "$CRONTAB_CMD" >/dev/null 2>&1; then
    echo "crontab is not installed on this machine: not installing anything" >&2
    exit 1
fi
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LINE="*/15 * * * * /bin/bash $REPO/scripts/watchdog.sh $MARKER"

current="$("$CRONTAB_CMD" -l 2>/dev/null || true)"
kept="$(printf '%s\n' "$current" | grep -vF -- "$MARKER" || true)"

case "$MODE" in
    show) echo "would install: $LINE" ;;
    remove)
        if [ "$kept" = "$current" ]; then echo "no watchdog line in the crontab; nothing changed"; exit 0; fi
        if [ -n "$kept" ]; then printf '%s\n' "$kept" | "$CRONTAB_CMD" -; else printf '' | "$CRONTAB_CMD" -; fi
        echo "removed the watchdog line; other crontab lines kept"
        ;;
    install)
        if printf '%s\n' "$current" | grep -qxF -- "$LINE"; then echo "already installed (unchanged): $LINE"; exit 0; fi
        { if [ -n "$kept" ]; then printf '%s\n' "$kept"; fi; printf '%s\n' "$LINE"; } | "$CRONTAB_CMD" -
        echo "installed: $LINE"
        ;;
esac

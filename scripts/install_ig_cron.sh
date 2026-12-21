#!/usr/bin/env bash
# MC-27 Instagram insights pull: ONE marked line in the current user's crontab, every 6 hours (minute 7).
#
#   bash scripts/install_ig_cron.sh            # add / replace
#   bash scripts/install_ig_cron.sh --remove   # uninstall (other crontab lines kept)
#   bash scripts/install_ig_cron.sh --show     # print what would be installed, change nothing
#
# `ig pull` reads IG_ACCESS_TOKEN from .env in-process (never printed). No token / API error = one clear line
# in out/posting/ig_cron.log, nothing invented. Idempotent; no sudo / systemd. Tests use CRONTAB_CMD=fake.
set -euo pipefail

MARKER="# music_slideshow ig pull (MC-27)"
MODE=install
while [ $# -gt 0 ]; do
    case "$1" in
        --remove|--uninstall) MODE=remove; shift ;;
        --show) MODE=show; shift ;;
        -h|--help) sed -n '2,9p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
CRONTAB_CMD="${CRONTAB_CMD:-crontab}"
if ! command -v "$CRONTAB_CMD" >/dev/null 2>&1; then
    echo "crontab is not installed on this machine: not installing anything" >&2
    exit 1
fi
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${IG_PYTHON:-$REPO/.venv/bin/python}"
LINE="7 */6 * * * cd $REPO && mkdir -p out/posting && (date -u +%FT%TZ; $PY -m music_slideshow ig pull) >> out/posting/ig_cron.log 2>&1 $MARKER"

current="$("$CRONTAB_CMD" -l 2>/dev/null || true)"
kept="$(printf '%s\n' "$current" | grep -vF -- "$MARKER" || true)"
case "$MODE" in
    show) echo "would install: $LINE" ;;
    remove)
        if [ "$kept" = "$current" ]; then echo "no ig pull line in the crontab; nothing changed"; exit 0; fi
        if [ -n "$kept" ]; then printf '%s\n' "$kept" | "$CRONTAB_CMD" -; else printf '' | "$CRONTAB_CMD" -; fi
        echo "removed the ig pull line; other crontab lines kept"
        ;;
    install)
        if printf '%s\n' "$current" | grep -qxF -- "$LINE"; then echo "already installed (unchanged): $LINE"; exit 0; fi
        { if [ -n "$kept" ]; then printf '%s\n' "$kept"; fi; printf '%s\n' "$LINE"; } | "$CRONTAB_CMD" -
        echo "installed: $LINE"
        ;;
esac

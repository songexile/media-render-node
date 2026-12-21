#!/usr/bin/env bash
# Install user systemd units for the picker, watchdog, queue, cleanup and backup.
# No sudo. Does not enable lingering. Cron installers stay available as the fallback.
#
#   bash scripts/install_systemd_user.sh            # copy + enable timers / picker
#   bash scripts/install_systemd_user.sh --remove
#   bash scripts/install_systemd_user.sh --show
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
MODE=install
case "${1:-}" in
  --remove|--uninstall) MODE=remove ;;
  --show) MODE=show ;;
  -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
  "") ;;
  *) echo "unknown argument: $1" >&2; exit 2 ;;
esac

UNITS=(
  music-slideshow-picker.service
  music-slideshow-watchdog.service
  music-slideshow-watchdog.timer
  music-slideshow-queue.service
  music-slideshow-queue.timer
  music-slideshow-cleanup.service
  music-slideshow-cleanup.timer
  music-slideshow-backup.service
  music-slideshow-backup.timer
)

if [ "$MODE" = show ]; then
  printf 'would install into %s:\n' "$UNIT_DIR"
  printf '  %s\n' "${UNITS[@]}"
  exit 0
fi

if ! command -v systemctl >/dev/null 2>&1; then
  echo "systemctl is not available; use the cron installers instead" >&2
  exit 1
fi

if [ "$MODE" = remove ]; then
  systemctl --user disable --now music-slideshow-picker.service \
    music-slideshow-watchdog.timer music-slideshow-queue.timer \
    music-slideshow-cleanup.timer music-slideshow-backup.timer 2>/dev/null || true
  for u in "${UNITS[@]}"; do
    rm -f "$UNIT_DIR/$u"
  done
  systemctl --user daemon-reload
  echo "removed user units from $UNIT_DIR"
  exit 0
fi

mkdir -p "$UNIT_DIR"
for u in "${UNITS[@]}"; do
  sed "s|%h/music_slideshow|$REPO|g" "$REPO/systemd/$u" > "$UNIT_DIR/$u"
done
systemctl --user daemon-reload
systemctl --user enable --now music-slideshow-picker.service \
  music-slideshow-watchdog.timer music-slideshow-queue.timer \
  music-slideshow-cleanup.timer music-slideshow-backup.timer
echo "installed user units in $UNIT_DIR (picker on 127.0.0.1:8765 unless MS_PICKER_HOST is set)"

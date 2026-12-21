#!/usr/bin/env bash
# Scheduled allow-listed export-data backup with retention.
# Never packs .env, audio, or clip videos unless MS_BACKUP_CLIPS=1.
#
#   bash scripts/backup_export.sh
# Env: MS_BACKUP_DIR (default ./data/backups), MS_BACKUP_KEEP (default 7)
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${MS_BACKUP_DIR:-$REPO/data/backups}"
KEEP="${MS_BACKUP_KEEP:-7}"
PY="${BACKUP_PYTHON:-$REPO/.venv/bin/python}"
mkdir -p "$DEST"
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
archive="$DEST/music_slideshow_data-$stamp.tar.gz"
args=(export-data "$archive")
[ "${MS_BACKUP_CLIPS:-0}" = "1" ] && args+=(--include-clips)
cd "$REPO"
"$PY" -m music_slideshow "${args[@]}"
# Retention: keep the newest $KEEP archives.
mapfile -t old < <(ls -1t "$DEST"/music_slideshow_data-*.tar.gz 2>/dev/null | tail -n +"$((KEEP + 1))" || true)
for f in "${old[@]+"${old[@]}"}"; do
  [ -n "$f" ] || continue
  rm -f "$f"
  echo "removed old backup $f"
done
echo "backup $archive (keep $KEEP)"

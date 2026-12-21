#!/usr/bin/env bash
# Retention cleanup for out/: drop preview encodes, progress leftovers and aged renders.
# Never touches library/, media/, audio/, .env or the current queue buffer.
#
#   bash scripts/cleanup_out.sh [--dry-run]
# Env: MS_OUT_KEEP_DAYS (default 14), MS_PREVIEW_KEEP_DAYS (default 3)
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$REPO/out"
KEEP_DAYS="${MS_OUT_KEEP_DAYS:-14}"
PREVIEW_DAYS="${MS_PREVIEW_KEEP_DAYS:-3}"
DRY=0
[ "${1:-}" = "--dry-run" ] && DRY=1
[ -d "$OUT" ] || { echo "no $OUT"; exit 0; }

drop() {
  local path="$1"
  if [ "$DRY" -eq 1 ]; then
    echo "would remove $path"
  else
    rm -rf "$path"
    echo "removed $path"
  fi
}

# Preview encodes and contact sheets older than PREVIEW_DAYS.
while IFS= read -r -d '' f; do
  drop "$f"
done < <(find "$OUT" -type f \( -name '*_preview.mp4' -o -name '*_cover.jpg' -o -name 'preview_sheet.jpg' \) -mtime +"$PREVIEW_DAYS" -print0 2>/dev/null)

# Aged render folders, skipping queue/, jobs/, progress/, posting/ and the beat cache.
while IFS= read -r -d '' d; do
  drop "$d"
done < <(find "$OUT" -mindepth 1 -maxdepth 1 -type d \
  ! -name queue ! -name jobs ! -name progress ! -name posting ! -name .cache \
  -mtime +"$KEEP_DAYS" -print0 2>/dev/null)

# Truncate oversized logs rather than deleting them (logrotate also covers these).
while IFS= read -r -d '' f; do
  size=$(wc -c < "$f")
  if [ "$size" -gt 20971520 ]; then
    if [ "$DRY" -eq 1 ]; then
      echo "would trim $f ($size bytes)"
    else
      tail -c 1048576 "$f" > "$f.tmp" && mv "$f.tmp" "$f"
      echo "trimmed $f"
    fi
  fi
done < <(find "$OUT" -type f -name '*.log' -print0 2>/dev/null)

echo "cleanup done (keep ${KEEP_DAYS}d renders, ${PREVIEW_DAYS}d previews)"

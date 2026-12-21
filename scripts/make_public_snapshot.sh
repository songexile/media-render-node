#!/usr/bin/env bash
# Copy the tracked files, minus .publicignore, into a new directory and make a
# one-commit git repository there. Does not push. Does not change this repo.
#
#   bash scripts/make_public_snapshot.sh [DEST]
#
# DEST defaults to ../media-render-node (sibling of this checkout). DEST must not
# already exist and must sit outside this repository. The commit is authored as
# songexile <26337237+songexile@users.noreply.github.com>.
# Public remote (do not push from this script):
#   https://github.com/songexile/media-render-node.git
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${1:-$REPO/../media-render-node}"
if [ "$#" -gt 1 ]; then
  echo "usage: bash scripts/make_public_snapshot.sh [DEST]" >&2
  exit 2
fi

if [ -x "$REPO/.venv/bin/python" ]; then
  PY="$REPO/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PY=python3
else
  PY=python
fi

exec "$PY" "$REPO/scripts/public_snapshot.py" "$REPO" "$DEST"

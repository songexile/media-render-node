#!/usr/bin/env bash
# Guarded SSH deploy from a Linux/macOS clone. Dry-run by default; pass --apply to install.
#
#   bash scripts/deploy-vm.sh --revision origin/main --server user@host
#   bash scripts/deploy-vm.sh --revision <sha> --server user@host --apply
#
# Environment (flags win):
#   MS_DEPLOY_SERVER   user@host
#   MS_DEPLOY_DIR      live checkout on the VM (default ~/music_slideshow)
#   MS_DEPLOY_RELEASES staging root on the VM (default ~/slideshow-releases)
set -euo pipefail

REVISION=""
SERVER="${MS_DEPLOY_SERVER:-}"
DEPLOY_DIR="${MS_DEPLOY_DIR:-~/music_slideshow}"
RELEASES="${MS_DEPLOY_RELEASES:-~/slideshow-releases}"
APPLY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --revision) REVISION="$2"; shift 2 ;;
    --server) SERVER="$2"; shift 2 ;;
    --deploy-dir) DEPLOY_DIR="$2"; shift 2 ;;
    --releases) RELEASES="$2"; shift 2 ;;
    --apply) APPLY=1; shift ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
[ -n "$REVISION" ] || { echo "usage: $0 --revision SHA [--server user@host] [--apply]" >&2; exit 2; }
[ -n "$SERVER" ] || { echo "set --server or MS_DEPLOY_SERVER" >&2; exit 2; }

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OPTS=(-o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=10)
git -C "$REPO" fetch origin
TARGET="$(git -C "$REPO" rev-parse --verify --end-of-options "${REVISION}^{commit}")"
PUBLISHED="$(git -C "$REPO" branch -r --contains "$TARGET" --list 'origin/*')"
[ -n "$PUBLISHED" ] || { echo "Publish the commit to origin first." >&2; exit 1; }

BASE="$(ssh "${OPTS[@]}" "$SERVER" "cd $DEPLOY_DIR && if test -f $RELEASES/current; then cat $RELEASES/current; else git -C $DEPLOY_DIR rev-parse HEAD 2>/dev/null || echo missing; fi")"
if ! [[ "$BASE" =~ ^[a-f0-9]{40}$ ]]; then
  echo "Invalid live revision: $BASE" >&2
  exit 1
fi
echo "live $BASE -> $TARGET"
ID="$(python3 -c 'import uuid; print(uuid.uuid4().hex)')"
REMOTE="$RELEASES/$ID"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
SCOPE=(music_slideshow config styles tests systemd scripts/deploy_vm.py scripts/deploy-vm.ps1 scripts/deploy-vm.sh)
mapfile -t INCLUDED < <(git -C "$REPO" ls-tree --name-only "$TARGET" -- "${SCOPE[@]}")
printf '%s\n' "${INCLUDED[@]}" | grep -qx music_slideshow || { echo "Incomplete release" >&2; exit 1; }
git -C "$REPO" -c core.autocrlf=false archive -o "$TMP/release.tar.gz" "$TARGET" -- "${INCLUDED[@]}"
git -C "$REPO" ls-tree -r "$BASE" -- "${SCOPE[@]}" > "$TMP/base.txt"
ssh "${OPTS[@]}" "$SERVER" "umask 077 && mkdir -p $RELEASES && mkdir $REMOTE"
scp "${OPTS[@]}" "$TMP/release.tar.gz" "$TMP/base.txt" "$REPO/scripts/deploy_vm.py" "$SERVER:$REMOTE/"
MODE=plan
[ "$APPLY" -eq 1 ] && MODE=apply
ssh "${OPTS[@]}" "$SERVER" "cd $REMOTE && MS_DEPLOY_DIR=$DEPLOY_DIR $DEPLOY_DIR/.venv/bin/python -B deploy_vm.py $BASE $TARGET $MODE"

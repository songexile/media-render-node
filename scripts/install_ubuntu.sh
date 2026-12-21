#!/usr/bin/env bash
# CPU-only install of music_slideshow on Ubuntu (22.04 / 24.04 / Debian-likes).
#
# Target box: a small server, e.g. Intel i5, 8 GB RAM, NO GPU, ~30-50 GB free disk
# (the library images + CLIP weights ~0.6 GB + torch CPU ~0.2 GB + rendered videos add up).
# Rendering is CPU only (libx264 `veryfast`); CLIP scoring on CPU is slow but fine for a few hundred images.
#
# Safe to re-run: apt skips what is installed, the venv is reused, pip only changes what differs.
# Nothing is piped from the network into a shell; only distro packages (apt) and PyPI / the official PyTorch
# CPU wheel index are used.
#
# Usage (from the repo root):   bash scripts/install_ubuntu.sh
# Env knobs:  PYTHON=python3.12   VENV=.venv   SKIP_APT=1 (no sudo / already have the OS packages)
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
VENV="${VENV:-.venv}"
# Official PyTorch CPU-only wheel index (no CUDA libraries, a few hundred MB instead of several GB).
TORCH_CPU_INDEX="${TORCH_CPU_INDEX:-https://download.pytorch.org/whl/cpu}"

say() { printf '\n==> %s\n' "$*"; }

if [ "${SKIP_APT:-0}" != "1" ]; then
  say "OS packages (needs sudo)"
  SUDO=""
  [ "$(id -u)" -ne 0 ] && SUDO="sudo"
  $SUDO apt-get update
  # ffmpeg: render + clip decode. build-essential/pkg-config + libsndfile1: wheels with a source fallback
  # (soundfile, librosa deps). libgl1/libglib2.0-0: opencv-python on a headless server.
  $SUDO apt-get install -y --no-install-recommends \
    git ffmpeg build-essential pkg-config \
    python3 python3-venv python3-pip python3-dev \
    libsndfile1 libgl1 libglib2.0-0 ca-certificates
  # Ubuntu 24.04 ships Python 3.12; 22.04 only 3.10 (too old). Try 3.12 explicitly when present.
  $SUDO apt-get install -y --no-install-recommends python3.12 python3.12-venv python3.12-dev 2>/dev/null \
    || echo "python3.12 not in the apt sources; using the default python3 if it is >= 3.11"
fi

say "Python"
PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  for c in python3.12 python3.11 python3; do
    if command -v "$c" >/dev/null 2>&1; then PY="$c"; break; fi
  done
fi
[ -n "$PY" ] || { echo "no python3 found" >&2; exit 1; }
"$PY" - <<'PYEOF'
import sys
if sys.version_info < (3, 11):
    sys.exit(f"Python >= 3.11 required (3.12 recommended), found {sys.version.split()[0]}. "
             "On Ubuntu 22.04 install 3.12 (deadsnakes PPA) or use 24.04.")
print("using Python", sys.version.split()[0])
PYEOF

say "Virtualenv in $VENV"
[ -d "$VENV" ] || "$PY" -m venv "$VENV"
# shellcheck disable=SC1091
. "$VENV/bin/activate"
python -m pip install --upgrade pip wheel

say "App requirements (+ dev tools for tests/lint)"
pip install -r requirements.txt -r requirements-dev.txt

# torch + torchvision together, from the official CPU index, so pip never pulls the
# default CUDA build (several GB). Installing torch alone lets `open_clip_torch`
# pull a PyPI torchvision with the same version number that does not match the CPU
# torch (RuntimeError: operator torchvision::nms does not exist).
say "torch + torchvision (CPU wheels from $TORCH_CPU_INDEX)"
pip install torch torchvision --index-url "$TORCH_CPU_INDEX"

say "CLIP (open_clip) + yt-dlp"
pip install -r requirements-clip.txt   # torch/torchvision already satisfied by the CPU wheels above
# If open_clip pulled a same-version PyPI torchvision, put the matching CPU wheels back.
pip install --force-reinstall --no-deps torch torchvision --index-url "$TORCH_CPU_INDEX"
pip install --upgrade yt-dlp

say "Checks"
ffmpeg -version | head -1
python - <<'PYEOF'
import torch, torchvision, open_clip  # noqa: F401
print(
    "torch", torch.__version__,
    "torchvision", torchvision.__version__,
    "| cuda available:", torch.cuda.is_available(), "(expected False)",
)
if "+cpu" not in torch.__version__ or "+cpu" not in torchvision.__version__:
    raise SystemExit("torch/torchvision are not CPU wheels; re-run with the official CPU index")
PYEOF
[ -f .env ] || { cp .env.example .env && echo "created .env from .env.example: put your SERPAPI_KEY in it (never commit it)"; }

cat <<EOM

Done. Next:
  . $VENV/bin/activate
  python -m music_slideshow import-data /path/to/music_slideshow_data-YYYYMMDD.tar.gz   # from your other machine
  python -m music_slideshow render projects/<song>.yaml --preview
EOM

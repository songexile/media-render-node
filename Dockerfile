# music_slideshow, CPU only (no GPU, no CUDA). Build:  docker compose build   (or docker build -t music_slideshow .)
# The image holds code + styles/ + config/ + references/ only. Your library, media, audio, projects, out/ and
# .env are NEVER baked in: docker-compose.yml bind-mounts them (see .dockerignore).
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    HOME=/tmp \
    XDG_CACHE_HOME=/cache \
    TORCH_HOME=/cache/torch \
    HF_HOME=/cache/hf \
    NUMBA_CACHE_DIR=/tmp/numba

# ffmpeg: render + clip decode. libsndfile1: soundfile. libgl1/libglib2.0-0: opencv on a headless box.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg git libsndfile1 libgl1 libglib2.0-0 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv && mkdir -p /cache && chmod 777 /cache

WORKDIR /app
COPY requirements.txt requirements-dev.txt requirements-clip.txt ./

# torch + torchvision together from the official CPU-only wheel index, so pip never
# pulls the multi-GB CUDA build. Reinstall the CPU wheels after requirements-clip.txt
# in case open_clip replaced torchvision with a same-version PyPI build
# (RuntimeError: operator torchvision::nms does not exist).
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements.txt -r requirements-dev.txt -r requirements-clip.txt \
    && pip install --force-reinstall --no-deps torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install yt-dlp

COPY . .
CMD ["python", "-m", "music_slideshow", "--help"]

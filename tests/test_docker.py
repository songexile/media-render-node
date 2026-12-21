"""Docker files exist and are CPU-only / secret-free. The image is never built in CI."""

import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]


def test_dockerfile_is_cpu_only():
    d = (REPO / "Dockerfile").read_text()
    assert "download.pytorch.org/whl/cpu" in d and "ffmpeg" in d and "yt-dlp" in d
    for r in ("requirements.txt", "requirements-dev.txt", "requirements-clip.txt"):
        assert r in d
    code = "\n".join(x for x in d.splitlines() if not x.lstrip().startswith("#"))
    assert "cuda" not in code.lower()


def test_dockerignore_keeps_secrets_and_data_out():
    lines = {x.strip() for x in (REPO / ".dockerignore").read_text().splitlines()}
    assert {".env", ".venv/", "library/", "media/", "out/"} <= lines
    assert "!.env.example" in lines


def test_compose_mounts():
    c = yaml.safe_load((REPO / "docker-compose.yml").read_text())
    app = c["services"]["app"]
    mounts = {v.split(":")[1] for v in app["volumes"] if v.startswith("./")}
    assert {"/app/media", "/app/projects", "/app/out", "/app/library", "/app/styles"} <= mounts
    env = app["env_file"][0]
    assert env["path"] == ".env" and env["required"] is False  # optional, never needed to render


@pytest.mark.skipif(shutil.which("docker") is None, reason="docker not installed")
def test_compose_config_validates():
    r = subprocess.run(
        ["docker", "compose", "-f", str(REPO / "docker-compose.yml"), "config", "-q"],
        capture_output=True,
        text=True,
        cwd=REPO,
    )
    assert r.returncode == 0, r.stderr

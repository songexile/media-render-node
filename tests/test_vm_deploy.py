import subprocess
import tarfile
from pathlib import Path

import pytest

from scripts import deploy_vm as release


def setup_release(tmp_path, monkeypatch):
    live = tmp_path / "live"
    work = tmp_path / "upload"
    work.mkdir()
    monkeypatch.chdir(work)
    (live / "out/queue").mkdir(parents=True)
    path = Path("music_slideshow/example.py")
    dest = live / path
    dest.parent.mkdir()
    dest.write_text("old")
    Path("base.txt").write_text(f"100644 blob {release.blob(dest)}\t{path}\n")
    Path("new").write_text("new")
    with tarfile.open("release.tar.gz", "w:gz") as archive:
        archive.add("new", arcname=str(path))
    return live, dest


@pytest.mark.parametrize("mode", ["plan", "apply", "conflict", "failure"])
def test_deploy(tmp_path, monkeypatch, mode):
    live, dest = setup_release(tmp_path, monkeypatch)

    def health(*args, **kwargs):
        assert dest.read_text() == "new"
        if mode == "failure":
            raise subprocess.CalledProcessError(1, "health")

    monkeypatch.setattr(release.subprocess, "run", health)
    if mode == "conflict":
        dest.write_text("local")
        with pytest.raises(SystemExit, match="Live edits"):
            release.deploy(live, "a", "b", "apply")
    elif mode == "failure":
        with pytest.raises(subprocess.CalledProcessError):
            release.deploy(live, "a", "b", "apply")
    else:
        release.deploy(live, "a", "b", mode)
    assert dest.read_text() == {"apply": "new", "conflict": "local"}.get(mode, "old")
    assert Path("../current").exists() == (mode == "apply")


def test_redeploy_previous_revision(tmp_path, monkeypatch):
    live, dest = setup_release(tmp_path, monkeypatch)
    added = dest.with_name("added.py")
    added.write_text("added")
    with Path("base.txt").open("a") as f:
        f.write(f"100644 blob {release.blob(added)}\tmusic_slideshow/added.py\n")
    monkeypatch.setattr(release.subprocess, "run", lambda *args, **kwargs: None)
    release.deploy(live, "a", "b", "apply")
    assert not added.exists()
    assert Path("retired/music_slideshow/added.py").read_text() == "added"


def test_unsafe_path_is_refused(tmp_path, monkeypatch):
    live, dest = setup_release(tmp_path, monkeypatch)
    Path("base.txt").write_text(f"100644 blob {release.blob(dest)}\t../escape.py\n")
    with pytest.raises(SystemExit, match="Unsafe destination"):
        release.deploy(live, "a", "b", "plan")

"""Guarded SSH deploy helper: plan or apply a published commit onto a live VM checkout.

Run from the staging directory created by deploy-vm.ps1 / deploy-vm.sh. The live tree is
`$MS_DEPLOY_DIR` (default: ~/music_slideshow). Dry-run (`plan`) prints adds/updates/retires and
changes nothing. `apply` takes the queue lock, copies files, runs the health check, and rolls
back automatically if the health check fails.

Git blob hashes of the live files must match the recorded base revision; a local edit aborts.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from tempfile import NamedTemporaryFile

if sys.platform == "win32":
    LOCK_EX, LOCK_NB, LOCK_UN = 2, 4, 8

    def flock(fd: int, operation: int) -> None:
        return None

else:
    import fcntl

    LOCK_EX, LOCK_NB, LOCK_UN = fcntl.LOCK_EX, fcntl.LOCK_NB, fcntl.LOCK_UN

    def flock(fd: int, operation: int) -> None:
        fcntl.flock(fd, operation)


ALLOWED_TOP = {"music_slideshow", "tests", "styles", "config", "systemd"}
ALLOWED_FILES = {
    Path("scripts/deploy_vm.py"),
    Path("scripts/deploy-vm.ps1"),
    Path("scripts/deploy-vm.sh"),
}


def blob(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def install(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        tmp.write(src.read_bytes())
        tmp_name = tmp.name
    shutil.copymode(src, tmp_name)
    os.replace(tmp_name, dest)


def allowed(path: Path) -> bool:
    return path.parts[0] in ALLOWED_TOP or path in ALLOWED_FILES


def live_dir() -> Path:
    raw = os.environ.get("MS_DEPLOY_DIR", "").strip()
    return Path(raw).expanduser() if raw else Path.home() / "music_slideshow"


def health_cmd(live: Path) -> list[str]:
    custom = os.environ.get("MS_DEPLOY_HEALTH", "").strip()
    python = live / ".venv/bin/python"
    exe = str(python) if python.is_file() else sys.executable
    if custom:
        return custom.split()
    return [exe, "-B", "-m", "music_slideshow", "doctor"]


def deploy(live: Path, base: str, target: str, mode: str) -> None:
    marker = Path("../current")
    if marker.exists() and marker.read_text().strip() != base:
        raise SystemExit("Release changed during upload")
    old: dict[Path, str] = {}
    for line in Path("base.txt").read_text().splitlines():
        meta, name = line.split("\t", 1)
        old[Path(name)] = meta.split()[2]
    stage = Path("stage")
    stage.mkdir(exist_ok=True)
    with tarfile.open("release.tar.gz") as archive:
        for entry in archive:
            if not (entry.isfile() or entry.isdir()):
                raise SystemExit("Unsupported archive entry")
        archive.extractall(stage, filter="data")
    new = {p.relative_to(stage): blob(p) for p in stage.rglob("*") if p.is_file()}
    if not new:
        raise SystemExit("Empty release")
    changes: list[Path] = []
    for path in sorted(old.keys() | new.keys()):
        digest = new.get(path)
        dest = live / path
        if not allowed(path) or dest.resolve() != dest:
            raise SystemExit(f"Unsafe destination: {path}")
        if old.get(path) == digest:
            continue
        current = blob(dest) if dest.exists() else None
        if current == digest:
            continue
        if current != old.get(path):
            raise SystemExit(f"Live edits detected: {path}")
        print("retire" if digest is None else "update" if current else "add", path)
        changes.append(path)
    print(f"{len(changes)} file(s) to deploy")
    if mode != "apply":
        return
    updated: list[Path] = []
    backup = Path("backup")
    lock_path = live / "out/queue/.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        flock(lock.fileno(), LOCK_EX | LOCK_NB)
        try:
            for path in changes:
                dest = live / path
                if dest.exists():
                    install(dest, backup / path)
                    if blob(backup / path) != old.get(path):
                        raise RuntimeError(f"Concurrent edit: {path}")
                elif path in old:
                    raise RuntimeError(f"Missing file: {path}")
                if path not in new:
                    retired = Path("retired") / path
                    retired.parent.mkdir(parents=True, exist_ok=True)
                    dest.rename(retired)
                    updated.append(path)
                    continue
                install(stage / path, dest)
                updated.append(path)
                if blob(dest) != new[path]:
                    raise RuntimeError(f"Failed verification: {path}")
            subprocess.run(health_cmd(live), cwd=live, check=True)
            Path("revision").write_text(target + "\n")
            install(Path("revision"), marker)
        except BaseException:
            for path in reversed(updated):
                if path in old:
                    install(backup / path, live / path)
                else:
                    (live / path).unlink(missing_ok=True)
            raise
        finally:
            flock(lock.fileno(), LOCK_UN)
    print("Deployed", target, "backup directory", Path.cwd())


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base")
    p.add_argument("target")
    p.add_argument("mode", choices=("plan", "apply"))
    p.add_argument("--live", default=None, help="live checkout (default $MS_DEPLOY_DIR or ~/music_slideshow)")
    args = p.parse_args(argv)
    live = Path(args.live).expanduser() if args.live else live_dir()
    lock = Path("../deploy.lock")
    with lock.open("a") as handle:
        flock(handle.fileno(), LOCK_EX | LOCK_NB)
        deploy(live, args.base, args.target, args.mode)


if __name__ == "__main__":
    main()

"""export-data / import-data: move the learned state between machines as one tar.gz.

Packed (paths relative to the repo root): everything under `library/` (images, index.json, embeddings,
taste_model.npz / .json, query_stats.json, ...), `media/candidates/index.json` if present,
`media/clips/index.json` + `tags.yaml` + `*.tags.yaml` if present, and with `include_clips` the clip videos
themselves (can be large, so off by default). Never packed: `.env`, anything else.

Import is allow-listed: only those locations are written, nothing outside the project, no links or special
files, `.env` is never touched. Existing files in the allowed locations are overwritten.
"""

from __future__ import annotations

import datetime as _dt
import json
import tarfile
from pathlib import Path, PurePosixPath

from .clips import CLIP_EXTS
from .config import ConfigError

MANIFEST = "export_manifest.json"
ALLOWED_DIRS = ("library",)
ALLOWED_FILES = ("media/candidates/index.json", "media/clips/index.json", "media/clips/tags.yaml")
CLIPS_DIR = "media/clips"


def default_archive_name() -> str:
    return f"music_slideshow_data-{_dt.date.today():%Y%m%d}.tar.gz"


def _files_to_pack(root: Path, include_clips: bool) -> list[Path]:
    out: list[Path] = []
    lib = root / "library"
    if lib.is_dir():
        out += sorted(p for p in lib.rglob("*") if p.is_file() and not p.is_symlink())
    out += [root / f for f in ALLOWED_FILES if (root / f).is_file()]
    clips = root / CLIPS_DIR
    if clips.is_dir():
        out += sorted(clips.glob("*.tags.yaml"))
        if include_clips:
            out += sorted(p for p in clips.iterdir() if p.is_file() and p.suffix.lower() in CLIP_EXTS)
    return list(dict.fromkeys(out))


def export_data(root: Path, archive: Path | None = None, include_clips: bool = False) -> dict:
    """Write the tarball. Returns {archive, files, bytes, include_clips}."""
    root = Path(root)
    dest = Path(archive) if archive else Path(default_archive_name())
    if dest.is_dir():
        dest = dest / default_archive_name()
    files = _files_to_pack(root, include_clips)
    if not files:
        raise ConfigError(f"nothing to export: no library/ or media/clips/index.json under {root.resolve()}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "version": 1,
        "created": _dt.datetime.now().isoformat(timespec="seconds"),
        "include_clips": include_clips,
        "files": [p.relative_to(root).as_posix() for p in files],
    }
    tmp = dest.with_name(dest.name + ".part")
    with tarfile.open(tmp, "w:gz") as tar:
        data = json.dumps(manifest, indent=1).encode()
        info = tarfile.TarInfo(MANIFEST)
        info.size = len(data)
        import io

        tar.addfile(info, io.BytesIO(data))
        for p in files:
            tar.add(p, arcname=p.relative_to(root).as_posix(), recursive=False)
    tmp.replace(dest)
    return {
        "archive": str(dest),
        "files": len(files),
        "bytes": dest.stat().st_size,
        "include_clips": include_clips,
    }


def _allowed(name: str) -> bool:
    parts = PurePosixPath(name).parts
    if not parts or PurePosixPath(name).is_absolute() or ".." in parts or "" in parts or ".env" in parts:
        return False
    if name in ALLOWED_FILES:
        return True
    if parts[0] in ALLOWED_DIRS and len(parts) > 1:
        return True
    if name.startswith(CLIPS_DIR + "/") and len(parts) == 3:  # media/clips/<file>: tags or a clip video
        f = parts[2]
        return f.endswith(".tags.yaml") or PurePosixPath(f).suffix.lower() in CLIP_EXTS
    return False


def import_data(root: Path, archive: Path) -> dict:
    """Extract an export into `root`. Returns {extracted, skipped, files}; skipped = entries not allowed."""
    root = Path(root).resolve()
    archive = Path(archive)
    if not archive.is_file():
        raise ConfigError(f"archive not found: {archive}")
    extracted: list[str] = []
    skipped: list[str] = []
    try:
        tar = tarfile.open(archive, "r:*")
    except (tarfile.TarError, OSError) as e:
        raise ConfigError(f"cannot read {archive}: {e}") from None
    with tar:
        for m in tar:
            if m.name == MANIFEST:
                continue
            if not m.isfile() or not _allowed(
                m.name
            ):  # no dirs/links/devices, nothing outside the allow-list
                if not m.isdir():
                    skipped.append(m.name)
                continue
            target = (root / m.name).resolve()
            if root not in target.parents:
                skipped.append(m.name)
                continue
            src = tar.extractfile(m)
            if src is None:
                skipped.append(m.name)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with src, open(target, "wb") as f:
                while chunk := src.read(1 << 20):
                    f.write(chunk)
            extracted.append(m.name)
    return {"extracted": len(extracted), "skipped": skipped, "files": extracted}

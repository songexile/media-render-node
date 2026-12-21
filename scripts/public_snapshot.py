"""Build a one-commit public snapshot. Invoked by scripts/make_public_snapshot.sh."""

from __future__ import annotations

import fnmatch
import os
import shutil
import subprocess
import sys
from pathlib import Path

AUTHOR_NAME = "songexile"
AUTHOR_EMAIL = "26337237+songexile@users.noreply.github.com"
PUBLIC_REPO = "songexile/media-render-node"
PUBLIC_REMOTE = "https://github.com/songexile/media-render-node.git"

# Assembled at runtime so this file does not contain the private-deployment markers.
_NEEDLES = (
    ("192", ".168.", "178.", "152"),
    ("/home/", "hermes"),
    ("video", "dump"),
    ("smbcred_", "video", "dump"),
    ("prod", "goon", "years"),
    ("virtual", "goon", "bot"),
    ("@", "virtual", "goon", "bot"),
    ("user_", "song_", "3"),
    ("1", "visa"),
    ("rb", "nation"),
    ("127-", "emo"),
    ("heart", "breaker"),
    ("gmail", ".com"),
    ("aut", "uni"),
    ("the", "running", "beta"),
)

_REWRITES = (
    (("192", ".168.", "178.", "152"), "127.0.0.1"),
    (("/home/", "hermes"), "/home/operator"),
    (("smbcred_", "video", "dump"), "smbcred"),
    (("video", "dump"), "inbox"),
    (("user_", "song_", "3"), "demo_song"),
    (("1", "visa"), "track_a"),
    (("rb", "nation"), "track_b"),
    (("127-", "emo"), "track_c"),
    (("heart", "breaker"), "track_d"),
    (("prod", "goon", "years"), "example_creator"),
    (("virtual", "goon", "bot"), "review_bot"),
    (("gmail", ".com"), "example.com"),
)

PUBLIC_DOCS = {
    "public/README.md": "README.md",
    "public/docs/ARCHITECTURE.md": "docs/ARCHITECTURE.md",
    "public/docs/RUNBOOK.md": "docs/RUNBOOK.md",
    "public/docs/POSTMORTEM_EXAMPLE.md": "docs/POSTMORTEM_EXAMPLE.md",
}

TEXT_SUFFIXES = {
    ".py",
    ".md",
    ".yml",
    ".yaml",
    ".sh",
    ".ps1",
    ".txt",
    ".html",
    ".toml",
    ".cfg",
    ".ini",
    ".example",
    ".service",
    ".timer",
    ".conf",
}


def needles() -> list[bytes]:
    return ["".join(parts).encode() for parts in _NEEDLES]


def load_patterns(path: Path) -> list[tuple[bool, str]]:
    found: list[tuple[bool, str]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        neg = line.startswith("!")
        if neg:
            line = line[1:].strip()
        if line:
            found.append((neg, line.lstrip("/")))
    return found


def _glob_parts(pattern: str, rel: str) -> bool:
    pat, text = pattern.split("/"), rel.split("/")
    if len(pat) != len(text):
        return False
    return all(fnmatch.fnmatchcase(part, glob) for glob, part in zip(pat, text, strict=True))


def _hit(pattern: str, rel: str) -> bool:
    if pattern.endswith("/"):
        folder = pattern.rstrip("/")
        return rel == folder or rel.startswith(folder + "/")
    if "/" not in pattern:
        return fnmatch.fnmatchcase(rel, pattern) or any(
            fnmatch.fnmatchcase(part, pattern) for part in rel.split("/")
        )
    if _glob_parts(pattern, rel):
        return True
    return rel == pattern or rel.startswith(pattern.rstrip("/") + "/")


def ignored(rel: str, patterns: list[tuple[bool, str]]) -> bool:
    rel = rel.replace("\\", "/").lstrip("./")
    matched = False
    for neg, pattern in patterns:
        if _hit(pattern, rel):
            matched = not neg
    return matched


def git_env() -> dict[str, str]:
    env = os.environ.copy()
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_NAMESPACE", "GIT_PREFIX"):
        env.pop(key, None)
    env["GIT_AUTHOR_NAME"] = AUTHOR_NAME
    env["GIT_AUTHOR_EMAIL"] = AUTHOR_EMAIL
    env["GIT_COMMITTER_NAME"] = AUTHOR_NAME
    env["GIT_COMMITTER_EMAIL"] = AUTHOR_EMAIL
    return env


def run(cmd: list[str], cwd: Path, env: dict[str, str]) -> str:
    result = subprocess.run(cmd, cwd=cwd, env=env, text=True, capture_output=True)
    if result.returncode != 0:
        sys.stderr.write(result.stdout + result.stderr)
        raise SystemExit(result.returncode or 1)
    return result.stdout


def tracked(repo: Path) -> list[str]:
    out = subprocess.check_output(["git", "ls-files", "-z"], cwd=repo)
    names = [item.decode() for item in out.split(b"\0") if item]
    extra = subprocess.check_output(["git", "ls-files", "-z", "--others", "--exclude-standard"], cwd=repo)
    for item in extra.split(b"\0"):
        if item:
            names.append(item.decode())
    return sorted(set(names))


def resolve_dest(repo: Path, raw: str) -> Path:
    dest = Path(raw)
    if not dest.is_absolute():
        dest = Path.cwd() / dest
    if dest.exists():
        raise SystemExit(f"destination already exists: {dest}")
    parent = dest.parent.resolve()
    if not parent.is_dir():
        raise SystemExit(f"parent directory does not exist: {parent}")
    dest = (parent / dest.name).resolve()
    repo_r = repo.resolve()
    if dest == repo_r or repo_r in dest.parents:
        raise SystemExit("destination must be outside the source repository")
    return dest


def rewrite_text(text: str) -> str:
    for parts, repl in _REWRITES:
        text = text.replace("".join(parts), repl)
    return text


def install_public_docs(repo: Path, dest: Path) -> None:
    for src, target in PUBLIC_DOCS.items():
        source = repo / src
        if not source.is_file():
            raise SystemExit(f"missing public doc {src}")
        out = dest / target
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rewrite_text(source.read_text(encoding="utf-8")), encoding="utf-8")


def rewrite_tree(dest: Path) -> None:
    for path in dest.rglob("*"):
        if not path.is_file() or ".git" in path.parts:
            continue
        if path.suffix.lower() not in TEXT_SUFFIXES and path.name not in {
            "Dockerfile",
            "LICENSE",
            ".publicignore",
            ".gitignore",
            ".dockerignore",
            ".gitattributes",
        }:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        new = rewrite_text(text)
        if new != text:
            path.write_text(new, encoding="utf-8")


def drop_broken_tests(dest: Path) -> int:
    """Remove tests that still import a module the snapshot left out."""
    missing_mods = []
    for rel in (
        "music_slideshow/telegram_io.py",
        "music_slideshow/ig_insights.py",
        "music_slideshow/songs.py",
        "music_slideshow/songs_web.py",
        "music_slideshow/cli_songs.py",
        "music_slideshow/scraper/__init__.py",
    ):
        if not (dest / rel).is_file():
            missing_mods.append(rel)
    if not missing_mods:
        return 0
    markers = (
        "telegram_io",
        "ig_insights",
        "songs_web",
        "cli_songs",
        "music_slideshow.songs",
        "from music_slideshow import songs",
        "scraper",
    )
    dropped = 0
    tests = dest / "tests"
    if not tests.is_dir():
        return 0
    for path in list(tests.glob("test_*.py")):
        text = path.read_text(encoding="utf-8")
        if any(marker in text for marker in markers):
            path.unlink()
            dropped += 1
    changed = True
    while changed:
        changed = False
        present = {p.stem for p in tests.glob("test_*.py")}
        for path in list(tests.glob("test_*.py")):
            for line in path.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if stripped.startswith("import test_") or stripped.startswith("from test_"):
                    mod = stripped.split()[1].split(".")[0]
                    if mod not in present:
                        path.unlink()
                        dropped += 1
                        changed = True
                        break
    return dropped


def format_snapshot(repo: Path, dest: Path) -> None:
    """Rewrites can shorten lines; keep the snapshot ruff-clean."""
    ruff = repo / ".venv" / "bin" / "ruff"
    exe = str(ruff) if ruff.is_file() else "ruff"
    subprocess.run([exe, "format", "."], cwd=dest, check=False, capture_output=True)


def leak_scan(dest: Path) -> list[str]:
    bad: list[str] = []
    wanted = needles()
    for path in dest.rglob("*"):
        if not path.is_file() or ".git" in path.relative_to(dest).parts:
            continue
        data = path.read_bytes()
        if any(needle in data for needle in wanted):
            bad.append(path.relative_to(dest).as_posix())
    return bad


def main() -> None:
    repo = Path(sys.argv[1]).resolve()
    dest = resolve_dest(repo, sys.argv[2])
    ignore_file = repo / ".publicignore"
    if not ignore_file.is_file():
        raise SystemExit(f"missing {ignore_file}")
    patterns = load_patterns(ignore_file)
    copied = 0
    skipped = 0
    dest.mkdir()
    for rel in tracked(repo):
        if ignored(rel, patterns):
            skipped += 1
            continue
        src = repo / rel
        if not src.is_file():
            continue
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)
        copied += 1
    install_public_docs(repo, dest)
    rewrite_tree(dest)
    dropped = drop_broken_tests(dest)
    format_snapshot(repo, dest)
    (dest / "projects").mkdir(exist_ok=True)
    (dest / "projects" / ".gitkeep").write_text("", encoding="utf-8")
    (dest / "styles").mkdir(exist_ok=True)
    if not (dest / "styles" / "default.yaml").is_file():
        raise SystemExit("snapshot is missing styles/default.yaml")
    env = git_env()
    git = [
        "git",
        "-c",
        "commit.gpgsign=false",
        "-c",
        "commit.template=",
        "-c",
        f"user.name={AUTHOR_NAME}",
        "-c",
        f"user.email={AUTHOR_EMAIL}",
    ]
    run(git + ["init", "-b", "main"], dest, env)
    run(git + ["add", "-A"], dest, env)
    message = (
        f"Initial public snapshot of {PUBLIC_REPO}\n\n"
        "Infrastructure and CPU render demo. Private operator notes, personal media,\n"
        "and the posting layer are left out. History starts here.\n"
        f"Remote: {PUBLIC_REMOTE}\n"
    )
    run(git + ["commit", "--no-gpg-sign", "-m", message], dest, env)
    ident = run(git + ["log", "-1", "--format=%an%n%ae%n%cn%n%ce"], dest, env).splitlines()
    expect = [AUTHOR_NAME, AUTHOR_EMAIL, AUTHOR_NAME, AUTHOR_EMAIL]
    if ident != expect:
        raise SystemExit(f"unexpected commit identity: {ident}")
    parents = run(git + ["rev-list", "--parents", "-n", "1", "HEAD"], dest, env).split()
    if len(parents) != 1:
        raise SystemExit(f"snapshot commit is not a root commit: {parents}")
    bad = leak_scan(dest)
    if bad:
        raise SystemExit("private marker still in snapshot:\n" + "\n".join(bad))
    sha = run(git + ["rev-parse", "--short", "HEAD"], dest, env).strip()
    print(f"snapshot: {copied} files, excluded {skipped}, dropped {dropped} tests, commit {sha} -> {dest}")


if __name__ == "__main__":
    main()

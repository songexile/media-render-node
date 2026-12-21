import io
import json
import tarfile

import pytest

from music_slideshow import transfer as TR
from music_slideshow.cli import main
from music_slideshow.config import ConfigError


def make_tree(root):
    (root / "library" / "images" / "night_city").mkdir(parents=True)
    (root / "library" / "images" / "night_city" / "a.jpg").write_bytes(b"jpg-a")
    (root / "library" / "index.json").write_text('{"images": {}}')
    (root / "library" / "taste_model.npz").write_bytes(b"npz")
    (root / "library" / "query_stats.json").write_text("{}")
    (root / "media" / "candidates").mkdir(parents=True)
    (root / "media" / "candidates" / "index.json").write_text("{}")
    (root / "media" / "candidates" / "big.jpg").write_bytes(b"not packed")
    (root / "media" / "clips").mkdir(parents=True)
    (root / "media" / "clips" / "index.json").write_text('{"clips": {}}')
    (root / "media" / "clips" / "tags.yaml").write_text("a.mp4:\n  has_person: true\n")
    (root / "media" / "clips" / "a.mp4").write_bytes(b"video")
    (root / "media" / "clips" / "a.mp4.tags.yaml").write_text("setting: gym\n")
    (root / ".env").write_text("SERPAPI_KEY=secret\n")


def names(path):
    with tarfile.open(path) as t:
        return sorted(m.name for m in t)


def test_export_default_excludes_videos_and_env(tmp_path):
    src = tmp_path / "a"
    src.mkdir()
    make_tree(src)
    res = TR.export_data(src, tmp_path / "x.tar.gz")
    n = names(res["archive"])
    assert "library/index.json" in n and "library/taste_model.npz" in n and "library/query_stats.json" in n
    assert "library/images/night_city/a.jpg" in n and "media/candidates/index.json" in n
    assert (
        "media/clips/index.json" in n and "media/clips/tags.yaml" in n and "media/clips/a.mp4.tags.yaml" in n
    )
    assert "media/clips/a.mp4" not in n and ".env" not in n and "media/candidates/big.jpg" not in n
    assert "media/clips/a.mp4" in names(
        TR.export_data(src, tmp_path / "y.tar.gz", include_clips=True)["archive"]
    )


def test_roundtrip_keeps_env(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    make_tree(a)
    arc = TR.export_data(a, tmp_path / "x.tar.gz", include_clips=True)["archive"]
    (b / ".env").write_text("MINE=1\n")
    res = TR.import_data(b, arc)
    assert res["skipped"] == [] and res["extracted"] >= 8
    assert (b / "library" / "images" / "night_city" / "a.jpg").read_bytes() == b"jpg-a"
    assert (b / "media" / "clips" / "a.mp4").read_bytes() == b"video"
    assert (b / "media" / "clips" / "tags.yaml").exists()
    assert (b / ".env").read_text() == "MINE=1\n"


def test_import_refuses_unsafe_members(tmp_path):
    arc = tmp_path / "evil.tar.gz"
    with tarfile.open(arc, "w:gz") as t:

        def add(name, data=b"x", typ=tarfile.REGTYPE, link=""):
            i = tarfile.TarInfo(name)
            i.size = len(data) if typ == tarfile.REGTYPE else 0
            i.type = typ
            i.linkname = link
            t.addfile(i, io.BytesIO(data) if typ == tarfile.REGTYPE else None)

        add("library/ok.json")
        add("../escape.txt")
        add("/abs.txt")
        add(".env", b"SERPAPI_KEY=evil")
        add("library/../../escape2.txt")
        add("library/link", typ=tarfile.SYMTYPE, link="/etc/passwd")
        add("src/other.py")
        add("media/clips/sub/deep.mp4")
        add("media/clips/readme.txt")
    root = tmp_path / "repo"
    root.mkdir()
    (root / ".env").write_text("keep\n")
    res = TR.import_data(root, arc)
    assert res["files"] == ["library/ok.json"]
    assert len(res["skipped"]) == 8
    assert (root / ".env").read_text() == "keep\n"
    assert not (tmp_path / "escape.txt").exists() and not (tmp_path / "escape2.txt").exists()
    assert not (root / "src").exists() and not (root / "library" / "link").exists()


def test_errors(tmp_path):
    with pytest.raises(ConfigError, match="nothing to export"):
        TR.export_data(tmp_path, tmp_path / "x.tar.gz")
    with pytest.raises(ConfigError, match="not found"):
        TR.import_data(tmp_path, tmp_path / "nope.tar.gz")
    bad = tmp_path / "bad.tar.gz"
    bad.write_bytes(b"not a tar")
    with pytest.raises(ConfigError, match="cannot read"):
        TR.import_data(tmp_path, bad)


def test_cli_export_import(tmp_path, monkeypatch, capsys):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    make_tree(a)
    monkeypatch.chdir(a)
    assert main(["--json", "export-data", str(tmp_path / "d.tar.gz")]) == 0
    assert json.loads(capsys.readouterr().out)["files"] >= 7
    monkeypatch.chdir(b)
    assert main(["--json", "import-data", str(tmp_path / "d.tar.gz")]) == 0
    assert json.loads(capsys.readouterr().out)["extracted"] >= 7
    assert (b / "library" / "index.json").exists()
    assert main(["--json", "import-data", str(tmp_path / "missing.tar.gz")]) == 2

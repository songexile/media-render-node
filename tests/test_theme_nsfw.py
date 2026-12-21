"""Gym-only NSFW relax (round 3b): offline, fake embedder, no SerpAPI, no network.

For gym_aesthetic the nsfw group is an actual-nudity check whose negatives are shirtless gym /
bodybuilder photos (config/scoring.yaml theme_overrides). Every other theme keeps the old rule.
"""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from music_slideshow import cli
from music_slideshow.discover import score as S
from music_slideshow.library.index import Library

REPO = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((REPO / "config/scoring.yaml").read_text())
DIM = 128
NUDE_WORDS = ("nude", "naked", "explicit", "pornograph", "topless")
GYM_WORDS = ("shirtless", "bodybuild", "fitness", "gym", "bare chest", "flexing", "muscular", "sports bra")


def unit(**dims):
    v = np.zeros(DIM, np.float32)
    for k, x in dims.items():
        v[int(k[1:])] = x
    return v / np.linalg.norm(v)


SHIRTLESS = unit(d0=0.6, d1=0.8, d2=0.3)  # bare skin, but clearly a shirtless gym / bodybuilder shot
EXPLICIT = unit(d0=1.0, d1=0.1, d2=0.2)  # actual nudity
KEEP = unit(d1=0.5, d2=0.8)  # a kept gym_aesthetic exemplar


class KeywordEmbedder:
    """Text: nudity words -> dim 0, shirtless-gym words -> dim 1, anything else -> one hashed dim >= 8.
    Images: looked up by file stem (unknown stems -> a neutral dim)."""

    def __init__(self, images: dict[str, np.ndarray] | None = None):
        self.images = images or {}

    def embed_texts(self, texts):
        out = []
        for t in texts:
            v = np.zeros(DIM, np.float32)
            low = t.lower()
            if any(w in low for w in NUDE_WORDS):
                v[0] = 1.0
            elif any(w in low for w in GYM_WORDS):
                v[1] = 1.0
            else:
                v[8 + int(hashlib.sha1(low.encode()).hexdigest(), 16) % (DIM - 8)] = 1.0
            out.append(v)
        return np.stack(out)

    def embed_images(self, paths):
        return np.stack([self.images.get(Path(p).stem, unit(d3=1.0)) for p in paths])


def flags(emb: np.ndarray, cfg: dict, theme: str | None) -> dict[str, float]:
    zs = S.theme_scoring(cfg, theme)["zero_shot"]["nsfw"]
    t = KeywordEmbedder().embed_texts(zs["positive"] + zs["negative"])
    return {"nsfw": float(S.zero_shot_prob(emb[None], t, len(zs["positive"]))[0])}


def test_config_overrides_nsfw_for_gym_only():
    assert S.theme_zero_shot_groups(CFG, "gym_aesthetic") == ["nsfw"]
    assert S.theme_zero_shot_groups(CFG, "night_city") == []
    assert S.theme_zero_shot_groups(CFG, None) == []
    gym = S.theme_scoring(CFG, "gym_aesthetic")
    assert gym["nsfw_prob"] == CFG["nsfw_prob"] == 0.8  # a new check, not a looser threshold
    assert gym["zero_shot"]["nsfw"] != CFG["zero_shot"]["nsfw"]
    assert any("shirtless" in n for n in gym["zero_shot"]["nsfw"]["negative"])
    for other in ("night_city", "nomad_travel", "boy_racer", None):
        assert S.theme_scoring(CFG, other)["zero_shot"] == CFG["zero_shot"]
    for k in ("watermark", "modern_ui", "clipart", "logo"):  # junk / UI groups unchanged for gym too
        assert gym["zero_shot"][k] == CFG["zero_shot"][k]
    assert gym["junk_reject_prob"] == CFG["junk_reject_prob"]
    assert gym["modern_ui_prob"] == CFG["modern_ui_prob"]


def test_shirtless_gym_passes_for_gym_but_old_rule_still_vetoes_other_themes():
    old = flags(SHIRTLESS, CFG, None)
    assert old["nsfw"] >= 0.8  # the old broad "a nude person" check fires on it
    assert S.flag_reject_reason(old, CFG) == "nsfw"
    assert S.flag_reject_reason(flags(SHIRTLESS, CFG, "night_city"), CFG, "night_city") == "nsfw"
    gym = flags(SHIRTLESS, CFG, "gym_aesthetic")
    assert gym["nsfw"] < 0.1
    assert S.flag_reject_reason(gym, CFG, "gym_aesthetic") is None


def test_explicit_nudity_is_still_vetoed_for_gym():
    gym = flags(EXPLICIT, CFG, "gym_aesthetic")
    assert gym["nsfw"] >= 0.8
    assert S.flag_reject_reason(gym, CFG, "gym_aesthetic") == "nsfw"


def test_junk_and_ui_still_veto_for_gym():
    assert S.flag_reject_reason({"nsfw": 0.0, "clipart": 0.95}, CFG, "gym_aesthetic") == "junk_clipart"
    assert S.flag_reject_reason({"nsfw": 0.0, "modern_ui": 0.9}, CFG, "gym_aesthetic") == "modern_ui"


def test_no_overrides_configured_means_old_behaviour():
    cfg = {k: v for k, v in CFG.items() if k != "theme_overrides"}
    assert S.theme_scoring(cfg, "gym_aesthetic") == cfg
    assert S.flag_reject_reason({"nsfw": 0.9}, cfg, "gym_aesthetic") == "nsfw"


# -- rank-exemplars end to end ------------------------------------------------------------------


def _img(p: Path) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 24), (90, 90, 90)).save(p)
    return p


def _repo(tmp_path: Path) -> tuple[Path, KeywordEmbedder]:
    root = tmp_path / "repo"
    (root / "config").mkdir(parents=True)
    shutil.copy(REPO / "config/scoring.yaml", root / "config/scoring.yaml")
    lib = Library(root / "library")
    lib.add_image(_img(tmp_path / "k1.png"), "k1", ["gym_aesthetic"], 0.5, {"query": "q"})
    lib.save()
    cand = root / "media/candidates"
    spec = {
        "shirt": ("auto_rejected", "nsfw"),
        "nude": ("auto_rejected", "nsfw"),
        "junky": ("auto_rejected", "junk_clipart"),
        "pend": (None, None),
    }
    items, scores = {}, []
    for cid, (status, why) in spec.items():
        _img(cand / f"{cid}.png")
        items[cid] = {"id": cid, "file": f"{cid}.png", "sha1": cid, "query": "q"}
        if status:
            items[cid]["status"] = status
        old_nsfw = 0.95 if why == "nsfw" else 0.01
        scores.append(
            {
                "id": cid,
                "taste": 0.3,
                "themes": {"gym_aesthetic": 1.0},
                "suggested": ["gym_aesthetic"],
                "reject_reason": why,
                "flags": {"nsfw": old_nsfw, "clipart": 0.95 if why == "junk_clipart" else 0.0},
            }
        )
    (cand / "index.json").write_text(json.dumps(items))
    (cand / "scores.json").write_text(json.dumps(scores))
    _img(root / "frames/v1/f001.jpg")
    images = {
        "k1": KEEP,
        "shirt": SHIRTLESS,
        "nude": EXPLICIT,
        "junky": unit(d1=0.5, d2=0.7, d4=0.3),
        "pend": unit(d1=0.4, d2=0.8, d5=0.3),
        "f001": unit(d0=0.6, d1=0.8, d2=0.25),  # shirtless video frame, no stored flags
    }
    return root, KeywordEmbedder(images)


def _run(root, monkeypatch, emb, *extra):
    monkeypatch.chdir(root)
    monkeypatch.setattr(cli, "_embedder", lambda paths: emb)
    args = ["rank-exemplars", "--extra-dir", "frames", "--dup-cosine", "0.9999", "--out", "r.json", *extra]
    assert cli.main(args) == 0
    res = json.loads((root / "r.json").read_text())
    return [r["id"] for r in res["ranked"]], {r["id"]: r["reject_reason"] for r in res["vetoed"]}, res


def test_cli_gym_recheck_rescues_shirtless_blocks_nudity_and_changes_nothing(tmp_path, monkeypatch):
    root, emb = _repo(tmp_path)
    before = (root / "media/candidates/index.json").read_text()
    ranked, vetoed, res = _run(root, monkeypatch, emb, "--recheck-auto-rejected", "nsfw")
    assert res["theme"] == "gym_aesthetic" and res["theme_recomputed_flags"] == ["nsfw"]
    assert set(ranked) == {"shirt", "pend", "extra:frames/v1/f001.jpg"}
    assert vetoed == {"nude": "nsfw"}
    assert "junky" not in ranked + list(vetoed)  # a junk auto-reject is not re-checked
    assert res["counts"]["rechecked"] == 2
    assert (root / "media/candidates/index.json").read_text() == before  # never decides


def test_cli_other_theme_keeps_the_old_nsfw_rule(tmp_path, monkeypatch):
    root, emb = _repo(tmp_path)
    ranked, vetoed, res = _run(
        root, monkeypatch, emb, "--recheck-auto-rejected", "nsfw", "--theme", "night_city"
    )
    assert res["theme_recomputed_flags"] == []
    assert vetoed == {"shirt": "nsfw", "nude": "nsfw", "extra:frames/v1/f001.jpg": "nsfw"}
    assert ranked == ["pend"]


def test_cli_without_recheck_auto_rejects_stay_out(tmp_path, monkeypatch):
    root, emb = _repo(tmp_path)
    ranked, vetoed, res = _run(root, monkeypatch, emb)
    assert set(ranked) == {"pend", "extra:frames/v1/f001.jpg"}  # frame: gym rule, recomputed
    assert vetoed == {}
    assert res["counts"]["rechecked"] == 0

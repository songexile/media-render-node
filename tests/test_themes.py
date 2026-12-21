"""The themes: the original five stay, gym_aesthetic is the sixth, neon_rain_city (MC-33) the seventh,
aero_nature + aero_city (MC-33b) the eighth and ninth."""

from pathlib import Path

import yaml

from music_slideshow.discover import queries as Q

ROOT = Path(__file__).resolve().parents[1]
FIVE = ["night_city", "nomad_travel", "hustler_tech", "boy_racer", "cold_east"]


def load(name):
    return yaml.safe_load((ROOT / "config" / name).read_text(encoding="utf-8"))


def test_six_themes_in_themes_and_queries():
    themes, q = load("themes.yaml")["themes"], load("queries.yaml")["themes"]
    assert list(themes)[:5] == FIVE and "gym_aesthetic" in themes
    assert (
        set(themes) == set(q) == {*FIVE, "gym_aesthetic", "neon_rain_city", "aero_nature", "aero_city"}
    )  # MC-33, MC-33b
    g = themes["gym_aesthetic"]
    assert len(g["prompts"]) >= 4 and g["keywords"]
    text = " ".join(g["prompts"]).lower()
    for word in ("gym", "mirror selfie", "locker room", "bodybuilding", "club"):
        assert word in text
    for t in q.values():
        assert t["subjects"] and t["places"] and t["explore"]


def test_gym_queries_generate_offline_with_era_filters():
    templates = load("queries.yaml")
    out = Q.generate(templates, "gym_aesthetic", 12)
    assert out and all(t == "gym_aesthetic" for t, _ in out)
    assert all("before:20" in qy for _, qy in out)  # 2000s/2010s-era filters; nothing is searched here

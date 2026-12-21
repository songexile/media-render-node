"""User decision 29 Nov: in image mode the first still lasts exactly as long as every other still (1 beat on
the default every-beat grid). No hero hold, no hero return after a flash burst. Frame rounding only."""

import pytest
from test_beats import make_analysis
from test_hook import cfg_for

from music_slideshow import hook as HK
from music_slideshow import render as R
from music_slideshow.config import HookConfig
from music_slideshow.visuals.media import list_images

BPM, FPS = 145, 30
BEAT = 60 / BPM


def plan_for(click_wav, image_dir, **kw):
    a = make_analysis(BPM)
    cfg = cfg_for(click_wav, image_dir, start=16 * BEAT, length=20 * BEAT, min_gap_beats=0.5, bpm=BPM, **kw)
    return cfg, a, R.build_plan(cfg, a, list_images(image_dir), 2, "stretch")


def frames_of(shot) -> int:
    return R.cut_frame(shot.end, FPS) - R.cut_frame(shot.start, FPS)


CASES = [
    dict(cut_mode="beats", loop=True),
    dict(cut_mode="beats", loop=False),
    dict(cut_every="1", loop=True),
    dict(cut_mode="beats", loop=True, hook=HookConfig(flash_intro=True)),
    dict(cut_mode="beats", loop=True, hook=HookConfig(flash_intro=True, flash_burst=3)),
    dict(cut_mode="beats", loop=True, hook=HookConfig(flash_intro=True, flash_burst=6)),
]


@pytest.mark.parametrize("kw", CASES)
def test_first_still_equals_every_other_still(click_wav, image_dir, kw):
    cfg, a, plan = plan_for(click_wav, image_dir, **kw)
    fp = HK.flash_plan(cfg, a)
    n_burst = fp[1] if fp else 0
    body = plan.shots[n_burst + 1 :]
    first = plan.shots[0]
    assert first.end - first.start == pytest.approx(BEAT, abs=1e-3)  # exactly one beat
    durs = [s.end - s.start for s in body]
    assert durs == pytest.approx([BEAT] * len(durs), abs=1e-3)  # every other full shot: one beat
    # rendered frames (nearest-frame cuts): shot 1 within one frame of every other still
    f1 = frames_of(first)
    assert all(abs(frames_of(s) - f1) <= 1 for s in body)
    # no other opener shot (burst) is longer than shot 1
    assert all(s.end - s.start <= first.end - first.start + 1e-3 for s in plan.shots[1 : n_burst + 1])


@pytest.mark.parametrize("burst", [3, 4, 5, 6])
def test_flash_never_reshows_the_hero(click_wav, image_dir, burst):
    _, _, plan = plan_for(
        click_wav, image_dir, loop=True, hook=HookConfig(flash_intro=True, flash_burst=burst)
    )
    order = plan.image_order()
    hero = order[0]
    assert hero not in order[1 : burst + 2]  # not in the burst, not right after it
    on_screen = sum(sh.end - sh.start for sh in plan.shots[: burst + 3] if sh.image.name == hero)
    assert on_screen == pytest.approx(BEAT, abs=1e-3)  # hero on screen exactly one beat in the opener
    assert all(s.end - s.start >= BEAT / 4 - 1e-3 for s in plan.shots)  # no strobe

import numpy as np
import pytest

from music_slideshow.config import LookConfig
from music_slideshow.visuals import media as M


@pytest.mark.parametrize("size", [(400, 300), (100, 80), (300, 900), (1600, 1200)])
@pytest.mark.parametrize("kind", ["full", "framed"])
def test_layout_sizes(size, kind):
    img = (np.random.default_rng(1).random((size[1], size[0], 3)) * 255).astype(np.uint8)
    out = M.layout(img, kind, 270, 480)
    assert out.shape == (480, 270, 3) and out.dtype == np.uint8


def test_era_look_deterministic_and_shape():
    img = (np.random.default_rng(1).random((120, 160, 3)) * 255).astype(np.uint8)
    a = M.era_look(img, np.random.default_rng(5), LookConfig())
    b = M.era_look(img, np.random.default_rng(5), LookConfig())
    assert a.shape == img.shape and np.array_equal(a, b)


def test_stretch_fills_exactly_and_distorts():
    img = np.zeros((300, 400, 3), np.uint8)
    img[:, :200] = 255  # left half white
    out = M.layout(img, "stretch", 270, 480)
    assert out.shape == (480, 270, 3)
    # whole image is visible (no crop, no bars): left half white, right half black, edge to edge
    assert out[:, :60].min() > 200 and out[:, -60:].max() < 50


def test_crop_has_no_bars_and_cuts_sides():
    img = np.zeros((300, 400, 3), np.uint8)
    img[:, :100] = 255  # outer left quarter: cropped away by centre crop to 9:16
    out = M.layout(img, "full", 270, 480)
    assert out.max() < 50

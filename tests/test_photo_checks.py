"""Tests for listright/photo_checks.py.

Images are generated here (data/ is not in git, so CI can't see real photos).
Real-photo thresholds are documented next to each constant in photo_checks.py.
"""

import cv2
import numpy as np
import pytest

from listright.photo_checks import (
    BLUR_MIN, check_photo, blur_score, brightness, fill_ratio, longest_side,
)


@pytest.fixture
def sharp():
    """1200x900 photo-like texture: random gray 6-px blocks with hard edges."""
    rng = np.random.default_rng(0)
    blocks = rng.integers(30, 225, size=(150, 200), dtype=np.uint8)
    gray = cv2.resize(blocks, (1200, 900), interpolation=cv2.INTER_NEAREST)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def codes(image, mask=None):
    return [p.code for p in check_photo(image, mask)]


def test_sharp_photo_passes(sharp):
    assert codes(sharp) == []


def test_blurry_photo_is_flagged(sharp):
    blurry = cv2.GaussianBlur(sharp, (0, 0), 8)
    assert blur_score(blurry) < BLUR_MIN < blur_score(sharp)
    assert codes(blurry) == ["blurry"]


def test_dark_photo_says_dark_not_blurry(sharp):
    dark = (sharp * 0.15).astype(np.uint8)
    assert codes(dark) == ["too_dark"]


def test_blown_out_photo_is_flagged(sharp):
    bright = sharp.copy()
    bright[:400] = 255  # top 44% pure white
    assert "too_bright" in codes(bright)


def test_low_resolution_is_flagged(sharp):
    small = cv2.resize(sharp, (320, 240), interpolation=cv2.INTER_NEAREST)
    assert longest_side(small) == 320
    assert "low_resolution" in codes(small)


def test_brightness_values():
    mean, clipped = brightness(np.full((100, 100, 3), 255, np.uint8))
    assert mean == 255 and clipped == 1.0


def test_fill_ratio_quarter():
    mask = np.zeros((100, 100), bool)
    mask[:50, :50] = True
    assert fill_ratio(mask) == pytest.approx(0.25)


def test_tiny_item_is_flagged_only_with_mask(sharp):
    mask = np.zeros(sharp.shape[:2], bool)
    mask[:30, :30] = True  # 0.08% of the frame
    assert codes(sharp) == []
    assert codes(sharp, mask) == ["item_too_small"]

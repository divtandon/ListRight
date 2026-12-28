"""Tests for the OpenCV parts of listright/cutout.py (SAM itself is measured
by hand on real photos; it needs a 150 MB model that CI doesn't download)."""

import numpy as np

from listright.cutout import clean_mask, distinct_options, on_white, pick_mask, preview, smooth_edge


def square(size=200, lo=50, hi=150):
    m = np.zeros((size, size), bool)
    m[lo:hi, lo:hi] = True
    return m


def test_pick_mask_prefers_whole_item_over_high_score_part():
    part, whole = np.zeros((100, 100), bool), np.zeros((100, 100), bool)
    part[40:50, 40:50] = True
    whole[10:90, 10:90] = True
    # Mirrors the real chair: the part scores 0.72, the whole chair 0.12.
    picked = pick_mask(np.stack([whole, part]), np.array([0.12, 0.72]))
    assert picked is not None and picked.sum() == whole.sum()


def test_pick_mask_skips_whole_scene_mask():
    scene, item = np.ones((100, 100), bool), square(100, 30, 70)
    picked = pick_mask(np.stack([scene, item]), np.array([0.9, 0.5]))
    assert picked.sum() == item.sum()


def test_outline_options_skip_the_scene_empty_masks_and_near_copies():
    item, wall = square(100, 30, 70), np.zeros((100, 100), bool)
    wall[:60] = True                         # the tap's item spilled onto the wall
    copy = item.copy(); copy[30, 30] = False  # SAM's near-identical twin of the item
    masks = np.stack([np.ones((100, 100), bool), item, copy, wall, np.zeros((100, 100), bool)])
    assert [i for i, _ in distinct_options(masks)] == [3, 1]   # biggest first, as pick_mask defaults


def test_preview_is_small_and_on_white():
    image, mask = np.zeros((400, 800, 3), np.uint8), np.zeros((400, 800), bool)
    mask[100:300, 200:600] = True
    small = preview(image, mask)
    assert small.shape[1] <= 160 and small[0, 0].tolist() == [255, 255, 255]  # margin is white


def test_preview_of_a_thin_tall_outline_stays_small():
    image, mask = np.zeros((4000, 3000, 3), np.uint8), np.zeros((4000, 3000), bool)
    mask[:, 1500] = True                       # 1 px wide, the whole photo tall
    assert max(preview(image, mask).shape[:2]) <= 160 * 1.1   # (+ the white margin)


def test_clean_mask_fills_hole():
    m = square()
    m[95:105, 95:105] = False
    assert clean_mask(m).sum() == square().sum()


def test_clean_mask_drops_stray_speck():
    m = square()
    m[5:8, 5:8] = True
    assert clean_mask(m).sum() == square().sum()


def test_clean_mask_keeps_real_gaps():
    m = square()
    m[80:120, 80:120] = False  # 16% of the item: the space between legs, not glare
    out = clean_mask(m)
    assert not out[85:115, 85:115].any() and out.sum() < square().sum() * 0.9


def test_clean_mask_keeps_every_item_of_a_set():
    m = np.zeros((200, 200), bool)
    m[20:80, 20:80] = True    # jar 1
    m[20:80, 120:180] = True  # jar 2, a separate blob
    assert clean_mask(m).sum() == m.sum()


def test_on_white_background_is_white_and_cropped():
    img = np.zeros((200, 200, 3), np.uint8)  # black item on black photo
    out = on_white(img, square())
    assert out.shape[:2] == (110, 110)       # 100 px item + 5% margin each side
    assert (out[0, 0] == 255).all()          # corner is background -> white
    assert (out[55, 55] == 0).all()          # center is the item


def test_smooth_edge_rounds_off_grid_steps():
    # A diagonal edge drawn on SAM's 256x256 grid and scaled up: 8 px stairs on a 2048 px image.
    n, cell = 2048, 2048 // 256
    blocks = np.arange(n) // cell
    stairs = np.where(np.add.outer(blocks, blocks) < 256, 1.0, -1.0)  # >0 = item, like SAM scores
    out = smooth_edge(stairs)

    def wobble(mask):  # a straight diagonal edge has a constant row + edge column
        along = (mask.sum(axis=1) + np.arange(n))[2 * cell:-2 * cell]
        return along.max() - along.min()

    assert out[100, 100] and not out[-100, -100]
    assert wobble(out) < wobble(stairs > 0) / 2

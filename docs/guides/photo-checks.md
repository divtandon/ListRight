# Guide: `listright/photo_checks.py`

You write this file by hand. This guide explains each idea and breaks the work into small steps. It has no solution code on purpose.

**Goal:** given a photo (and later the item mask), return a list of problems, each with a plain reason a seller understands, e.g. `"Photo looks blurry. Hold the phone still and tap to focus."`

**Test photos:** `data/test_photos/` (rebuild with `python scripts/make_test_photos.py data/test_photos`). Real chair photos: `data/my_photos/checks/` (good, close, bright, wide should pass; blurry, dark, overexposed, small_and_dim should fail).

**CI note:** `data/` is not in git, so GitHub Actions can't see these files. For tests that run in CI, build small images inside the test with NumPy/OpenCV (e.g. a pytest fixture that draws a striped square, then blurs or darkens it). Use the photo files for manual checks and threshold tuning.

| File | Should fail |
|---|---|
| `sharp.jpg` | nothing |
| `blurry.jpg` | blur |
| `dark.jpg` | too dark |
| `tiny_item.jpg` | item too small in frame |
| `low_res.jpg` | resolution too low |

---

## The four checks

### 1. Blur: variance of the Laplacian
- **Idea:** sharp photos have hard edges; blur softens them.
- **How:** grayscale → `cv2.Laplacian(gray, cv2.CV_64F)` → `.var()`.
- **Why it works:** the Laplacian is a 3×3 kernel (`0 1 0 / 1 -4 1 / 0 1 0`) that is ~0 on flat areas and large where brightness jumps. Many strong edges → high variance.
- **Whiteboard question you'll get:** "Why `CV_64F` and not `uint8`?" (Hint: the Laplacian can be negative.)
- **Known weakness:** a sharp photo of a plain, smooth item (a white mug on a white table) also has few edges → false "blurry". Write this down for the failure-mode report.

### 2. Brightness: mean + clipped pixels
- **Idea:** too dark, or blown out to white.
- **How:** grayscale mean (0–255), plus the % of pixels near 0 and near 255.
- **Why two numbers:** a photo can have a normal mean but half of it pure black (strong shadow).

### 3. Resolution
- **Idea:** eBay wants photos at least 500 px on the longest side (check eBay's current photo policy and cite it in a comment).
- **How:** `image.shape[:2]` → longest side.
- Note: ABO "small" images are 256 px, so they will all fail this check. That's correct, not a bug.

### 4. Fill ratio: how much of the frame is the item
- **Idea:** item pixels ÷ all pixels.
- **Today:** you don't have SAM masks yet (that's `cutout.py`, Mon 22). Design the function to **take a mask as input** (a 2D array of 0/1 or bool). In tests, build a fake mask with NumPy (e.g. a filled rectangle).
- **Design point:** pure function in, number out. No file loading inside. That's what makes it testable.

---

## Suggested design (you decide the details)

- One small function per check that returns a **number** (score), e.g. `blur_score(image) -> float`.
- One function that turns scores into **problems** using thresholds, e.g. `check_photo(image, mask=None) -> list[Problem]`.
- Thresholds as named constants at the top, each with a one-line comment saying **where the number came from**.
- `Problem` can be a small dataclass: `code` (e.g. `"blurry"`), `message` (plain English), `value`, `threshold`.

Why split score from decision: you can test the math and the thresholds separately, and the eval can sweep thresholds later without changing code.

---

## Steps (one commit each)

1. `blur_score` → print it for `sharp.jpg` and `blurry.jpg`. Pick a threshold between them, with room on both sides.
2. Test: `tests/test_photo_checks.py`, sharp passes, blurry fails.
3. `brightness` → print for `sharp.jpg` and `dark.jpg`; threshold; test.
4. `resolution` check → test with `low_res.jpg`.
5. `fill_ratio(mask)` → test with a NumPy mask (25% filled → 0.25).
6. `check_photo(...)` that combines them and returns problems with messages → test that `sharp.jpg` returns `[]`.
7. Tomorrow: run on your real phone photos. If a threshold is wrong on real photos, change it and note why.

## Questions to be ready for

- Why Laplacian variance instead of a neural network? (Fast, explainable, no training, good enough for a gate.)
- How did you choose each threshold? (From measured scores, not guesses.)
- What does it get wrong? (Smooth items look blurry; very dark items look like dark photos.)

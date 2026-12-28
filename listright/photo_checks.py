"""Photo checks: is this photo good enough to list from?

Each check is a small pure function that returns a number (a score).
`check_photo` turns those scores into plain-English problems using thresholds.
Scores and decisions are split so the thresholds can be tested and tuned
without touching the math.
"""

from dataclasses import dataclass

import cv2
import numpy as np

# Scores are measured on a copy shrunk to this longest side. At full 12 MP,
# sensor noise looks like "edges": our blurry chair photo scored HIGHER than the
# sharp one (221 vs 190). At 512 px the noise averages out and real edges win.
ANALYSIS_SIDE = 512

# Thresholds, measured 22 Dec 2026 on data/my_photos/checks (real phone photos).
# Each sits between the worst "should pass" and best "should fail" score.
BLUR_MIN = 1100           # blurry.jpg 837 < 1100 < close.jpg 1433 (lowest sharp photo)
DARK_MEAN_MAX = 55        # small_and_dim 42.8 < 55 < wide.jpg 70.7 (darkest OK photo)
BRIGHT_CLIPPED_MAX = 0.10  # bright.jpg 2.7% OK < 10% < overexposed.jpg 34.9%
MIN_LONG_SIDE = 500       # eBay asks for at least 500 px on the longest side (verify before publishing)
# shortcut: provisional guess (close.jpg's chair fills 25.6%); re-tune on the 50 eval photos with SAM masks.
MIN_FILL = 0.08


@dataclass
class Problem:
    code: str       # short id, e.g. "blurry"
    message: str    # what the seller sees
    value: float    # the measured score
    threshold: float


def _gray(image: np.ndarray) -> np.ndarray:
    """BGR photo -> grayscale, shrunk so the longest side is ANALYSIS_SIDE."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    scale = ANALYSIS_SIDE / max(gray.shape[:2])
    if scale < 1:
        # INTER_AREA averages pixels when shrinking, so it doesn't invent edges.
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return gray


def blur_score(image: np.ndarray) -> float:
    """Variance of the Laplacian. High = many sharp edges, low = blurry.

    CV_64F because the Laplacian is negative on one side of every edge;
    uint8 would clip those to 0 and lose half the signal.
    """
    return float(cv2.Laplacian(_gray(image), cv2.CV_64F).var())


def brightness(image: np.ndarray) -> tuple[float, float]:
    """(mean gray level 0-255, fraction of pixels blown out to >= 250)."""
    gray = _gray(image)
    return float(gray.mean()), float((gray >= 250).mean())


def longest_side(image: np.ndarray) -> int:
    """Longest side of the original photo in pixels."""
    return max(image.shape[:2])


def fill_ratio(mask: np.ndarray) -> float:
    """Fraction of the frame covered by the item (mask: 2D bool or 0/1)."""
    return float(np.count_nonzero(mask) / mask.size)


def check_photo(image: np.ndarray, mask: np.ndarray | None = None) -> list[Problem]:
    """Return every problem found; an empty list means the photo is fine."""
    problems = []

    mean, clipped = brightness(image)
    too_dark = mean < DARK_MEAN_MAX
    if too_dark:
        problems.append(Problem(
            "too_dark", "Photo is too dark. Turn on a light or move near a window.",
            mean, DARK_MEAN_MAX))

    # A dark photo has few visible edges, so it always scores "blurry" too.
    # Skip the blur check then: one clear message beats two confusing ones.
    blur = blur_score(image)
    if not too_dark and blur < BLUR_MIN:
        problems.append(Problem(
            "blurry", "Photo looks blurry. Hold the phone still and tap the item to focus.",
            blur, BLUR_MIN))

    if clipped > BRIGHT_CLIPPED_MAX:
        problems.append(Problem(
            "too_bright", "Parts of the photo are washed out. Move out of direct light.",
            clipped, BRIGHT_CLIPPED_MAX))

    side = longest_side(image)
    if side < MIN_LONG_SIDE:
        problems.append(Problem(
            "low_resolution", f"Photo is too small ({side} px). eBay needs at least {MIN_LONG_SIDE} px.",
            side, MIN_LONG_SIDE))

    if mask is not None:
        fill = fill_ratio(mask)
        if fill < MIN_FILL:
            problems.append(Problem(
                "item_too_small", "The item is small in the frame. Move closer.",
                fill, MIN_FILL))

    return problems

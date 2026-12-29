"""Cut the tapped item out of a photo and put it on white.

Pipeline: SAM 2.1 (one tap -> 3 candidate masks) -> pick the whole-item mask
-> second SAM pass with that mask's box -> smooth the edge -> clean holes and
specks with OpenCV -> composite onto white and crop.
Images are OpenCV BGR uint8 arrays everywhere in this package.
"""

from collections.abc import Sequence
from functools import cache

import cv2
import numpy as np
import torch

SAM_MODEL = "facebook/sam2.1-hiera-tiny"

# A mask covering more than this is almost always "the whole room", not an item.
MAX_COVER = 0.90
# Cleanup kernel as a fraction of the shorter image side: big enough to close
# speckles on shiny parts, small enough to keep thin chair legs.
CLOSE_FRACTION = 0.01
# A blob at least this share of the biggest one is part of the item (a set of jars), not a speck.
PART_FRACTION = 0.05
# A hole smaller than this share of the item is glare and gets filled; bigger is a real gap (chair legs).
HOLE_FRACTION = 0.02
# Cut-out margin around the item, as a fraction of the item's bounding box.
MARGIN = 0.05
# Edge smoothing blur as a fraction of the shorter side: ~one SAM grid cell (1/256).
SMOOTH_FRACTION = 0.004
# Two of SAM's candidates overlapping this much (IoU) look the same to a seller: show one.
SAME_OUTLINE = 0.9
PREVIEW_WIDTH = 160


@cache
def _sam():
    """Load SAM once per process (about 0.2 s and 150 MB), not per photo."""
    from transformers import Sam2Model, Sam2Processor
    return Sam2Model.from_pretrained(SAM_MODEL).eval(), Sam2Processor.from_pretrained(SAM_MODEL)


def segment(image: np.ndarray, x: int, y: int, box_pass: bool = True) -> np.ndarray:
    """One positive tap at (x, y) in original pixels -> the whole item's mask, HxW bool."""
    return segment_options(image, x, y, box_pass)[0]


def segment_options(image: np.ndarray, x: int, y: int, box_pass: bool = True, choice: int | None = None,
                    more: Sequence[tuple[int, int, int]] = ()) -> tuple[np.ndarray, list[tuple[int, np.ndarray]], int]:
    """Tap -> (mask, outline options, index used). The options are SAM's other answers for the same tap.

    From one tap SAM can't tell "the whole chair" from "the chair and the wall" (28 Dec: its own
    scores and stability rate both the same), so pick_mask guesses and the seller can pick another
    option (choice = its index) when the guess spilled onto the wall or floor.

    Two passes over one image encoding (the slow part, so it runs once):
    1. the tap alone -> 3 candidates -> pick_mask takes the whole item;
    2. the tap + that mask's bounding box -> one mask. A box tells SAM how big
       the item is, so it stops leaking into the wall and finds the base and
       wheels that the tap-only mask dropped (IMG_7512: 23.8% -> 28.0% of the photo).
    box_pass=False stops after pass 1 (scripts/mask_eval.py measures what pass 2 adds).
    more: the seller's extra taps, (x, y, 1 = "this is part of it" / 0 = "this is not"). One tap gets one
    cushion of a sofa (28 Dec, real photos); taps on the other cushions add them, a tap on the wall
    removes it. With extra taps SAM's answer is no longer ambiguous, so it gives one mask, not three.
    """
    model, processor = _sam()
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    # Nesting: image -> object -> point -> (x, y). Label 1 = "this is the item".
    tap = {"input_points": [[[[x, y]] + [[mx, my] for mx, my, _ in more]]],
           "input_labels": [[[1] + [label for _, _, label in more]]]}
    inputs = processor(images=rgb, **tap, return_tensors="pt")
    sizes = inputs["original_sizes"]
    with torch.inference_mode():
        emb = model.get_image_embeddings(inputs["pixel_values"])
        out = model(image_embeddings=emb, input_points=inputs["input_points"], input_labels=inputs["input_labels"],
                    multimask_output=not more)
        masks = processor.post_process_masks(out.pred_masks, sizes)[0][0].numpy().astype(bool)
        used = 0 if more else pick_index(masks, out.iou_scores[0, 0].numpy()) if choice is None else choice
        if not box_pass:
            return masks[used], distinct_options(masks), used

        def box_pass_for(first: np.ndarray) -> np.ndarray:
            if not first.any():
                return first
            bx, by, bw, bh = cv2.boundingRect(first.astype(np.uint8))
            boxed = processor(**tap, input_boxes=[[[bx, by, bx + bw, by + bh]]], original_sizes=sizes,
                              return_tensors="pt")
            o = model(image_embeddings=emb, input_points=boxed["input_points"], input_labels=boxed["input_labels"],
                      input_boxes=boxed["input_boxes"], multimask_output=False)
            # Keep SAM's raw scores (not yes/no) so the edge can be smoothed before cutting.
            return smooth_edge(processor.post_process_masks(o.pred_masks, sizes, binarize=False)[0][0, 0].numpy())

        # Every option gets the same second pass, so its preview is exactly what picking it cuts out.
        finals = np.stack([box_pass_for(m) for m in masks])
    return finals[used], distinct_options(finals), used


def distinct_options(masks: np.ndarray) -> list[tuple[int, np.ndarray]]:
    """SAM's candidates worth showing: not the whole scene, not empty, not a near-copy of a bigger one."""
    kept: list[tuple[int, np.ndarray]] = []
    for i in sorted(range(len(masks)), key=lambda i: -masks[i].sum()):
        m = masks[i]
        if not m.any() or m.mean() > MAX_COVER:
            continue
        if all((m & k).sum() / (m | k).sum() < SAME_OUTLINE for _, k in kept):
            kept.append((i, m))
    return kept


def preview(image: np.ndarray, mask: np.ndarray, width: int = PREVIEW_WIDTH) -> np.ndarray:
    """A small on-white picture of one outline option: cropped to it, then shrunk (sharp and cheap)."""
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    pad = int(max(w, h) * MARGIN)
    y0, y1, x0, x1 = max(0, y - pad), min(mask.shape[0], y + h + pad), max(0, x - pad), min(mask.shape[1], x + w + pad)
    # Fit inside width x width and never enlarge: a 1 px-wide, very tall outline stays small.
    scale = min(1.0, width / (x1 - x0), width / (y1 - y0))
    size = (max(1, round((x1 - x0) * scale)), max(1, round((y1 - y0) * scale)))
    small = cv2.resize(mask[y0:y1, x0:x1].astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    return on_white(cv2.resize(image[y0:y1, x0:x1], size, interpolation=cv2.INTER_AREA), small)


def smooth_edge(logits: np.ndarray) -> np.ndarray:
    """SAM's raw scores (>0 = item) -> mask without staircase edges.

    SAM predicts on a 256x256 grid, so on a 4032px photo each grid cell is
    ~16 px and the cut edge shows 16 px steps. Blurring the scores by about one
    cell before the >0 cut rounds those steps off.
    """
    sigma = min(logits.shape) * SMOOTH_FRACTION
    return cv2.GaussianBlur(logits.astype(np.float32), (0, 0), sigma) > 0


def pick_mask(masks: np.ndarray, scores: np.ndarray) -> np.ndarray:
    return masks[pick_index(masks, scores)]


def pick_index(masks: np.ndarray, scores: np.ndarray) -> int:
    """Pick the largest mask that isn't the whole scene.

    SAM's scores rank how clean a mask is, not whether it is the whole object:
    on our chair photo the top score (0.72) was just the backrest panel and the
    whole chair scored 0.12. A seller taps an item to sell the whole item, so
    size is the better signal.
    """
    covers = masks.reshape(len(masks), -1).mean(axis=1)
    candidates = [i for i in range(len(masks)) if covers[i] <= MAX_COVER] or [int(scores.argmax())]
    return max(candidates, key=lambda i: covers[i])


def clean_mask(mask: np.ndarray) -> np.ndarray:
    """Close small cracks, drop specks, fill small holes (glare), keep real gaps.

    25 Dec mask eval (docs/results.md): the first version kept only the biggest blob and
    filled every hole, which dropped the other jars of a set and filled the gaps between
    stool and table legs with background (median IoU 0.94 -> 0.83).
    """
    m = mask.astype(np.uint8)
    k = max(3, int(min(m.shape) * CLOSE_FRACTION) | 1)  # odd kernel size
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))

    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return m.astype(bool)
    areas = stats[1:, cv2.CC_STAT_AREA]  # label 0 is background
    m = np.isin(labels, 1 + np.flatnonzero(areas >= PART_FRACTION * areas.max())).astype(np.uint8)

    # Holes = background the outside can't reach. Fill the small ones only.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(1 - m, connectivity=4)
    h, w = m.shape
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        touches_edge = x == 0 or y == 0 or x + bw == w or y + bh == h
        if not touches_edge and area < HOLE_FRACTION * m.sum():
            m[labels == i] = 1
    return m.astype(bool)


def on_white(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Item on a white background, cropped to the item plus a small margin."""
    # Feather the edge a little so the cut doesn't look jagged.
    sigma = max(1.0, min(mask.shape) * 0.002)
    alpha = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigma)[..., None]
    out = image.astype(np.float32) * alpha + 255.0 * (1 - alpha)

    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    pad_x, pad_y = int(w * MARGIN), int(h * MARGIN)
    y0, y1 = max(0, y - pad_y), min(mask.shape[0], y + h + pad_y)
    x0, x1 = max(0, x - pad_x), min(mask.shape[1], x + w + pad_x)
    return out[y0:y1, x0:x1].round().astype(np.uint8)


def cut_out(image: np.ndarray, x: int, y: int) -> tuple[np.ndarray, np.ndarray]:
    """Photo + tap -> (item on white, cleaned full-size mask for photo checks)."""
    return cut_out_options(image, x, y)[:2]


def cut_out_options(image: np.ndarray, x: int, y: int, choice: int | None = None,
                    more: Sequence[tuple[int, int, int]] = ()):
    """Like cut_out, plus the outline options as (index, small preview) and the index used."""
    raw, options, used = segment_options(image, x, y, choice=choice, more=more)
    mask = clean_mask(raw)
    return on_white(image, mask), mask, [(i, preview(image, m)) for i, m in options], used

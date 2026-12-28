# Guide: `listright/cutout.py`

You write this file by hand. This guide gives the ideas, what we already measured, and small steps. No solution code.

**Goal:** photo + one tap (x, y) → the item on a clean white background, plus the mask (so `photo_checks` can compute fill ratio).

---

## What we already know (sanity check, 21 Dec, `close.jpg`, tap on the chair's backrest)

- `Sam2Model` / `Sam2Processor` from `transformers` work with `facebook/sam2.1-hiera-tiny`. One tap on a 12 MP photo: **0.56 s** on CPU.
- The "`sam2_video` checkpoint loaded as `sam2`" warning is harmless: the masks are correct.
- SAM returns **3 masks** per tap, each with a predicted-IoU score:

  | Mask | Predicted IoU | Covers | What it was |
  |---|---|---|---|
  | 0 | 0.12 | 25.6% of image | **the whole chair** (what we want) |
  | 1 | 0.72 | 2.1% | only the backrest panel under the tap |
  | 2 | 0.43 | 4.8% | a mid-size part |

- **Lesson 1 (ambiguity):** the highest score was the *wrong* answer for us. A tap is ambiguous ("this panel" vs "this chair"), and SAM's scores rank "how clean is this mask", not "is this the whole object". Picking `argmax(score)` would cut out a strip of fabric.
- **Lesson 2 (holes):** the whole-chair mask has speckled holes in the armrests and the chrome base (shiny and dark parts). These need cleanup.

---

## Concepts

### Point prompts
- `input_points` is 4-level nested: image → object → point → (x, y). `input_labels`: `1` = "this is the item", `0` = "this is NOT the item".
- Coordinates are in **original image pixels**. The React page will show a scaled-down image, so you'll map the tap back: `x_orig = x_screen * (orig_width / shown_width)`.

### Picking among the 3 masks (your design decision)
Options to compare (try at least two, measure on a few photos):
1. Largest mask: simple, matches "the whole item" for furniture.
2. Largest mask whose score is above a minimum: avoids huge garbage masks.
3. Ask for one more tap when unsure (a second positive point usually resolves it).
Write down which you chose and why, in one sentence.

### Mask cleanup (OpenCV)
- **Morphological close** (dilate then erode) fills small holes and cracks.
- **Morphological open** (erode then dilate) removes small specks outside the item.
- **Largest connected component** (`cv2.connectedComponentsWithStats`) drops stray blobs not attached to the item.
- **Hole filling**: flood-fill the background from a corner; anything not reached is inside the item.
- Kernel size matters: too small does nothing, too big eats thin parts (chair legs). Make it scale with image size.

### Compositing onto white
- `out = item * alpha + white * (1 - alpha)`, where `alpha` is the mask (0..1).
- A slight blur on the mask edge (feathering) avoids a jagged cut-out look.
- Crop to the mask's bounding box plus a margin, so the item fills the frame like an eBay photo.

---

## Suggested shape (you decide details)

- `segment(image, x, y) -> (masks, scores)`: SAM only.
- `pick_mask(masks, scores) -> mask`: your rule from above.
- `clean_mask(mask) -> mask`: pure OpenCV, easy to unit-test with a NumPy array that has a hole in it.
- `on_white(image, mask) -> image`: compositing + crop.
- Load the model **once** (module-level or a small class), not on every call: loading is ~0.2 s plus memory.

## Steps (one commit each)

1. `segment()` → print the 3 scores and mask sizes for `close.jpg` (tap ~x=1510, y=1640). You should see roughly the table above.
2. `pick_mask()` with your rule → save the chosen mask as an image and look at it.
3. `clean_mask()` + test: a 100×100 square mask with a 10×10 hole → the hole is filled.
4. `on_white()` → save the cut-out of `close.jpg`; check edges by eye.
5. Try `good.jpg`, `wide.jpg`, `small_and_dim.jpg`. Note where it fails.
6. Test that runs SAM once on a small image (mark it slow if needed).

## Questions to be ready for

- Why does SAM return 3 masks? (A single point is ambiguous: part vs whole.)
- Why not trust the highest score? (Show the table above.)
- What does morphological close do, and what's the trade-off of kernel size?
- How do you map a tap on a resized image back to original pixels?

---

## Results, 22 Dec 2026 (`listright/cutout.py`, rule: largest mask under 90% of the frame)

| Photo | SAM time | Masks (cover @ score) | Picked | After cleanup |
|---|---|---|---|---|
| close | 0.8 s* | 25.6% @ 0.12, 2.1% @ 0.72, 4.8% @ 0.43 | whole chair | 25.5% |
| good | 0.81 s | 26.8% @ 0.17, 2.1% @ 0.43, 4.8% @ 0.40 | whole chair | 26.9% |
| bright | 0.92 s | 23.7% @ 0.21, 1.8% @ 0.41, 6.0% @ 0.36 | whole chair | 23.8% |
| wide | 0.79 s | 12.0% @ 0.17, 0.9% @ 0.47, 2.9% @ 0.43 | whole chair | 12.4% |
| small_and_dim | 0.76 s | 2.9% @ 0.25, 0.5% @ 0.71, 1.5% @ 0.38 | whole chair | 2.8% |

\* first call 3.6 s (PyTorch warm-up); later calls ~0.8 s on 12 MP photos.

- In all 5 photos the highest score was a part; "largest" picked the whole chair every time.
- **Failure mode:** the dark chair base and wheels on a dark floor are mostly lost (low contrast). The dim photo also loses the armrests. Write this in the README.

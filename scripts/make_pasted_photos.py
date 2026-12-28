"""Test photos with a known answer: held-out catalog items pasted onto busy photos (mostly rooms).

A catalog photo is an item on white, so its exact outline is known (every pixel that
isn't white). Pasting it onto another product's in-room photo gives a "messy" photo whose
true mask we know, which real phone photos can't give without hand-labelling:
- mask IoU of the cut-out (scripts/mask_eval.py)
- raw photo vs cut-out accuracy (python -m listright.eval data/eval/pasted/labels.csv)

Honest limit: pasted items are easier than real photos (no shadows, lighting doesn't
have to match, a crisp edge). Real phone photos are the real test; this is the upper bound.

Items: data/abo/labels_heldout_200.csv (never seen by the trained picker).
Backgrounds: ABO "other" images of products NOT in that list whose border isn't white
(room / lifestyle shots).

Usage: python scripts/make_pasted_photos.py  -> data/eval/pasted/{photos,masks}/, labels.csv
"""

import csv
import gzip
import io
import json
import random
import re
import sys
import tarfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ABO = Path("data/abo")
OUT = Path("data/eval/pasted")
SIDE = 768            # scene size; ABO "small" images are 256 px, so everything is upscaled
WHITE = 240           # a catalog pixel with all channels above this is background
SEED = 42
CANDIDATES = 4000     # "other" images to look at for backgrounds
CATEGORIES = {"CHAIR", "SOFA", "RUG", "TABLE", "WALL_ART", "LAMP", "PLANTER", "JAR", "STOOL_SEATING", "PILLOW"}
SPECK = 0.002         # holes smaller than this share of the item are glare, not gaps


def true_mask(item: np.ndarray) -> np.ndarray | None:
    """Item pixels of a white-background photo; None if it isn't one (or the item is white)."""
    border = np.concatenate([item[0], item[-1], item[:, 0], item[:, -1]])
    if (border.min(axis=1) > WHITE).mean() < 0.9:  # not on white: a room photo, skip
        return None
    m = (item.min(axis=2) <= WHITE).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return None
    # Keep real gaps (between chair legs, inside a frame) but fill glare specks. Not
    # cutout.clean_mask: that fills every hole, which would paste the white gaps as item.
    keep = 1 + np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= SPECK * m.sum())
    m = np.isin(labels, keep).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(1 - m, connectivity=4)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        inside = x > 0 and y > 0 and x + w < m.shape[1] and y + h < m.shape[0]
        if inside and area < SPECK * m.sum():
            m[labels == i] = 1
    mask = m.astype(bool)
    return mask if 0.05 < mask.mean() < 0.95 else None  # white item lost, or nothing left


def is_room_photo(img: np.ndarray) -> bool:
    border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])
    return (border.min(axis=1) > WHITE).mean() < 0.2 and img.std() > 30


def backgrounds(skip_ids: set[str], n: int, rng: random.Random) -> list[np.ndarray]:
    others = []
    for f in sorted((ABO / "listings/metadata").glob("listings_*.json.gz")):
        for line in gzip.open(f, "rt", encoding="utf-8"):
            d = json.loads(line)
            # home products only: their extra photos are mostly rooms (other types: ads, shoes)
            if d.get("main_image_id") not in skip_ids and d.get("product_type", [{}])[0].get("value") in CATEGORIES:
                others += [i for i in d.get("other_image_id", []) if re.fullmatch(r"[A-Za-z0-9+_-]+", i)]
    wanted = set(rng.sample(sorted(set(others)), CANDIDATES))
    found = []
    with tarfile.open(ABO / "abo-images-small.tar") as tar:
        meta = tar.extractfile("images/metadata/images.csv.gz")
        paths = {f"images/small/{r['path']}" for r in csv.DictReader(io.TextIOWrapper(gzip.open(meta), encoding="utf-8"))
                 if r["image_id"] in wanted}
        for m in tar:
            if m.name in paths:
                img = cv2.imdecode(np.frombuffer(tar.extractfile(m).read(), np.uint8), cv2.IMREAD_COLOR)
                if img is not None and min(img.shape[:2]) >= 150 and is_room_photo(img):
                    found.append(img)
    rng.shuffle(found)
    if len(found) < n:
        print(f"only {len(found)} room photos found; reusing them")
    return [found[i % len(found)] for i in range(n)]


def cover(img: np.ndarray, side: int) -> np.ndarray:
    """Resize and center-crop to a side x side square."""
    s = side / min(img.shape[:2])
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    y, x = (img.shape[0] - side) // 2, (img.shape[1] - side) // 2
    return img[y:y + side, x:x + side]


def paste(bg: np.ndarray, item: np.ndarray, mask: np.ndarray, rng: random.Random) -> tuple[np.ndarray, np.ndarray]:
    """Item at 35-65% of the scene's side, at a random spot fully inside it."""
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    item, mask = item[y:y + h, x:x + w], mask[y:y + h, x:x + w]
    s = rng.uniform(0.35, 0.65) * SIDE / max(w, h)
    item = cv2.resize(item, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    mask = cv2.resize(mask.astype(np.uint8), (item.shape[1], item.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    ox, oy = rng.randint(0, SIDE - item.shape[1]), rng.randint(0, SIDE - item.shape[0])
    scene, full = bg.copy(), np.zeros((SIDE, SIDE), bool)
    region = scene[oy:oy + item.shape[0], ox:ox + item.shape[1]]
    region[mask] = item[mask]
    full[oy:oy + item.shape[0], ox:ox + item.shape[1]] = mask
    return scene, full


def tap_point(mask: np.ndarray) -> tuple[int, int]:
    """Where a seller would tap: the point deepest inside the item (never in a gap)."""
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.unravel_index(int(dist.argmax()), dist.shape)
    return int(x), int(y)


def main() -> None:
    rng = random.Random(SEED)
    with open(ABO / "labels_heldout_200.csv", encoding="utf-8") as fh:
        # a few products share one photo; a second copy would overwrite the first's files
        items = list({r["image"]: r for r in reversed(list(csv.DictReader(fh)))}.values())[::-1]
    bgs = backgrounds({Path(r["image"]).stem for r in items}, len(items), rng)
    (OUT / "photos").mkdir(parents=True, exist_ok=True)
    (OUT / "masks").mkdir(exist_ok=True)
    rows, skipped = [], 0
    for r, bg in zip(items, bgs):
        item = cv2.imread(str(ABO / r["image"]))
        mask = true_mask(item)
        if mask is None:
            skipped += 1
            continue
        scene, full = paste(cover(bg, SIDE), item, mask, rng)
        name = Path(r["image"]).stem
        cv2.imwrite(str(OUT / "photos" / f"{name}.jpg"), scene, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(str(OUT / "masks" / f"{name}.png"), full.astype(np.uint8) * 255)
        x, y = tap_point(full)
        assert full[y, x]
        rows.append({"image": f"photos/{name}.jpg", "category": r["category"], "color": r["color"], "x": x, "y": y})
    with open(OUT / "labels.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["image", "category", "color", "x", "y"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} pasted photos -> {OUT} ({skipped} skipped: not on white, or a white item)")


if __name__ == "__main__":
    main()

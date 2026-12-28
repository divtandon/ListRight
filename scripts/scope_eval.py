"""How close is each photo's cut-out to its nearest catalog product? Picks the "not one of
my items" cut-off (pipeline.MIN_CATALOG_SIMILARITY).

Three sets:
- in: 160 pasted held-out items (data/eval/pasted), their own catalog entry left out
- home: the seller's own photos of home items (data/my_photos/eval), tapped in the middle
- wrong: photos that aren't home items (data/my_photos/wrong), tapped in the middle

Usage: python scripts/scope_eval.py  -> data/eval/scope_eval.csv + a summary
"""

import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from listright.cutout import cut_out  # noqa: E402
from listright.pick_details import image_vector  # noqa: E402
from listright.retrieve import load_catalog, similar  # noqa: E402


def nearest(path: Path, x: int | None = None, y: int | None = None, exclude: str | None = None) -> float:
    img = cv2.imread(str(path))
    if x is None:
        y, x = (s // 2 for s in img.shape[:2])
    white, _ = cut_out(img, x, y)
    vec = image_vector(Image.fromarray(cv2.cvtColor(white, cv2.COLOR_BGR2RGB)))
    return similar(vec, k=1, exclude_item=exclude)[0].similarity


def main() -> None:
    rows, _ = load_catalog()
    item_of_image = {r["image_id"]: r["item_id"] for r in rows}
    out = []
    with open(ROOT / "data/eval/pasted/labels.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            p = ROOT / "data/eval/pasted" / r["image"]
            out.append(("in", p.name, nearest(p, int(r["x"]), int(r["y"]), item_of_image.get(p.stem))))
    for group, folder in (("home", "data/my_photos/eval"), ("wrong", "data/my_photos/wrong")):
        for p in sorted((ROOT / folder).glob("*.jpg")):
            out.append((group, p.name, nearest(p)))
            print(group, p.name, round(out[-1][2], 3), flush=True)

    with open(ROOT / "data/eval/scope_eval.csv", "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows([("group", "photo", "nearest_similarity"), *out])
    for g in ("in", "home", "wrong"):
        s = np.array([v for grp, _, v in out if grp == g])
        print(f"{g:5s} n={len(s):3d}  min {s.min():.3f}  p1 {np.percentile(s, 1):.3f}  "
              f"p5 {np.percentile(s, 5):.3f}  median {np.median(s):.3f}  max {s.max():.3f}")


if __name__ == "__main__":
    main()

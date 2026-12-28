"""How good is the cut-out? SAM's mask vs the true mask on pasted photos (IoU).

IoU = overlap / union of the two masks: 1.0 is a perfect outline; 0.5 means half
of what either mask covers is wrong. Three versions on the same photos and taps,
to show what each step of cutout.py adds:
  tap only     SAM pass 1 (pick_mask over 3 candidates)
  + box pass   pass 2 with that mask's box (cutout.segment), before cleanup
  + cleanup    clean_mask: close cracks, drop specks, fill small holes (what the app uses)

Usage: python scripts/make_pasted_photos.py, then python scripts/mask_eval.py
       -> data/eval/mask_eval.csv + summary
"""

import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from listright.cutout import clean_mask, segment  # noqa: E402

DIR = Path("data/eval/pasted")
OUT = Path("data/eval/mask_eval.csv")
VERSIONS = ["tap only", "+ box pass", "+ cleanup"]


def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0


def main() -> None:
    with open(DIR / "labels.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    results = []
    for r in rows:
        img = cv2.imread(str(DIR / r["image"]))
        truth = cv2.imread(str(DIR / "masks" / (Path(r["image"]).stem + ".png")), cv2.IMREAD_GRAYSCALE) > 0
        x, y = int(r["x"]), int(r["y"])
        t0 = time.perf_counter()
        boxed = segment(img, x, y)
        seconds = time.perf_counter() - t0
        masks = [segment(img, x, y, box_pass=False), boxed, clean_mask(boxed)]
        results.append({"image": r["image"], "category": r["category"], "seconds": round(seconds, 2)}
                       | {v: round(iou(m, truth), 3) for v, m in zip(VERSIONS, masks)})
        print(f"{r['category']:14} " + "  ".join(f"{v}={results[-1][v]:.2f}" for v in VERSIONS), flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)

    def line(name, rs):
        cells = "".join(f" {np.median([x[v] for x in rs]):>10.3f} {np.mean([x[v] >= 0.8 for x in rs]):>6.0%}" for v in VERSIONS)
        return f"{name:14} {len(rs):>3}{cells}"
    print(f"\n{'':14} {'n':>3}" + "".join(f" {v + ' IoU':>10} {'>=0.8':>6}" for v in VERSIONS))
    for cat in sorted({x["category"] for x in results}):
        print(line(cat, [x for x in results if x["category"] == cat]))
    print(line("ALL", results))
    print(f"median SAM time (both passes) {np.median([x['seconds'] for x in results]):.2f} s -> {OUT}")


if __name__ == "__main__":
    main()

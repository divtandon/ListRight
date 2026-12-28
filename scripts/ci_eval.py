"""Eval regression gate: CI fails if the cut-out or the category picker gets worse.

Runs on the 20 pasted photos in evals/ci/ (held-out products with a known outline; see
scripts/make_pasted_photos.py) and compares with evals/ci/baseline.json:
- category: photos the trained picker gets right after the cut-out (a "not sure" counts as not right)
- mask IoU: median overlap of the cut-out mask with the true outline

Allowed slack: 1 photo, and 0.02 IoU (CPU maths differs a little between machines).
It would have caught the 25 Dec cleanup bug (median IoU 0.94 -> 0.83).

    python scripts/ci_eval.py            # exit 1 on a regression
    python scripts/ci_eval.py --update   # after an intended improvement: new baseline
"""

import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from listright import allowed_values  # noqa: E402
from listright.cutout import cut_out  # noqa: E402
from listright.eval import evaluate  # noqa: E402
from mask_eval import iou  # noqa: E402

DIR = Path(__file__).resolve().parents[1] / "evals" / "ci"
BASELINE = DIR / "baseline.json"
SLACK = {"category_correct": 1, "mask_iou_median": 0.02}


def measure() -> dict:
    with open(DIR / "labels.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    report = evaluate(rows, DIR, [0.0], allowed_values.values("CHAIR", "Color"))
    answered, total, acc = report[("cut-out", "trained")]["category"]
    ious = []
    for r in rows:
        _, mask = cut_out(cv2.imread(str(DIR / r["image"])), int(r["x"]), int(r["y"]))
        truth = cv2.imread(str(DIR / "masks" / (Path(r["image"]).stem + ".png")), cv2.IMREAD_GRAYSCALE) > 0
        ious.append(iou(mask, truth))
    return {"photos": total, "category_correct": round(answered * acc),
            "mask_iou_median": round(float(np.median(ious)), 3)}


def regressions(now: dict, base: dict) -> list[str]:
    return [f"{k}: {now[k]} vs baseline {base[k]} (slack {s})" for k, s in SLACK.items() if now[k] < base[k] - s]


def main() -> int:
    now = measure()
    print(json.dumps(now))
    if "--update" in sys.argv or not BASELINE.exists():
        BASELINE.write_text(json.dumps(now, indent=2) + "\n", encoding="utf-8")
        print(f"baseline written -> {BASELINE}")
        return 0
    bad = regressions(now, json.loads(BASELINE.read_text(encoding="utf-8")))
    for line in bad:
        print("REGRESSION", line)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

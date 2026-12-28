"""Labels CSV of products ListRight's trained picker never saw: a random sample of the
test split (by product family) from scripts/selective_experiment.py, 20 per category,
color mapped to eBay's list (blank if it doesn't map cleanly). Same columns as
labels_sample_200.csv, so listright/eval.py and scripts/vlm_baseline.py both read it.

Usage: python scripts/make_heldout_labels.py data/abo  -> data/abo/labels_heldout_200.csv
"""

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from selective_experiment import CATS, SEED, load, split_groups  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from listright import allowed_values  # noqa: E402

PER_CATEGORY = 20


def main(root: Path) -> None:
    rows, _, cmap = load(root)
    colors = set(allowed_values.values("CHAIR", "Color"))
    split = split_groups(rows, "family")
    rng = np.random.default_rng(SEED)
    out = []
    for cat in CATS:
        idx = [i for i, r in enumerate(rows) if split[i] == 2 and r["product_type"] == cat]
        for i in rng.permutation(idx)[:PER_CATEGORY]:
            r = rows[i]
            color = cmap.get(r["color"], "")
            out.append({"image": f"catalog_images/{r['image_id']}.jpg", "category": cat,
                        "color": color if color in colors else "",  # same rule as the experiment
                        "x": "", "y": ""})
    dest = root / "labels_heldout_200.csv"
    with open(dest, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["image", "category", "color", "x", "y"])
        w.writeheader()
        w.writerows(out)
    print(f"{len(out)} products -> {dest} ({sum(1 for o in out if o['color'])} with a color)")


if __name__ == "__main__":
    main(Path(sys.argv[1]))

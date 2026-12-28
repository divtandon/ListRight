"""Turn ABO sample_200 into an eval labels file (dev set; no taps, clean photos).

Color label = the reviewed ABO->eBay color mapping; AMBIGUOUS/UNMAPPED colors
are left blank (decided 21 Dec: excluded from color accuracy).
Usage: python scripts/make_abo_labels.py data/abo
"""

import csv
import sys
from pathlib import Path

root = Path(sys.argv[1])
with open(root / "color_map_draft.csv", encoding="utf-8") as fh:
    cmap = {r["abo_color"]: r["proposed_ebay_color"] for r in csv.DictReader(fh)}

with open(root / "sample_200.csv", encoding="utf-8") as fh:
    rows = list(csv.DictReader(fh))

out = root / "labels_sample_200.csv"
with open(out, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=["image", "category", "color", "x", "y"])
    w.writeheader()
    for r in rows:
        color = cmap.get(r["color"], "")
        if color.startswith(("AMBIGUOUS", "UNMAPPED")):
            color = ""
        w.writerow({"image": r["image_file"], "category": r["product_type"], "color": color, "x": "", "y": ""})
labelled = sum(1 for r in rows if not cmap.get(r["color"], "UNMAPPED").startswith(("AMBIGUOUS", "UNMAPPED")))
print(f"wrote {out}: {len(rows)} photos, {labelled} with a color label")

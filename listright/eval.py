"""Evaluate category and color picking, with and without the cut-out.

Labels CSV columns: image (path relative to the CSV), category, color (eBay
color, blank = not labelled), x, y (tap point; blank = no cut-out run).

Reports, for each margin and for the trained picker: how often it answers
(coverage) and how often the answer is right (accuracy when answered). The headline compares the raw photo
against the cut-out on the same photos.

Usage: python -m listright.eval LABELS.csv [--margins 0,0.005,0.01,0.02]
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from listright.embed import embed_texts
from listright.pick_details import CATEGORY_WORDS, MIN_MARGIN, choose, choose_trained, image_vector, prompts


def score(picks_truth: list[tuple[str | None, str]]) -> tuple[int, int, float]:
    """(answered, total, accuracy when answered) for (picked or None, truth) pairs."""
    answered = [(p, t) for p, t in picks_truth if p is not None]
    acc = float(np.mean([p == t for p, t in answered])) if answered else 0.0
    return len(answered), len(picks_truth), acc


def evaluate(rows: list[dict], base: Path, margins: list[float], colors: list[str]) -> dict:
    from listright.cutout import cut_out  # only needed when taps are given

    cats = list(CATEGORY_WORDS)
    cat_vecs = embed_texts([f"a photo of a {CATEGORY_WORDS[c]}" for c in cats])
    color_vecs = {c: embed_texts(prompts("Color", colors, CATEGORY_WORDS[c])) for c in cats}
    from listright import allowed_values
    types = {c: allowed_values.values(c, "Type") for c in cats}
    type_vecs = {c: embed_texts(prompts("Type", types[c], CATEGORY_WORDS[c])) for c in cats if types[c]}

    variants: dict[str, list[tuple[np.ndarray, dict]]] = {"raw photo": [], "cut-out": []}
    for r in rows:
        with Image.open(base / r["image"]) as im:  # upright, as the app reads phone photos
            bgr = cv2.cvtColor(np.asarray(ImageOps.exif_transpose(im).convert("RGB")), cv2.COLOR_RGB2BGR)
        variants["raw photo"].append((image_vector(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))), r))
        if r.get("x") and r.get("y"):
            white, _ = cut_out(bgr, int(r["x"]), int(r["y"]))
            variants["cut-out"].append((image_vector(Image.fromarray(cv2.cvtColor(white, cv2.COLOR_BGR2RGB))), r))

    report = {}
    for name, items in variants.items():
        if not items:
            continue
        for m in margins:
            cat = score([(choose(v, cat_vecs, cats, m).value, r["category"]) for v, r in items])
            # Color is judged inside the true category, so a category miss doesn't count twice.
            col = score([(choose(v, color_vecs[r["category"]], colors, m).value, r["color"])
                         for v, r in items if r.get("color")])
            typ = score([(choose(v, type_vecs[r["category"]], types[r["category"]], m).value, r["type"])
                         for v, r in items if r.get("type") and r["category"] in type_vecs])
            report[(name, m)] = {"category": cat, "color": col, "type": typ}
        # The trained picker the app uses (docs/results.md, 24 Dec); "-" if models/pickers.npz is missing.
        if choose_trained(items[0][0], cat_vecs, cats, "category") is not None:
            cat = score([(choose_trained(v, cat_vecs, cats, "category").value, r["category"]) for v, r in items])
            col = score([(choose_trained(v, color_vecs[r["category"]], colors, "color").value, r["color"])
                         for v, r in items if r.get("color")])
            report[(name, "trained")] = {"category": cat, "color": col, "type": report[(name, MIN_MARGIN)]["type"]
                                         if (name, MIN_MARGIN) in report else (0, 0, 0.0)}
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("labels")
    ap.add_argument("--margins", default="0,0.005,0.01,0.02")
    ap.add_argument("--values", default="ebay_us", help="allowed-values file for the color list")
    args = ap.parse_args()

    from listright import allowed_values
    name = args.values if (allowed_values.FOLDER / f"{args.values}.json").exists() else "ebay_us_draft"
    colors = allowed_values.values("CHAIR", "Color", name)
    labels = Path(args.labels)
    with open(labels, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    report = evaluate(rows, labels.parent, [float(m) for m in args.margins.split(",")], colors)
    print(f"{len(rows)} photos, colors from {name}")
    print(f"{'variant':10} {'margin':>7} | {'category answered':>17} {'acc':>6} | {'color answered':>14} {'acc':>6}"
          f" | {'type answered':>13} {'acc':>6}")
    for (variant, m), r in report.items():
        (ca, ct, cacc), (oa, ot, oacc), (ta, tt, tacc) = r["category"], r["color"], r["type"]
        shown = m if isinstance(m, str) else f"{m:.3f}"
        print(f"{variant:10} {shown:>7} | {ca:>8}/{ct:<8} {cacc:6.1%} | {oa:>6}/{ot:<7} {oacc:6.1%}"
              f" | {ta:>6}/{tt:<6} {tacc:6.1%}")  # type: trained row = margin rule (Type isn't trained)


if __name__ == "__main__":
    main()

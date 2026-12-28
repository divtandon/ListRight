"""Which of eBay's 15,111 leaf categories is this item? Two ways, measured on the seller's own photos.

A. SigLIP: the cut-out's image vector vs a text vector per category ("a photo of Lamps, Home & Garden ...").
B. Florence-2 writes a caption of the cut-out; eBay's getCategorySuggestions turns the caption into categories.
C. Same as B on the whole photo, no cut-out (does the cut-out help or hurt?).

A suggestion is right if the category's own name matches the photo's label (data/my_photos/category_labels.csv,
private). Prints top-1 / top-3 for each method and every photo's suggestions.

Usage: python scripts/category_eval.py
"""

import csv
import json
import os
import re
import sys
import time
import urllib.parse
from pathlib import Path

import cv2
import numpy as np
from dotenv import load_dotenv
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from listright.ebay import API, MARKETPLACE, app_token  # noqa: E402
from listright.ebay import get as _get  # noqa: E402
from listright.api import decode  # noqa: E402  (the app's decoder: turns phone photos upright)
from listright.cutout import cut_out  # noqa: E402
from listright.describe import item_words  # noqa: E402
from listright.embed import embed_texts  # noqa: E402
from listright.pick_details import image_vector  # noqa: E402

CATS = json.loads((ROOT / "allowed_values/ebay_us_categories.json").read_text(encoding="utf-8"))["categories"]
VECS = ROOT / "data/ebay_category_vectors.npy"
FLORENCE = "florence-community/Florence-2-base"


def category_text(c: dict) -> str:
    parents = c["path"].split(" > ")[:-1]
    return f"a photo of {c['name']}, {' > '.join(parents[-2:])}"


def category_vectors() -> np.ndarray:
    if not VECS.exists():
        texts = [category_text(c) for c in CATS]
        vecs = np.concatenate([embed_texts(texts[i:i + 256]) for i in range(0, len(texts), 256)])
        np.save(VECS, vecs.astype(np.float16))
    return np.load(VECS).astype(np.float32)


def caption(model, processor, pil: Image.Image) -> str:
    inputs = processor(text="<CAPTION>", images=pil, return_tensors="pt")
    ids = model.generate(**inputs, max_new_tokens=40, num_beams=3)
    text = processor.batch_decode(ids, skip_special_tokens=False)[0]
    return processor.post_process_generation(text, task="<CAPTION>", image_size=pil.size)["<CAPTION>"].strip()


def main() -> None:
    from transformers import AutoProcessor, Florence2ForConditionalGeneration

    load_dotenv(ROOT / ".env")
    token = app_token(os.environ["EBAY_CLIENT_ID"], os.environ["EBAY_CLIENT_SECRET"])
    tree = _get(f"{API}/commerce/taxonomy/v1/get_default_category_tree_id?marketplace_id={MARKETPLACE}",
                token)["categoryTreeId"]
    vecs = category_vectors()
    model = Florence2ForConditionalGeneration.from_pretrained(FLORENCE).eval()
    processor = AutoProcessor.from_pretrained(FLORENCE)

    hits = {k: [0, 0] for k in ("A", "B", "C", "D", "E", "B+C", "D+E")}

    def suggest(text: str) -> list[str]:
        sugg = _get(f"{API}/commerce/taxonomy/v1/category_tree/{tree}/get_category_suggestions?"
                    f"q={urllib.parse.quote(text)}", token).get("categorySuggestions", [])
        return [s["category"]["categoryName"] for s in sugg[:3]]
    rows = list(csv.DictReader(open(ROOT / "data/my_photos/category_labels.csv", encoding="utf-8")))
    for r in rows:
        img = decode((ROOT / "data/my_photos" / r["file"]).read_bytes())
        h, w = img.shape[:2]
        white, _ = cut_out(img, int(float(r["fx"]) * w), int(float(r["fy"]) * h))
        pil = Image.fromarray(cv2.cvtColor(white, cv2.COLOR_BGR2RGB))

        t0 = time.perf_counter()
        sims = vecs @ image_vector(pil)
        a = [CATS[i]["name"] for i in np.argsort(sims)[::-1][:3]]
        ta = time.perf_counter() - t0

        t0 = time.perf_counter()
        cap = caption(model, processor, pil)
        b = suggest(cap)
        tb = time.perf_counter() - t0
        whole = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        cap_c = caption(model, processor, whole)
        c = suggest(cap_c)
        d, e = suggest(item_words(cap)), suggest(item_words(cap_c))

        def both(x, y):  # what the app shows: whole-photo answer first, then the cut-out's, top 3 distinct
            return list(dict.fromkeys(y + x))[:3]

        right = re.compile(r["right_if_name_matches"], re.I)
        for key, top in (("A", a), ("B", b), ("C", c), ("D", d), ("E", e), ("B+C", both(b, c)), ("D+E", both(d, e))):
            hits[key][0] += bool(top) and bool(right.search(top[0]))
            hits[key][1] += any(right.search(n) for n in top)
        print(f"\n{r['item']}  ({Path(r['file']).name})\n  A {ta:4.1f}s  {a}\n  B {tb:4.1f}s  \"{cap}\" -> {b}\n  C        \"{cap_c}\" -> {c}"
              f"\n  D        \"{item_words(cap)}\" -> {d}\n  E        \"{item_words(cap_c)}\" -> {e}", flush=True)

    n = len(rows)
    for key, name in (("A", "SigLIP vs category names"), ("B", "Florence-2 caption of the cut-out -> eBay"),
                      ("C", "Florence-2 caption of the whole photo -> eBay"),
                      ("D", "cut-out caption, item words only -> eBay"),
                      ("E", "whole-photo caption, item words only -> eBay"),
                      ("B+C", "both full captions (the app before 28 Dec)"),
                      ("D+E", "both, item words only")):
        print(f"{name}: top-1 {hits[key][0]}/{n}, top-3 {hits[key][1]}/{n}")


if __name__ == "__main__":
    main()

"""Baseline for the head-to-head: a small vision LLM reads the photo and fills in the
details directly, the way typical AI listing tools do. It always answers.

Two prompts:
  free  "what color is it?"            -> also counts answers that aren't eBay values
  list  "pick from eBay's 16 colors"   -> the fairest version of the baseline
Reports accuracy, how often the color isn't an eBay value, and seconds per photo.
Same labels CSV as listright/eval.py (image, category, color).

Usage: python scripts/vlm_baseline.py LABELS.csv [--model Qwen/Qwen3.5-2B] [--limit N] [--prompt free|list]
"""

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import torch
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from listright import allowed_values  # noqa: E402
from listright.pick_details import CATEGORY_WORDS  # noqa: E402

# Long side the photo is shrunk to before the model sees it: a 12 MP photo would be
# thousands of image tokens on CPU. 768 px keeps the item readable.
MAX_SIDE = 768
WORD_TO_CATEGORY = {w: c for c, w in CATEGORY_WORDS.items()} | {"wall art": "WALL_ART", "planter": "PLANTER",
                                                                "pillow": "PILLOW", "stool": "STOOL_SEATING"}


def prompt(colors: list[str], mode: str) -> str:
    cats = ", ".join(sorted(WORD_TO_CATEGORY))
    color_rule = (f"color: exactly one of: {', '.join(colors)}." if mode == "list"
                  else "color: the item's main color, one or two words.")
    return ("You are filling in an eBay listing for the item in this photo. "
            'Reply with JSON only, like {"category": "...", "color": "..."}.\n'
            f"category: exactly one of: {cats}.\n{color_rule}")


def parse(text: str) -> dict:
    """First {...} in the reply -> dict with lower-cased category and color ('' if missing)."""
    m = re.search(r"\{.*?\}", text, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        d = {}
    return {"category": str(d.get("category", "")).strip().lower(), "color": str(d.get("color", "")).strip()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("labels")
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--prompt", choices=["free", "list"], default="free")
    args = ap.parse_args()

    from transformers import AutoModelForImageTextToText, AutoProcessor
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.float32).eval()

    colors = allowed_values.values("CHAIR", "Color")
    labels = Path(args.labels)
    rows = list(csv.DictReader(open(labels, encoding="utf-8")))[: args.limit or None]
    text = prompt(colors, args.prompt)
    out, seconds = [], []
    for r in rows:
        img = ImageOps.exif_transpose(Image.open(labels.parent / r["image"])).convert("RGB")
        img.thumbnail((MAX_SIDE, MAX_SIDE))
        messages = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": text}]}]
        inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True,
                                               return_tensors="pt", enable_thinking=False)
        t = time.perf_counter()
        with torch.inference_mode():
            ids = model.generate(**inputs, max_new_tokens=40, do_sample=False)
        seconds.append(time.perf_counter() - t)
        reply = processor.decode(ids[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        p = parse(reply)
        out.append({"image": r["image"], "truth_category": r["category"], "truth_color": r.get("color", ""),
                    "category": WORD_TO_CATEGORY.get(p["category"], p["category"]), "color": p["color"],
                    "reply": reply})
        print(f"{r['image'][-30:]:30} {out[-1]['category']:14} {p['color']:12} ({seconds[-1]:.1f}s)")

    n = len(out)
    cat_right = sum(o["category"] == o["truth_category"] for o in out)
    labelled = [o for o in out if o["truth_color"]]
    col_right = sum(o["color"].lower() == o["truth_color"].lower() for o in labelled)
    off_list = sum(o["color"].lower() not in {c.lower() for c in colors} for o in out)
    print(f"\n{args.model}, prompt={args.prompt}, {n} photos, always answers")
    print(f"category right: {cat_right}/{n} = {cat_right / n:.1%}")
    if labelled:
        print(f"color right:    {col_right}/{len(labelled)} = {col_right / len(labelled):.1%}")
    print(f"color not an eBay value: {off_list}/{n} = {off_list / n:.1%}")
    print(f"seconds per photo: {sum(seconds) / n:.1f}")
    dest = labels.parent / f"vlm_baseline_{args.prompt}_{args.model.split('/')[-1]}.json"
    dest.write_text(json.dumps(out, indent=2))
    print(f"saved {dest}")


if __name__ == "__main__":
    main()

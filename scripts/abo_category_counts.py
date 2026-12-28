"""Count ABO product types that have a photo + English name, color and material.
Usage: python scripts/abo_category_counts.py data/abo/listings/metadata
"""
import gzip, json, glob, sys, collections
total = 0; types = collections.Counter(); usable = collections.Counter()
for f in sorted(glob.glob(sys.argv[1] + "/listings_*.json.gz")):
    for line in gzip.open(f, "rt", encoding="utf-8"):
        d = json.loads(line); total += 1
        t = d.get("product_type", [{}])[0].get("value")
        types[t] += 1
        en = lambda k: any(x.get("language_tag", "").startswith("en") for x in d.get(k, []))
        if d.get("main_image_id") and en("item_name") and en("color") and en("material"):
            usable[t] += 1
print("listings:", total, "| product types:", len(types))
print("top types with image + English name + color + material:")
for t, n in usable.most_common(30):
    print(f"  {t:<28}{n:>6}  (all: {types[t]})")

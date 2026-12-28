"""Draft a mapping from ABO's free-text colors to eBay-style color values, for human review.

ABO colors are often product names ("Scavo Willow", "Ocean"), so they can't be ground truth as-is.
This proposes a value by keyword match and marks the rest UNMAPPED; a person approves the final file.

Usage: python scripts/draft_color_map.py data/abo/listings/metadata data/abo/color_map_draft.csv
"""
import collections, csv, glob, gzip, json, re, sys

CATEGORIES = {"CHAIR", "SOFA", "RUG", "TABLE", "WALL_ART", "LAMP", "PLANTER", "JAR", "STOOL_SEATING", "PILLOW"}

# shortcut: eBay color list written from memory; replace with getItemAspectsForCategory values on 23 Dec.
# Order matters: first match wins ("light grey" -> Gray before "light" matters; "rose gold" -> Gold before Pink).
KEYWORDS = [
    ("Multicolor", r"multi|assorted|rainbow|mixed"),
    ("Gold", r"gold|brass"),
    ("Silver", r"silver|chrome|nickel|stainless|pewter"),
    ("Bronze", r"bronze|copper"),
    ("Clear", r"clear|transparent"),
    ("Gray", r"gr[ae]y|charcoal|slate|graphite|ash|smoke|stone|cement"),
    ("Beige", r"beige|cream|tan|sand|linen|oatmeal|natural|khaki|taupe|ivory|off.?white|ecru"),
    ("White", r"white|snow"),
    ("Black", r"black|ebony|onyx|jet"),
    ("Brown", r"brown|walnut|espresso|chocolate|coffee|mocha|oak|wood|teak|mahogany|cherry|chestnut|caramel|cognac|rust"),
    ("Blue", r"blue|navy|teal|turquoise|aqua|indigo|denim|cobalt|ocean|sky"),
    ("Green", r"green|olive|sage|emerald|mint|forest|moss|jade"),
    ("Red", r"red|burgundy|wine|crimson|maroon|scarlet"),
    ("Pink", r"pink|blush|rose|coral|fuchsia|magenta"),
    ("Purple", r"purple|violet|lavender|plum|lilac|mauve"),
    ("Yellow", r"yellow|mustard|lemon|ochre"),
    ("Orange", r"orange|peach|terracotta|amber"),
]

def propose(color):
    c = color.lower()
    hits = [name for name, pat in KEYWORDS if re.search(rf"\b(?:{pat})", c)]
    if len(set(hits)) > 1 and "Multicolor" not in hits:
        return "AMBIGUOUS:" + "/".join(dict.fromkeys(hits))
    return hits[0] if hits else "UNMAPPED"

counts = collections.Counter()
for f in sorted(glob.glob(sys.argv[1] + "/listings_*.json.gz")):
    for line in gzip.open(f, "rt", encoding="utf-8"):
        d = json.loads(line)
        if d.get("product_type", [{}])[0].get("value") not in CATEGORIES:
            continue
        for x in d.get("color", []):
            if x.get("language_tag", "").startswith("en"):
                counts[x["value"].strip()] += 1
                break

rows = [(c, n, propose(c)) for c, n in counts.most_common()]
with open(sys.argv[2], "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["abo_color", "count", "proposed_ebay_color"])
    w.writerows(rows)

total = sum(counts.values())
by = collections.Counter()
for _, n, p in rows:
    by["mapped" if ":" not in p and p != "UNMAPPED" else p.split(":")[0]] += n
print(f"{len(rows)} distinct ABO colors, {total} products")
for k, n in by.most_common():
    print(f"  {k:<10} {n:>5} products ({n / total:.0%})")

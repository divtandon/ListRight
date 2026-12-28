"""Pick 20 ABO products per category (fixed seed) and extract their main images.
Usage: python scripts/prepare_abo_sample.py data/abo
Writes <dir>/sample_200.csv and <dir>/sample_images/<image_id>.jpg
"""
import csv, gzip, glob, io, json, random, re, sys, tarfile
from pathlib import Path

CATEGORIES = ["CHAIR", "SOFA", "RUG", "TABLE", "WALL_ART",
              "LAMP", "PLANTER", "JAR", "STOOL_SEATING", "PILLOW"]
PER_CATEGORY = 20
root = Path(sys.argv[1])

def en(d, key):
    """First English value of a multilingual field, or None."""
    for x in d.get(key, []):
        if x.get("language_tag", "").startswith("en"):
            return x.get("value")
    return None

# 1. candidates: right type, has a main image, English name + color + material
pool = {c: [] for c in CATEGORIES}
for f in sorted(glob.glob(str(root / "listings/metadata/listings_*.json.gz"))):
    for line in gzip.open(f, "rt", encoding="utf-8"):
        d = json.loads(line)
        t = d.get("product_type", [{}])[0].get("value")
        # image_id becomes a filename: only accept the plain ABO alphabet (blocks "../" in downloaded data)
        if t in pool and re.fullmatch(r"[A-Za-z0-9+_-]+", d.get("main_image_id") or "") and all(en(d, k) for k in ("item_name", "color", "material")):
            pool[t].append({"item_id": d["item_id"], "product_type": t,
                            "item_name": en(d, "item_name"), "color": en(d, "color"),
                            "material": en(d, "material"), "image_id": d["main_image_id"]})

rng = random.Random(42)
sample = []
for c in CATEGORIES:
    items = sorted(pool[c], key=lambda r: r["item_id"])
    sample += rng.sample(items, PER_CATEGORY)

# 2. image_id -> path inside the archive, then extract only those 200 files
tar_path = root / "abo-images-small.tar"
wanted = {r["image_id"] for r in sample}
out_dir = root / "sample_images"
out_dir.mkdir(exist_ok=True)
with tarfile.open(tar_path) as tar:
    meta = tar.extractfile("images/metadata/images.csv.gz")
    paths = {row["image_id"]: row["path"] for row in csv.DictReader(io.TextIOWrapper(gzip.open(meta), encoding="utf-8"))
             if row["image_id"] in wanted}
    member_to_id = {f"images/small/{p}": i for i, p in paths.items()}
    for m in tar:
        if m.name in member_to_id:
            (out_dir / f"{member_to_id[m.name]}.jpg").write_bytes(tar.extractfile(m).read())

for r in sample:
    r["image_file"] = f"sample_images/{r['image_id']}.jpg"
with open(root / "sample_200.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(sample[0]))
    w.writeheader(); w.writerows(sample)

missing = [r["image_id"] for r in sample if not (root / r["image_file"]).exists()]
assert not missing, f"{len(missing)} images missing, e.g. {missing[:3]}"
print(f"OK: {len(sample)} products, {len(list(out_dir.glob('*.jpg')))} images")

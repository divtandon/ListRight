"""Build the RAG catalog: every usable ABO product in our 10 categories.

Usage: python scripts/build_catalog.py data/abo
Writes <dir>/catalog.csv (one row per product, English text fields),
<dir>/catalog_images/<image_id>.jpg and <dir>/catalog_vectors.npy
(row i = SigLIP 2 image vector of catalog.csv row i).
"""

import csv
import gzip
import glob
import io
import json
import re
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from listright.embed import embed_images  # noqa: E402

CATEGORIES = {"CHAIR", "SOFA", "RUG", "TABLE", "WALL_ART", "LAMP", "PLANTER", "JAR", "STOOL_SEATING", "PILLOW"}
TEXT_FIELDS = ["item_name", "brand", "color", "material", "style"]
BATCH = 32


def en_all(d: dict, key: str) -> list[str]:
    return [x["value"] for x in d.get(key, []) if x.get("language_tag", "").startswith("en") and x.get("value")]


def read_products(root: Path) -> list[dict]:
    rows = []
    for f in sorted(glob.glob(str(root / "listings/metadata/listings_*.json.gz"))):
        for line in gzip.open(f, "rt", encoding="utf-8"):
            d = json.loads(line)
            t = d.get("product_type", [{}])[0].get("value")
            # image_id becomes a filename: plain ABO alphabet only (blocks "../" in downloaded data)
            if t not in CATEGORIES or not re.fullmatch(r"[A-Za-z0-9+_-]+", d.get("main_image_id") or ""):
                continue
            row = {"item_id": d["item_id"], "product_type": t, "image_id": d["main_image_id"]}
            row |= {k: (en_all(d, k) or [""])[0] for k in TEXT_FIELDS}
            if not row["item_name"]:
                continue
            row["bullets"] = " | ".join(en_all(d, "bullet_point")[:5])
            rows.append(row)
    rows.sort(key=lambda r: r["item_id"])
    # ABO lists some products once per marketplace; keep one row per item_id.
    return list({r["item_id"]: r for r in rows}.values())


def extract_images(root: Path, rows: list[dict]) -> Path:
    out = root / "catalog_images"
    out.mkdir(exist_ok=True)
    wanted = {r["image_id"] for r in rows if not (out / f"{r['image_id']}.jpg").exists()}
    if wanted:
        with tarfile.open(root / "abo-images-small.tar") as tar:
            meta = tar.extractfile("images/metadata/images.csv.gz")
            member_to_id = {f"images/small/{row['path']}": row["image_id"]
                            for row in csv.DictReader(io.TextIOWrapper(gzip.open(meta), encoding="utf-8"))
                            if row["image_id"] in wanted}
            for m in tar:
                if m.name in member_to_id:
                    (out / f"{member_to_id[m.name]}.jpg").write_bytes(tar.extractfile(m).read())
    return out


def main() -> None:
    root = Path(sys.argv[1])
    rows = read_products(root)
    img_dir = extract_images(root, rows)
    rows = [r for r in rows if (img_dir / f"{r['image_id']}.jpg").exists()]
    print(f"{len(rows)} products with images")

    with open(root / "catalog.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    vecs, t0 = [], time.perf_counter()
    for i in range(0, len(rows), BATCH):
        batch = [Image.open(img_dir / f"{r['image_id']}.jpg").convert("RGB") for r in rows[i:i + BATCH]]
        vecs.append(embed_images(batch))
        if i % (BATCH * 20) == 0:
            print(f"  {i + len(batch)}/{len(rows)}  {time.perf_counter() - t0:.0f}s", flush=True)
    vectors = np.concatenate(vecs)
    assert vectors.shape == (len(rows), 768) and np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-3)
    np.save(root / "catalog_vectors.npy", vectors)
    print(f"done: {vectors.shape} in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()

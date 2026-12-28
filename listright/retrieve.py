"""Find the catalog products most similar to the seller's photo (RAG retrieval).

The catalog (scripts/build_catalog.py) is 6,363 ABO products with SigLIP 2 image
vectors. Vectors are unit length, so cosine similarity = one matrix-vector product.
At this size exact search takes milliseconds; pgvector HNSW is the same query in SQL.
"""

import csv
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

CATALOG_DIR = Path(__file__).resolve().parents[1] / "data" / "abo"


@dataclass
class Match:
    item_id: str
    product_type: str
    item_name: str
    color: str
    material: str
    style: str
    brand: str
    bullets: str
    image_id: str
    similarity: float


@cache
def load_catalog(folder: Path = CATALOG_DIR) -> tuple[list[dict], np.ndarray]:
    with open(folder / "catalog.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    vectors = np.load(folder / "catalog_vectors.npy")
    assert len(rows) == len(vectors), "catalog.csv and catalog_vectors.npy are out of sync; rebuild"
    return rows, vectors


def similar(query_vec: np.ndarray, k: int = 5, category: str | None = None,
            exclude_item: str | None = None, folder: Path = CATALOG_DIR) -> list[Match]:
    """Top-k catalog products by cosine similarity, optionally within one category.

    exclude_item: leave out a product (so an eval on catalog photos can't find itself).
    """
    rows, vectors = load_catalog(folder)
    sims = vectors @ query_vec
    keep = np.ones(len(rows), bool)
    if category:
        keep &= np.array([r["product_type"] == category for r in rows])
    if exclude_item:
        keep &= np.array([r["item_id"] != exclude_item for r in rows])
    sims = np.where(keep, sims, -np.inf)
    top = np.argsort(sims)[::-1][:k]
    return [Match(**{f: rows[i][f] for f in Match.__dataclass_fields__ if f != "similarity"},
                  similarity=float(sims[i])) for i in top if np.isfinite(sims[i])]


def by_ids(item_ids: list[str], folder: Path = CATALOG_DIR, rows: list[dict] | None = None) -> list[Match]:
    """Catalog products by id, in the given order: the page sends back the ids /analyze found,
    so writing the title later doesn't need the photo again. similarity is unknown here (0).
    rows: catalog rows already loaded (the API reads them from Postgres); default: catalog.csv."""
    if not item_ids:
        return []
    rows = rows if rows is not None else load_catalog(folder)[0]
    index = {r["item_id"]: r for r in rows}
    return [Match(**{f: index[i][f] for f in Match.__dataclass_fields__ if f != "similarity"}, similarity=0.0)
            for i in item_ids if i in index]


def similar_db(query_vec: np.ndarray, conn, k: int = 5, category: str | None = None,
               exclude_item: str | None = None) -> list[Match]:
    """Same as similar(), but pgvector's HNSW index finds the neighbours inside Postgres.

    conn: an open SQLAlchemy connection (listright.db.engine().connect()).
    """
    from sqlalchemy import select, text

    from listright.db import Product

    fields = [f for f in Match.__dataclass_fields__ if f != "similarity"]
    distance = Product.embedding.cosine_distance(query_vec.tolist())
    query = select(*[getattr(Product, f) for f in fields], distance.label("distance")).order_by(distance).limit(k)
    if category:
        query = query.where(Product.product_type == category)
    if exclude_item:
        query = query.where(Product.item_id != exclude_item)
    # HNSW looks at ~40 candidates, then filters: a category filter could leave fewer than k.
    # Iterative scan (pgvector 0.8+) keeps searching until k rows pass the filter.
    conn.execute(text("SET hnsw.iterative_scan = strict_order"))
    return [Match(**{f: row._mapping[f] for f in fields}, similarity=1 - row.distance)
            for row in conn.execute(query)]


def rows_db(conn) -> list[dict]:
    """Every catalog row from Postgres, without vectors: the same dicts load_catalog() gives,
    so a deployed server needs no catalog files on disk."""
    from sqlalchemy import select

    from listright.db import Product

    fields = [f for f in Match.__dataclass_fields__ if f != "similarity"]
    return [dict(r._mapping) for r in conn.execute(select(*[getattr(Product, f) for f in fields]))]

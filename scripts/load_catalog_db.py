"""Copy the catalog (catalog.csv + catalog_vectors.npy) into Postgres, then check the HNSW index.

Run after `docker compose up -d` and `alembic upgrade head`:
    python scripts/load_catalog_db.py [--check 200]

The check asks both searches for the top 5 of N catalog products and reports
recall@5 = share of the exact top 5 that the HNSW index also returned, plus the time per query.
"""

import argparse
import time

import numpy as np
from sqlalchemy import delete, insert

from listright.db import Product, engine
from listright.retrieve import load_catalog, similar, similar_db


def load(conn, rows, vectors):
    conn.execute(delete(Product))
    conn.execute(insert(Product), [r | {"embedding": v.tolist()} for r, v in zip(rows, vectors)])


def check(conn, rows, vectors, n, k=5, seed=42):
    picks = np.random.default_rng(seed).choice(len(rows), n, replace=False)
    hits, exact_s, db_s = 0, 0.0, 0.0
    for i in picks:
        t = time.perf_counter()
        exact = {m.item_id for m in similar(vectors[i], k)}
        exact_s += time.perf_counter() - t
        t = time.perf_counter()
        hnsw = {m.item_id for m in similar_db(vectors[i], conn, k)}
        db_s += time.perf_counter() - t
        hits += len(exact & hnsw)
    print(f"recall@{k} over {n} queries: {hits / (n * k):.1%}")
    print(f"per query: exact NumPy {1000 * exact_s / n:.1f} ms, pgvector HNSW {1000 * db_s / n:.1f} ms")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", type=int, default=200, help="queries for the recall check (0 = skip)")
    args = ap.parse_args()
    rows, vectors = load_catalog()
    with engine().begin() as conn:
        t = time.perf_counter()
        load(conn, rows, vectors)
        print(f"loaded {len(rows)} products in {time.perf_counter() - t:.1f} s")
    if args.check:
        with engine().connect() as conn:
            check(conn, rows, vectors, args.check)


if __name__ == "__main__":
    main()

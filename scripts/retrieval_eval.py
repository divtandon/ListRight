"""Retrieval eval: does pgvector's HNSW index find the same neighbours as an exact search, and how fast?

For 200 catalog products (seed 42), each used as a query with itself left out:
- ANN recall@5: share of the exact top-5 (numpy, every vector compared) that HNSW also returns.
- Relevance: share of the 5 neighbours (no category filter) that are the same product type.
- Speed: ms per query for numpy exact, Postgres exact (full scan) and Postgres HNSW (index forced).

Finding (25 Dec): at 6,363 vectors Postgres's planner picks a full scan over the HNSW index on
its own, and it is right: reading every vector (~15 ms) beats walking the graph. So the HNSW
run forces the index (enable_seqscan = off) to measure the index's real recall.

Needs the Postgres container with the catalog loaded (scripts/load_catalog_db.py).

    python -m scripts.retrieval_eval
"""
import random
import statistics
import time

import numpy as np
from sqlalchemy import text

from listright.db import engine
from listright.retrieve import load_catalog, similar, similar_db

N, K = 200, 5


def timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return out, (time.perf_counter() - t0) * 1000


def main() -> None:
    rows, vectors = load_catalog()
    queries = random.Random(42).sample(range(len(rows)), N)
    recall, same_type, ms = [], [], {"numpy exact": [], "postgres exact": [], "postgres hnsw": []}
    with engine().connect() as conn:
        for i in queries:
            item = rows[i]["item_id"]
            exact, t = timed(lambda: similar(vectors[i], K, exclude_item=item))
            ms["numpy exact"].append(t)
            conn.execute(text("SET enable_seqscan = off"))  # force the HNSW index
            hnsw, t = timed(lambda: similar_db(vectors[i], conn, K, exclude_item=item))
            ms["postgres hnsw"].append(t)
            conn.execute(text("SET enable_seqscan = on; SET enable_indexscan = off"))  # full scan: exact
            _, t = timed(lambda: similar_db(vectors[i], conn, K, exclude_item=item))
            ms["postgres exact"].append(t)
            conn.execute(text("SET enable_indexscan = on"))
            truth = {m.item_id for m in exact}
            recall.append(len(truth & {m.item_id for m in hnsw}) / K)
            same_type.append(np.mean([m.product_type == rows[i]["product_type"] for m in exact]))
    print(f"{N} queries, {len(rows):,} products, k={K}")
    print(f"ANN recall@{K} (HNSW vs exact): {np.mean(recall):.3f}  (queries with all 5 found: {np.mean([r == 1 for r in recall]):.1%})")
    print(f"same product type among the {K} neighbours (no category filter): {np.mean(same_type):.1%}")
    for name, v in ms.items():
        print(f"{name:15} median {statistics.median(v):6.2f} ms   p95 {np.percentile(v, 95):6.2f} ms")


if __name__ == "__main__":
    main()

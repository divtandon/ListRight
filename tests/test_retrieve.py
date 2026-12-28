import csv

import numpy as np
import pytest

from listright.retrieve import similar

FIELDS = ["item_id", "product_type", "image_id", "item_name", "brand", "color", "material", "style", "bullets"]


@pytest.fixture
def catalog(tmp_path):
    rows = [("A", "CHAIR"), ("B", "CHAIR"), ("C", "SOFA"), ("D", "CHAIR")]
    with open(tmp_path / "catalog.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for item, cat in rows:
            w.writerow({f: "" for f in FIELDS} | {"item_id": item, "product_type": cat, "item_name": f"name {item}"})
    vecs = np.array([[1, 0], [0.8, 0.6], [0.99, 0.14], [0, 1]], np.float32)
    np.save(tmp_path / "catalog_vectors.npy", vecs / np.linalg.norm(vecs, axis=1, keepdims=True))
    return tmp_path


def ids(matches):
    return [m.item_id for m in matches]


def test_top_k_by_similarity(catalog):
    assert ids(similar(np.array([1, 0], np.float32), k=3, folder=catalog)) == ["A", "C", "B"]


def test_category_filter(catalog):
    assert ids(similar(np.array([1, 0], np.float32), k=3, category="CHAIR", folder=catalog)) == ["A", "B", "D"]


def test_exclude_self(catalog):
    assert ids(similar(np.array([1, 0], np.float32), k=2, exclude_item="A", folder=catalog)) == ["C", "B"]


def test_fewer_than_k_available(catalog):
    assert ids(similar(np.array([1, 0], np.float32), k=5, category="SOFA", folder=catalog)) == ["C"]


def test_by_ids_keeps_order_and_skips_unknown(catalog):
    from listright.retrieve import by_ids
    assert ids(by_ids(["C", "nope", "A"], folder=catalog)) == ["C", "A"]

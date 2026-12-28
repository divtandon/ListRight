"""similar_db must give the same answers as similar(). Needs Postgres; skipped when none is running."""

import uuid

import numpy as np
import pytest
from sqlalchemy import insert, text
from sqlalchemy.exc import OperationalError

from listright.db import DIM, Product, engine
from listright.retrieve import by_ids, rows_db, similar_db

ROWS = [("A", "CHAIR"), ("B", "CHAIR"), ("C", "SOFA"), ("D", "CHAIR")]
VECS = [[1, 0], [0.8, 0.6], [0.99, 0.14], [0, 1]]


def vec(xy):
    v = np.zeros(DIM, np.float32)
    v[:2] = xy
    return v / np.linalg.norm(v)


@pytest.fixture
def conn():
    try:
        connection = engine().connect()
    except OperationalError:
        pytest.skip("no Postgres running (docker compose up -d)")
    schema = f"test_{uuid.uuid4().hex[:8]}"  # throwaway schema: never touches the real products table
    connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    connection.execute(text(f"CREATE SCHEMA {schema}"))
    connection.execute(text(f"SET search_path TO {schema}, public"))
    # no "already exists?" check: it would see public.products and write test rows into the real table
    Product.__table__.create(connection, checkfirst=False)
    connection.execute(insert(Product), [
        {"item_id": item, "product_type": cat, "image_id": "", "item_name": f"name {item}", "brand": "",
         "color": "", "material": "", "style": "", "bullets": "", "embedding": vec(v).tolist()}
        for (item, cat), v in zip(ROWS, VECS)])
    yield connection
    connection.rollback()
    connection.execute(text(f"DROP SCHEMA IF EXISTS {schema} CASCADE"))
    connection.commit()
    connection.close()


def ids(matches):
    return [m.item_id for m in matches]


def test_top_k_by_similarity(conn):
    matches = similar_db(vec([1, 0]), conn, k=3)
    assert ids(matches) == ["A", "C", "B"]
    assert matches[0].similarity == pytest.approx(1.0, abs=1e-5)


def test_category_filter(conn):
    assert ids(similar_db(vec([1, 0]), conn, k=3, category="CHAIR")) == ["A", "B", "D"]


def test_exclude_self(conn):
    assert ids(similar_db(vec([1, 0]), conn, k=2, exclude_item="A")) == ["C", "B"]


def test_fewer_than_k_available(conn):
    assert ids(similar_db(vec([1, 0]), conn, k=5, category="SOFA")) == ["C"]


def test_rows_db_feeds_by_ids_without_files(conn):
    rows = rows_db(conn)
    assert sorted(r["item_id"] for r in rows) == ["A", "B", "C", "D"]
    assert "embedding" not in rows[0]
    assert [m.item_name for m in by_ids(["C", "A"], rows=rows)] == ["name C", "name A"]

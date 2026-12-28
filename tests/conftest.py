"""Shared fixtures."""

import uuid

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.exc import OperationalError

from listright.db import RefreshToken, SavedListing, User, database_url, engine


@pytest.fixture
def eng():
    """An engine whose connections only see a throwaway schema with fresh auth tables."""
    try:
        admin = engine().connect()
    except OperationalError:
        pytest.skip("no Postgres running (docker compose up -d)")
    schema = f"test_{uuid.uuid4().hex[:8]}"
    admin.execute(text(f"CREATE SCHEMA {schema}"))
    admin.commit()
    test_engine = create_engine(database_url(), connect_args={"options": f"-csearch_path={schema}"})
    with test_engine.begin() as conn:
        for table in (User.__table__, RefreshToken.__table__, SavedListing.__table__):
            table.create(conn, checkfirst=False)
    yield test_engine
    test_engine.dispose()
    admin.execute(text(f"DROP SCHEMA IF EXISTS {schema} CASCADE"))
    admin.commit()
    admin.close()



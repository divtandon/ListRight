"""Postgres + pgvector tables.

products: one row per ABO product, its text fields (wording examples) and its SigLIP 2
image vector. An HNSW index on the vector makes "5 nearest products" a fast SQL query.
users / refresh_tokens / listings: accounts, sessions, and each seller's saved listings
(what ListRight predicted next to what the seller kept, for the user study).
"""

import os

from dotenv import load_dotenv
from pgvector.sqlalchemy import Vector
from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, Index, Integer, LargeBinary, String, Text, create_engine, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

DIM = 768  # SigLIP 2 base vector size


class Base(DeclarativeBase):
    pass


class Product(Base):
    __tablename__ = "products"

    item_id: Mapped[str] = mapped_column(String(20), primary_key=True)
    product_type: Mapped[str] = mapped_column(String(40), index=True)
    image_id: Mapped[str] = mapped_column(String(40))
    item_name: Mapped[str] = mapped_column(Text)
    brand: Mapped[str] = mapped_column(Text)
    color: Mapped[str] = mapped_column(Text)
    material: Mapped[str] = mapped_column(Text)
    style: Mapped[str] = mapped_column(Text)
    bullets: Mapped[str] = mapped_column(Text)
    embedding = mapped_column(Vector(DIM), nullable=False)

    __table_args__ = (
        # m / ef_construction are pgvector's defaults; cosine ops because SigLIP vectors are compared by angle
        Index("products_embedding_hnsw", "embedding", postgresql_using="hnsw",
              postgresql_with={"m": 16, "ef_construction": 64},
              postgresql_ops={"embedding": "vector_cosine_ops"}),
    )


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    email: Mapped[str] = mapped_column(String(254), unique=True)  # stored lower-case
    password_hash: Mapped[str] = mapped_column(String(60))         # bcrypt, never the password
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class RefreshToken(Base):
    """One row per login session. Only a SHA-256 of the token is stored, so a database
    leak doesn't hand out sessions; revoked_at ends it (logout, or reuse after rotation)."""
    __tablename__ = "refresh_tokens"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    token_hash: Mapped[str] = mapped_column(String(64), unique=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class SavedListing(Base):
    __tablename__ = "listings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    category: Mapped[str] = mapped_column(String(100))  # the eBay category name
    title: Mapped[str] = mapped_column(Text)
    description: Mapped[str] = mapped_column(Text)
    predicted = mapped_column(JSONB, nullable=False)  # aspect -> what ListRight filled in (null = asked)
    final = mapped_column(JSONB, nullable=False)      # aspect -> what the seller kept
    photo: Mapped[bytes | None] = mapped_column(LargeBinary)  # small cut-out JPEG (thumbnail)


def database_url() -> str:
    load_dotenv()
    url = os.getenv("DATABASE_URL", "postgresql://listright:listright@localhost:5433/listright")
    # Neon and .env give plain postgresql://; SQLAlchemy needs the driver name for psycopg 3
    return url.replace("postgresql://", "postgresql+psycopg://", 1)


def engine(url: str | None = None):
    # fail in 5 s when Postgres is down, instead of hanging /health and the tests
    return create_engine(url or database_url(), connect_args={"connect_timeout": 5}, pool_pre_ping=True)

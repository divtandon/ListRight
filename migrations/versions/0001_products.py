"""Catalog table with a pgvector column and an HNSW cosine index.

Revision ID: 0001
"""
import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector

revision = "0001"
down_revision = None


def upgrade():
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.create_table(
        "products",
        sa.Column("item_id", sa.String(20), primary_key=True),
        sa.Column("product_type", sa.String(40), nullable=False),
        sa.Column("image_id", sa.String(40), nullable=False),
        *[sa.Column(name, sa.Text, nullable=False)
          for name in ("item_name", "brand", "color", "material", "style", "bullets")],
        sa.Column("embedding", Vector(768), nullable=False),
    )
    op.create_index("ix_products_product_type", "products", ["product_type"])
    op.create_index("products_embedding_hnsw", "products", ["embedding"], postgresql_using="hnsw",
                    postgresql_with={"m": 16, "ef_construction": 64},
                    postgresql_ops={"embedding": "vector_cosine_ops"})


def downgrade():
    op.drop_table("products")

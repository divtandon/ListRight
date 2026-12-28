"""Saved listings keep a small cut-out photo.

Revision ID: 0003
"""
import sqlalchemy as sa
from alembic import op

revision = "0003"
down_revision = "0002"


def upgrade():
    op.add_column("listings", sa.Column("photo", sa.LargeBinary, nullable=True))


def downgrade():
    op.drop_column("listings", "photo")

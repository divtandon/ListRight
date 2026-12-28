"""A listing's category is now any eBay category's name (up to 50 letters), not one of our 10.

Revision ID: 0004
"""
import sqlalchemy as sa
from alembic import op

revision = "0004"
down_revision = "0003"


def upgrade():
    op.alter_column("listings", "category", type_=sa.String(100), existing_type=sa.String(40))


def downgrade():
    op.alter_column("listings", "category", type_=sa.String(40), existing_type=sa.String(100))

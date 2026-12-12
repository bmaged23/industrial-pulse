"""index predictions.event_id

The stream processor checks for a duplicate by event id twice per event. The column had no index,
so each check scanned the whole predictions table and the cost per event grew with the table
(found by the Task 4 benchmark). IF NOT EXISTS keeps this safe on a database where the index was
already created by hand.

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-12 02:30:00
"""

from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE INDEX IF NOT EXISTS ix_predictions_event_id ON predictions (event_id)")


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_predictions_event_id")

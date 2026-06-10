"""Add composite index on job_info(schedule_state, priority, spot_job_id).

Fork-local migration (no upstream equivalent). It supports the managed-jobs
pool-capacity admission gate added in this fork: the scheduler's claim query
(`get_waiting_job_async` in `sky/jobs/state.py`) filters
`schedule_state = WAITING` and orders by `(priority DESC, spot_job_id ASC)` on
every monitor-loop iteration of every jobs controller, and the gate's
`get_distinct_waiting_pools` also filters on `schedule_state`. Without this
index the claim query is a full SCAN of `job_info` plus a temp B-tree sort.

The composite (with `priority DESC`) lets SQLite/PostgreSQL satisfy both the
`schedule_state` equality filter and the ORDER BY directly from the index, with
no separate sort. The leftmost `schedule_state` prefix also serves
`get_distinct_waiting_pools`.

NOTE (fork reconciliation): this revision chains off upstream's 020. When the
fork later syncs to an upstream that adds its own post-020 spot_jobs migration,
Alembic will report multiple heads; resolve with a one-time `alembic merge`.

Revision ID: 021
Revises: 020
Create Date: 2026-06-10

"""
# pylint: disable=invalid-name
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = '021'
down_revision: Union[str, Sequence[str], None] = '020'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_INDEX_NAME = 'ix_job_info_schedule_state_priority'
_TABLE_NAME = 'job_info'


def _existing_indexes(table_name: str) -> set:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    return {ix['name'] for ix in inspector.get_indexes(table_name)}


def upgrade():
    """Create the composite index if it doesn't already exist.

    Idempotent: skips if the index already exists. Created inside an
    autocommit block so PostgreSQL accepts the implicit transactional DDL and
    SQLite runs it directly (matches migration 020).
    """
    if _INDEX_NAME in _existing_indexes(_TABLE_NAME):
        return
    with op.get_context().autocommit_block():
        op.create_index(
            _INDEX_NAME,
            _TABLE_NAME,
            [
                sa.text('schedule_state'),
                sa.text('priority DESC'),
                sa.text('spot_job_id'),
            ],
        )


def downgrade():
    """No-op for backward compatibility."""
    pass

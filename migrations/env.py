"""Alembic environment: DATABASE_URL from the environment, metadata from storage.schema."""

import os

from alembic import context
from sqlalchemy import create_engine

from industrial_pulse.storage.schema import metadata

target_metadata = metadata


def run_offline() -> None:
    context.configure(url=os.environ["DATABASE_URL"], target_metadata=metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()


def run_online() -> None:
    engine = create_engine(os.environ["DATABASE_URL"])
    with engine.connect() as conn:
        context.configure(connection=conn, target_metadata=metadata, compare_type=True)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_offline()
else:
    run_online()

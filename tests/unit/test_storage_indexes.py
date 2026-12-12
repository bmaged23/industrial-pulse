"""Query-plan regression tests for the stream processor's hot lookups."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from sqlalchemy import create_engine, inspect, select, text

from industrial_pulse.storage.schema import metadata, predictions

ROOT = Path(__file__).resolve().parents[2]


def test_duplicate_check_uses_an_index():
    """`_existing` runs this query twice per event; a full scan grew the cost with the table."""
    engine = create_engine("sqlite://")
    metadata.create_all(engine)
    query = select(predictions).where(predictions.c.event_id == "e1")
    compiled = query.compile(engine, compile_kwargs={"literal_binds": True})
    with engine.connect() as conn:
        plan = conn.execute(text("EXPLAIN QUERY PLAN " + str(compiled))).fetchall()
    detail = " ".join(str(row[-1]) for row in plan)
    assert "USING INDEX" in detail or "USING COVERING INDEX" in detail, detail
    assert "SCAN predictions" not in detail, detail


def test_migrations_create_the_event_id_index(tmp_path):
    """Upgrade to head twice (the index may already exist), then downgrade one step."""
    url = f"sqlite:///{tmp_path / 'm.db'}"
    env = {**os.environ, "DATABASE_URL": url}

    def alembic(*args: str) -> None:
        subprocess.run(
            [sys.executable, "-m", "alembic", "-c", str(ROOT / "alembic.ini"), *args],
            check=True,
            env=env,
            cwd=ROOT,
            capture_output=True,
        )

    def index_names() -> set[str]:
        return {i["name"] for i in inspect(create_engine(url)).get_indexes("predictions")}

    alembic("upgrade", "head")
    assert "ix_predictions_event_id" in index_names()
    alembic("upgrade", "head")  # no error when it is already there
    alembic("downgrade", "0002")
    assert "ix_predictions_event_id" not in index_names()

"""PostgreSQL schema (SQLAlchemy Core). Alembic migrations in migrations/ mirror these tables.

Unique constraints give logical idempotency: one reading per event, one prediction per
(engine, cycle, release), one alert per alert_id.
"""

from __future__ import annotations

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Float,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    UniqueConstraint,
    func,
)

metadata = MetaData()

engines = Table(
    "engines",
    metadata,
    Column("engine_key", String(32), primary_key=True),
    Column("subset", String(8), nullable=False),
    Column("last_cycle", Integer, nullable=False, default=0),
    Column("n_readings", Integer, nullable=False, default=0),
    Column("alert_state", JSON, nullable=True),
    Column("updated_at", DateTime(timezone=True), server_default=func.now(), onupdate=func.now()),
)

sensor_readings = Table(
    "sensor_readings",
    metadata,
    Column(
        "id", BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True
    ),
    Column("event_id", String(64), nullable=False, unique=True),
    Column("engine_key", String(32), nullable=False),
    Column("cycle", Integer, nullable=False),
    Column("schema_version", String(8), nullable=False),
    Column("settings", JSON, nullable=False),
    Column("sensors", JSON, nullable=False),
    Column("event_time", DateTime(timezone=True), nullable=False),
    Column("ingest_time", DateTime(timezone=True), nullable=False),
    UniqueConstraint("engine_key", "cycle", name="uq_reading_engine_cycle"),
    Index("ix_readings_engine_cycle", "engine_key", "cycle"),
)

predictions = Table(
    "predictions",
    metadata,
    Column("prediction_id", String(64), primary_key=True),
    Column("event_id", String(64), nullable=False),
    Column("engine_key", String(32), nullable=False),
    Column("cycle", Integer, nullable=False),
    Column("release_id", String(64), nullable=False),
    Column("rul_model_version", String(128), nullable=False),
    Column("anomaly_model_version", String(128), nullable=False),
    Column("feature_schema_hash", String(32), nullable=False),
    Column("status", String(16), nullable=False),  # ok | warmup
    Column("rul_pred", Float, nullable=True),
    Column("anomaly_score", Float, nullable=True),
    Column("score_type", String(32), nullable=False),
    Column("anomaly_threshold", Float, nullable=True),
    Column("history_len", Integer, nullable=False),
    Column("feature_snapshot", JSON, nullable=True),
    Column("path", String(8), nullable=False, default="stream"),
    Column("created_at", DateTime(timezone=True), server_default=func.now()),
    UniqueConstraint("engine_key", "cycle", "release_id", "path", name="uq_prediction_logical"),
    Index("ix_predictions_engine_cycle", "engine_key", "cycle"),
    Index("ix_predictions_created", "created_at"),
    # The processor looks an event up by id twice per event (duplicate check). Without this index
    # that is a full scan of the table, so the cost per event grew with the table: 19 -> 29
    # events/s on 168k rows once added (docs/streaming-benchmark.md).
    Index("ix_predictions_event_id", "event_id"),
)

explanations = Table(
    "explanations",
    metadata,
    Column(
        "id", BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True
    ),
    Column("prediction_id", String(64), nullable=False),
    Column("method", String(32), nullable=False),
    Column("model_version", String(128), nullable=False),
    Column("status", String(16), nullable=False),  # pending | done | failed
    Column("payload", JSON, nullable=True),
    Column("created_at", DateTime(timezone=True), server_default=func.now()),
    UniqueConstraint("prediction_id", "method", "model_version", name="uq_explanation"),
)

alerts = Table(
    "alerts",
    metadata,
    Column("alert_id", String(64), primary_key=True),
    Column("engine_key", String(32), nullable=False),
    Column("cycle", Integer, nullable=False),
    Column("kind", String(16), nullable=False),
    Column("severity", String(16), nullable=False),
    Column("status", String(16), nullable=False, default="open"),
    Column("policy_version", String(32), nullable=False),
    Column("prediction_id", String(64), nullable=False),
    Column("reason", JSON, nullable=False),
    Column("created_at", DateTime(timezone=True), server_default=func.now()),
    Index("ix_alerts_engine_cycle", "engine_key", "cycle"),
    Index("ix_alerts_created", "created_at"),
)

model_deployments = Table(
    "model_deployments",
    metadata,
    Column(
        "id", BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True
    ),
    Column("release_id", String(64), nullable=False),
    Column("manifest_sha256", String(64), nullable=False),
    Column("action", String(16), nullable=False),  # load | promote | rollback
    Column("detail", JSON, nullable=True),
    Column("created_at", DateTime(timezone=True), server_default=func.now()),
)

outbox = Table(
    "outbox",
    metadata,
    Column(
        "id", BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True
    ),
    Column("message_id", String(64), nullable=False, unique=True),
    Column("topic", String(64), nullable=False),
    Column("key", String(64), nullable=False),
    Column("payload", JSON, nullable=False),
    Column("published", Boolean, nullable=False, default=False),
    Column("attempts", Integer, nullable=False, default=0),
    Column("created_at", DateTime(timezone=True), server_default=func.now()),
    Index("ix_outbox_unpublished", "published", "id"),
)

replay_runs = Table(
    "replay_runs",
    metadata,
    Column("replay_id", String(64), primary_key=True),
    Column("config", JSON, nullable=False),
    Column("events_sent", Integer, nullable=False, default=0),
    Column("status", String(16), nullable=False),
    Column("note", Text, nullable=True),
    Column("created_at", DateTime(timezone=True), server_default=func.now()),
)


# ---------------------------------------------------------------- M12 engineer UI: access control
users = Table(
    "users",
    metadata,
    Column("username", String(64), primary_key=True),
    Column("display_name", String(128), nullable=False),
    Column("password_hash", String(256), nullable=False),  # scrypt, see api/security.py
    Column("role", String(16), nullable=False, default="engineer"),  # engineer | admin
    Column("engines", JSON, nullable=False),  # assigned engine-key patterns, e.g. ["FD001/*"]
    Column("active", Boolean, nullable=False, default=True),
    Column("failed_logins", Integer, nullable=False, default=0),
    Column("locked_until", DateTime(timezone=True), nullable=True),
    Column("created_at", DateTime(timezone=True), server_default=func.now()),
)

sessions = Table(
    "sessions",
    metadata,
    Column("token_sha256", String(64), primary_key=True),  # the token itself is never stored
    Column("username", String(64), nullable=False),
    Column("expires_at", DateTime(timezone=True), nullable=False),
    Column("created_at", DateTime(timezone=True), server_default=func.now()),
    Index("ix_sessions_username", "username"),
)

audit_log = Table(
    "audit_log",
    metadata,
    Column(
        "id", BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=True
    ),
    Column("username", String(64), nullable=False),
    Column("action", String(48), nullable=False),
    Column("target", String(128), nullable=True),
    Column("detail", JSON, nullable=True),
    Column("created_at", DateTime(timezone=True), server_default=func.now()),
    Index("ix_audit_created", "created_at"),
)

retrain_requests = Table(
    "retrain_requests",
    metadata,
    Column("request_id", String(64), primary_key=True),
    Column("requested_by", String(64), nullable=False),
    Column("reason", Text, nullable=False),
    Column(
        "status", String(24), nullable=False
    ),  # queued|training|awaiting_approval|promoting|approved|rejected|failed
    Column("champion_release", String(64), nullable=True),
    Column("candidate_release", String(64), nullable=True),
    Column("gates", JSON, nullable=True),
    Column("decided_by", String(64), nullable=True),
    Column("note", Text, nullable=True),
    Column("airflow_dag", String(64), nullable=True),  # the DAG run that currently owns it
    Column("airflow_run_id", String(128), nullable=True),
    Column("created_at", DateTime(timezone=True), server_default=func.now()),
    Column("updated_at", DateTime(timezone=True), server_default=func.now(), onupdate=func.now()),
)

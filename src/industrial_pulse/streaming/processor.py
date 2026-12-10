"""Stateful per-engine inference with durable, idempotent writes.

Per event, inside ONE database transaction: dedupe by event_id, reject late/out-of-order
cycles, store the raw reading, compute features from the engine's recent raw history, predict,
update the alert policy state, write prediction + alerts + outbox rows, advance the engine's
last processed cycle. Kafka offsets are committed by the caller only after this commits.
External effects are at-least-once; unique keys make re-processing idempotent.
"""

from __future__ import annotations

import json
import logging
from collections import OrderedDict
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from pydantic import ValidationError
from sqlalchemy import Engine, insert, select, update
from sqlalchemy.exc import IntegrityError

from industrial_pulse.alerts.policy import AlertPolicyConfig, EngineAlertState, evaluate
from industrial_pulse.registry.bundle import ModelBundle, event_rows_to_frame
from industrial_pulse.storage import schema as t
from industrial_pulse.streaming.events import TOPICS, SensorEvent, stable_id

log = logging.getLogger(__name__)


@dataclass
class ProcessResult:
    status: str  # ok | warmup | duplicate | late | invalid
    prediction: dict[str, Any] | None = None
    alerts: list[dict[str, Any]] | None = None
    reason: str | None = None


class HistoryCache:
    """Bounded in-process cache of recent raw rows per engine (DB remains the source of truth)."""

    def __init__(self, max_engines: int = 20000):
        self.max_engines = max_engines
        self._data: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()

    def get(self, key: str) -> list[dict[str, Any]] | None:
        rows = self._data.get(key)
        if rows is not None:
            self._data.move_to_end(key)
        return rows

    def put(self, key: str, rows: list[dict[str, Any]]) -> None:
        self._data[key] = rows
        self._data.move_to_end(key)
        while len(self._data) > self.max_engines:
            self._data.popitem(last=False)

    def drop(self, key: str) -> None:
        self._data.pop(key, None)


class RedisHistoryCache:
    """Optional Redis-backed history cache shared across worker restarts.

    Redis is acceleration only: every read is validated against the engine's durable
    last_cycle, and Redis errors fall back to the database.
    """

    def __init__(self, url: str, ttl_seconds: int = 6 * 3600, prefix: str = "ip:hist:"):
        import redis

        self.client = redis.Redis.from_url(url, socket_timeout=0.5, socket_connect_timeout=0.5)
        self.ttl = ttl_seconds
        self.prefix = prefix

    def get(self, key: str) -> list[dict[str, Any]] | None:
        try:
            raw = self.client.get(self.prefix + key)
        except Exception as exc:  # redis down: degrade to DB reads
            log.debug("redis get failed: %s", exc)
            return None
        return None if raw is None else json.loads(raw)

    def put(self, key: str, rows: list[dict[str, Any]]) -> None:
        try:
            self.client.set(self.prefix + key, json.dumps(rows), ex=self.ttl)
        except Exception as exc:
            log.debug("redis put failed: %s", exc)

    def drop(self, key: str) -> None:
        try:
            self.client.delete(self.prefix + key)
        except Exception as exc:
            log.debug("redis delete failed: %s", exc)


class StreamProcessor:
    def __init__(
        self,
        db: Engine,
        bundle: ModelBundle,
        policy: AlertPolicyConfig | None = None,
        cache: HistoryCache | RedisHistoryCache | None = None,
        explain_on_alert: bool = True,
    ):
        self.db = db
        self.bundle = bundle
        m_policy = dict(bundle.manifest.get("alert_policy", {}))
        thr = bundle.manifest["anomaly"]["thresholds"]
        m_policy.setdefault("warning_score", thr["warning"])
        m_policy.setdefault("critical_score", thr["critical"])
        self.policy = policy or AlertPolicyConfig.from_dict(m_policy)
        self.cache = cache or HistoryCache()
        self.explain_on_alert = explain_on_alert
        self.window = bundle.history_needed

    # ------------------------------------------------------------------ public
    def parse(self, payload: dict[str, Any]) -> SensorEvent | ProcessResult:
        try:
            return SensorEvent.model_validate(payload).stamped()
        except ValidationError as exc:
            return ProcessResult("invalid", reason=exc.errors(include_url=False).__repr__()[:500])

    def process(self, event: SensorEvent, path: str = "stream") -> ProcessResult:
        for attempt in range(2):
            try:
                with self.db.begin() as conn:
                    result, hist = self._process(conn, event, path)
                if hist is not None:  # cache only after the transaction committed
                    self.cache.put(event.engine_key, hist)
                return result
            except IntegrityError:
                # A concurrent/retried delivery committed first: return the stored result.
                self.cache.drop(event.engine_key)
                with self.db.connect() as conn:
                    existing = self._existing(conn, event.event_id)
                if existing is not None:
                    return ProcessResult("duplicate", prediction=existing)
                if attempt == 1:  # e.g. two first events of a new engine raced; retried once
                    raise
        raise AssertionError("unreachable")

    # ------------------------------------------------------------------ internals
    def _existing(self, conn, event_id: str) -> dict[str, Any] | None:
        row = (
            conn.execute(select(t.predictions).where(t.predictions.c.event_id == event_id))
            .mappings()
            .first()
        )
        return dict(row) if row else None

    def _history(self, conn, engine_key: str, last_cycle: int) -> list[dict[str, Any]]:
        """Recent raw rows with cycle <= last_cycle; cache hits are validated against the DB."""
        cached = self.cache.get(engine_key)
        if cached is not None:
            fresh = (not cached and last_cycle == 0) or (
                bool(cached) and int(cached[-1]["cycle"]) == last_cycle
            )
            if fresh:
                return cached
        rows = (
            conn.execute(
                select(
                    t.sensor_readings.c.cycle,
                    t.sensor_readings.c.settings,
                    t.sensor_readings.c.sensors,
                )
                .where(t.sensor_readings.c.engine_key == engine_key)
                .order_by(t.sensor_readings.c.cycle.desc())
                .limit(self.window)
            )
            .mappings()
            .all()
        )
        return [dict(r) for r in reversed(rows)]

    def _process(self, conn, ev: SensorEvent, path: str):
        existing = self._existing(conn, ev.event_id)
        if existing is not None:
            return ProcessResult("duplicate", prediction=existing), None

        eng_sel = select(t.engines).where(t.engines.c.engine_key == ev.engine_key)
        if conn.dialect.name == "postgresql":
            eng_sel = eng_sel.with_for_update()
        eng = conn.execute(eng_sel).mappings().first()
        if eng is None:
            conn.execute(
                insert(t.engines).values(
                    engine_key=ev.engine_key,
                    subset=ev.subset,
                    last_cycle=0,
                    n_readings=0,
                    alert_state=None,
                )
            )
            last_cycle, n_readings, alert_state = 0, 0, EngineAlertState()
        else:
            last_cycle, n_readings = eng["last_cycle"], eng["n_readings"]
            alert_state = EngineAlertState.from_dict(eng["alert_state"])
        if ev.cycle <= last_cycle:
            # Late or out-of-order: rejected (no recompute); caller routes it to the DLQ.
            return (
                ProcessResult("late", reason=f"cycle {ev.cycle} <= last processed {last_cycle}"),
                None,
            )

        prior = self._history(conn, ev.engine_key, last_cycle)
        new_row = {"cycle": ev.cycle, "settings": ev.settings, "sensors": ev.sensors}
        hist = [*prior, new_row][-self.window :]
        conn.execute(
            insert(t.sensor_readings).values(
                event_id=ev.event_id,
                engine_key=ev.engine_key,
                cycle=ev.cycle,
                schema_version=ev.schema_version,
                settings=ev.settings,
                sensors=ev.sensors,
                event_time=ev.event_time,
                ingest_time=ev.ingest_time,
            )
        )
        frame = event_rows_to_frame(ev.engine_key, ev.subset, hist)
        pred = self.bundle.predict_history(frame, total_history=n_readings + 1)
        m = self.bundle.manifest
        pid = stable_id(ev.engine_key, ev.cycle, self.bundle.release_id, path)
        prediction = {
            "prediction_id": pid,
            "event_id": ev.event_id,
            "engine_key": ev.engine_key,
            "cycle": ev.cycle,
            "release_id": self.bundle.release_id,
            "rul_model_version": m["rul"]["version"],
            "anomaly_model_version": m["anomaly"]["version"],
            "feature_schema_hash": m["rul"]["feature_schema_hash"],
            "status": pred["status"],
            "rul_pred": pred["rul_pred"],
            "anomaly_score": pred["anomaly_score"],
            "score_type": pred["score_type"],
            "anomaly_threshold": pred["anomaly_threshold"],
            "history_len": pred["history_len"],
            "feature_snapshot": pred["snapshot"],
            "path": path,
            # Explicit wall-clock insert time: Postgres now() is the transaction START, which would
            # hide the model-compute time from the ingest-to-durable latency measurement.
            "created_at": datetime.now(UTC),
        }
        conn.execute(insert(t.predictions).values(**prediction))
        outbox = [
            {
                "message_id": f"pred-{pid}",
                "topic": TOPICS["prediction"],
                "key": ev.engine_key,
                "payload": {
                    k: v
                    for k, v in prediction.items()
                    if k not in ("feature_snapshot", "created_at")
                },
            }
        ]
        new_state, alert_ev = evaluate(
            alert_state, ev.cycle, pred["rul_pred"], pred["anomaly_score"], self.policy
        )
        alerts = []
        if alert_ev is not None:
            aid = stable_id(
                "alert", ev.engine_key, ev.cycle, alert_ev["kind"], alert_ev["severity"]
            )
            alert = {
                "alert_id": aid,
                "engine_key": ev.engine_key,
                "cycle": ev.cycle,
                "kind": alert_ev["kind"],
                "severity": alert_ev["severity"],
                "status": "open" if alert_ev["kind"] == "raised" else "closed",
                "policy_version": alert_ev["policy_version"],
                "prediction_id": pid,
                "reason": alert_ev["reason"],
            }
            conn.execute(insert(t.alerts).values(**alert))
            outbox.append(
                {
                    "message_id": f"alert-{aid}",
                    "topic": TOPICS["alert"],
                    "key": ev.engine_key,
                    "payload": alert,
                }
            )
            alerts.append(alert)
            if self.explain_on_alert and alert_ev["kind"] == "raised":
                conn.execute(
                    insert(t.explanations).values(
                        prediction_id=pid,
                        method="auto",  # the release decides: TreeSHAP or Integrated Gradients
                        model_version=m["rul"]["version"],
                        status="pending",
                    )
                )
                outbox.append(
                    {
                        "message_id": f"explain-{pid}",
                        "topic": TOPICS["explain_request"],
                        "key": ev.engine_key,
                        "payload": {"prediction_id": pid, "model_version": m["rul"]["version"]},
                    }
                )
        conn.execute(insert(t.outbox), outbox)
        conn.execute(
            update(t.engines)
            .where(t.engines.c.engine_key == ev.engine_key)
            .values(
                last_cycle=ev.cycle,
                n_readings=n_readings + 1,
                alert_state=new_state.to_dict(),
            )
        )
        return ProcessResult(pred["status"], prediction=prediction, alerts=alerts), hist

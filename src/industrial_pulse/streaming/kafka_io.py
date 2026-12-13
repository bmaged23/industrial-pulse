"""Kafka (KRaft) producer/consumer wrappers, replay generator, worker and outbox publisher.

Producer: idempotent, acks=all, key=engine_key (per-engine ordering within a partition).
Consumer: manual offset commits only after the DB transaction commits (at-least-once).
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from typing import Any

import pandas as pd
from sqlalchemy import Engine, select, update

from industrial_pulse.metrics import PREDICTIONS
from industrial_pulse.storage import schema as t
from industrial_pulse.streaming.events import TOPICS, stable_event_id
from industrial_pulse.streaming.processor import StreamProcessor

log = logging.getLogger(__name__)

try:
    from prometheus_client import Counter, Histogram

    WORKER_EVENTS = Counter("ip_worker_events_total", "Worker events by outcome", ["status"])
    WORKER_E2E = Histogram(
        "ip_worker_event_to_durable_seconds",
        "event_time -> durable prediction commit (replay clock, same host)",
        buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60),
    )
except ImportError:  # pragma: no cover
    WORKER_EVENTS = WORKER_E2E = None


def producer(bootstrap: str, **extra: Any):
    from confluent_kafka import Producer

    return Producer(
        {
            "bootstrap.servers": bootstrap,
            "enable.idempotence": True,
            "acks": "all",
            "linger.ms": 5,
            "queue.buffering.max.messages": 100000,  # bounded queue -> backpressure
            **extra,
        }
    )


def consumer(bootstrap: str, group: str, topics: list[str], **extra: Any):
    from confluent_kafka import Consumer

    c = Consumer(
        {
            "bootstrap.servers": bootstrap,
            "group.id": group,
            "enable.auto.commit": False,
            "auto.offset.reset": "earliest",
            "max.poll.interval.ms": 300000,
            **extra,
        }
    )
    c.subscribe(topics)
    return c


def ensure_topics(bootstrap: str, partitions: int = 6) -> None:
    from confluent_kafka.admin import AdminClient, NewTopic

    admin = AdminClient({"bootstrap.servers": bootstrap})
    existing = set(admin.list_topics(timeout=10).topics)
    new = [
        NewTopic(n, num_partitions=partitions, replication_factor=1)
        for n in TOPICS.values()
        if n not in existing
    ]
    if new:
        for name, fut in admin.create_topics(new).items():
            try:
                fut.result()
                log.info("created topic %s", name)
            except Exception as exc:  # already exists (race) is fine
                log.info("topic %s: %s", name, exc)


def replay_events(
    frame: pd.DataFrame,
    replay_id: str,
    engines: int | None = None,
    key_namespace: str | None = None,
) -> Iterator[dict[str, Any]]:
    """Interleave engines in ascending cycle order (round-robin by cycle). No labels emitted.

    key_namespace='sim' rewrites keys to FD00x/sim/NNN so replays can be repeated as new engines.
    """
    keys = sorted(frame["engine_key"].unique())[: engines or None]
    df = frame[frame["engine_key"].isin(keys)].sort_values(["cycle", "engine_key"], kind="stable")
    for row in df.itertuples(index=False):
        key = row.engine_key
        if key_namespace:
            subset, _, num = key.split("/")
            key = f"{subset}/{key_namespace}/{num}"
        yield {
            "schema_version": "1",
            "event_id": stable_event_id(replay_id, key, row.cycle),
            "engine_key": key,
            "subset": row.subset,
            "cycle": int(row.cycle),
            "event_time": datetime.now(UTC).isoformat(),
            "settings": [float(row.setting_1), float(row.setting_2), float(row.setting_3)],
            "sensors": [float(getattr(row, f"sensor_{i:02d}")) for i in range(1, 22)],
        }


def run_replay(
    prod,
    events: Iterator[dict[str, Any]],
    rate: float | None = None,
    progress: Callable[[int], None] | None = None,
    every: float = 2.0,
) -> int:
    """Send events at `rate` events/s (None = as fast as possible). Returns events sent.

    `progress` is told the count about every `every` seconds while sending."""
    n, t0 = 0, time.perf_counter()
    reported = t0
    for ev in events:
        while True:
            try:
                prod.produce(TOPICS["sensor"], key=ev["engine_key"], value=json.dumps(ev).encode())
                break
            except BufferError:  # local queue full: apply backpressure
                prod.poll(0.1)
        prod.poll(0)
        n += 1
        if progress and time.perf_counter() - reported >= every:
            reported = time.perf_counter()
            progress(n)
        if rate:
            ahead = n / rate - (time.perf_counter() - t0)
            if ahead > 0:
                time.sleep(ahead)
    prod.flush(30)
    return n


def run_worker(
    processor: StreamProcessor,
    cons,
    prod,
    max_messages: int | None = None,
    idle_timeout: float | None = None,
    watcher=None,
) -> dict[str, int]:
    """Consume sensor events; commit each offset only after the DB transaction commits.

    `watcher` (a `ReleaseWatcher`) swaps in a newly promoted release between messages."""
    stats = {"ok": 0, "warmup": 0, "duplicate": 0, "late": 0, "invalid": 0, "errors": 0}
    last_msg = time.perf_counter()
    while max_messages is None or sum(stats.values()) < max_messages:
        if watcher is not None and (new := watcher.check()) is not None:
            log.info("switching to release %s", new.release_id)
            processor.bundle = new
        msg = cons.poll(1.0)
        if msg is None:
            if idle_timeout and time.perf_counter() - last_msg > idle_timeout:
                break
            continue
        if msg.error():
            log.warning("kafka error: %s", msg.error())
            continue
        last_msg = time.perf_counter()
        try:
            payload = json.loads(msg.value())
        except (ValueError, TypeError) as exc:
            _dlq(prod, msg.key(), msg.value(), f"bad json: {exc}")
            stats["invalid"] += 1
            if WORKER_EVENTS is not None:
                WORKER_EVENTS.labels("invalid").inc()
            cons.commit(message=msg, asynchronous=False)
            continue
        parsed = processor.parse(payload)
        if not hasattr(parsed, "engine_key"):
            _dlq(prod, msg.key(), msg.value(), parsed.reason)
            stats["invalid"] += 1
            if WORKER_EVENTS is not None:
                WORKER_EVENTS.labels("invalid").inc()
            cons.commit(message=msg, asynchronous=False)
            continue
        for attempt in range(5):
            try:
                res = processor.process(parsed, path="stream")
                break
            except Exception as exc:  # DB outage etc.: retry with backoff, do not commit
                log.warning("process failed (attempt %d): %s", attempt + 1, exc)
                time.sleep(min(2**attempt, 15))
        else:
            stats["errors"] += 1
            raise RuntimeError("processing failed repeatedly; exiting without committing offset")
        if res.status == "late":
            _dlq(prod, msg.key(), msg.value(), res.reason)
        stats[res.status] += 1
        if WORKER_EVENTS is not None:
            WORKER_EVENTS.labels(res.status).inc()
            PREDICTIONS.labels(res.status, "kafka").inc()
            if res.status in ("ok", "warmup"):
                lag = (datetime.now(UTC) - parsed.event_time).total_seconds()
                WORKER_E2E.observe(max(lag, 0.0))
        cons.commit(message=msg, asynchronous=False)
    return stats


def _dlq(prod, key, value, reason: str | None) -> None:
    body = {
        "reason": reason,
        "raw": value.decode(errors="replace") if isinstance(value, bytes) else value,
    }
    prod.produce(TOPICS["dlq"], key=key, value=json.dumps(body).encode())
    prod.poll(0)


def publish_outbox(db: Engine, prod, batch: int = 500) -> int:
    """Publish unpublished outbox rows (at-least-once; consumers dedupe by message_id)."""
    with db.connect() as conn:
        rows = (
            conn.execute(
                select(t.outbox)
                .where(t.outbox.c.published.is_(False))
                .order_by(t.outbox.c.id)
                .limit(batch)
            )
            .mappings()
            .all()
        )
    if not rows:
        return 0
    for r in rows:
        prod.produce(
            r["topic"],
            key=r["key"],
            value=json.dumps(r["payload"], default=str).encode(),
            headers={"message_id": r["message_id"]},
        )
    prod.flush(30)
    with db.begin() as conn:
        conn.execute(
            update(t.outbox)
            .where(t.outbox.c.id.in_([r["id"] for r in rows]))
            .values(published=True, attempts=t.outbox.c.attempts + 1)
        )
    return len(rows)

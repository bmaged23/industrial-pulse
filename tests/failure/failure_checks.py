"""Checks for the Task 4 failure scenarios (`tests/failure/run_failure_tests.sh`).

Runs inside the Compose network like `stream_bench.py`; every command prints one JSON line.

    integrity --ns N --sent K     every measured event stored exactly once, no gaps per engine
    wait-lag                      wait until the worker group has consumed everything
    dlq-count                     messages in the dead-letter topic
    poison --ns N --tag T         send bad JSON, schema-invalid, late and duplicate events
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine, text

# the event helpers live with the load test (tests/load)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "load"))
from stream_bench import START_CYCLE, build_events, prefix_for  # noqa: E402

GROUP = "ip-worker"


def integrity(db, ns: int, sent: int) -> dict[str, Any]:
    prefix = prefix_for(ns)
    with db.connect() as conn:
        row = conn.execute(
            text(
                """
                SELECT count(*) AS predictions,
                       count(DISTINCT p.event_id) AS distinct_events,
                       count(DISTINCT p.engine_key) AS engines
                FROM predictions p
                WHERE p.engine_key LIKE :prefix AND p.cycle >= :lo
                """
            ),
            {"prefix": prefix, "lo": START_CYCLE},
        ).one()
        readings = conn.execute(
            text(
                "SELECT count(*) FROM sensor_readings WHERE engine_key LIKE :prefix "
                "AND cycle >= :lo"
            ),
            {"prefix": prefix, "lo": START_CYCLE},
        ).scalar_one()
        # per engine, stored cycles must be contiguous from START_CYCLE (no hole in the middle)
        gaps = conn.execute(
            text(
                """
                SELECT count(*) FROM (
                    SELECT engine_key, max(cycle) - min(cycle) + 1 - count(*) AS holes
                    FROM predictions WHERE engine_key LIKE :prefix AND cycle >= :lo
                    GROUP BY engine_key
                ) g WHERE holes <> 0
                """
            ),
            {"prefix": prefix, "lo": START_CYCLE},
        ).scalar_one()
    return {
        "sent": sent,
        "predictions": row.predictions,
        "distinct_events": row.distinct_events,
        "sensor_readings": readings,
        "lost": sent - row.distinct_events,
        "stored_twice": row.predictions - row.distinct_events,
        "engines_with_gaps": gaps,
        "ok": row.distinct_events == sent == row.predictions and gaps == 0,
    }


def _admin():
    from confluent_kafka.admin import AdminClient

    return AdminClient({"bootstrap.servers": os.environ["KAFKA_BOOTSTRAP"]})


def topic_end_offsets(topic: str) -> dict[int, int]:
    from confluent_kafka import Consumer, TopicPartition

    c = Consumer({"bootstrap.servers": os.environ["KAFKA_BOOTSTRAP"], "group.id": "ip-checks"})
    try:
        parts = c.list_topics(topic, timeout=10).topics[topic].partitions
        return {p: c.get_watermark_offsets(TopicPartition(topic, p), timeout=10)[1] for p in parts}
    finally:
        c.close()


def group_lag(topic: str) -> int:
    """Messages not yet committed by the worker group (end offset minus committed offset)."""
    from confluent_kafka import Consumer, TopicPartition

    ends = topic_end_offsets(topic)
    c = Consumer(
        {
            "bootstrap.servers": os.environ["KAFKA_BOOTSTRAP"],
            "group.id": GROUP,
            "enable.auto.commit": False,
        }
    )
    try:  # asks for the group's offsets only; does not join the group or move any offset
        committed = c.committed([TopicPartition(topic, p) for p in ends], timeout=30)
    finally:
        c.close()
    return sum(max(0, ends[tp.partition] - max(tp.offset, 0)) for tp in committed)


def wait_lag(timeout_s: float) -> dict[str, Any]:
    from industrial_pulse.streaming.events import TOPICS

    t0 = time.monotonic()
    while True:
        lag = group_lag(TOPICS["sensor"])
        if lag == 0 or time.monotonic() - t0 > timeout_s:
            return {"lag": lag, "waited_s": round(time.monotonic() - t0, 1)}
        time.sleep(1.0)


def dlq_count() -> int:
    from industrial_pulse.streaming.events import TOPICS

    return sum(topic_end_offsets(TOPICS["dlq"]).values())


def poison(db, ns: int, tag: str, k: int = 5) -> dict[str, Any]:
    """k each of: bad JSON, schema-invalid, late (old cycle, new id), exact duplicates."""
    from industrial_pulse.streaming.events import TOPICS
    from industrial_pulse.streaming.kafka_io import producer
    from industrial_pulse.streaming.traces import stamp

    measured = build_events(k, tag, ns, START_CYCLE, START_CYCLE)  # first measured cycle
    keys = [e["engine_key"] for e in measured]
    before = {"dlq": dlq_count(), "integrity": _count(db, ns)}
    prod = producer(os.environ["KAFKA_BOOTSTRAP"])
    for key in keys:
        prod.produce(TOPICS["sensor"], key=key, value=b'{"not json')
        bad = {**stamp(measured[0]), "engine_key": key, "event_id": f"bad-{key}", "sensors": [1.0]}
        prod.produce(TOPICS["sensor"], key=key, value=json.dumps(bad).encode())
    for ev in measured:
        late = {**stamp(ev), "event_id": f"late-{ev['event_id']}", "cycle": 5}
        prod.produce(TOPICS["sensor"], key=ev["engine_key"], value=json.dumps(late).encode())
        prod.produce(TOPICS["sensor"], key=ev["engine_key"], value=json.dumps(stamp(ev)).encode())
    prod.flush(30)
    lag = wait_lag(120)
    time.sleep(2)
    after = {"dlq": dlq_count(), "integrity": _count(db, ns)}
    return {
        "sent": {"bad_json": k, "schema_invalid": k, "late": k, "duplicate": k},
        "dlq_added": after["dlq"] - before["dlq"],
        "dlq_expected": 3 * k,
        "predictions_before": before["integrity"],
        "predictions_after": after["integrity"],
        "lag_after": lag,
        "ok": after["dlq"] - before["dlq"] == 3 * k
        and after["integrity"] == before["integrity"]
        and lag["lag"] == 0,
    }


def _count(db, ns: int) -> int:
    with db.connect() as conn:
        return conn.execute(
            text("SELECT count(*) FROM predictions WHERE engine_key LIKE :p"),
            {"p": prefix_for(ns)},
        ).scalar_one()


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("integrity")
    i.add_argument("--ns", type=int, required=True)
    i.add_argument("--sent", type=int, required=True)
    w = sub.add_parser("wait-lag")
    w.add_argument("--timeout", type=float, default=600.0)
    sub.add_parser("dlq-count")
    p = sub.add_parser("poison")
    p.add_argument("--ns", type=int, required=True)
    p.add_argument("--tag", required=True, help="tag of the measured run on that namespace")
    args = ap.parse_args()

    db = create_engine(os.environ["DATABASE_URL"], pool_pre_ping=True)
    if args.cmd == "integrity":
        out: Any = integrity(db, args.ns, args.sent)
    elif args.cmd == "wait-lag":
        out = wait_lag(args.timeout)
    elif args.cmd == "dlq-count":
        out = {"dlq": dlq_count()}
    else:
        out = poison(db, args.ns, args.tag)
    print(json.dumps(out))


if __name__ == "__main__":
    main()

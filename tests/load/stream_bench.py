"""Task 4 benchmark: Kafka-path load generator and the latency analysis shared by both paths.

Both paths replay the same virtual FD001 fleet (`streaming.traces.virtual_engine_events`). The HTTP
path is driven by `tests/load/locustfile.py`; this script drives the Kafka path and measures both
paths from the database, so the two numbers mean exactly the same thing:

    latency = event_time (stamped right before the event is sent)
              -> commit time of the transaction that stored its prediction

The commit time comes from Postgres (`track_commit_timestamp = on`, set in compose.yaml). All
containers share one kernel clock, so the subtraction is valid.

The first cycles of every engine are warm-up: no model runs until the release has enough history.
`prime` sends those cycles first (unmeasured), so the measured phase only contains real
predictions. The broker and Postgres are not published to the host, so this runs inside the
Compose network (see `tests/load/run_load_test.sh`):

    docker compose run --rm --no-deps -T -v ./tests:/bench:ro --entrypoint python replay \
        /bench/load/stream_bench.py prime --engines 100 --ns 301 --tag p301
    ... /bench/load/stream_bench.py kafka --engines 100 --ns 301 --tag k301 --rate 12 --duration 120
    ... /bench/load/stream_bench.py analyze --ns 302      # after a Locust run on namespace 302

Each command prints one JSON line.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import create_engine, text

START_CYCLE = 32  # first measured cycle; the served release needs 31 cycles of history

LAT_SQL = text(
    """
    SELECT p.status,
           EXTRACT(EPOCH FROM e.event_time) AS sent,
           EXTRACT(EPOCH FROM pg_xact_commit_timestamp(p.xmin)) AS durable
    FROM predictions p JOIN sensor_readings e ON e.event_id = p.event_id
    WHERE p.engine_key LIKE :prefix AND p.cycle >= :min_cycle
    """
)
COUNT_SQL = text(
    "SELECT count(*) FROM predictions WHERE engine_key LIKE :prefix "
    "AND cycle >= :min_cycle AND cycle <= :max_cycle"
)


def prefix_for(ns: int) -> str:
    return f"FD001/sim{ns}/%"


def next_free_ns(db, floor: int = 1000) -> int:
    """A namespace no earlier run has used (runs must never share engines)."""
    with db.connect() as conn:
        used = conn.execute(
            text(
                "SELECT max(CAST(substring(engine_key FROM 'sim([0-9]+)/') AS integer)) "
                "FROM engines WHERE engine_key LIKE 'FD001/sim%'"
            )
        ).scalar_one()
    return max(floor, (used or 0) + 1)


def build_events(
    n_engines: int, tag: str, ns: int, min_cycle: int, max_cycle: int
) -> list[dict[str, Any]]:
    """Round-robin cycle order (what a fleet emits) for cycles in [min_cycle, max_cycle]."""
    from industrial_pulse.data.prepare import load_processed
    from industrial_pulse.streaming.traces import interleave, virtual_engine_events

    root = Path(os.environ.get("INDUSTRIAL_PULSE_DATA", "/data"))
    frame = load_processed(root, ["FD001"], "train")
    traces = virtual_engine_events(frame, n_engines, tag, ns)
    traces = [[e for e in t if min_cycle <= e["cycle"] <= max_cycle] for t in traces]
    return list(interleave(traces))


def produce(events: list[dict[str, Any]], rate: float) -> dict[str, float]:
    """Send events at `rate` events/s (0 = as fast as possible), open loop: the generator never
    waits for the system under test, only for the local producer queue."""
    from industrial_pulse.streaming.events import TOPICS
    from industrial_pulse.streaming.kafka_io import producer
    from industrial_pulse.streaming.traces import stamp

    prod = producer(os.environ["KAFKA_BOOTSTRAP"])
    t0, behind = time.perf_counter(), 0.0
    for i, ev in enumerate(events):
        if rate > 0:
            ahead = i / rate - (time.perf_counter() - t0)
            if ahead > 0:
                time.sleep(ahead)
            else:
                behind = max(behind, -ahead)
        body = json.dumps(stamp(ev)).encode()
        while True:
            try:
                prod.produce(TOPICS["sensor"], key=ev["engine_key"], value=body)
                break
            except BufferError:  # local queue full
                prod.poll(0.05)
        prod.poll(0)
    unflushed = prod.flush(60)
    send_s = time.perf_counter() - t0
    return {
        "events_sent": len(events),
        "send_seconds": round(send_s, 2),
        "achieved_send_rate": round(len(events) / send_s, 2) if send_s > 0 else None,
        "generator_max_behind_s": round(behind, 3),
        "unflushed": unflushed,
    }


def wait_stored(
    db, prefix: str, lo: int, hi: int, expected: int, stall_s: float, timeout_s: float
) -> dict[str, Any]:
    """Wait until `expected` predictions exist for cycles [lo, hi], or progress stalls."""
    t0 = last_change = time.monotonic()
    last = -1
    while True:
        with db.connect() as conn:
            n = conn.execute(
                COUNT_SQL, {"prefix": prefix, "min_cycle": lo, "max_cycle": hi}
            ).scalar_one()
        now = time.monotonic()
        if n != last:
            last, last_change = n, now
        if n >= expected or now - last_change > stall_s or now - t0 > timeout_s:
            return {"stored": n, "complete": n >= expected, "waited_s": round(now - t0, 1)}
        time.sleep(1.0)


def analyze(db, prefix: str, min_cycle: int) -> dict[str, Any]:
    with db.connect() as conn:
        rows = conn.execute(LAT_SQL, {"prefix": prefix, "min_cycle": min_cycle}).all()
    if not rows:
        return {"n": 0}
    status = np.array([r.status for r in rows])
    sent = np.array([float(r.sent) for r in rows])
    durable = np.array([float(r.durable) for r in rows])
    lat = durable - sent

    q = np.percentile(lat, [50, 95, 99]) * 1000
    # backlog over time: events sent but not yet durable (a send counts first at equal times)
    times = np.concatenate([sent, durable])
    step = np.concatenate([np.ones_like(sent), -np.ones_like(durable)])
    order = np.lexsort((-step, times))
    backlog = np.cumsum(step[order])
    span = float(durable.max() - sent.min())
    return {
        "n": int(len(rows)),
        "status_counts": {s: int((status == s).sum()) for s in np.unique(status)},
        "latency_ms": {
            "p50": round(float(q[0]), 1),
            "p95": round(float(q[1]), 1),
            "p99": round(float(q[2]), 1),
            "max": round(float(lat.max() * 1000), 1),
            "mean": round(float(lat.mean() * 1000), 1),
        },
        "throughput_eps": round(len(rows) / span, 2) if span > 0 else None,
        "send_window_s": round(float(sent.max() - sent.min()), 2),
        "first_send_to_last_durable_s": round(span, 2),
        "drain_after_last_send_s": round(float(durable.max() - sent.max()), 2),
        "max_backlog_events": int(backlog.max()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prime", help="send the warm-up cycles (unmeasured) and wait for them")
    k = sub.add_parser("kafka", help="measured Kafka run")
    for s in (p, k):
        s.add_argument("--engines", type=int, required=True)
        s.add_argument("--ns", type=int, required=True, help="engine namespace, unique per run")
        s.add_argument("--tag", required=True, help="unique per run (event ids)")
        s.add_argument("--stall", type=float, default=120.0)
        s.add_argument("--timeout", type=float, default=1800.0)
    k.add_argument("--rate", type=float, default=0.0, help="events/s (0 = as fast as possible)")
    k.add_argument("--duration", type=float, default=0.0, help="cap the run at rate x duration")
    k.add_argument("--cycles", type=int, default=0, help="cap cycles per engine (0 = all)")
    k.add_argument("--limit", type=int, default=0, help="send only the first N events (0 = all)")
    sub.add_parser("next-ns", help="print an unused engine namespace")
    a = sub.add_parser("analyze", help="measure a namespace (e.g. after a Locust run)")
    a.add_argument("--ns", type=int, required=True)
    for s in (p, k, a):
        s.add_argument("--label", default="")
    args = ap.parse_args()

    db = create_engine(os.environ["DATABASE_URL"], pool_pre_ping=True)
    if args.cmd == "next-ns":
        print(next_free_ns(db))
        return
    prefix = prefix_for(args.ns)
    report: dict[str, Any] = {"cmd": args.cmd, "label": args.label, "ns": args.ns}
    if args.cmd == "prime":
        events = build_events(args.engines, args.tag, args.ns, 1, START_CYCLE - 1)
        report["producer"] = produce(events, 0.0)
        report["completion"] = wait_stored(
            db, prefix, 1, START_CYCLE - 1, len(events), args.stall, args.timeout
        )
    elif args.cmd == "kafka":
        hi = START_CYCLE + args.cycles - 1 if args.cycles else 10**6
        events = build_events(args.engines, args.tag, args.ns, START_CYCLE, hi)
        if args.rate > 0 and args.duration > 0:
            events = events[: int(args.rate * args.duration)]
        if args.limit:
            events = events[: args.limit]
        report.update(engines=args.engines, target_rate=args.rate, duration=args.duration)
        report["producer"] = produce(events, args.rate)
        report["completion"] = wait_stored(
            db, prefix, START_CYCLE, 10**6, len(events), args.stall, args.timeout
        )
        report["db"] = analyze(db, prefix, START_CYCLE)
    else:
        report["db"] = analyze(db, prefix, START_CYCLE)
    print(json.dumps(report))


if __name__ == "__main__":
    main()

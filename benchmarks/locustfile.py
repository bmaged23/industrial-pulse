"""Locust load test for the synchronous path A (POST /v1/predict).

One Locust user = one virtual engine replaying a real C-MAPSS trajectory, in cycle order, with
`event_time` stamped at send time. The Kafka path B uses the same traces through
`industrial-pulse stream replay`, so both paths see the same input.

    BENCH_ENGINES=100 BENCH_TRACE=FD001 locust -f benchmarks/locustfile.py --headless \
        -u 100 -r 20 -t 2m --host http://127.0.0.1:8000 --csv results/benchmark/sync_100

Environment: API_KEY, BENCH_RUN_TAG (unique per run), BENCH_NS (namespace base),
BENCH_RATE_PER_USER (events/s per virtual engine, paced like the Kafka generator; default 0 =
closed loop with BENCH_INTERVAL_S think time), BENCH_TIMEOUT_S (client timeout, default 10),
BENCH_START_CYCLE (skip earlier cycles; send them first with `stream_bench.py prime`),
INDUSTRIAL_PULSE_DATA. `benchmarks/stream_bench.py analyze` then measures the stored predictions
exactly as for the Kafka path.
"""

import itertools
import os
from pathlib import Path

import pandas as pd
from locust import HttpUser, constant, constant_throughput, task
from locust.exception import StopUser

from industrial_pulse.streaming.traces import stamp, virtual_engine_events

SUBSET = os.environ.get("BENCH_TRACE", "FD001")
N = int(os.environ.get("BENCH_ENGINES", "10"))
RUN_TAG = os.environ.get("BENCH_RUN_TAG", "locust-run")
NS_BASE = int(os.environ.get("BENCH_NS", "1"))
HEADERS = {"X-API-Key": os.environ["API_KEY"]} if os.environ.get("API_KEY") else {}
RATE_PER_USER = float(os.environ.get("BENCH_RATE_PER_USER", "0"))
TIMEOUT_S = float(os.environ.get("BENCH_TIMEOUT_S", "10"))
DATA = Path(os.environ.get("INDUSTRIAL_PULSE_DATA", "data"))

_frame = pd.read_parquet(DATA / "processed" / f"{SUBSET}_train.parquet")
START_CYCLE = int(os.environ.get("BENCH_START_CYCLE", "1"))
TRACES = [
    [e for e in trace if e["cycle"] >= START_CYCLE]
    for trace in virtual_engine_events(_frame, N, RUN_TAG, NS_BASE)
]
_next = itertools.count()


class VirtualEngine(HttpUser):
    if RATE_PER_USER > 0:
        wait_time = constant_throughput(RATE_PER_USER)
    else:
        wait_time = constant(float(os.environ.get("BENCH_INTERVAL_S", "0")))

    def on_start(self) -> None:
        index = next(_next)
        if index >= len(TRACES):
            raise StopUser()  # more users than virtual engines
        self.events, self.pos = TRACES[index], 0

    @task
    def send_next_cycle(self) -> None:
        if self.pos >= len(self.events):
            raise StopUser()  # trajectory finished
        event = stamp(self.events[self.pos])
        with self.client.post(
            "/v1/predict",
            json=event,
            headers=HEADERS,
            name="POST /v1/predict",
            timeout=TIMEOUT_S,
            catch_response=True,
        ) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}: {resp.text[:120]}")
        self.pos += 1

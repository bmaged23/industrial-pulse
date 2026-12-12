"""Time one served prediction (features + Transformer + anomaly model) at the thread count set by
OMP_NUM_THREADS. Run inside a CPU-limited container, once per thread count:

    docker compose run --rm -e OMP_NUM_THREADS=1 -v ./benchmarks:/bench:ro \
        --entrypoint python worker /bench/thread_probe.py
"""

import json
import os
import statistics
import time
from pathlib import Path

import torch

from industrial_pulse.data.prepare import load_processed
from industrial_pulse.registry.bundle import ModelBundle, current_release

rdir = Path(os.environ.get("RELEASES_DIR", "/artifacts/releases"))
bundle = ModelBundle.load(rdir / current_release(rdir))
frame = load_processed(Path(os.environ.get("INDUSTRIAL_PULSE_DATA", "/data")), ["FD001"], "train")
engine = frame[frame["engine_key"] == sorted(frame["engine_key"].unique())[0]].sort_values("cycle")
need = bundle.history_needed
ends = list(range(need + 5, len(engine)))[:120]
for end in ends[:10]:  # warm-up
    bundle.predict_history(engine.iloc[end - need : end])
times = []
for end in ends:
    t0 = time.perf_counter()
    bundle.predict_history(engine.iloc[end - need : end])
    times.append((time.perf_counter() - t0) * 1000)
q = statistics.quantiles(times, n=20)
print(
    json.dumps(
        {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "unset"),
            "torch_threads": torch.get_num_threads(),
            "cpu_count": os.cpu_count(),
            "n": len(times),
            "median_ms": round(statistics.median(times), 2),
            "p95_ms": round(q[18], 2),
        }
    )
)

"""What the scheduled retraining DAGs run: `ip_monitor`, `ip_periodic` and `ip_retraining`.

Airflow calls these functions from `@task.external_python` tasks, so they run in the application's
own environment (`IP_PYTHON`, see infra/airflow/Dockerfile) with the library versions locked in
uv.lock, never in Airflow's interpreter. They need no Airflow: the settings come from the same
environment variables the DAGs use, and every result is plain JSON (no numpy numbers or paths),
because Airflow's interpreter reads the result back and has none of the data libraries.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any


def settings() -> tuple[dict[str, Any], Path, Path]:
    """(policy config, data folder, MLOps folder), read from the environment when called.

    These DAGs drive the retraining-strategy scenario, which `industrial-pulse mlops init` creates
    once; without it a task stops here and names the command to run: the one next to the Python
    running the task. In the Airflow image that is /opt/ip-venv/bin/industrial-pulse; the plain
    `industrial-pulse` there belongs to Airflow's own Python, which lacks the model libraries."""
    from industrial_pulse.config import load_config
    from industrial_pulse.mlops.service import Paths

    config = Path(os.environ.get("IP_MLOPS_CONFIG", "/app/configs/mlops/policies.yaml"))
    data = Path(os.environ.get("INDUSTRIAL_PULSE_DATA", "/app/data"))
    base = Path(os.environ.get("IP_MLOPS_DIR", "/data/mlops"))
    if not Paths(base).state.exists():
        cli = Path(sys.executable).with_name("industrial-pulse")
        raise FileNotFoundError(
            f"No retraining scenario in {base}. These DAGs drive the retraining-strategy "
            f"scenario: create it once with `{cli} mlops init --config {config}`."
        )
    return load_config(config), data, base


def plain(value: Any) -> Any:
    """`value` built from plain Python values only: numpy numbers and arrays become Python numbers
    and lists, tuples and sets become lists, keys become text, and anything else JSON cannot hold
    (paths, timestamps) becomes text."""
    if isinstance(value, dict):
        return {k if type(k) is str else str(plain(k)): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [plain(v) for v in value]
    if value is None or type(value) is bool:
        return value
    if isinstance(value, str):
        return str.__str__(value)  # an exact str, also for subclasses such as numpy.str_
    if isinstance(value, int):  # bool is handled above
        return int(value)
    if isinstance(value, float):  # also numpy.float64, a float subclass
        return float(value)
    if hasattr(value, "tolist"):  # numpy scalars and arrays (numpy.int64 is no int subclass)
        return plain(value.tolist())
    return str(value)


def monitor() -> dict[str, Any]:
    """`ip_monitor`: process the next arrival batch; `retrain` says whether to start a run."""
    from industrial_pulse.mlops.service import monitor_step

    cfg, data, base = settings()
    return plain(monitor_step(cfg, data, base))


def periodic() -> dict[str, Any]:
    """`ip_periodic`: the schedule fired; `retrain` says whether the eligibility rules pass."""
    from industrial_pulse.mlops.service import periodic_check

    cfg, _, base = settings()
    return plain(periodic_check(cfg, base))


def step(name: str, run_id: str | None = None, reason: str = "manual") -> dict[str, Any]:
    """`ip_retraining`: one pipeline step (acquire_lock, snapshot, validate, ..., release_lock).

    The training pool is left out of the result: the next step reads it from disk."""
    from industrial_pulse.mlops.service import run_step

    cfg, data, base = settings()
    result = run_step(cfg, data, base, name, run_id, reason)
    return plain({k: v for k, v in result.items() if k != "pool"})

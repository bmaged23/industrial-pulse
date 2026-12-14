"""Shared helpers for the IndustrialPulse Airflow DAGs.

Only the Airflow image imports this module (it needs `airflow`); nothing else in the package does.
It lives in the installed package, so DAG files never depend on `sys.path` holding the DAGs folder.

Airflow 3 exposes the authoring API in `airflow.sdk`; Airflow 2.x in `airflow.decorators`.
Model code never runs in Airflow's own interpreter, which has different library versions and no
LightGBM or PyTorch: every task that needs it is a `@task.external_python(python=IP_PYTHON)` task
running in the application's environment (see `industrial_pulse.mlops.dag_steps`), and its imports
happen inside the task, so the scheduler's DAG parsing stays fast.
"""

from __future__ import annotations

import logging
import os
from datetime import timedelta

try:  # Airflow 3
    from airflow.sdk import dag, task
except ImportError:  # pragma: no cover - Airflow 2.x
    from airflow.decorators import dag, task

try:  # Airflow 3 standard provider
    from airflow.providers.standard.operators.trigger_dagrun import TriggerDagRunOperator
except ImportError:  # pragma: no cover - Airflow 2.x
    from airflow.operators.trigger_dagrun import TriggerDagRunOperator

__all__ = [
    "DEFAULT_ARGS",
    "IP_PYTHON",
    "TriggerDagRunOperator",
    "dag",
    "notify_failure",
    "task",
]

log = logging.getLogger(__name__)

# The application's own interpreter (infra/airflow/Dockerfile installs it from uv.lock).
IP_PYTHON = os.environ.get("IP_PYTHON", "/opt/ip-venv/bin/python")

DEFAULT_ARGS = {
    "owner": "industrial-pulse",
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
    "execution_timeout": timedelta(hours=2),
}


def notify_failure(context: dict) -> None:
    """Failure alert hook. The pipeline also appends to runs/alerts.jsonl; no external channel
    (email/Slack) is configured by default - a documented gap, not a silent one."""
    ti = context.get("task_instance")
    log.error(
        "ALERT: task %s of DAG %s failed (try %s)",
        getattr(ti, "task_id", "?"),
        getattr(ti, "dag_id", "?"),
        getattr(ti, "try_number", "?"),
    )

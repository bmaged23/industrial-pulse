"""Airflow DAG `ip_periodic`: periodic strategy (B). A schedule fires, the same eligibility rules
apply, then the same retraining DAG runs. No special training code path exists for B."""

from __future__ import annotations

import os
from datetime import datetime

from industrial_pulse.mlops.airflow_support import (
    BASE_DIR,
    DEFAULT_ARGS,
    TriggerDagRunOperator,
    dag,
    load_cfg,
    task,
)

SCHEDULE = os.environ.get("IP_PERIODIC_SCHEDULE", "@weekly") or None


@dag(
    dag_id="ip_periodic",
    schedule=SCHEDULE,
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    default_args=DEFAULT_ARGS,
    tags=["industrial-pulse", "retraining", "periodic"],
)
def ip_periodic():
    @task.short_circuit
    def eligible() -> bool:
        from industrial_pulse.mlops.service import periodic_check

        return bool(periodic_check(load_cfg(), BASE_DIR)["retrain"])

    trigger = TriggerDagRunOperator(
        task_id="trigger_retraining",
        trigger_dag_id="ip_retraining",
        conf={"reason": "periodic"},
        wait_for_completion=False,
    )
    eligible() >> trigger


ip_periodic()

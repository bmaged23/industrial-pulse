"""Airflow DAGs behind the engineer UI's "Request retraining" and "Approve" buttons.

`ip_engineer_retraining` (conf: request_id): train a candidate with the release recipe, compare it
with the live model on the hold-out engines (neither model trained or stopped on them), record the
gate results and wait for the engineer. `ip_engineer_promotion` (conf: request_id, approver,
note): canary-checked atomic promotion with automatic rollback; the API and the stream worker
hot-reload the new release.

Both are triggered by the API through the Airflow REST API; state lives in the application
database (`retrain_requests`), so the UI shows progress without talking to Airflow.

The tasks run in the application's own virtualenv (`IP_PYTHON`, see infra/airflow/Dockerfile):
Airflow 3.0 pins SQLAlchemy 1.4, the application needs SQLAlchemy 2.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta

from industrial_pulse.mlops.airflow_support import DEFAULT_ARGS, dag, notify_failure, task

RELEASES_DIR = os.environ.get("RELEASES_DIR", "/artifacts/releases")
IP_PYTHON = os.environ.get("IP_PYTHON", "/opt/ip-venv/bin/python")
ARGS = {**DEFAULT_ARGS, "retries": 0, "execution_timeout": timedelta(minutes=30)}


@dag(
    dag_id="ip_engineer_retraining",
    schedule=None,
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    is_paused_upon_creation=False,  # triggered on demand by the console; must not sit paused
    default_args=ARGS,
    params={"request_id": ""},
    on_failure_callback=notify_failure,
    tags=["industrial-pulse", "retraining", "engineer-ui"],
)
def ip_engineer_retraining():
    @task.external_python(python=IP_PYTHON, expect_airflow=False)
    def build_and_gate(request_id: str, releases_dir: str) -> str:
        # Runs in IP_PYTHON: self-contained, imports happen here.
        import os
        from pathlib import Path

        from sqlalchemy import create_engine

        from industrial_pulse.api.retrain import build_and_gate as run

        db = create_engine(os.environ["DATABASE_URL"], pool_pre_ping=True)
        return run(db, request_id, Path(releases_dir))

    build_and_gate("{{ params.request_id }}", RELEASES_DIR)


@dag(
    dag_id="ip_engineer_promotion",
    schedule=None,
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    is_paused_upon_creation=False,  # triggered on demand by the console; must not sit paused
    default_args=ARGS,
    params={"request_id": "", "approver": "", "note": ""},
    on_failure_callback=notify_failure,
    tags=["industrial-pulse", "retraining", "engineer-ui"],
)
def ip_engineer_promotion():
    @task.external_python(python=IP_PYTHON, expect_airflow=False)
    def promote(request_id: str, releases_dir: str, approver: str, note: str) -> str:
        import os
        from pathlib import Path

        from sqlalchemy import create_engine

        from industrial_pulse.api.retrain import promote as run

        db = create_engine(os.environ["DATABASE_URL"], pool_pre_ping=True)
        return run(db, request_id, Path(releases_dir), approver, note)

    promote(
        "{{ params.request_id }}",
        RELEASES_DIR,
        "{{ params.approver }}",
        "{{ params.note }}",
    )


ip_engineer_retraining()
ip_engineer_promotion()

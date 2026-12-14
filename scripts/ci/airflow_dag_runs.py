"""Release check: run the scheduled retraining DAGs for real inside the built Airflow image.

Run with Airflow's own Python inside the image, after `airflow db migrate` and
`airflow dags reserialize`, with the repository mounted read-only at REPO:

    python scripts/ci/airflow_dag_runs.py REPO

The synthetic test data and its policy config (tests/fixtures/mlops_scenario.py) are written to the
folders that IP_MLOPS_CONFIG and INDUSTRIAL_PULSE_DATA name. The scenario is then created with the
one-time command the docs give, the project's own `industrial-pulse` next to IP_PYTHON
(`/opt/ip-venv/bin/industrial-pulse mlops init --config ...`), in IP_MLOPS_DIR, and moved to the
batch just before the drift shows. Airflow's test runner (`DAG.test()`: the scheduler's task logic
and the task runner, in one process) then runs:

1. ip_monitor on the batch with the drift, so it asks for a retraining run (queued, not run here)
2. ip_periodic: the same eligibility rules are met, so it asks too
3. ip_retraining: every step from the lock to the report; the new model must go live

Task retries are switched off so that a failure ends the check at once, not after retry delays.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from airflow.models.dagbag import DagBag
from airflow.models.dagrun import DagRun

REPO = Path(sys.argv[1])

WORLD = """
import json, os
from pathlib import Path
from tests.fixtures.mlops_scenario import CFG, write_world

Path(os.environ["IP_MLOPS_CONFIG"]).write_text(json.dumps(CFG))
write_world(Path(os.environ["INDUSTRIAL_PULSE_DATA"]))
"""

WARM_UP = """
from industrial_pulse.mlops.dag_steps import monitor

for _ in range(3):  # two old-domain batches and the first shifted one: no retraining asked yet
    assert not monitor()["retrain"]
"""

OUTCOME = """
import json, os
from pathlib import Path
from industrial_pulse.mlops.service import Paths
from industrial_pulse.registry.bundle import current_release

paths = Paths(Path(os.environ["IP_MLOPS_DIR"]))
runs = sorted(p for p in paths.runs.iterdir() if p.is_dir() and p.name.startswith("rt-"))
print(json.dumps({
    "live": current_release(paths.releases),
    "champion": json.loads(paths.state.read_text())["champion"],
    "runs": [p.name for p in runs],
    "outcomes": [json.loads((p / "promote.json").read_text())["outcome"] for p in runs],
    "audits": [(p / "audit.md").exists() for p in runs],
    "locked": (paths.runs / "retrain.lock").exists(),
}))
"""


def in_app_env(code: str) -> str:
    """Run `code` with IP_PYTHON, the repository's tests importable; return what it printed."""
    env = {**os.environ, "PYTHONPATH": str(REPO), "PYTHONDONTWRITEBYTECODE": "1"}
    done = subprocess.run(
        [os.environ["IP_PYTHON"], "-c", code],
        env=env,
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    return done.stdout


def run(bag: DagBag, dag_id: str, conf: dict | None = None) -> dict[str, str]:
    """One real run of `dag_id`; returns each task's final state."""
    dag = bag.get_dag(dag_id)
    for task in dag.tasks:
        task.retries = 0
    dagrun = dag.test(run_conf=conf)
    states = {ti.task_id: str(ti.state) for ti in dagrun.get_task_instances()}
    print(f"== {dag_id}: {dagrun.state} {states}", flush=True)
    assert str(dagrun.state) == "success", (dag_id, states)
    return states


def main() -> None:
    in_app_env(WORLD)
    # The one-time setup exactly as the docs give it; data and scenario folders come from the env.
    cli = Path(os.environ["IP_PYTHON"]).with_name("industrial-pulse")
    config = os.environ["IP_MLOPS_CONFIG"]
    subprocess.run([str(cli), "mlops", "init", "--config", config, "--seed", "7"], check=True)
    in_app_env(WARM_UP)
    bag = DagBag(include_examples=False)
    assert not bag.import_errors, bag.import_errors

    monitor = run(bag, "ip_monitor")
    assert monitor["trigger_retraining"] == "success", monitor  # drift: retraining asked for
    periodic = run(bag, "ip_periodic")
    assert periodic["trigger_retraining"] == "success", periodic  # rules met: asked for too
    retraining = run(bag, "ip_retraining", {"reason": "drift"})
    assert len(retraining) == 10 and set(retraining.values()) == {"success"}, retraining

    # The two requests are queued runs of ip_retraining, each with the reason its DAG passed on.
    reasons = sorted(str(r.conf.get("reason")) for r in DagRun.find(dag_id="ip_retraining"))
    assert reasons == ["drift", "drift", "periodic"], reasons

    outcome = json.loads(in_app_env(OUTCOME))
    print("== outcome:", outcome, flush=True)
    assert outcome["outcomes"] == ["promoted"] and outcome["audits"] == [True], outcome
    assert outcome["live"] == outcome["champion"] == outcome["runs"][0], outcome
    assert not outcome["locked"], outcome
    print("The scheduled retraining DAGs ran end to end in Airflow; the new model is live.")


if __name__ == "__main__":
    main()

"""Static checks for the Airflow DAG files (run without Airflow installed)."""

import ast
import pathlib

import pytest

DAGS = pathlib.Path(__file__).resolve().parents[2] / "airflow" / "dags"
FILES = sorted(p for p in DAGS.glob("*.py") if not p.name.startswith("_"))


def test_expected_dag_files_exist():
    assert {p.stem for p in FILES} == {
        "ip_monitor",
        "ip_periodic",
        "ip_retraining",
        "ip_engineer_retraining",
    }


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_scheduler_will_discover_the_file(path):
    # Airflow's safe-mode discovery only parses files whose text contains BOTH words.
    text = path.read_text().lower()
    assert "airflow" in text and "dag" in text


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_heavy_packages_are_imported_inside_tasks_only(path):
    tree = ast.parse(path.read_text())
    top_level = {
        (n.module or "").split(".")[0] if isinstance(n, ast.ImportFrom) else a.name.split(".")[0]
        for n in tree.body
        if isinstance(n, (ast.Import, ast.ImportFrom))
        for a in (n.names if isinstance(n, ast.Import) else [None])
    }
    assert not top_level & {"pandas", "lightgbm", "sklearn", "numpy", "mlflow"}


def test_dagbag_loads_when_airflow_is_installed(monkeypatch):
    # The repo's own ./airflow folder can shadow the real package as a namespace package,
    # so probe a module only the real Airflow has.
    pytest.importorskip("airflow.models")
    from airflow.models import DagBag

    monkeypatch.setenv(
        "IP_MLOPS_CONFIG", str(DAGS.parents[1] / "configs" / "mlops" / "policies.yaml")
    )
    bag = DagBag(dag_folder=str(DAGS), include_examples=False)
    assert not bag.import_errors
    assert set(bag.dags) == {
        "ip_monitor",
        "ip_periodic",
        "ip_retraining",
        "ip_engineer_retraining",
        "ip_engineer_promotion",
    }
    for dag_id in ("ip_engineer_retraining", "ip_engineer_promotion"):
        assert bag.dags[dag_id].max_active_runs == 1 and bag.dags[dag_id].schedule is None
    retraining = bag.dags["ip_retraining"]
    assert retraining.max_active_runs == 1
    assert [t.task_id for t in retraining.topological_sort()][:3] == [
        "acquire_lock",
        "snapshot",
        "validate",
    ]
    assert retraining.get_task("release_lock").trigger_rule == "all_done"

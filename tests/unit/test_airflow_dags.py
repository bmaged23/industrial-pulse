"""Static checks for the Airflow DAG files (run without Airflow installed)."""

import ast
import builtins
import pathlib

import pytest

DAGS = pathlib.Path(__file__).resolve().parents[2] / "airflow" / "dags"
FILES = sorted(p for p in DAGS.glob("*.py") if not p.name.startswith("_"))
HELPERS = "industrial_pulse.mlops.airflow_support"  # the only module Airflow's own Python imports
# Airflow 3.0's context keys (Context in Task SDK 1.0.6). Airflow fills a task parameter with such a
# name itself and rejects a value the DAG passes for it, which only shows when the task runs. The
# release smoke test checks the same against the list in the built image.
AIRFLOW_CONTEXT_KEYS = frozenset(
    {
        "conn",
        "dag",
        "dag_run",
        "data_interval_end",
        "data_interval_start",
        "ds",
        "ds_nodash",
        "exception",
        "expanded_ti_count",
        "inlet_events",
        "inlets",
        "logical_date",
        "macros",
        "map_index_template",
        "outlet_events",
        "outlets",
        "params",
        "prev_data_interval_end_success",
        "prev_data_interval_start_success",
        "prev_end_date_success",
        "prev_start_date_success",
        "reason",
        "run_id",
        "start_date",
        "task",
        "task_instance",
        "task_instance_key_str",
        "task_reschedule_count",
        "templates_dict",
        "test_mode",
        "ti",
        "triggering_asset_events",
        "try_number",
        "ts",
        "ts_nodash",
        "ts_nodash_with_tz",
        "var",
    }
)


def _is_task(fn: ast.FunctionDef) -> bool:
    """Is `fn` decorated with @task or @task.<kind>, with or without arguments?"""
    for d in fn.decorator_list:
        target = d.func if isinstance(d, ast.Call) else d
        if isinstance(target, ast.Name) and target.id == "task":
            return True
        if (
            isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Name)
            and target.value.id == "task"
        ):
            return True
    return False


def _stores_result_as_one_value(fn: ast.FunctionDef) -> bool:
    """False if `fn` is annotated to return a mapping without multiple_outputs=False: Airflow then
    infers multiple_outputs and stores each key as its own XCom, and Airflow 3.0 fails on a key
    whose value is None."""
    returns = ast.unparse(fn.returns) if fn.returns is not None else ""
    if returns.split("[")[0].split(".")[-1] not in {"dict", "Dict", "Mapping", "MutableMapping"}:
        return True
    return any(
        kw.arg == "multiple_outputs"
        and isinstance(kw.value, ast.Constant)
        and kw.value.value is False
        for d in fn.decorator_list
        if isinstance(d, ast.Call)
        for kw in d.keywords
    )


def _parameters(fn: ast.FunctionDef) -> set[str]:
    a = fn.args
    return {x.arg for x in a.posonlyargs + a.args + a.kwonlyargs}


def _runs_in_app_env(fn: ast.FunctionDef) -> bool:
    """Is `fn` a @task.external_python task (it runs in IP_PYTHON, the application's own env)?"""
    for d in fn.decorator_list:
        target = d.func if isinstance(d, ast.Call) else d
        if isinstance(target, ast.Attribute) and target.attr == "external_python":
            return True
    return False


def _imports_with_owner(tree: ast.AST) -> list[tuple[str, ast.FunctionDef | None]]:
    """(imported module, innermost function around the import, or None) for every import."""
    found: list[tuple[str, ast.FunctionDef | None]] = []

    def visit(node: ast.AST, owner: ast.FunctionDef | None) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.FunctionDef):
                visit(child, child)
                continue
            if isinstance(child, ast.ImportFrom):
                found.append((child.module or "", owner))
            elif isinstance(child, ast.Import):
                found.extend((a.name, owner) for a in child.names)
            visit(child, owner)

    visit(tree, None)
    return found


def _outside_names(fn: ast.FunctionDef) -> set[str]:
    """Names the body of `fn` reads without receiving, assigning or importing them itself."""
    a = fn.args
    bound = {x.arg for x in a.posonlyargs + a.args + a.kwonlyargs}
    bound |= {x.arg for x in (a.vararg, a.kwarg) if x}
    read: set[str] = set()
    for node in (n for stmt in fn.body for n in ast.walk(stmt)):
        if isinstance(node, ast.Name):
            (read if isinstance(node.ctx, ast.Load) else bound).add(node.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            bound |= {(x.asname or x.name).split(".")[0] for x in node.names}
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
    return read - bound - set(dir(builtins))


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


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_model_code_runs_only_in_the_application_environment(path):
    # Airflow's own Python has other library versions and no LightGBM or PyTorch, so a DAG file
    # imports the package only for the Airflow helpers; anything else is imported inside a
    # @task.external_python task, which runs in the application's environment (IP_PYTHON).
    for module, owner in _imports_with_owner(ast.parse(path.read_text())):
        if module.startswith("industrial_pulse") and module != HELPERS:
            assert owner is not None and _runs_in_app_env(owner), (
                f"{path.name}: {module} is imported outside a @task.external_python task"
            )


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_tasks_in_the_application_environment_are_self_contained(path):
    # Such a task runs in another interpreter that receives only its arguments. A name taken from
    # the DAG file (a constant, a loop variable) still lets the DAG load and fails only when the
    # task runs, so it is caught here.
    tasks = [
        fn
        for fn in ast.walk(ast.parse(path.read_text()))
        if isinstance(fn, ast.FunctionDef) and _runs_in_app_env(fn)
    ]
    assert tasks, f"{path.name} has no @task.external_python task"
    for fn in tasks:
        assert not _outside_names(fn), f"{path.name}: {fn.name} uses {_outside_names(fn)}"


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_task_parameters_avoid_airflow_context_names(path):
    tasks = [
        fn
        for fn in ast.walk(ast.parse(path.read_text()))
        if isinstance(fn, ast.FunctionDef) and _is_task(fn)
    ]
    assert tasks
    for fn in tasks:
        clash = _parameters(fn) & AIRFLOW_CONTEXT_KEYS
        assert not clash, f"{path.name}: {fn.name} has parameters Airflow reserves: {clash}"


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_tasks_returning_a_dict_store_it_as_one_value(path):
    for fn in ast.walk(ast.parse(path.read_text())):
        if isinstance(fn, ast.FunctionDef) and _is_task(fn):
            assert _stores_result_as_one_value(fn), (
                f"{path.name}: {fn.name} needs multiple_outputs=False"
            )


def test_the_checks_catch_the_old_mistakes():
    old = ast.parse(
        "def dag():\n"
        "    @task\n"
        "    def check():\n"
        "        from industrial_pulse.mlops.service import periodic_check\n"
        "    def make(step):\n"
        "        @task.external_python(python=IP_PYTHON)\n"
        "        def run(run_id):\n"
        "            return go(step, run_id)\n"
    )
    owners = [owner for module, owner in _imports_with_owner(old) if module.endswith("service")]
    assert owners and not _runs_in_app_env(owners[0])
    run = next(n for n in ast.walk(old) if isinstance(n, ast.FunctionDef) and n.name == "run")
    assert _outside_names(run) == {"go", "step"}
    assert _is_task(run) and _is_task(owners[0])
    assert _parameters(run) & AIRFLOW_CONTEXT_KEYS == {"run_id"}
    dict_tasks = ast.parse(
        "@task.external_python(python=IP_PYTHON)\ndef a() -> dict: ...\n"
        "@task.external_python(python=IP_PYTHON, multiple_outputs=False)\ndef b() -> dict: ...\n"
        "@task\ndef c() -> dict[str, int]: ...\n"
        "@task\ndef d() -> str: ...\n"
    )
    verdicts = {f.name: _stores_result_as_one_value(f) for f in dict_tasks.body}
    assert verdicts == {"a": False, "b": True, "c": False, "d": True}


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

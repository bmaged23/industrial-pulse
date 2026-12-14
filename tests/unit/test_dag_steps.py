"""industrial_pulse.mlops.dag_steps: what the scheduled DAGs run in the application environment."""

import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from industrial_pulse.mlops import dag_steps
from industrial_pulse.mlops.dag_steps import plain


def test_without_a_scenario_every_dag_task_says_how_to_create_it(tmp_path, monkeypatch):
    monkeypatch.setenv("IP_MLOPS_DIR", str(tmp_path / "mlops"))
    monkeypatch.setenv("IP_MLOPS_CONFIG", "/app/configs/mlops/policies.yaml")
    # The command named is the one next to the Python running the task (in the Airflow image,
    # /opt/ip-venv/bin/industrial-pulse), so it exists and has the model libraries.
    cli = Path(sys.executable).with_name("industrial-pulse")
    assert cli.exists()
    expected = re.escape(f"`{cli} mlops init --config /app/configs/mlops/policies.yaml`")
    for run in (dag_steps.monitor, dag_steps.periodic, lambda: dag_steps.step("acquire_lock")):
        with pytest.raises(FileNotFoundError, match=expected):
            run()


def test_plain_leaves_nothing_that_needs_numpy_or_pathlib_to_read_back():
    out = plain(
        {
            "count": np.int64(3),
            "score": np.float64(0.25),
            "flag": np.bool_(True),
            "curve": np.array([1.5, 2.5]),
            "name": np.str_("rt-1"),
            "path": Path("/data/mlops"),
            "pair": (np.int32(1), None, False),
            np.int64(7): {"nested": [np.float32(0.5)]},
        }
    )
    assert out == {
        "count": 3,
        "score": 0.25,
        "flag": True,
        "curve": [1.5, 2.5],
        "name": "rt-1",
        "path": "/data/mlops",
        "pair": [1, None, False],
        "7": {"nested": [0.5]},
    }
    exact = [out["count"], out["score"], out["flag"], out["name"], *out["curve"], *out["pair"]]
    assert [type(v) for v in exact] == [int, float, bool, str, float, float, int, type(None), bool]
    blob = pickle.dumps(out)  # Airflow's Python unpickles task results and has no numpy
    assert b"numpy" not in blob and b"pathlib" not in blob

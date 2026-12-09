"""End-to-end run of the Task 5 driver on SYNTHETIC data (never benchmark results)."""

import json

import pandas as pd
import pytest

from industrial_pulse.data.splits import make_split, save_split
from industrial_pulse.mlops.experiment import run_retraining
from tests.fixtures.synthetic import synthetic_domain

FEATS = {"windows": [5, 10], "stats": ["mean", "slope"], "include_settings": False}
SMALL = {"n_estimators": 30, "num_leaves": 8, "min_child_samples": 5}


def _ids(start, n):
    return list(range(start, start + n))


@pytest.fixture(scope="module")
def data_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("retrain-data")
    (root / "processed").mkdir()
    # FD001/FD003 = domain "old"; FD002/FD004 = shifted domain; 3 cohorts per subset
    sizes = {"FD001": 30, "FD002": 55, "FD003": 30, "FD004": 45}
    shifts = {"FD001": 0.0, "FD002": 4.0, "FD003": 0.0, "FD004": 4.0}
    by_subset = {}
    for i, (subset, n) in enumerate(sizes.items()):
        units = _ids(1, n) + _ids(101, 4) + _ids(201, 4)
        df = synthetic_domain(subset, units, seed=10 + i, shift=shifts[subset])
        df.to_parquet(root / "processed" / f"{subset}_train.parquet", index=False)
        by_subset[subset] = sorted(df["engine_key"].unique())
    split = make_split(by_subset, seed=3)
    save_split(split, root / "manifests" / "split.json")
    return root


def _cfg():
    return {
        "name": "synthetic-retraining",
        "split_file": "manifests/split.json",
        "streams": ["shifted", "control"],
        "seeds": [1],
        "policies": ["A", "B", "C"],
        "periodic_every": 3,
        "stream": {
            "old_subset": "FD001",
            "new_subset": "FD002",
            "batch_size": 4,
            "n_initial": 12,
            "prefix_batches": 2,
            "shifted_batches": 4,
            "label_delay_batches": 1,
        },
        "dev": {
            "seed": 7,
            "old_subset": "FD003",
            "new_subset": "FD004",
            "psi_grid": [[0.2, 0.2], [0.3, 0.3]],
            "ratio_grid": [1.5, 3.0],
            "max_detection_delay_batches": 1,
        },
        "drift": {
            "psi_threshold": 0.2,
            "feature_share": 0.2,
            "consecutive": 2,
            "min_rows": 80,
            "min_engines": 3,
            "bins": 10,
        },
        "performance": {"ratio_limit": 1.5, "consecutive": 2},
        "eligibility": {"min_new_engines": 4, "cooldown_batches": 1},
        "gates": {},
        "endpoints": {"per_engine": 3, "max_rul": 200, "seed": 1},
        "mlflow": {"enabled": True},
        "release": {
            "min_history": 3,
            "rul": {"train_baseline": True, "features": FEATS, "params": SMALL},
            "anomaly": {"horizon": 15, "features": FEATS, "params": SMALL},
            "alert_policy": {"warning_rul": 30, "critical_rul": 10},
        },
    }


def test_driver_writes_frozen_config_before_policy_results_and_all_artifacts(data_root, tmp_path):
    pytest.importorskip("mlflow")
    out = run_retraining(_cfg(), data_root, tmp_path / "out")
    names = {p.name for p in out.iterdir()}
    for expected in (
        "frozen_config.json",
        "dev_threshold_grid.csv",
        "dev_batch_statistics.csv",
        "timeline.csv",
        "candidates.csv",
        "summary_seed_level.csv",
        "summary_by_policy.csv",
        "comparisons_paired_bootstrap.csv",
        "registry_export.json",
        "run.json",
        "plots",
    ):
        assert expected in names, expected
    frozen = json.loads((out / "frozen_config.json").read_text())
    run = json.loads((out / "run.json").read_text())
    assert run["frozen_config_sha256"] == frozen["sha256"] and run["official_test_used"] is False
    # the freeze happened before any policy output was produced
    assert (out / "frozen_config.json").stat().st_mtime_ns <= (
        out / "timeline.csv"
    ).stat().st_mtime_ns

    summary = pd.read_csv(out / "summary_seed_level.csv")
    assert set(summary["stream"]) == {"shifted", "control"} and set(summary["policy"]) == set("ABC")
    a = summary[(summary["policy"] == "A")]
    assert (a["n_candidates"] == 0).all()
    shifted_c = summary[(summary["stream"] == "shifted") & (summary["policy"] == "C")].iloc[0]
    assert shifted_c["first_drift_trigger_batch"] == 3  # onset 2, two consecutive batches
    control = summary[summary["stream"] == "control"]
    assert (control["drift_trigger_batches"] == 0).all()

    # audit logs and model registry export (versions carry the champion alias)
    assert (out / "audit" / "shifted_s1_C" / "HISTORY.json").is_file()
    registry = json.loads((out / "registry_export.json").read_text())
    models = {m["name"]: m for m in registry["models"]}
    assert len(models) == 6  # 2 streams x 1 seed x 3 policies, one lineage each
    static = models["industrial-pulse-shifted-s1-A"]
    assert len(static["versions"]) == 1 and static["aliases"] == {"champion": "1"}
    lineage_c = models["industrial-pulse-shifted-s1-C"]
    assert len(lineage_c["versions"]) >= 2 and "candidate" in lineage_c["aliases"]
    promoted = [v for v in lineage_c["versions"] if v["outcome"] == "promoted"]
    if promoted:  # champion alias points at the newest promoted version
        assert lineage_c["aliases"]["champion"] == promoted[-1]["version"]
    assert list((out / "plots").glob("timeline_shifted_*.png"))
    assert list((out / "plots").glob("timeline_shifted_*.csv"))  # table view next to each chart
    cmp_df = pd.read_csv(out / "comparisons_paired_bootstrap.csv")
    assert {"A->B", "A->C", "B->C"} == set(cmp_df["comparison"])

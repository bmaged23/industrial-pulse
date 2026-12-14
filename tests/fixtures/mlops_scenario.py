"""A small retraining scenario on synthetic data: the policy config and the data files.

The MLOps integration tests use it, and the release check builds the same scenario inside the
Airflow image to run the scheduled retraining DAGs on it (scripts/ci/airflow_dag_runs.py). It needs
only numpy and pandas, so it also runs in the application environment of that image.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tests.fixtures.synthetic import synthetic_world

FEATS = {"windows": [5, 10], "stats": ["mean", "slope"], "include_settings": False}
SMALL = {"n_estimators": 40, "num_leaves": 8, "min_child_samples": 5}
CFG: dict[str, Any] = {
    "split_file": "manifests/split.json",
    "stream": {
        "old_subset": "FD001",
        "new_subset": "FD002",
        "batch_size": 5,
        "n_initial": 20,
        "prefix_batches": 2,
        "shifted_batches": 6,
        "label_delay_batches": 1,
    },
    "drift": {"min_rows": 100, "min_engines": 3, "consecutive": 2},
    "performance": {"ratio_limit": 3.0, "consecutive": 2},
    "eligibility": {"min_new_engines": 5, "cooldown_batches": 2},
    "gates": {
        "min_new_improvement": -1e9,
        "max_old_degradation": 1e9,
        "max_nasa_regression": 1e9,
        "max_recall_drop": 1e9,
    },
    "endpoints": {"per_engine": 3, "max_rul": 200, "seed": 1},
    "release": {
        "min_history": 3,
        "rul": {"train_baseline": True, "features": FEATS, "params": SMALL},
        "anomaly": {"horizon": 15, "features": FEATS, "params": SMALL},
    },
}


def write_world(root: Path) -> Path:
    """Write the synthetic subsets and the evaluation split where `data prepare` puts them."""
    (root / "processed").mkdir(parents=True, exist_ok=True)
    frames, split = synthetic_world()
    for subset, g in frames.groupby("subset"):
        g.to_parquet(root / "processed" / f"{subset}_train.parquet", index=False)
    (root / "manifests").mkdir(exist_ok=True)
    (root / "manifests" / "split.json").write_text(json.dumps(split))
    return root

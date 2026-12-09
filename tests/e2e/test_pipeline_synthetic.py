"""End-to-end smoke test on SYNTHETIC data: train -> test evaluation -> explanations.

Numbers produced here are fixture outputs, never benchmark results.
"""

import json

import numpy as np
import pandas as pd
import pytest

from industrial_pulse.data.cmapss import _add_keys, add_test_rul, add_train_rul
from industrial_pulse.data.splits import make_split, save_split
from tests.fixtures.synthetic import synthetic_raw

pytest.importorskip("shap")
pytest.importorskip("lime")


@pytest.fixture(scope="module")
def data_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    (root / "processed").mkdir()
    train = add_train_rul(_add_keys(synthetic_raw(30, seed=5), "FD001", "train"))
    train.to_parquet(root / "processed" / "FD001_train.parquet", index=False)
    raw_test = synthetic_raw(12, seed=9)
    rng = np.random.default_rng(0)
    keep, terminal = [], {}
    for uid, g in raw_test.groupby("unit_id"):
        cut = int(rng.integers(20, len(g) - 5))
        keep.append(g.iloc[:cut])
        terminal[f"FD001/test/{uid:03d}"] = len(g) - cut
    test = _add_keys(pd.concat(keep), "FD001", "test")
    test = add_test_rul(test, pd.Series(terminal))
    test.to_parquet(root / "processed" / "FD001_test.parquet", index=False)
    split = make_split({"FD001": sorted(train["engine_key"].unique())}, seed=1)
    save_split(split, root / "manifests" / "split.json")
    return root


TAB_CFG = {
    "name": "synthetic-tab",
    "subsets": ["FD001"],
    "split_file": "manifests/split.json",
    "seeds": [42],
    "n_jobs": 2,
    "tuning": {"n_trials": 2},
    "endpoints": {"per_engine": 3, "max_rul": 200, "seed": 0},
    "variants": [
        {
            "name": "rolling_cap125",
            "target_cap": 125,
            "features": {"windows": [5, 10], "stats": ["mean", "slope"]},
            "families": ["mean", "ridge", "lgbm"],
        }
    ],
}


def test_tabular_train_evaluate_and_explain(data_root, tmp_path):
    from industrial_pulse.training.rul_tabular import evaluate_test, train_rul

    run = train_rul(TAB_CFG, data_root, tmp_path / "rul")
    meta = json.loads((run / "run.json").read_text())
    assert meta["test_evaluated"] is False and meta["split_id"].startswith("split-")
    summ = pd.read_csv(run / "metrics_validation_summary.csv")
    assert set(summ["model"]) == {"mean", "ridge", "lgbm"}
    test = evaluate_test(run, data_root)
    assert len(test) == 3 and (test["n"] == 12).all()
    preds = pd.read_parquet(run / "predictions_test.parquet")
    assert (preds["y_pred"] >= 0).all()

    seq_cfg = {
        "name": "synthetic-seq",
        "kind": "sequence",
        "subsets": ["FD001"],
        "split_file": "manifests/split.json",
        "seeds": [42],
        "window": 10,
        "target_cap": 125,
        "features": {"windows": [5]},
        "families": ["lstm"],
        "n_threads": 2,
        "max_epochs": 2,
        "patience": 2,
        "default_params": {"lstm": {"hidden": 8, "batch_size": 64}},
        "endpoints": {"per_engine": 3, "max_rul": 200, "seed": 0},
    }
    pytest.importorskip("torch")
    from industrial_pulse.training.rul_sequence import evaluate_sequence_test, train_sequence

    seq_run = train_sequence(seq_cfg, data_root, tmp_path / "rul")
    assert len(evaluate_sequence_test(seq_run, data_root)) == 1

    from industrial_pulse.xai.experiment import run_xai

    xcfg = {
        "name": "synthetic-xai",
        "variant": "rolling_cap125",
        "family": "lgbm",
        "sequence_family": "lstm",
        "seed": 42,
        "background_size": 20,
        "explain_per_engine": 5,
        "permutation_repeats": 1,
        "pdp_features": 1,
        "pdp_grid": 5,
        "ice_rows": 10,
        "lime_seeds": [0, 1],
        "lime_samples": 200,
        "ig_steps": 8,
        "sequence_endpoints_per_engine": 1,
        "sequence_healthy_min_rul": 20,
        "occlusion_widths": [5],
        "n_threads": 2,
        "anomaly": {
            "horizon": 15,
            "healthy_min_rul": 30,
            "features": {"windows": [5, 10], "stats": ["mean", "slope"], "include_settings": False},
            "params": {"n_estimators": 20},
        },
        "selection": {
            "cv_folds": 2,
            "shap_rows_per_engine": 5,
            "sizes": [5, 3],
            "random_controls": 1,
            "seeds": [42],
            "tolerance": 0.02,
        },
    }
    out = run_xai(xcfg, data_root, tmp_path / "xai", run, seq_run)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["rul_tree"]["additivity_max_abs_error"] < 1e-2
    assert summary["anomaly"]["additivity_max_abs_error_logodds"] < 1e-2
    assert summary["sequence"]["n_samples"] > 0
    assert np.isfinite(summary["sequence"]["ig_convergence_delta_cycles"]["healthy_mean"])
    sel = json.loads((out / "selection.json").read_text())
    assert sel["selected"] in {"full", "top5", "top3"}
    assert "sensor_01" in sel["zero_variance_sensors_dropped_on_train"]
    for name in (
        "rul_global_importance_by_sensor.png",
        "rul_local_waterfall.png",
        "rul_permutation_importance.png",
        "lime_weights_seed0.png",
        "sequence_ig_heatmap.png",
        "selection_test_terminal.csv",
        "local_explanation_template.txt",
    ):
        assert (out / name).exists(), name
    # Ranking for feature selection comes from training engines only.
    rank = pd.read_csv(out / "selection_cv_ranking.csv")
    assert rank["sensor"].str.startswith("sensor_").all()

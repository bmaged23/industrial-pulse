"""Shared fixtures. Releases built here are SYNTHETIC and never benchmark results."""

import pytest

from industrial_pulse.data.splits import make_split, save_split
from industrial_pulse.registry.release import build_release
from industrial_pulse.training.rul_tabular import split_frames
from tests.fixtures.synthetic import synthetic_frame

FEATS = {"windows": [5, 10], "stats": ["mean", "slope"], "include_settings": False}


@pytest.fixture(scope="session")
def release(tmp_path_factory):
    root = tmp_path_factory.mktemp("rel")
    df = synthetic_frame(30, seed=3)
    keys = {"FD001": sorted(df["engine_key"].unique())}
    split = make_split(keys, seed=0)
    save_split(split, root / "split.json")
    frames = split_frames(df, split)
    cfg = {
        "subsets": ["FD001"],
        "split_file": "split.json",
        "release_id": "release-synthetic-a",
        "min_history": 3,
        "rul": {"train_baseline": True, "features": FEATS, "params": {"n_estimators": 30}},
        "anomaly": {"features": FEATS, "params": {"n_estimators": 30}, "horizon": 15},
        "alert_policy": {"warning_rul": 30, "critical_rul": 10, "persistence": 2},
    }
    path = build_release(cfg, root, root / "releases", frames=frames)
    return root, path, df


SEQ_RUL = {
    "train_sequence": True,
    "family": "transformer",
    "window": 10,
    "features": {"normalization": "global"},
    "params": {"d_model": 16, "heads": 2, "layers": 1, "dropout": 0.0, "lr": 3e-3},
    "max_epochs": 2,
    "patience": 2,
    "n_threads": 2,
}


@pytest.fixture(scope="session")
def sequence_release(tmp_path_factory):
    """A tiny SYNTHETIC Transformer release (window 10, 2 epochs): plumbing, not accuracy."""
    root = tmp_path_factory.mktemp("seqrel")
    df = synthetic_frame(30, seed=3)
    keys = {"FD001": sorted(df["engine_key"].unique())}
    split = make_split(keys, seed=0)
    save_split(split, root / "split.json")
    frames = split_frames(df, split)
    cfg = {
        "subsets": ["FD001"],
        "split_file": "split.json",
        "release_id": "release-synthetic-seq",
        "min_history": 3,
        "rul": SEQ_RUL,
        "anomaly": {"features": FEATS, "params": {"n_estimators": 30}, "horizon": 15},
        "alert_policy": {"warning_rul": 30, "critical_rul": 10, "persistence": 2},
    }
    path = build_release(cfg, root, root / "releases", frames=frames)
    return root, path, df

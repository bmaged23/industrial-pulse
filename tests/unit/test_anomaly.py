import numpy as np
import pandas as pd
import pytest

from industrial_pulse.evaluation.classification import (
    calibrate_threshold,
    persistent_alerts,
    proxy_labels,
    ranking_metrics,
    threshold_metrics,
    trajectory_metrics,
)
from industrial_pulse.models.anomaly import DETECTORS
from industrial_pulse.models.pseudo_label import (
    KMeansPseudoLabeler,
    cap_pseudo_mass,
    pseudo_weights,
    weighted_loss,
)
from industrial_pulse.training.anomaly_experiment import reveal_engines


def test_proxy_labels():
    assert proxy_labels([0, 30, 31, 200], 30).tolist() == [1, 1, 0, 0]


def test_threshold_metrics_hand_calculated():
    m = threshold_metrics([1, 1, 0, 0, 0], [1, 0, 1, 0, 0])
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (1, 1, 2, 1)
    assert m["precision"] == 0.5 and m["recall"] == 0.5
    assert m["specificity"] == pytest.approx(2 / 3)
    assert m["false_alarms_per_100_healthy"] == pytest.approx(100 / 3)


def test_ranking_metrics_single_class_is_nan():
    r = ranking_metrics([0, 0, 0], [0.1, 0.2, 0.3])
    assert np.isnan(r["auroc"])


def test_calibrate_threshold_respects_fpr_cap():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(900), np.ones(100)].astype(int)
    s = np.r_[rng.normal(0, 1, 900), rng.normal(2, 1, 100)]
    t = calibrate_threshold(y, s, max_fpr=0.05)
    assert ((s >= t) & (y == 0)).sum() / 900 <= 0.05


def test_persistent_alerts_reset_per_engine():
    keys = ["a"] * 4 + ["b"] * 4
    flags = [1, 1, 1, 1, 1, 1, 0, 1]
    out = persistent_alerts(keys, flags, k=3)
    assert out.tolist() == [False, False, True, True, False, False, False, False]


def test_trajectory_metrics_lead_time_and_missed():
    df = pd.DataFrame(
        {
            "engine_key": ["a"] * 10 + ["b"] * 10,
            "cycle": list(range(1, 11)) * 2,
            "rul": list(range(9, -1, -1)) * 2,
        }
    )
    flags = np.zeros(20, dtype=bool)
    flags[5:10] = True  # engine a flagged from rul 4 -> alert at rul 2 (k=3)
    m = trajectory_metrics(df, flags, horizon=3, lead_window=6, k=3)
    assert m["missed_events"] == 1 and m["lead_time_mean"] == 2


def _blobs(seed=0):
    rng = np.random.default_rng(seed)
    healthy = rng.normal(0, 0.5, size=(300, 2))
    failing = rng.normal(4, 0.5, size=(100, 2))
    X = np.vstack([healthy, failing])
    y = np.r_[np.zeros(300), np.ones(100)].astype(int)
    eng = np.array([f"e{i // 20}" for i in range(400)])
    return X, y, eng


def test_cluster_mapping_uses_only_revealed_labels():
    X, y, eng = _blobs()
    lab = np.zeros(400, dtype=bool)
    lab[::10] = True
    pl = KMeansPseudoLabeler(k=2, min_support=5, min_engines=2).fit(X, X[lab], y[lab], eng[lab])
    # Flipping hidden (unrevealed) labels must not change the mapping.
    y_flipped = y.copy()
    y_flipped[~lab] = 1 - y_flipped[~lab]
    pl2 = KMeansPseudoLabeler(k=2, min_support=5, min_engines=2).fit(
        X, X[lab], y_flipped[lab], eng[lab]
    )
    assert pl.summary() == pl2.summary()
    out = pl.assign(X[~lab])
    acc = (out["label"][out["label"] >= 0] == y[~lab][out["label"] >= 0]).mean()
    assert acc > 0.95


def test_abstains_on_low_support_and_far_points():
    X, y, eng = _blobs()
    lab = np.zeros(400, dtype=bool)
    lab[:3] = True  # only 3 labelled rows -> below min_support
    pl = KMeansPseudoLabeler(k=2, min_support=5).fit(X, X[lab], y[lab], eng[lab])
    assert (pl.assign(X)["label"] == -1).all()
    lab[::10] = True
    pl = KMeansPseudoLabeler(k=2).fit(X, X[lab], y[lab], eng[lab])
    far = pl.assign(np.array([[100.0, 100.0]]))
    assert far["label"][0] == -1 and far["reason"][0] == "far_from_centroid"


def test_confidence_bounds():
    X, y, eng = _blobs()
    lab = np.zeros(400, dtype=bool)
    lab[::5] = True
    out = KMeansPseudoLabeler(k=3).fit(X, X[lab], y[lab], eng[lab]).assign(X)
    assert ((out["confidence"] >= 0) & (out["confidence"] <= 1)).all()
    assert ((out["margin"] >= 0) & (out["margin"] <= 1)).all()


def test_pseudo_weight_bounds_and_cap():
    c = np.array([0.2, 0.9])
    assert pseudo_weights(c, 0.5).tolist() == [0.5, 0.5]
    assert pseudo_weights(c, "confidence", lam=0.5).tolist() == [0.1, 0.45]
    with pytest.raises(ValueError):
        pseudo_weights(c, 1.5)
    capped = cap_pseudo_mass(np.ones(10), labeled_mass=2.0, max_ratio=3.0)
    assert capped.sum() == pytest.approx(6.0)


def test_weighted_loss_formula():
    assert weighted_loss([1.0, 3.0], [1.0, 0.5]) == pytest.approx((1 + 1.5) / 1.5)


def test_reveal_engines_deterministic_and_min_two():
    keys = [f"FD001/train/{i:03d}" for i in range(1, 71)]
    assert reveal_engines(keys, 0.1, 42) == reveal_engines(keys, 0.1, 42)
    assert len(reveal_engines(keys, 0.1, 42)) == 7
    assert len(reveal_engines(keys[:5], 0.01, 1)) == 2


@pytest.mark.parametrize("name", ["isolation_forest", "one_class_svm", "lof", "kmeans_distance"])
def test_detectors_score_outliers_higher(name):
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, size=(300, 4))
    det = DETECTORS[name](seed=0).fit(X)
    s = det.score(np.array([[0, 0, 0, 0], [8, 8, 8, 8]], dtype=float))
    assert s[1] > s[0]


def test_selection_scores_penalise_one_class_labeller():
    from industrial_pulse.training.anomaly_experiment import pseudo_selection_scores

    y = np.array([0] * 80 + [1] * 20)
    healthy_only = np.where(y == 0, 0, -1)  # perfect accuracy on accepted rows, no positives
    both = y.copy()
    both[:10] = -1
    s1 = pseudo_selection_scores(healthy_only, y)
    s2 = pseudo_selection_scores(both, y)
    assert s1["val_accuracy"] == 1.0 and s1["val_macro_f1"] <= 0.5
    assert s2["val_macro_f1"] > s1["val_macro_f1"]

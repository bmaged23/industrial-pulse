import numpy as np
import pandas as pd
import pytest

from industrial_pulse.xai.attribution import (
    EXPLANATION_FIELDS,
    additivity_error,
    donor_permutation,
    engine_balanced_importance,
    explanation_records,
    group_by_sensor,
    relative_shares,
    sensor_of,
    template_text,
    tree_shap,
)

shap = pytest.importorskip("shap")


def test_relative_shares_spec_example():
    share, undefined = relative_shares(np.array([-45.0, -20.0, -5.0]))
    np.testing.assert_allclose(share * 100, [64.2857, 28.5714, 7.1429], atol=1e-3)
    assert not undefined
    zero, undefined = relative_shares(np.zeros(3))
    assert undefined and np.all(zero == 0)


def test_sensor_grouping_keeps_additivity():
    names = ["sensor_02__cur", "sensor_02__mean5", "sensor_03__cur", "setting_1"]
    phi = np.array([[1.0, -3.0, 2.0, 0.5]])
    signed, absolute, sensors = group_by_sensor(phi, names)
    assert sensors == ["sensor_02", "sensor_03", "setting_1"]
    np.testing.assert_allclose(signed[0], [-2.0, 2.0, 0.5])
    np.testing.assert_allclose(absolute[0], [4.0, 2.0, 0.5])
    assert signed.sum() == pytest.approx(phi.sum())
    assert sensor_of("sensor_11__slope30") == "sensor_11"


def test_engine_balanced_importance_weights_engines_equally():
    vals = np.array([[1.0], [1.0], [1.0], [10.0]])
    engines = np.array(["a", "a", "a", "b"])
    assert engine_balanced_importance(vals, engines)[0] == pytest.approx(5.5)


def test_tree_shap_regression_additivity():
    from lightgbm import LGBMRegressor

    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 4)).astype(np.float32)
    y = 3 * X[:, 0] - 2 * X[:, 1] + rng.normal(0, 0.1, 400)
    model = LGBMRegressor(n_estimators=50, verbose=-1).fit(X, y)
    res = tree_shap(model, X[:100], X[:20])
    assert additivity_error(res["base"], res["values"], model.predict(X[:20])) < 1e-3


def test_tree_shap_classifier_log_odds_space():
    from lightgbm import LGBMClassifier

    rng = np.random.default_rng(1)
    X = rng.normal(size=(400, 3))
    y = (X[:, 0] > 0).astype(int)
    clf = LGBMClassifier(n_estimators=40, verbose=-1).fit(X, y)
    res = tree_shap(clf, X[:100], X[:10], output="raw")
    raw = clf.predict(X[:10], raw_score=True)
    assert additivity_error(res["base"], res["values"], raw) < 1e-3


def test_explanation_records_schema_and_template():
    recs = explanation_records(
        engine_id="FD001/test/001",
        cycle=31,
        model_version="r1:rul",
        output_space="rul_cycles",
        prediction=30.0,
        baseline=100.0,
        feature_ids=["Temperature", "Pressure", "Speed"],
        phi=np.array([-45.0, -20.0, -5.0]),
        method="tree_shap",
        background_version="bg",
    )
    assert tuple(recs[0]) == EXPLANATION_FIELDS
    assert recs[0]["feature_id"] == "Temperature"
    text = template_text(recs)
    assert "lowers the output by 45.0" in text and "not a physical diagnosis" in text


def test_donor_permutation_moves_whole_trajectories():
    df = pd.DataFrame(
        {
            "engine_key": ["a"] * 3 + ["b"] * 2,
            "cycle": [1, 2, 3, 1, 2],
            "x": [1.0, 2.0, 3.0, 10.0, 20.0],
            "keep": [0, 0, 0, 1, 1],
        }
    )
    rng = np.random.default_rng(3)
    out = donor_permutation(df, ["x"], rng)
    assert out["keep"].tolist() == df["keep"].tolist()
    assert set(out["x"]).issubset(set(df["x"]))
    # each engine's values come from a single donor trajectory, matched by cycle
    for _, g in out.groupby("engine_key"):
        donor_vals = g["x"].tolist()
        assert donor_vals in ([1.0, 2.0, 3.0][: len(g)], [10.0, 20.0, 20.0][: len(g)])


def test_integrated_gradients_completeness():
    torch = pytest.importorskip("torch")
    from industrial_pulse.models.sequence import build_sequence_model
    from industrial_pulse.xai.temporal import integrated_gradients, window_occlusion

    torch.manual_seed(0)
    model = build_sequence_model("transformer", 3, {"d_model": 8, "heads": 2, "layers": 1})
    model.eval()
    X = np.random.default_rng(0).normal(size=(2, 6, 3)).astype(np.float32)
    M = np.ones((2, 6), dtype=bool)
    base = np.zeros((6, 3), dtype=np.float32)
    attr, delta = integrated_gradients(model, X, M, base, n_steps=128)
    with torch.no_grad():
        fx = model(torch.from_numpy(X), torch.from_numpy(M)).numpy()
        fb = model(torch.from_numpy(np.zeros_like(X)), torch.from_numpy(M)).numpy()
    np.testing.assert_allclose(attr.reshape(2, -1).sum(1), fx - fb, atol=5e-2)
    assert attr.shape == X.shape and np.all(delta < 5e-2)
    changes, spans = window_occlusion(model, X, M, base, width=3)
    assert changes.shape == (2, 2) and spans == [(0, 3), (3, 6)]

import math

import numpy as np
import pytest

from industrial_pulse.evaluation.metrics import (
    engine_bootstrap_ci,
    mae,
    nasa_score,
    nasa_score_per_engine,
    r2,
    regression_report,
    rmse,
)


def test_mae_rmse_hand_calculated():
    y, p = [10, 20, 30], [12, 18, 33]
    assert mae(y, p) == pytest.approx((2 + 2 + 3) / 3)
    assert rmse(y, p) == pytest.approx(math.sqrt((4 + 4 + 9) / 3))


def test_r2_hand_calculated_and_negative():
    y, p = [1, 2, 3], [1, 2, 4]
    assert r2(y, p) == pytest.approx(1 - 1 / 2)
    assert r2([1, 2, 3], [3, 3, 3]) < 0


def test_r2_constant_target_is_nan():
    assert math.isnan(r2([5, 5, 5], [5, 4, 6]))


def test_nasa_score_late_prediction_penalised_more():
    # d = pred - truth. Early by 10: exp(10/13)-1; late by 10: exp(10/10)-1.
    early = nasa_score([50], [40])
    late = nasa_score([50], [60])
    assert early == pytest.approx(math.exp(10 / 13) - 1)
    assert late == pytest.approx(math.e - 1)
    assert late > early


def test_nasa_score_sums_engines_and_zero_error():
    per = nasa_score_per_engine([10, 20], [10, 25])
    assert per[0] == 0.0
    assert per[1] == pytest.approx(math.exp(0.5) - 1)
    assert nasa_score([10, 20], [10, 25]) == pytest.approx(per.sum())


def test_report_and_shape_errors():
    rep = regression_report([1, 2, 3], [1, 2, 3])
    assert rep["rmse"] == 0 and rep["n"] == 3
    with pytest.raises(ValueError):
        mae([1, 2], [1])
    with pytest.raises(ValueError):
        mae([], [])


def test_bootstrap_ci_contains_mean():
    rng = np.random.default_rng(0)
    a = rng.normal(5, 1, 100)
    b = rng.normal(4, 1, 100)
    ci = engine_bootstrap_ci(a, b, n_boot=500)
    assert ci["ci_low"] <= ci["mean_diff"] <= ci["ci_high"]

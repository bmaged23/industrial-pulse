"""Serving runs one row per event, single-threaded and without per-call warning spam."""

import warnings

import numpy as np
import pytest

from industrial_pulse.registry.bundle import _serve_single_threaded

lightgbm = pytest.importorskip("lightgbm")


def _fitted(n_jobs: int):
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(200, 4)), rng.integers(0, 2, 200)
    return lightgbm.LGBMClassifier(n_estimators=5, n_jobs=n_jobs, verbose=-1).fit(X, y)


def test_training_threads_are_reset_for_serving():
    model = _fitted(4)
    _serve_single_threaded(model)
    assert model.get_params()["n_jobs"] == 1


def test_models_without_params_are_left_alone():
    _serve_single_threaded(object())  # e.g. the sequence wrapper: no get_params, no error


def test_bundle_module_silences_the_false_feature_name_warning():
    # installed when registry.bundle is imported (above); a model warning per event is log spam
    msg = "X does not have valid feature names, but LGBMClassifier was fitted with feature names"
    assert any(
        action == "ignore" and pattern is not None and pattern.match(msg)
        for action, pattern, *_ in warnings.filters
    )

"""Tabular RUL model families, their Optuna search spaces and baselines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import optuna
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TABULAR_FAMILIES = ("mean", "cycle_ridge", "ridge", "rf", "xgb", "lgbm")


class MeanBaseline:
    """Predicts the training-target mean regardless of input."""

    def fit(self, X, y, **_):
        self.value_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.value_, dtype=float)


@dataclass
class ModelSpec:
    family: str
    params: dict[str, Any]
    uses_features: str  # "none" | "cycle" | "tabular"


def suggest_params(family: str, trial: optuna.Trial) -> dict[str, Any]:
    if family == "ridge":
        return {"alpha": trial.suggest_categorical("alpha", [0.01, 0.1, 1.0, 10.0])}
    if family == "rf":
        depth = trial.suggest_categorical("max_depth", [6, 10, 14, 20, 0])
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 400, step=50),
            "max_depth": None if depth == 0 else depth,
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20, log=True),
            "max_features": trial.suggest_categorical("max_features", [0.3, 0.5, 1.0]),
        }
    if family == "xgb":
        return {
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 20.0, log=True),
        }
    if family == "lgbm":
        return {
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 100, log=True),
        }
    return {}


def default_params(family: str) -> dict[str, Any]:
    return {
        "ridge": {"alpha": 1.0},
        "rf": {"n_estimators": 200, "max_depth": 14, "min_samples_leaf": 5, "max_features": 0.5},
        "xgb": {"max_depth": 5, "learning_rate": 0.05, "n_estimators": 300},
        "lgbm": {"num_leaves": 31, "learning_rate": 0.05, "n_estimators": 300},
    }.get(family, {})


def build_model(family: str, params: dict[str, Any], seed: int, n_jobs: int):
    if family == "mean":
        return MeanBaseline()
    if family in ("ridge", "cycle_ridge"):
        return make_pipeline(StandardScaler(), Ridge(alpha=params.get("alpha", 1.0)))
    if family == "rf":
        return RandomForestRegressor(random_state=seed, n_jobs=n_jobs, **params)
    if family == "xgb":
        from xgboost import XGBRegressor

        return XGBRegressor(
            random_state=seed,
            n_jobs=n_jobs,
            tree_method="hist",
            early_stopping_rounds=50,
            eval_metric="rmse",
            **params,
        )
    if family == "lgbm":
        from lightgbm import LGBMRegressor

        return LGBMRegressor(
            random_state=seed, n_jobs=n_jobs, subsample_freq=1, verbose=-1, **params
        )
    raise ValueError(f"Unknown model family {family!r}; expected one of {TABULAR_FAMILIES}")


def fit_model(model, family: str, X, y, X_val=None, y_val=None):
    """Fit with early stopping where the family supports it."""
    if family == "xgb" and X_val is not None:
        model.fit(X, y, eval_set=[(X_val, y_val)], verbose=False)
    elif family == "lgbm" and X_val is not None:
        import lightgbm

        model.fit(
            X,
            y,
            eval_set=[(X_val, y_val)],
            callbacks=[lightgbm.early_stopping(50, verbose=False)],
        )
    else:
        if family == "xgb":
            model.set_params(early_stopping_rounds=None)
        model.fit(X, y)
    return model


def predict_rul(model, X) -> np.ndarray:
    """Predictions are clipped to be nonnegative (RUL >= 0 cycles)."""
    return np.clip(np.asarray(model.predict(X), dtype=float), 0.0, None)

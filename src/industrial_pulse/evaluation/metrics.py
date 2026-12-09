"""RUL regression metrics. All errors are in operating cycles."""

from __future__ import annotations

import math

import numpy as np


def _arrays(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    t = np.asarray(y_true, dtype=float).ravel()
    p = np.asarray(y_pred, dtype=float).ravel()
    if t.shape != p.shape:
        raise ValueError(f"Shape mismatch: {t.shape} vs {p.shape}")
    if t.size == 0:
        raise ValueError("Empty inputs")
    return t, p


def mae(y_true, y_pred) -> float:
    t, p = _arrays(y_true, y_pred)
    return float(np.mean(np.abs(p - t)))


def rmse(y_true, y_pred) -> float:
    t, p = _arrays(y_true, y_pred)
    return float(np.sqrt(np.mean((p - t) ** 2)))


def r2(y_true, y_pred) -> float:
    """Coefficient of determination; NaN (reported explicitly) when targets are constant."""
    t, p = _arrays(y_true, y_pred)
    ss_tot = float(np.sum((t - t.mean()) ** 2))
    if ss_tot == 0.0:
        return math.nan
    return 1.0 - float(np.sum((t - p) ** 2)) / ss_tot


def nasa_score_per_engine(y_true, y_pred) -> np.ndarray:
    """PHM08 asymmetric score: d = pred - truth; d<0: exp(-d/13)-1, else exp(d/10)-1."""
    t, p = _arrays(y_true, y_pred)
    d = p - t
    return np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)


def nasa_score(y_true, y_pred) -> float:
    return float(np.sum(nasa_score_per_engine(y_true, y_pred)))


def regression_report(y_true, y_pred) -> dict[str, float]:
    t, p = _arrays(y_true, y_pred)
    per = nasa_score_per_engine(t, p)
    return {
        "n": int(t.size),
        "mae": mae(t, p),
        "rmse": rmse(t, p),
        "r2": r2(t, p),
        "nasa_score": float(per.sum()),
        "nasa_score_per_engine": float(per.mean()),
    }


def engine_bootstrap_ci(
    errors_a, errors_b, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05
) -> dict[str, float]:
    """Paired engine bootstrap CI for mean(errors_a - errors_b) (one value per engine)."""
    a, b = _arrays(errors_a, errors_b)
    diff = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(n_boot, diff.size))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return {"mean_diff": float(diff.mean()), "ci_low": float(lo), "ci_high": float(hi)}

"""Proxy near-failure classification metrics, threshold calibration and alert evaluation.

Scores are generic anomaly scores (larger = more abnormal) unless a model explicitly outputs a
calibrated probability; they are never labelled as probabilities here. Average precision uses
scikit-learn's step-wise definition (no interpolation) as the PR-AUC convention.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def proxy_labels(rul, horizon: int = 30) -> np.ndarray:
    """Binary near-failure proxy: 1 when true RUL <= horizon."""
    return (np.asarray(rul) <= horizon).astype(int)


def threshold_metrics(y, pred) -> dict[str, float]:
    y = np.asarray(y).astype(int)
    pred = np.asarray(pred).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": specificity,
        "false_alarms_per_100_healthy": 100.0 * fp / (tn + fp) if tn + fp else 0.0,
    }


def ranking_metrics(y, score) -> dict[str, float]:
    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype=float)
    if y.min() == y.max():
        return {"auroc": float("nan"), "average_precision": float("nan")}
    return {
        "auroc": float(roc_auc_score(y, score)),
        "average_precision": float(average_precision_score(y, score)),
    }


def calibrate_threshold(y, score, max_fpr: float = 0.05) -> float:
    """Threshold maximising F1 subject to false-positive rate <= max_fpr (validation only)."""
    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype=float)
    cands = np.unique(np.quantile(score, np.linspace(0.5, 0.999, 300)))
    best_t, best_f1 = float(cands[-1]), -1.0
    neg = max(int((y == 0).sum()), 1)
    for t in cands:
        pred = score >= t
        fpr = float((pred & (y == 0)).sum()) / neg
        if fpr > max_fpr:
            continue
        f1 = threshold_metrics(y, pred)["f1"]
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t


def persistent_alerts(engine_keys, flags, k: int = 3) -> np.ndarray:
    """An alert is active once `flags` has been true for k consecutive cycles of an engine.

    Rows must be sorted by engine then cycle.
    """
    s = pd.Series(np.asarray(flags).astype(int))
    keys = pd.Series(np.asarray(engine_keys))
    run = s.groupby((s != s.shift()).cumsum().astype(str) + "|" + keys).cumsum()
    return ((run >= k) & (s == 1)).to_numpy()


def trajectory_metrics(
    frame: pd.DataFrame,
    flags,
    horizon: int = 30,
    lead_window: int = 60,
    k: int = 3,
) -> dict[str, float]:
    """Alert evaluation on complete run-to-failure engines (rows sorted by engine, cycle).

    - persistent false alarm: persistent alert at a cycle with RUL > lead_window
    - detection: a persistent alert at any cycle with RUL <= lead_window
    - lead time: RUL at the first such alert; missed event: engine with no detection
    """
    df = frame[["engine_key", "cycle", "rul"]].reset_index(drop=True).copy()
    df["alert"] = persistent_alerts(df["engine_key"], flags, k)
    leads, missed = [], 0
    for _, g in df.groupby("engine_key", sort=False):
        hits = g[(g["alert"]) & (g["rul"] <= lead_window)]
        if hits.empty:
            missed += 1
        else:
            leads.append(int(hits["rul"].iloc[0]))
    healthy = df["rul"] > lead_window
    n_eng = df["engine_key"].nunique()
    return {
        "engines": n_eng,
        "missed_events": missed,
        "detection_rate": (n_eng - missed) / n_eng if n_eng else float("nan"),
        "lead_time_mean": float(np.mean(leads)) if leads else float("nan"),
        "lead_time_median": float(np.median(leads)) if leads else float("nan"),
        "persistent_false_alarms_per_100_healthy": 100.0
        * float((df["alert"] & healthy).sum())
        / max(int(healthy.sum()), 1),
    }

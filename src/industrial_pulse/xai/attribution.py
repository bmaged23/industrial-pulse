"""Numerical attribution utilities (Task 3).

Attributions describe learned associations of a model, not causal physical effects. Shares are
attribution magnitudes, not failure probabilities.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from industrial_pulse.utils.runinfo import utc_now

SENSOR_RE = re.compile(r"^(sensor_\d{2}|setting_\d)")
EXPLANATION_FIELDS = (
    "engine_id",
    "cycle",
    "model_version",
    "output_space",
    "prediction",
    "baseline",
    "feature_id",
    "signed_attribution",
    "abs_share",
    "attribution_method",
    "background_version",
    "generated_at",
    "warnings",
)


def sensor_of(feature: str) -> str:
    m = SENSOR_RE.match(feature)
    return m.group(1) if m else feature


def relative_shares(phi: np.ndarray) -> tuple[np.ndarray, bool]:
    """|phi_i| / sum_j |phi_j|; returns zeros and an 'undefined' flag if the sum is zero."""
    a = np.abs(np.asarray(phi, float))
    total = a.sum(axis=-1, keepdims=True)
    undefined = bool(np.any(total == 0))
    with np.errstate(invalid="ignore", divide="ignore"):
        share = np.where(total > 0, a / np.where(total == 0, 1, total), 0.0)
    return share, undefined


def group_by_sensor(
    phi: np.ndarray, feature_names: list[str]
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Group engineered features by original sensor.

    Returns (signed_sum, abs_sum, sensor_names): signed sums keep additivity (baseline + sum of
    signed grouped values = prediction); abs_sum is the sum of absolute member contributions.
    """
    sensors = list(dict.fromkeys(sensor_of(f) for f in feature_names))
    idx = {s: [i for i, f in enumerate(feature_names) if sensor_of(f) == s] for s in sensors}
    phi = np.atleast_2d(phi)
    signed = np.stack([phi[:, idx[s]].sum(axis=1) for s in sensors], axis=1)
    absolute = np.stack([np.abs(phi[:, idx[s]]).sum(axis=1) for s in sensors], axis=1)
    return signed, absolute, sensors


def engine_balanced_importance(abs_values: np.ndarray, engines: np.ndarray) -> np.ndarray:
    """Global importance = mean over engines of the per-engine mean |phi| (engine-balanced)."""
    df = pd.DataFrame(abs_values)
    df["_e"] = engines
    return df.groupby("_e").mean().mean(axis=0).to_numpy()


def tree_shap(model, background: np.ndarray, X: np.ndarray, output: str = "raw") -> dict[str, Any]:
    """TreeSHAP with an interventional training background.

    For regressors the output space is the prediction in cycles. For binary classifiers 'raw'
    explains log-odds; 'probability' uses model_output='probability' (interventional).
    """
    import shap

    explainer = shap.TreeExplainer(
        model,
        data=background,
        feature_perturbation="interventional",
        model_output=output,
    )
    values = explainer.shap_values(X, check_additivity=False)
    if isinstance(values, list):
        values = values[-1]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[..., -1]
    base = np.asarray(explainer.expected_value, dtype=float).ravel()[-1]
    return {"values": values, "base": float(base)}


def additivity_error(base: float, values: np.ndarray, model_output: np.ndarray) -> float:
    """Max |baseline + sum(phi) - f(x)| over rows."""
    return float(np.max(np.abs(base + values.sum(axis=1) - np.asarray(model_output, float))))


def explanation_records(
    *,
    engine_id: str,
    cycle: int,
    model_version: str,
    output_space: str,
    prediction: float,
    baseline: float,
    feature_ids: list[str],
    phi: np.ndarray,
    method: str,
    background_version: str,
    warnings: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Structured, deterministic-schema explanation rows (one per feature/sensor)."""
    share, undefined = relative_shares(phi)
    warn = list(warnings or [])
    if undefined:
        warn.append("abs_share undefined: all attributions are zero")
    now = utc_now()
    order = np.argsort(-np.abs(phi), kind="stable")
    return [
        {
            "engine_id": engine_id,
            "cycle": int(cycle),
            "model_version": model_version,
            "output_space": output_space,
            "prediction": float(prediction),
            "baseline": float(baseline),
            "feature_id": feature_ids[i],
            "signed_attribution": float(phi[i]),
            "abs_share": float(share[i]),
            "attribution_method": method,
            "background_version": background_version,
            "generated_at": now,
            "warnings": "; ".join(warn),
        }
        for i in order
    ]


def template_text(records: list[dict[str, Any]], top: int = 3, unit: str = "cycles") -> str:
    """Deterministic maintenance-style summary built only from structured values."""
    if not records:
        return "No explanation available."
    r0 = records[0]
    parts = [
        f"Engine {r0['engine_id']} at cycle {r0['cycle']}: model {r0['model_version']} "
        f"predicts {r0['prediction']:.1f} {unit} ({r0['output_space']}); "
        f"baseline {r0['baseline']:.1f}."
    ]
    for r in records[:top]:
        direction = "lowers" if r["signed_attribution"] < 0 else "raises"
        parts.append(
            f"{r['feature_id']} {direction} the output by {abs(r['signed_attribution']):.1f} "
            f"({100 * r['abs_share']:.1f}% of attribution magnitude)."
        )
    parts.append(
        "These are learned model associations on simulated data, not a physical diagnosis "
        "or a maintenance instruction."
    )
    return " ".join(parts)


def donor_permutation(
    frame: pd.DataFrame,
    columns: list[str],
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Whole-trajectory permutation: each engine receives the `columns` of another engine.

    Rows are matched by cycle; when the donor trajectory is shorter its last row is reused.
    This keeps temporal structure inside each permuted group.
    """
    engines = frame["engine_key"].unique()
    donors = dict(zip(engines, rng.permutation(engines), strict=True))
    out = frame.copy()
    by_engine = {e: g.set_index("cycle")[columns] for e, g in frame.groupby("engine_key")}
    for e, g in frame.groupby("engine_key"):
        donor = by_engine[donors[e]]
        cyc = np.minimum(g["cycle"].to_numpy(), donor.index.max())
        cyc = np.maximum(cyc, donor.index.min())
        out.loc[g.index, columns] = donor.reindex(cyc, method="nearest").to_numpy()
    return out

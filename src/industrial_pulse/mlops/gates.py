"""Promotion gates for a retrained candidate (all thresholds configurable and frozen up front).

Defaults are the specification's proposed values; they are not tuned on policy-evaluation data.
The decision uses the validation (gate) cohorts only - never the reserved evaluation cohorts and
never the official test set. Every decision is logged with the values behind it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class GateConfig:
    min_new_improvement: float = 0.02  # relative RMSE gain on the new-domain gate cohort
    max_old_degradation: float = 0.05  # relative RMSE loss allowed on the old-domain gate cohort
    max_nasa_regression: float = 0.10  # relative per-engine NASA score increase allowed (each)
    max_recall_drop: float = 0.02  # absolute anomaly recall drop allowed (each domain)
    max_latency_ratio: float = 1.5  # candidate median latency vs champion, measured back to back
    max_latency_ms: float = 1000.0  # absolute p95 ceiling (sanity bound; the ratio is the budget)
    max_model_mb: float = 100.0  # serialized release size budget
    max_train_seconds: float = 900.0  # wall-clock training budget

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> GateConfig:
        return cls(**(d or {}))

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def relative_change(new: float, old: float) -> float:
    """(new - old) / old with an explicit guard for a zero/NaN baseline."""
    if not np.isfinite(new) or not np.isfinite(old) or old == 0:
        return float("nan")
    return (new - old) / old


def evaluate_gates(
    champion: dict[str, dict[str, float]],
    candidate: dict[str, dict[str, float]],
    resources: dict[str, float],
    cfg: GateConfig,
    smoke_ok: bool,
) -> dict[str, Any]:
    """Compare candidate with champion on the gate cohorts.

    `champion`/`candidate` map "old"/"new" to dicts with rmse, nasa_score_per_engine and
    recall. `resources` carries the candidate's latency_p95_ms / latency_median_ms, the
    champion's latency measured at the same moment (champion_latency_median_ms), model_mb and
    train_seconds. The latency budget is relative on purpose: absolute milliseconds vary with
    the machine's load, the ratio between two releases measured back to back does not.
    A gate whose inputs are not finite FAILS (never passes by accident).
    """
    new_gain = -relative_change(candidate["new"]["rmse"], champion["new"]["rmse"])
    old_loss = relative_change(candidate["old"]["rmse"], champion["old"]["rmse"])
    nasa = {
        d: relative_change(
            candidate[d]["nasa_score_per_engine"], champion[d]["nasa_score_per_engine"]
        )
        for d in ("old", "new")
    }
    recall_drop = {d: champion[d]["recall"] - candidate[d]["recall"] for d in ("old", "new")}

    def ok(value: float, limit: float, kind: str) -> bool:
        if not np.isfinite(value):
            return False
        return value >= limit if kind == "min" else value <= limit

    gates = {
        "schema_and_smoke": bool(smoke_ok),
        "new_domain_rmse_gain": ok(new_gain, cfg.min_new_improvement, "min"),
        "old_domain_rmse_loss": ok(old_loss, cfg.max_old_degradation, "max"),
        "nasa_old": ok(nasa["old"], cfg.max_nasa_regression, "max"),
        "nasa_new": ok(nasa["new"], cfg.max_nasa_regression, "max"),
        "recall_old": ok(recall_drop["old"], cfg.max_recall_drop, "max"),
        "recall_new": ok(recall_drop["new"], cfg.max_recall_drop, "max"),
        "latency": ok(resources["latency_p95_ms"], cfg.max_latency_ms, "max")
        and ok(
            relative_change(
                resources["latency_median_ms"], resources["champion_latency_median_ms"]
            ),
            cfg.max_latency_ratio - 1.0,
            "max",
        ),
        "model_size": ok(resources["model_mb"], cfg.max_model_mb, "max"),
        "train_budget": ok(resources["train_seconds"], cfg.max_train_seconds, "max"),
    }
    failed = [k for k, v in gates.items() if not v]
    return {
        "promote": not failed,
        "failed_gates": failed,
        "gates": gates,
        "values": {
            "new_domain_rmse_gain": new_gain,
            "old_domain_rmse_loss": old_loss,
            "nasa_rel_change_old": nasa["old"],
            "nasa_rel_change_new": nasa["new"],
            "recall_drop_old": recall_drop["old"],
            "recall_drop_new": recall_drop["new"],
            **{f"resource_{k}": v for k, v in resources.items()},
        },
        "thresholds": cfg.to_dict(),
    }

"""Data-drift monitoring with explicit statistics (PSI, KS, Wasserstein) and a frozen trigger.

Reference distributions come from training rows only. PSI uses reference-quantile bins with an
epsilon for empty bins. KS p-values are reported with Benjamini-Hochberg adjustment but rows
within an engine are correlated, so p-values are descriptive only; the trigger uses PSI on a
share of features over consecutive eligible batches, which is a heuristic to be tuned on a
development stream - not a universal rule. Data drift says nothing about concept drift.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from industrial_pulse.data.cmapss import SENSOR_COLS, SETTING_COLS

EPS = 1e-4


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population stability index over reference-quantile bins (epsilon for empty bins)."""
    reference = np.asarray(reference, float)
    current = np.asarray(current, float)
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # (near-)constant reference: fall back to a two-bin split at the value
        edges = np.array([-np.inf, edges[0], np.inf])
    else:
        edges[0], edges[-1] = -np.inf, np.inf
    ref_p = np.histogram(reference, edges)[0] / len(reference)
    cur_p = np.histogram(current, edges)[0] / len(current)
    ref_p, cur_p = np.clip(ref_p, EPS, None), np.clip(cur_p, EPS, None)
    return float(np.sum((cur_p - ref_p) * np.log(cur_p / ref_p)))


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(adj, 0, 1)
    return out


@dataclass
class DriftConfig:
    psi_threshold: float = 0.2
    feature_share: float = 0.2
    consecutive: int = 2
    min_rows: int = 300
    min_engines: int = 5
    bins: int = 10
    envelope_quantile: float = 0.995  # settings distance beyond this = outside reference envelope

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> DriftConfig:
        return cls(**(d or {}))


@dataclass
class DriftMonitor:
    config: DriftConfig = field(default_factory=DriftConfig)
    features_: list[str] = field(default_factory=list)
    reference_: pd.DataFrame | None = None
    ranges_: dict[str, tuple[float, float]] = field(default_factory=dict)
    settings_center_: np.ndarray | None = None
    settings_scale_: np.ndarray | None = None
    envelope_radius_: float = 0.0
    streak_: int = 0

    def fit(self, reference: pd.DataFrame) -> DriftMonitor:
        """Reference = raw training rows. Monitors non-constant sensors and settings."""
        cols = [c for c in SENSOR_COLS + SETTING_COLS if reference[c].std(ddof=0) > 1e-8]
        self.features_ = cols
        self.reference_ = reference[cols].astype(float).reset_index(drop=True)
        self.ranges_ = {c: (float(reference[c].min()), float(reference[c].max())) for c in cols}
        s = reference[SETTING_COLS].to_numpy(float)
        self.settings_center_ = np.median(s, axis=0)
        self.settings_scale_ = s.std(axis=0) + 1e-3
        dist = np.linalg.norm((s - self.settings_center_) / self.settings_scale_, axis=1)
        self.envelope_radius_ = float(np.quantile(dist, self.config.envelope_quantile))
        self.streak_ = 0
        return self

    def evaluate(self, batch: pd.DataFrame) -> dict[str, Any]:
        """Statistics for one batch; updates the consecutive-trigger state when eligible."""
        cfg = self.config
        n_rows, n_eng = len(batch), int(batch["engine_key"].nunique()) if len(batch) else 0
        eligible = n_rows >= cfg.min_rows and n_eng >= cfg.min_engines
        out: dict[str, Any] = {"n_rows": n_rows, "n_engines": n_eng, "eligible": eligible}
        if not eligible:
            out.update({"drift_share": None, "triggered": False, "streak": self.streak_})
            return out
        if self.reference_ is None:
            raise RuntimeError("DriftMonitor.evaluate called before fit")
        per = []
        for c in self.features_:
            cur = batch[c].astype(float).to_numpy()
            missing = float(np.mean(~np.isfinite(cur)))
            cur = cur[np.isfinite(cur)]
            ref = self.reference_[c].to_numpy()
            lo, hi = self.ranges_[c]
            ks = stats.ks_2samp(ref, cur)
            per.append(
                {
                    "feature": c,
                    "psi": psi(ref, cur, cfg.bins),
                    "ks_stat": float(ks.statistic),
                    "ks_p": float(ks.pvalue),
                    "wasserstein_in_ref_sd": float(
                        stats.wasserstein_distance(ref, cur) / (ref.std() + 1e-12)
                    ),
                    "missing_rate": missing,
                    "range_violation_rate": float(np.mean((cur < lo) | (cur > hi))),
                }
            )
        table = pd.DataFrame(per)
        table["ks_p_bh"] = benjamini_hochberg(table["ks_p"].to_numpy())
        drifted = table["psi"] > cfg.psi_threshold
        share = float(drifted.mean())
        s = batch[SETTING_COLS].to_numpy(float)
        dist = np.linalg.norm((s - self.settings_center_) / self.settings_scale_, axis=1)
        out_env = float(np.mean(dist > self.envelope_radius_))
        self.streak_ = self.streak_ + 1 if share >= cfg.feature_share else 0
        triggered = self.streak_ >= cfg.consecutive
        out.update(
            {
                "drift_share": share,
                "drifted_features": table.loc[drifted, "feature"].tolist(),
                "max_psi": float(table["psi"].max()),
                "outside_operating_envelope": out_env,
                "streak": self.streak_,
                "triggered": triggered,
                "table": table,
            }
        )
        return out

    def reset(self) -> None:
        self.streak_ = 0

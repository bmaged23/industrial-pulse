"""Shared, causal feature pipeline used both offline (training) and online (streaming).

Every statistic is fitted on allowed training engines only. Rolling features use past-only
windows ending at cycle t. Warm-up policy: windows shorter than requested at the start of an
engine's history use the cycles available so far (`min_periods=1`); a standard deviation or
slope over a single cycle is 0. The `history_len` column records how many cycles were seen.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from industrial_pulse.data.cmapss import SENSOR_COLS, SETTING_COLS
from industrial_pulse.utils.runinfo import file_hash, json_hash

STATS = ("mean", "std", "min", "max", "slope", "delta")


@dataclass
class FeatureConfig:
    normalization: str = "global"  # "global" | "regime" | "none"
    n_regimes: int = 6
    min_regime_rows: int = 50
    variance_threshold: float = 1e-6
    windows: tuple[int, ...] = (5, 10, 20, 30)
    stats: tuple[str, ...] = STATS
    include_current: bool = True
    include_rolling: bool = True
    include_settings: bool = True
    include_cycle: bool = False  # separate ablation only
    sensors: tuple[str, ...] | None = None  # restrict to a sensor subset (Task 3 selection)
    seed: int = 42

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> FeatureConfig:
        d = dict(d or {})
        for key in ("windows", "stats", "sensors"):
            if d.get(key) is not None:
                d[key] = tuple(d[key])
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"Unknown feature config keys: {sorted(unknown)}")
        cfg = cls(**d)
        if cfg.normalization not in ("global", "regime", "none"):
            raise ValueError(f"normalization must be global|regime|none, got {cfg.normalization}")
        bad = set(cfg.stats) - set(STATS)
        if bad:
            raise ValueError(f"Unknown rolling stats {sorted(bad)}")
        return cfg

    def to_dict(self) -> dict[str, Any]:
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.__dict__.items()}


@dataclass
class FeaturePipeline:
    config: FeatureConfig = field(default_factory=FeatureConfig)
    sensors_: list[str] = field(default_factory=list)
    dropped_sensors_: list[str] = field(default_factory=list)
    global_mean_: pd.Series | None = None
    global_std_: pd.Series | None = None
    settings_mean_: np.ndarray | None = None
    settings_std_: np.ndarray | None = None
    kmeans_: KMeans | None = None
    regime_stats_: dict[int, tuple[pd.Series, pd.Series]] = field(default_factory=dict)
    regime_diagnostics_: dict[str, Any] = field(default_factory=dict)
    feature_names_: list[str] = field(default_factory=list)
    fitted_engines_hash_: str = ""

    # ------------------------------------------------------------------ fitting
    def fit(self, train_df: pd.DataFrame) -> FeaturePipeline:
        if (train_df["partition"] == "test").any():
            raise AssertionError("FeaturePipeline.fit received official test rows")
        cfg = self.config
        candidates = list(cfg.sensors) if cfg.sensors else list(SENSOR_COLS)
        raw = train_df[candidates].astype(float)
        self.global_mean_ = raw.mean()
        self.global_std_ = raw.std(ddof=0)

        if cfg.normalization == "regime":
            self._fit_regimes(train_df, candidates)
            normed = self._normalize(train_df, candidates)
            spread = normed[candidates].std(ddof=0)
        else:
            spread = self.global_std_
        # Near-constant sensors are dropped based on the training split only.
        self.dropped_sensors_ = [s for s in candidates if not spread[s] > cfg.variance_threshold]
        self.sensors_ = [s for s in candidates if s not in self.dropped_sensors_]
        self.fitted_engines_hash_ = json_hash(sorted(train_df["engine_key"].unique()))
        self.feature_names_ = self._feature_names()
        return self

    def _fit_regimes(self, df: pd.DataFrame, sensors: list[str]) -> None:
        cfg = self.config
        settings = df[SETTING_COLS].to_numpy(float)
        self.settings_mean_ = settings.mean(axis=0)
        self.settings_std_ = settings.std(axis=0) + 1e-12
        z = (settings - self.settings_mean_) / self.settings_std_
        km = KMeans(n_clusters=cfg.n_regimes, n_init=10, random_state=cfg.seed)
        labels = km.fit_predict(z)
        self.kmeans_ = km
        counts = np.bincount(labels, minlength=cfg.n_regimes)
        self.regime_stats_ = {}
        for r in range(cfg.n_regimes):
            if counts[r] >= cfg.min_regime_rows:
                rows = df.loc[labels == r, sensors].astype(float)
                self.regime_stats_[r] = (rows.mean(), rows.std(ddof=0))
        dist = km.transform(z).min(axis=1)
        self.regime_diagnostics_ = {
            "n_regimes": cfg.n_regimes,
            "inertia": float(km.inertia_),
            "rows_per_regime": counts.tolist(),
            "supported_regimes": sorted(self.regime_stats_),
            "distance_p95": float(np.percentile(dist, 95)),
            "distance_p99": float(np.percentile(dist, 99)),
        }

    # ------------------------------------------------------------------ transforms
    def regimes(self, df: pd.DataFrame) -> np.ndarray:
        if self.kmeans_ is None:
            return np.zeros(len(df), dtype=int)
        z = (df[SETTING_COLS].to_numpy(float) - self.settings_mean_) / self.settings_std_
        return self.kmeans_.predict(z)

    def _normalize(self, df: pd.DataFrame, sensors: list[str]) -> pd.DataFrame:
        cfg = self.config
        out = df.copy()
        vals = df[sensors].astype(float)
        if cfg.normalization == "none":
            out[sensors] = vals
            return out
        gm, gs = self.global_mean_[sensors], self.global_std_[sensors].replace(0, 1.0)
        normed = (vals - gm) / gs
        if cfg.normalization == "regime":
            reg = self.regimes(df)
            for r, (m, s) in self.regime_stats_.items():
                sel = reg == r
                if sel.any():
                    s = s[sensors].where(s[sensors] > 0, 1.0)
                    normed.loc[sel] = (vals.loc[sel] - m[sensors]) / s
            # Unsupported regimes keep the global fallback scaling.
        out[sensors] = normed
        return out

    def normalize(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return df with kept sensors normalized (used for sequence models)."""
        self._check_fitted()
        return self._normalize(df, self.sensors_)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute tabular features for every row; requires rows sorted by engine/cycle."""
        self._check_fitted()
        cfg = self.config
        df = df.sort_values(["engine_key", "cycle"], kind="stable")
        normed = self._normalize(df, self.sensors_)
        blocks: list[pd.DataFrame] = []
        if cfg.include_current:
            blocks.append(normed[self.sensors_].add_suffix("__cur"))
        if cfg.include_rolling:
            blocks.append(_rolling_features(normed, self.sensors_, cfg.windows, cfg.stats))
        if cfg.include_settings:
            blocks.append(df[SETTING_COLS].astype(float))
        if cfg.include_cycle:
            blocks.append(df[["cycle"]].astype(float))
        feats = pd.concat(blocks, axis=1)
        feats = feats[self.feature_names_]
        meta = df[[c for c in ("engine_key", "subset", "partition", "cycle", "rul") if c in df]]
        hist = df.groupby("engine_key").cumcount() + 1
        out = pd.concat([meta, hist.rename("history_len"), feats], axis=1)
        return out.reset_index(drop=True)

    def _feature_names(self) -> list[str]:
        cfg = self.config
        names: list[str] = []
        if cfg.include_current:
            names += [f"{s}__cur" for s in self.sensors_]
        if cfg.include_rolling:
            for w in cfg.windows:
                for stat in cfg.stats:
                    names += [f"{s}__{stat}{w}" for s in self.sensors_]
        if cfg.include_settings:
            names += list(SETTING_COLS)
        if cfg.include_cycle:
            names.append("cycle")
        return names

    def _check_fitted(self) -> None:
        if not self.feature_names_:
            raise RuntimeError("FeaturePipeline is not fitted")

    # ------------------------------------------------------------------ schema / io
    def schema(self) -> dict[str, Any]:
        body = {
            "config": self.config.to_dict(),
            "sensors": self.sensors_,
            "dropped_sensors": self.dropped_sensors_,
            "feature_names": self.feature_names_,
            "warmup_policy": "min_periods=1; std/slope of a single cycle = 0",
        }
        body["schema_hash"] = json_hash(body)[:16]
        return body

    def save(self, path: Path) -> str:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            pickle.dump(self, fh)
        return file_hash(path)

    @staticmethod
    def load(path: Path, expected_sha256: str | None = None) -> FeaturePipeline:
        path = Path(path)
        if expected_sha256 is not None and file_hash(path) != expected_sha256:
            raise ValueError(f"Checksum mismatch for {path}; refusing to load untrusted artifact")
        with path.open("rb") as fh:
            obj = pickle.load(fh)  # noqa: S301 - only checksum-verified local artifacts
        if not isinstance(obj, FeaturePipeline):
            raise TypeError(f"{path} does not contain a FeaturePipeline")
        return obj


def _rolling_features(
    normed: pd.DataFrame, sensors: list[str], windows: tuple[int, ...], stats: tuple[str, ...]
) -> pd.DataFrame:
    """Past-only rolling statistics per engine (no centered windows, no future rows)."""
    out_parts: list[pd.DataFrame] = []
    t = normed["cycle"].astype(float)
    g = normed.groupby("engine_key", sort=False)
    for w in windows:
        cols: dict[str, pd.DataFrame] = {}
        roll = g[sensors].rolling(w, min_periods=1)
        if "mean" in stats or "slope" in stats:
            mean = roll.mean().reset_index(level=0, drop=True)
        if "mean" in stats:
            cols["mean"] = mean
        if "std" in stats:
            cols["std"] = roll.std(ddof=0).reset_index(level=0, drop=True).fillna(0.0)
        if "min" in stats:
            cols["min"] = roll.min().reset_index(level=0, drop=True)
        if "max" in stats:
            cols["max"] = roll.max().reset_index(level=0, drop=True)
        if "slope" in stats:
            tdf = pd.DataFrame({"engine_key": normed["engine_key"], "t": t})
            tg = tdf.groupby("engine_key", sort=False)["t"].rolling(w, min_periods=1)
            t_mean = tg.mean().reset_index(level=0, drop=True)
            t_var = tg.var(ddof=0).reset_index(level=0, drop=True)
            xt = normed[sensors].mul(t, axis=0)
            xt["engine_key"] = normed["engine_key"]
            xt_mean = (
                xt.groupby("engine_key", sort=False)[sensors]
                .rolling(w, min_periods=1)
                .mean()
                .reset_index(level=0, drop=True)
            )
            cov = xt_mean.sub(mean.mul(t_mean, axis=0))
            denom = t_var.where(t_var > 0)
            cols["slope"] = cov.div(denom, axis=0).fillna(0.0)
        if "delta" in stats:
            first = g[sensors].transform("first")
            # delta_w = x_t - x_{t-w}; during warm-up the first observed value is the lag.
            lagged = g[sensors].shift(w)
            lagged = lagged.fillna(first)
            cols["delta"] = normed[sensors] - lagged
        for stat in stats:
            frame = cols[stat].loc[normed.index]
            out_parts.append(frame.add_suffix(f"__{stat}{w}"))
    # Rolling mean/variance/slope are computed with running sums, so their last ~1e-13 depends on
    # how much history precedes the window. Tree splits sit exactly on such values (e.g. the slope
    # of a flat sensor is 0 vs +-1e-14), which made the online path (truncated history) disagree
    # with the offline path. Rounding at 1e-12, far below any signal, makes both paths identical.
    return pd.concat(out_parts, axis=1).round(12) + 0.0  # "+ 0.0" turns -0.0 into 0.0


def cap_target(y: np.ndarray, cap: float | None) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    return y if cap is None else np.minimum(y, cap)


def make_windows(
    normed: pd.DataFrame,
    channels: list[str],
    window: int,
    endpoints: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Past-only windows ending at each endpoint; left-padded with zeros plus a validity mask.

    Returns X (N, W, C) float32, mask (N, W) bool (True = real observation) and the endpoint
    metadata rows. `endpoints` defaults to every row of `normed`.
    """
    normed = normed.sort_values(["engine_key", "cycle"], kind="stable").reset_index(drop=True)
    if endpoints is None:
        endpoints = normed
    values = normed[channels].to_numpy(np.float32)
    starts = normed.groupby("engine_key", sort=False).indices
    pos = {}
    for key, idx in starts.items():
        cycles = normed["cycle"].to_numpy()[idx]
        pos[key] = (idx, dict(zip(cycles.tolist(), range(len(idx)), strict=True)))
    n = len(endpoints)
    X = np.zeros((n, window, len(channels)), dtype=np.float32)
    mask = np.zeros((n, window), dtype=bool)
    for i, (key, cyc) in enumerate(zip(endpoints["engine_key"], endpoints["cycle"], strict=True)):
        idx, lookup = pos[key]
        j = lookup[int(cyc)]
        lo = max(0, j - window + 1)
        seg = values[idx[lo : j + 1]]
        X[i, window - len(seg) :] = seg
        mask[i, window - len(seg) :] = True
    return X, mask, endpoints.reset_index(drop=True)

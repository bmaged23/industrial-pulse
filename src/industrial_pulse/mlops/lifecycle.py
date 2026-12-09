"""Release evaluation, smoke tests, canary replay and atomic promotion with rollback."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from industrial_pulse.evaluation.classification import (
    proxy_labels,
    ranking_metrics,
    threshold_metrics,
    trajectory_metrics,
)
from industrial_pulse.evaluation.metrics import regression_report
from industrial_pulse.registry.bundle import (
    BundleError,
    ModelBundle,
    current_release,
    rollback,
    set_current,
)


def cohort_metrics(
    bundle: ModelBundle,
    frame: pd.DataFrame,
    endpoints: pd.DataFrame,
    horizon: int = 30,
    lead_window: int = 60,
    persistence: int = 3,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Metrics of one release on a labelled cohort of complete trajectories.

    RUL metrics use the fixed `endpoints` (raw labels, cycles); anomaly metrics use every row
    with the proxy label RUL <= horizon at the release's own warning threshold. Returns the
    scalar metrics and the per-endpoint predictions (for paired engine bootstrap).
    """
    pred = bundle.predict_frame(frame)
    rows = (
        frame[["engine_key", "cycle", "rul"]]
        .merge(
            pred[["engine_key", "cycle", "rul_pred", "anomaly_score"]],
            on=["engine_key", "cycle"],
            validate="one_to_one",
        )
        .sort_values(["engine_key", "cycle"])
        .reset_index(drop=True)
    )
    ep = rows.merge(endpoints, on=["engine_key", "cycle"], validate="one_to_one")
    out: dict[str, float] = {
        **regression_report(ep["rul"], ep["rul_pred"]),
        "n_engines": int(rows["engine_key"].nunique()),
    }
    y = proxy_labels(rows["rul"], horizon)
    thr = float(bundle.manifest["anomaly"]["thresholds"]["warning"])
    flags = rows["anomaly_score"].to_numpy() >= thr
    out.update(ranking_metrics(y, rows["anomaly_score"]))
    out.update(threshold_metrics(y, flags))
    out.update(
        trajectory_metrics(
            rows[["engine_key", "cycle", "rul"]], flags, horizon, lead_window, persistence
        )
    )
    return out, ep[["engine_key", "cycle", "rul", "rul_pred"]]


def bootstrap_rmse_gain(
    a: pd.DataFrame, b: pd.DataFrame, n_boot: int = 1000, seed: int = 0
) -> dict[str, float]:
    """Paired engine bootstrap of the relative RMSE gain of model b over model a.

    gain = 1 - RMSE_b / RMSE_a on identical endpoints (positive = b is better). Engines are the
    resampling unit because endpoints within an engine are correlated.
    """

    def per_engine(df: pd.DataFrame) -> pd.DataFrame:
        err2 = (df["rul_pred"] - df["rul"]) ** 2
        return err2.groupby(df["engine_key"]).agg(sse="sum", n="count")

    pa, pb = per_engine(a), per_engine(b)
    if not pa.index.equals(pb.index):
        raise ValueError("Models must be compared on identical engines")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(pa), size=(n_boot, len(pa)))
    n = pa["n"].to_numpy()[idx].sum(axis=1)
    rmse_a = np.sqrt(pa["sse"].to_numpy()[idx].sum(axis=1) / n)
    rmse_b = np.sqrt(pb["sse"].to_numpy()[idx].sum(axis=1) / n)
    gain = 1.0 - rmse_b / rmse_a
    point = 1.0 - np.sqrt(pb["sse"].sum() / pb["n"].sum()) / np.sqrt(
        pa["sse"].sum() / pa["n"].sum()
    )
    lo, hi = np.quantile(gain, [0.025, 0.975])
    return {"gain": float(point), "ci_low": float(lo), "ci_high": float(hi)}


def smoke_test(
    bundle: ModelBundle, frame: pd.DataFrame, n_engines: int = 3, steps: int = 4, tol: float = 1e-5
) -> dict[str, Any]:
    """Online/offline parity smoke test; never raises (a failure is a result, not a crash).

    The last `steps` cycles of `n_engines` engines are replayed event by event through
    `predict_history` (the serving path) and compared with the offline batch path.
    """
    try:
        min_hist = int(bundle.manifest.get("min_history", 1))
        timings, max_diff, checked = [], 0.0, 0
        for key in sorted(frame["engine_key"].unique())[:n_engines]:
            eng = frame[frame["engine_key"] == key].sort_values("cycle").reset_index(drop=True)
            offline = bundle.predict_frame(eng).set_index("cycle")
            for t in range(max(min_hist, len(eng) - steps), len(eng)):
                hist = eng.iloc[: t + 1]
                t0 = time.perf_counter()
                online = bundle.predict_history(hist, total_history=t + 1)
                timings.append((time.perf_counter() - t0) * 1000.0)
                cycle = int(hist["cycle"].iloc[-1])
                if online["status"] != "ok":
                    raise BundleError(f"{key}@{cycle}: unexpected status {online['status']}")
                for name in ("rul_pred", "anomaly_score"):
                    value = online[name]
                    if value is None or not np.isfinite(value):
                        raise BundleError(f"{key}@{cycle}: non-finite {name}")
                    max_diff = max(max_diff, abs(value - float(offline.loc[cycle, name])))
                checked += 1
        if checked == 0:
            raise BundleError("smoke test replayed no events")
        ok = max_diff <= tol
        return {
            "ok": bool(ok),
            "max_abs_diff": float(max_diff),
            "events": checked,
            "latency_p95_ms": float(np.percentile(timings, 95)),
            "latency_median_ms": float(np.median(timings)),
            "error": None if ok else f"online/offline mismatch {max_diff:.3g} > {tol}",
        }
    except Exception as exc:  # a failing candidate must be rejected, not crash the pipeline
        return {
            "ok": False,
            "max_abs_diff": float("nan"),
            "events": 0,
            "latency_p95_ms": float("nan"),
            "latency_median_ms": float("nan"),
            "error": f"{type(exc).__name__}: {exc}",
        }


def release_size_mb(directory: Path) -> float:
    return sum(p.stat().st_size for p in Path(directory).iterdir() if p.is_file()) / 1e6


def promote_release(
    releases_dir: Path,
    release_id: str,
    canary_frame: pd.DataFrame,
    detail: dict[str, Any] | None = None,
    before_health_check: Callable[[Path], None] | None = None,
) -> dict[str, Any]:
    """Switch CURRENT atomically, health-check the live release and roll back on any error.

    The health check re-loads the live release from disk (integrity + schema validation) and
    replays canary engines event by event against the offline path. `before_health_check` is a
    fault-injection hook used by tests.
    """
    releases_dir = Path(releases_dir)
    previous = current_release(releases_dir)
    set_current(releases_dir, release_id, "promote", detail)
    try:
        if before_health_check is not None:
            before_health_check(releases_dir / release_id)
        live = current_release(releases_dir)
        bundle = ModelBundle.load(releases_dir / str(live))
        health = smoke_test(bundle, canary_frame)
        if not health["ok"]:
            raise BundleError(f"canary replay failed: {health['error']}")
        return {"promoted": True, "rolled_back": False, "health": health, "previous": previous}
    except Exception as exc:
        if previous is not None:
            rollback(releases_dir, f"health check failed: {type(exc).__name__}: {exc}")
        return {
            "promoted": False,
            "rolled_back": previous is not None,
            "error": f"{type(exc).__name__}: {exc}",
            "previous": previous,
        }

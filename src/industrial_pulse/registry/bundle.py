"""Paired RUL + anomaly model bundle described by ONE atomic release manifest.

Layout: <releases_dir>/<release_id>/{manifest.json, *.pkl, rul_model.pt}; <releases_dir>/CURRENT
holds the active release id and <releases_dir>/HISTORY.json the promotion history used for
rollback. Every artifact is SHA-256 verified before it is loaded; only local trusted artifacts.

The RUL model takes one of two inputs (manifest `rul.input`):
- `features` (default): a tree model on the rolling-window feature row of the last cycle;
- `window`: a sequence model (Transformer/LSTM, `registry.sequence.SequenceRUL`) on the last
  `rul.window` cycles of normalised sensors.
"""

from __future__ import annotations

import json
import pickle
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from industrial_pulse.data.cmapss import SENSOR_COLS, SETTING_COLS
from industrial_pulse.features.pipeline import FeaturePipeline
from industrial_pulse.utils.runinfo import file_hash, utc_now, write_json

# LightGBM >= 4.6 reports `feature_names_in_` even when fitted on a plain array, so scikit-learn
# warns on every array prediction although the columns are aligned (the pipeline orders them).
warnings.filterwarnings(
    "ignore", message="X does not have valid feature names", category=UserWarning
)


class BundleError(RuntimeError):
    pass


def _serve_single_threaded(model: Any) -> None:
    """Serving predicts one row per event, so a thread pool only adds start-up and spin cost,
    and spinning threads steal CPU from the other process sharing the container. Training-time
    settings such as LightGBM `n_jobs=4` are therefore reset to 1 thread for serving."""
    get = getattr(model, "get_params", None)
    if get is None:
        return
    params = get()
    for name in ("n_jobs", "nthread", "num_threads"):
        if params.get(name) not in (None, 1):
            model.set_params(**{name: 1})


def _verified_pickle(path: Path, sha: str):
    if file_hash(path) != sha:
        raise BundleError(f"Checksum mismatch for {path}; refusing to load")
    with path.open("rb") as fh:
        return pickle.load(fh)  # noqa: S301 - checksum verified local artifact


@dataclass
class ModelBundle:
    manifest: dict[str, Any]
    rul_pipe: FeaturePipeline
    rul_model: Any
    anom_pipe: FeaturePipeline
    anom_scaler: Any
    anom_model: Any
    directory: Path

    @property
    def release_id(self) -> str:
        return self.manifest["release_id"]

    @property
    def rul_input(self) -> str:
        return str(self.manifest["rul"].get("input", "features"))

    @property
    def history_needed(self) -> int:
        """Cycles of raw history needed to reproduce offline features exactly."""
        anom_w = max(self.anom_pipe.config.windows, default=1)
        if self.rul_input == "window":  # the RUL pipeline only normalises; no rolling features
            return max(anom_w + 1, int(self.manifest["rul"]["window"]))
        return max(max(self.rul_pipe.config.windows, default=1), anom_w) + 1

    @classmethod
    def load(cls, directory: Path) -> ModelBundle:
        directory = Path(directory)
        mpath = directory / "manifest.json"
        if not mpath.is_file():
            raise BundleError(f"No manifest.json in {directory}")
        m = json.loads(mpath.read_text())
        art = m["artifacts"]
        rul_pipe = _verified_pickle(
            directory / art["rul_pipeline"]["file"], art["rul_pipeline"]["sha256"]
        )
        if m["rul"].get("input", "features") == "window":
            from industrial_pulse.registry.sequence import SequenceRUL

            try:
                rul_model = SequenceRUL.load(
                    directory / art["rul_model"]["file"],
                    art["rul_model"]["sha256"],
                    m["rul"]["channels"],
                    int(m["rul"]["window"]),
                )
            except ValueError as exc:
                raise BundleError(str(exc)) from None
        else:
            rul_model = _verified_pickle(
                directory / art["rul_model"]["file"], art["rul_model"]["sha256"]
            )
        anom_pipe = _verified_pickle(
            directory / art["anomaly_pipeline"]["file"], art["anomaly_pipeline"]["sha256"]
        )
        anom_scaler = _verified_pickle(
            directory / art["anomaly_scaler"]["file"], art["anomaly_scaler"]["sha256"]
        )
        anom_model = _verified_pickle(
            directory / art["anomaly_model"]["file"], art["anomaly_model"]["sha256"]
        )
        _serve_single_threaded(anom_model)
        if m["rul"].get("input", "features") != "window":
            _serve_single_threaded(rul_model)
        b = cls(m, rul_pipe, rul_model, anom_pipe, anom_scaler, anom_model, directory)
        b.validate()
        return b

    def validate(self) -> None:
        """Model/feature compatibility checks before accepting traffic."""
        m = self.manifest
        if self.rul_pipe.schema()["schema_hash"] != m["rul"]["feature_schema_hash"]:
            raise BundleError("RUL feature schema hash does not match the manifest")
        if self.anom_pipe.schema()["schema_hash"] != m["anomaly"]["feature_schema_hash"]:
            raise BundleError("Anomaly feature schema hash does not match the manifest")
        if self.rul_input == "window":
            if list(self.rul_model.channels) != list(self.rul_pipe.sensors_):
                raise BundleError("sequence model channels differ from the pipeline's sensors")
        else:
            n_rul = getattr(self.rul_model, "n_features_in_", len(self.rul_pipe.feature_names_))
            if n_rul != len(self.rul_pipe.feature_names_):
                raise BundleError("RUL model input width differs from the feature pipeline")
        n_an = getattr(self.anom_model, "n_features_in_", len(self.anom_pipe.feature_names_))
        if n_an != len(self.anom_pipe.feature_names_):
            raise BundleError("Anomaly model input width differs from the feature pipeline")

    def predict_history(
        self, history: pd.DataFrame, total_history: int | None = None
    ) -> dict[str, Any]:
        """Predict at the LAST row of an engine's recent raw history (sorted by cycle).

        `history` may be truncated to `history_needed` rows; `total_history` is the number of
        cycles observed for the engine so far (defaults to len(history)).
        """
        min_hist = int(self.manifest.get("min_history", 1))
        n = int(total_history) if total_history is not None else len(history)
        out: dict[str, Any] = {
            "history_len": n,
            "score_type": self.manifest["anomaly"]["score_type"],
            "anomaly_threshold": self.manifest["anomaly"]["thresholds"]["warning"],
        }
        if n < min_hist:
            return {
                **out,
                "status": "warmup",
                "rul_pred": None,
                "anomaly_score": None,
                "snapshot": None,
            }
        tail = history.iloc[-self.history_needed :]
        af = self.anom_pipe.transform(tail).iloc[[-1]]
        x_an = self.anom_scaler.transform(af[self.anom_pipe.feature_names_].to_numpy())
        score = float(self.anom_model.predict_proba(x_an)[0, 1])
        snapshot: dict[str, Any]
        if self.rul_input == "window":
            last = tail.sort_values("cycle", kind="stable").iloc[[-1]][["engine_key", "cycle"]]
            X, M, _ = self.rul_model.windows(self.rul_pipe, tail, last)
            rul = float(self.rul_model.predict_windows(X, M)[0])
            # The exact model input, so the explanation worker can attribute it later.
            snapshot = {"window": X[0].tolist(), "mask": M[0].tolist()}
        else:
            rf = self.rul_pipe.transform(tail).iloc[[-1]]
            x_rul = rf[self.rul_pipe.feature_names_].to_numpy(np.float32)
            rul = float(np.clip(self.rul_model.predict(x_rul)[0], 0, None))
            snapshot = {
                f: float(v) for f, v in zip(self.rul_pipe.feature_names_, x_rul[0], strict=True)
            }
        return {
            **out,
            "status": "ok",
            "rul_pred": rul,
            "anomaly_score": score,
            "snapshot": snapshot,
        }

    def predict_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Offline batch path over full trajectories (used for parity checks and metrics)."""
        af = self.anom_pipe.transform(frame)
        score = self.anom_model.predict_proba(
            self.anom_scaler.transform(af[self.anom_pipe.feature_names_].to_numpy())
        )[:, 1]
        out = af[["engine_key", "cycle", "history_len"]].assign(anomaly_score=score)
        if self.rul_input == "window":
            X, M, ends = self.rul_model.windows(self.rul_pipe, frame)
            rul_df = ends[["engine_key", "cycle"]].assign(
                rul_pred=self.rul_model.predict_windows(X, M)
            )
            merged = out.merge(rul_df, on=["engine_key", "cycle"], how="left", validate="1:1")
            merged.index = out.index
            return merged[["engine_key", "cycle", "history_len", "rul_pred", "anomaly_score"]]
        rf = self.rul_pipe.transform(frame)
        rul = np.clip(
            self.rul_model.predict(rf[self.rul_pipe.feature_names_].to_numpy(np.float32)), 0, None
        )
        return out.assign(rul_pred=rul)[
            ["engine_key", "cycle", "history_len", "rul_pred", "anomaly_score"]
        ]


def event_rows_to_frame(engine_key: str, subset: str, rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Raw history rows (cycle, settings[3], sensors[21]) -> pipeline-ready frame."""
    data = {
        "engine_key": engine_key,
        "subset": subset,
        "partition": "stream",
        "cycle": [int(r["cycle"]) for r in rows],
    }
    for i, c in enumerate(SETTING_COLS):
        data[c] = [float(r["settings"][i]) for r in rows]
    for i, c in enumerate(SENSOR_COLS):
        data[c] = [float(r["sensors"][i]) for r in rows]
    return pd.DataFrame(data)


# ---------------------------------------------------------------- release pointer management
def current_release(releases_dir: Path) -> str | None:
    p = Path(releases_dir) / "CURRENT"
    return p.read_text().strip() if p.is_file() else None


def set_current(
    releases_dir: Path, release_id: str, action: str, detail: dict | None = None
) -> None:
    """Atomically switch the CURRENT pointer and append to the promotion history."""
    releases_dir = Path(releases_dir)
    if not (releases_dir / release_id / "manifest.json").is_file():
        raise BundleError(f"Unknown release {release_id}")
    hist_path = releases_dir / "HISTORY.json"
    history = json.loads(hist_path.read_text()) if hist_path.is_file() else []
    history.append(
        {
            "release_id": release_id,
            "previous": current_release(releases_dir),
            "action": action,
            "at": utc_now(),
            "detail": detail or {},
        }
    )
    tmp = releases_dir / "CURRENT.tmp"
    tmp.write_text(release_id)
    tmp.replace(releases_dir / "CURRENT")
    write_json(hist_path, history)


def rollback(releases_dir: Path, reason: str) -> str:
    """Restore the release that was active before the current one."""
    releases_dir = Path(releases_dir)
    history = json.loads((releases_dir / "HISTORY.json").read_text())
    cur = current_release(releases_dir)
    prev = next((h["previous"] for h in reversed(history) if h["release_id"] == cur), None)
    if not prev:
        raise BundleError("No previous release to roll back to")
    set_current(releases_dir, prev, "rollback", {"from": cur, "reason": reason})
    return prev


class ReleaseWatcher:
    """Hot-reload: follow the CURRENT pointer so a release promoted elsewhere (Airflow, CLI) is
    served without a restart. `check` is cheap (one small file read, at most every `interval_s`);
    a release that fails to load is logged and the old one stays live."""

    def __init__(self, releases_dir: Path, current_id: str | None, interval_s: float = 10.0):
        self.releases_dir = Path(releases_dir)
        self.current_id = current_id
        self.interval_s = interval_s
        self._next = 0.0

    def check(self, now: float | None = None) -> ModelBundle | None:
        import time

        now = time.monotonic() if now is None else now
        if now < self._next:
            return None
        self._next = now + self.interval_s
        rid = current_release(self.releases_dir)
        if not rid or rid == self.current_id:
            return None
        try:
            bundle = ModelBundle.load(self.releases_dir / rid)
        except Exception as exc:  # keep serving the old release
            import logging

            logging.getLogger(__name__).error("release %s failed to load: %s", rid, exc)
            self.current_id = rid  # do not retry a broken release every tick
            return None
        self.current_id = rid
        return bundle

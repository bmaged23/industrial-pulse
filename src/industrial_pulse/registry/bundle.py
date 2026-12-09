"""Paired RUL + anomaly model bundle described by ONE atomic release manifest.

Layout: <releases_dir>/<release_id>/{manifest.json, *.pkl}; <releases_dir>/CURRENT holds the
active release id and <releases_dir>/HISTORY.json the promotion history used for rollback.
Every artifact is SHA-256 verified before unpickling; only local trusted artifacts are loaded.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from industrial_pulse.data.cmapss import SENSOR_COLS, SETTING_COLS
from industrial_pulse.features.pipeline import FeaturePipeline
from industrial_pulse.utils.runinfo import file_hash, utc_now, write_json


class BundleError(RuntimeError):
    pass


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
    def history_needed(self) -> int:
        """Cycles of raw history needed to reproduce offline features exactly."""
        w = max(
            max(self.rul_pipe.config.windows, default=1),
            max(self.anom_pipe.config.windows, default=1),
        )
        return w + 1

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
        rf = self.rul_pipe.transform(tail).iloc[[-1]]
        af = self.anom_pipe.transform(tail).iloc[[-1]]
        x_rul = rf[self.rul_pipe.feature_names_].to_numpy(np.float32)
        x_an = self.anom_scaler.transform(af[self.anom_pipe.feature_names_].to_numpy())
        rul = float(np.clip(self.rul_model.predict(x_rul)[0], 0, None))
        score = float(self.anom_model.predict_proba(x_an)[0, 1])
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
        """Offline batch path over full trajectories (used for parity checks)."""
        rf = self.rul_pipe.transform(frame)
        af = self.anom_pipe.transform(frame)
        rul = np.clip(
            self.rul_model.predict(rf[self.rul_pipe.feature_names_].to_numpy(np.float32)), 0, None
        )
        score = self.anom_model.predict_proba(
            self.anom_scaler.transform(af[self.anom_pipe.feature_names_].to_numpy())
        )[:, 1]
        return rf[["engine_key", "cycle", "history_len"]].assign(rul_pred=rul, anomaly_score=score)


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

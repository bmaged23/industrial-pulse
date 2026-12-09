"""Asynchronous explanation worker: TreeSHAP for stored predictions, off the critical path.

Uses the immutable feature snapshot stored with the prediction and the exact release that
produced it. Results are cached by (prediction_id, method, model_version) via a unique key.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path

import numpy as np
from sqlalchemy import Engine, select, update

from industrial_pulse.registry.bundle import BundleError, ModelBundle
from industrial_pulse.storage import schema as t
from industrial_pulse.utils.runinfo import file_hash
from industrial_pulse.xai.attribution import additivity_error, explanation_records, tree_shap

log = logging.getLogger(__name__)


class Explainer:
    def __init__(self, releases_dir: Path):
        self.releases_dir = Path(releases_dir)
        self._bundles: dict[str, tuple[ModelBundle, np.ndarray]] = {}

    def bundle(self, release_id: str) -> tuple[ModelBundle, np.ndarray]:
        if release_id not in self._bundles:
            b = ModelBundle.load(self.releases_dir / release_id)
            art = b.manifest["artifacts"]["explain_background"]
            p = b.directory / art["file"]
            if file_hash(p) != art["sha256"]:
                raise BundleError("background checksum mismatch")
            with p.open("rb") as fh:
                bg = pickle.load(fh)  # noqa: S301 - checksum verified
            self._bundles[release_id] = (b, bg)
        return self._bundles[release_id]

    def explain(self, prediction: dict) -> list[dict]:
        b, bg = self.bundle(prediction["release_id"])
        names = b.rul_pipe.feature_names_
        snap = prediction.get("feature_snapshot")
        if not snap:
            raise ValueError("prediction has no feature snapshot (warm-up?)")
        x = np.array([[snap[f] for f in names]], dtype=np.float32)
        res = tree_shap(b.rul_model, bg, x, output="raw")
        raw_pred = float(b.rul_model.predict(x)[0])
        err = additivity_error(res["base"], res["values"], [raw_pred])
        warnings = []
        if err > 1e-3 * max(1.0, abs(raw_pred)):
            warnings.append(f"additivity error {err:.4g}")
        if raw_pred < 0:
            warnings.append("raw model output < 0; served prediction clipped to 0")
        return explanation_records(
            engine_id=prediction["engine_key"],
            cycle=prediction["cycle"],
            model_version=prediction["rul_model_version"],
            output_space="rul_cycles_unclipped",
            prediction=raw_pred,
            baseline=res["base"],
            feature_ids=names,
            phi=res["values"][0],
            method="tree_shap_interventional",
            background_version=b.manifest["explain_background_version"],
            warnings=warnings,
        )


def process_pending(db: Engine, explainer: Explainer, limit: int = 20) -> int:
    with db.connect() as conn:
        pending = (
            conn.execute(
                select(t.explanations).where(t.explanations.c.status == "pending").limit(limit)
            )
            .mappings()
            .all()
        )
    done = 0
    for row in pending:
        with db.connect() as conn:
            pred = (
                conn.execute(
                    select(t.predictions).where(
                        t.predictions.c.prediction_id == row["prediction_id"]
                    )
                )
                .mappings()
                .first()
            )
        try:
            payload, status = {"records": explainer.explain(dict(pred))}, "done"
        except Exception as exc:  # keep worker alive; record failure
            log.warning("explanation failed for %s: %s", row["prediction_id"], exc)
            payload, status = {"error": str(exc)[:500]}, "failed"
        with db.begin() as conn:
            conn.execute(
                update(t.explanations)
                .where(t.explanations.c.id == row["id"])
                .values(status=status, payload=payload)
            )
        done += 1
    return done

"""Asynchronous explanation worker for stored predictions, off the critical path.

Uses the immutable input snapshot stored with the prediction and the exact release that
produced it. Results are cached by (prediction_id, method, model_version) via a unique key.
The method follows the model: TreeSHAP for tree models on feature rows; Integrated Gradients
(captum) for sequence models on the 30-cycle window, summed per sensor over the window, against
a healthy-engine reference window. Both add up (to the prediction, or to prediction minus the
reference prediction) up to a reported error.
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
        if b.rul_input == "window":
            return _ig_records(b, bg, prediction)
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


def _ig_records(b: ModelBundle, bg: np.ndarray, prediction: dict, n_steps: int = 64) -> list[dict]:
    import torch

    from industrial_pulse.registry.sequence import TARGET_SCALE
    from industrial_pulse.xai.temporal import integrated_gradients

    snap = prediction.get("feature_snapshot") or {}
    if "window" not in snap:
        raise ValueError("prediction has no input window snapshot (warm-up?)")
    seq = b.rul_model
    X = np.asarray([snap["window"]], dtype=np.float32)
    M = np.asarray([snap["mask"]], dtype=bool)

    class _Cycles(torch.nn.Module):  # attribute in cycles, not in the network's 0-1 scale
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, x, m):
            return self.inner(x.double(), m) * TARGET_SCALE  # serving runs in float64

    model = _Cycles(seq.module).eval()
    attrs, deltas = integrated_gradients(model, X, M, bg.astype(np.float32), n_steps=n_steps)
    phi = (attrs[0] * M[0][:, None]).sum(axis=0)  # per sensor, over the observed cycles
    raw_pred = float(seq.raw_output(X, M)[0])
    base = float(seq.raw_output(bg[None].astype(np.float32), M)[0])
    warnings = []
    err = abs(float(phi.sum()) - (raw_pred - base))
    if err > 0.05 * max(1.0, abs(raw_pred - base)):
        warnings.append(f"integrated-gradients completeness error {err:.3g} cycles")
    if raw_pred < 0:
        warnings.append("raw model output < 0; served prediction clipped to 0")
    w = seq.window
    return explanation_records(
        engine_id=prediction["engine_key"],
        cycle=prediction["cycle"],
        model_version=prediction["rul_model_version"],
        output_space="rul_cycles_unclipped",
        prediction=raw_pred,
        baseline=base,
        feature_ids=[f"{c}__window{w}" for c in seq.channels],
        phi=phi,
        method="integrated_gradients",
        background_version=b.manifest["explain_background_version"],
        warnings=warnings,
    )

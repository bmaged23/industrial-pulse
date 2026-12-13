"""Build a release bundle (paired RUL + anomaly models, thresholds, background, manifest).

Explicit sources for the RUL model (the manifest records which one was used):
- `rul.run_dir` + `variant` + `family`: package a tabular model trained and selected in Task 1;
- `rul.run_dir` + `family: transformer|lstm|gru` + `seed`: package that Task 1 sequence
  checkpoint exactly as evaluated;
- `rul.train_sequence: true` (+ `family`, `params`, `window`): train the sequence model with
  FIXED hyperparameters chosen earlier in Task 1 (no tuning at build time) - the default served
  model and the retraining recipe; early stopping uses the validation engines, as in Task 1;
- `rul.train_baseline: true`: a lightweight LightGBM baseline with fixed parameters.
The anomaly model is a LightGBM classifier on the proxy label (RUL <= horizon) trained on all
training-split engines; warning/critical thresholds are calibrated on validation engines.
"""

from __future__ import annotations

import json
import pickle
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.preprocessing import StandardScaler

from industrial_pulse.config import project_root
from industrial_pulse.data.prepare import load_processed
from industrial_pulse.data.splits import load_split
from industrial_pulse.evaluation.classification import (
    calibrate_threshold,
    proxy_labels,
    ranking_metrics,
)
from industrial_pulse.evaluation.endpoints import sample_endpoints, select_rows
from industrial_pulse.evaluation.metrics import regression_report
from industrial_pulse.features.pipeline import FeatureConfig, FeaturePipeline, cap_target
from industrial_pulse.registry.bundle import ModelBundle, set_current
from industrial_pulse.training.rul_tabular import split_frames
from industrial_pulse.utils.runinfo import file_hash, git_sha, new_run_id, utc_now, write_json


def _dump(obj: Any, path: Path) -> dict[str, str]:
    with path.open("wb") as fh:
        pickle.dump(obj, fh)
    return {"file": path.name, "sha256": file_hash(path)}


def train_rul_baseline(frames, cfg: dict[str, Any], seed: int):
    from lightgbm import LGBMRegressor

    pipe = FeaturePipeline(FeatureConfig.from_dict(cfg.get("features"))).fit(frames["train"])
    tr = pipe.transform(frames["train"])
    model = LGBMRegressor(random_state=seed, n_jobs=4, verbose=-1, **cfg.get("params", {}))
    model.fit(
        tr[pipe.feature_names_].to_numpy(np.float32),
        cap_target(tr["rul"].to_numpy(), cfg.get("target_cap", 125)),
    )
    return pipe, model


SEQUENCE_FAMILIES = ("transformer", "lstm", "gru")


def _validation_windows(pipe: FeaturePipeline, frame, window: int, channels: list[str], ends):
    from industrial_pulse.features.pipeline import make_windows

    X, M, e = make_windows(pipe.normalize(frame), channels, window, ends)
    y = e.merge(frame[["engine_key", "cycle", "rul"]], on=["engine_key", "cycle"], how="left")[
        "rul"
    ].to_numpy(float)
    return X, M, y


def train_rul_sequence(
    frames,
    cfg: dict[str, Any],
    seed: int,
    progress: Callable[[int, int], None] | None = None,
):
    """Sequence RUL model with fixed hyperparameters (Task 1 protocol, no tuning)."""
    import torch

    from industrial_pulse.features.pipeline import make_windows
    from industrial_pulse.registry.sequence import SequenceRUL
    from industrial_pulse.training.rul_sequence import channels_for, fit_sequence

    family = cfg.get("family", "transformer")
    window = int(cfg.get("window", 30))
    cap = cfg.get("target_cap", 125)
    torch.set_num_threads(int(cfg.get("n_threads", 4)))
    pipe = FeaturePipeline(FeatureConfig.from_dict(cfg.get("features"))).fit(frames["train"])
    channels = channels_for(pipe)
    Xtr, Mtr, tr_ends = make_windows(pipe.normalize(frames["train"]), channels, window)
    ends = sample_endpoints(frames["validation"], per_engine=5, max_rul=200, seed=42)
    Xva, Mva, yva = _validation_windows(pipe, frames["validation"], window, channels, ends)
    data = {
        "Xtr": Xtr,
        "Mtr": Mtr,
        "ytr": cap_target(tr_ends["rul"].to_numpy(), cap),
        "Xva": Xva,
        "Mva": Mva,
        "yva": yva,
    }
    params = dict(cfg.get("params", {}))
    module, hist = fit_sequence(
        family,
        params,
        data,
        seed,
        "cpu",
        int(cfg.get("max_epochs", 30)),
        int(cfg.get("patience", 5)),
        progress=progress,
    )
    info = {k: v for k, v in hist.items() if k != "history"}
    return pipe, SequenceRUL(module, family, params, channels, window), info


def train_anomaly(frames, cfg: dict[str, Any], seed: int):
    from lightgbm import LGBMClassifier

    pipe = FeaturePipeline(FeatureConfig.from_dict(cfg.get("features"))).fit(frames["train"])
    tr = pipe.transform(frames["train"])
    scaler = StandardScaler().fit(tr[pipe.feature_names_].to_numpy())
    y = proxy_labels(tr["rul"], cfg.get("horizon", 30))
    model = LGBMClassifier(random_state=seed, n_jobs=4, verbose=-1, **cfg.get("params", {}))
    model.fit(scaler.transform(tr[pipe.feature_names_].to_numpy()), y)
    return pipe, scaler, model


def package_release(
    releases_dir: Path,
    release_id: str,
    *,
    rul_pipe,
    rul_model,
    anom_pipe,
    anom_scaler,
    anom_model,
    background: np.ndarray,
    fields: dict[str, Any],
    activate: bool = False,
    action: str = "load",
    detail: dict | None = None,
) -> Path:
    """Write an immutable release atomically (.partial dir -> verify -> rename).

    `fields` holds the manifest body (subsets, split_id, seed, min_history, rul, anomaly,
    explain_background_version, alert_policy, ...); provenance and checksums are added here.
    """
    releases_dir = Path(releases_dir)
    out = releases_dir / release_id
    if out.exists():
        raise FileExistsError(f"Release {release_id} already exists (releases are immutable)")
    tmp = releases_dir / f".{release_id}.partial"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    if getattr(rul_model, "input_kind", "features") == "window":
        rul_model.save(tmp / "rul_model.pt")  # weights only, loaded with weights_only=True
        rul_art = {"file": "rul_model.pt", "sha256": file_hash(tmp / "rul_model.pt")}
    else:
        rul_art = _dump(rul_model, tmp / "rul_model.pkl")
    artifacts = {
        "rul_pipeline": _dump(rul_pipe, tmp / "rul_pipeline.pkl"),
        "rul_model": rul_art,
        "anomaly_pipeline": _dump(anom_pipe, tmp / "anomaly_pipeline.pkl"),
        "anomaly_scaler": _dump(anom_scaler, tmp / "anomaly_scaler.pkl"),
        "anomaly_model": _dump(anom_model, tmp / "anomaly_model.pkl"),
        "explain_background": _dump(background, tmp / "explain_background.pkl"),
    }
    lock = project_root() / "uv.lock"
    manifest = {
        "release_id": release_id,
        "created_at": utc_now(),
        "git_sha": git_sha(),
        "dependency_lock_sha256": file_hash(lock) if lock.is_file() else None,
        **fields,
        "artifacts": artifacts,
    }
    write_json(tmp / "manifest.json", manifest)
    ModelBundle.load(tmp)  # integrity + compatibility check before publishing the release
    tmp.rename(out)
    if activate:
        set_current(releases_dir, release_id, action, detail)
    return out


def build_release(cfg: dict[str, Any], data_root: Path, releases_dir: Path, frames=None) -> Path:
    split = load_split(data_root / cfg["split_file"])
    if frames is None:
        frames = split_frames(load_processed(data_root, cfg["subsets"], "train"), split)
    return build_release_from_frames(
        cfg, frames, releases_dir, split_id=split["split_id"], release_id=cfg.get("release_id")
    )


def build_release_from_frames(
    cfg: dict[str, Any],
    frames: dict[str, Any],
    releases_dir: Path,
    split_id: str,
    release_id: str | None = None,
    extra_fields: dict[str, Any] | None = None,
    activate: bool | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> Path:
    """Train/package a paired release from explicit `train` and `validation` frames.

    Used by the demo bootstrap, the champion packaging and retraining candidates. Thresholds
    and validation metrics come from `frames["validation"]` only.
    """
    seed = int(cfg.get("seed", 42))
    subsets = cfg["subsets"]
    release_id = release_id or cfg.get("release_id") or new_run_id("release")
    if (Path(releases_dir) / release_id).exists():
        raise FileExistsError(f"Release {release_id} already exists (releases are immutable)")

    rcfg = cfg["rul"]
    if rcfg.get("run_dir") and rcfg.get("family") in SEQUENCE_FAMILIES:
        from industrial_pulse.registry.sequence import SequenceRUL

        run_dir = Path(rcfg["run_dir"])
        if not run_dir.is_absolute():
            run_dir = project_root() / run_dir
        meta = json.loads((run_dir / "run.json").read_text())
        fam = meta["families"][rcfg["family"]]
        seed_info = fam["seeds"][str(rcfg["seed"])]
        rul_pipe = FeaturePipeline.load(
            run_dir / "models" / "feature_pipeline.pkl", meta["feature_pipeline_sha256"]
        )
        rul_model = SequenceRUL.load(
            run_dir / "models" / seed_info["checkpoint"],
            seed_info["sha256"],
            list(meta["channels"]),
            int(meta["window"]),
        )
        rul_source = {
            "kind": "task1_run",
            "run_id": meta["run_id"],
            "family": rcfg["family"],
            "seed": int(rcfg["seed"]),
            "params": fam["params"],
            "target_cap": meta.get("config", {}).get("target_cap", 125),
        }
    elif rcfg.get("train_sequence"):
        rul_pipe, rul_model, fit_info = train_rul_sequence(frames, rcfg, seed, progress)
        rul_source = {
            "kind": "sequence_trained_at_build_fixed_params",
            "family": rul_model.family,
            "params": rul_model.params,
            "params_source": rcfg.get("params_source"),
            "target_cap": rcfg.get("target_cap", 125),
            "training": fit_info,
        }
    elif rcfg.get("run_dir"):
        run_dir = Path(rcfg["run_dir"])
        if not run_dir.is_absolute():
            run_dir = project_root() / run_dir
        meta = json.loads((run_dir / "run.json").read_text())
        info = meta["variants"][rcfg["variant"]]
        vdir = run_dir / "models" / rcfg["variant"]
        rul_pipe = FeaturePipeline.load(
            vdir / "feature_pipeline.pkl", info["feature_pipeline_sha256"]
        )
        mpath = vdir / f"{rcfg['family']}.pkl"
        if file_hash(mpath) != info["model_sha256"][rcfg["family"]]:
            raise ValueError(f"Checksum mismatch for {mpath}")
        with mpath.open("rb") as fh:
            rul_model = pickle.load(fh)  # noqa: S301 - checksum verified
        rul_source = {
            "kind": "task1_run",
            "run_id": meta["run_id"],
            "variant": rcfg["variant"],
            "family": rcfg["family"],
            "target_cap": info.get("target_cap"),
        }
    elif rcfg.get("train_baseline"):
        rul_pipe, rul_model = train_rul_baseline(frames, rcfg, seed)
        rul_source = {
            "kind": "lightweight_baseline_trained_at_build",
            "family": "lgbm",
            "params": rcfg.get("params", {}),
            "target_cap": rcfg.get("target_cap", 125),
        }
    else:
        raise ValueError("rul config needs run_dir/variant/family or train_baseline: true")

    acfg = cfg["anomaly"]
    anom_pipe, anom_scaler, anom_model = train_anomaly(frames, acfg, seed)

    # Validation-derived thresholds and validation metrics (never official test).
    ends = sample_endpoints(frames["validation"], per_engine=5, max_rul=200, seed=42)
    sequence = getattr(rul_model, "input_kind", "features") == "window"
    if sequence:
        Xv, Mv, yv = _validation_windows(
            rul_pipe, frames["validation"], rul_model.window, rul_model.channels, ends
        )
        rul_val = regression_report(yv, rul_model.predict_windows(Xv, Mv))
    else:
        va_end = select_rows(rul_pipe.transform(frames["validation"]), ends)
        rul_val = regression_report(
            va_end["rul"],
            np.clip(
                rul_model.predict(va_end[rul_pipe.feature_names_].to_numpy(np.float32)), 0, None
            ),
        )
    va_an = anom_pipe.transform(frames["validation"])
    y_va = proxy_labels(va_an["rul"], acfg.get("horizon", 30))
    s_va = anom_model.predict_proba(
        anom_scaler.transform(va_an[anom_pipe.feature_names_].to_numpy())
    )[:, 1]
    thr_warn = calibrate_threshold(y_va, s_va, acfg.get("warning_max_fpr", 0.05))
    thr_crit = max(calibrate_threshold(y_va, s_va, acfg.get("critical_max_fpr", 0.01)), thr_warn)

    if sequence:
        # Integrated-Gradients reference: a healthy engine, i.e. the mean normalised reading of
        # training rows far from failure (RUL at the target cap, or the top decile if shorter),
        # repeated over the window.
        normed = rul_pipe.normalize(frames["train"])
        cap_v = float(rcfg.get("target_cap", 125) or 125)
        cut = min(cap_v, float(normed["rul"].quantile(0.9)))
        healthy = normed.loc[normed["rul"] >= cut, rul_model.channels].mean()
        background = np.tile(healthy.to_numpy(np.float32), (rul_model.window, 1))
        if not np.isfinite(background).all():
            raise ValueError("healthy reference window is not finite")
        bg_version = f"{release_id}:healthy-window"
        rul_extra = {
            "input": "window",
            "window": rul_model.window,
            "channels": rul_model.channels,
            "n_parameters": rul_model.n_parameters,
        }
    else:
        tr_rul = rul_pipe.transform(frames["train"])
        rng = np.random.default_rng(seed)
        bg_idx = rng.choice(len(tr_rul), size=min(200, len(tr_rul)), replace=False)
        background = tr_rul[rul_pipe.feature_names_].to_numpy(np.float32)[bg_idx]
        bg_version = f"{release_id}:bg200"
        rul_extra = {"input": "features"}

    fields = {
        "subsets": subsets,
        "split_id": split_id,
        "seed": seed,
        "min_history": int(cfg.get("min_history", 5)),
        "rul": {
            **rul_source,
            **rul_extra,
            "version": f"{release_id}:rul",
            "feature_schema_hash": rul_pipe.schema()["schema_hash"],
            "validation": rul_val,
            "output": "RUL in cycles, clipped >= 0",
        },
        "anomaly": {
            "version": f"{release_id}:anomaly",
            "family": "lgbm_classifier",
            "label": f"proxy y=1 if RUL <= {acfg.get('horizon', 30)} cycles",
            "score_type": "classifier_score_uncalibrated",
            "feature_schema_hash": anom_pipe.schema()["schema_hash"],
            "thresholds": {"warning": thr_warn, "critical": thr_crit},
            "validation": ranking_metrics(y_va, s_va),
        },
        "explain_background_version": bg_version,
        "alert_policy": cfg.get("alert_policy", {}),
        **(extra_fields or {}),
    }
    return package_release(
        releases_dir,
        release_id,
        rul_pipe=rul_pipe,
        rul_model=rul_model,
        anom_pipe=anom_pipe,
        anom_scaler=anom_scaler,
        anom_model=anom_model,
        background=background,
        fields=fields,
        activate=cfg.get("activate", True) if activate is None else activate,
        action="load",
        detail={"source": rul_source["kind"]},
    )

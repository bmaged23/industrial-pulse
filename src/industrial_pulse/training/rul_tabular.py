"""Task 1 tabular training: baselines, Ridge, RF, XGBoost, LightGBM with Optuna tuning.

Model selection uses validation engines only. Official test is scored by a separate,
explicit `evaluate rul --split test` call on a frozen run.
"""

from __future__ import annotations

import logging
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd

from industrial_pulse.data.cmapss import terminal_rows
from industrial_pulse.data.prepare import load_processed
from industrial_pulse.data.splits import load_split
from industrial_pulse.evaluation.endpoints import sample_endpoints, select_rows
from industrial_pulse.evaluation.metrics import regression_report
from industrial_pulse.features.pipeline import FeatureConfig, FeaturePipeline, cap_target
from industrial_pulse.models.rul import (
    build_model,
    default_params,
    fit_model,
    predict_rul,
    suggest_params,
)
from industrial_pulse.utils.runinfo import (
    file_hash,
    json_hash,
    new_run_id,
    run_metadata,
    set_seed,
    write_json,
)

log = logging.getLogger(__name__)
TUNABLE = {"ridge", "rf", "xgb", "lgbm"}


def split_frames(df: pd.DataFrame, split: dict) -> dict[str, pd.DataFrame]:
    out = {}
    for name, keys in split["engines"].items():
        out[name] = df[df["engine_key"].isin(set(keys))].copy()
    covered = sum(len(v) for v in out.values())
    if covered != len(df):
        raise ValueError("Split manifest does not cover all training engines of these subsets")
    return out


def _matrix(frame: pd.DataFrame, family: str, feature_names: list[str]) -> np.ndarray:
    if family == "mean":
        return np.zeros((len(frame), 1))
    if family == "cycle_ridge":
        return frame[["cycle"]].to_numpy(float)
    return frame[feature_names].to_numpy(np.float32)


def _latency_ms(model, family: str, X: np.ndarray, repeats: int = 3) -> float:
    n = min(len(X), 1000)
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        model.predict(X[:n])
        best = min(best, time.perf_counter() - t0)
    return 1000.0 * best / n


def run_variant(
    variant: dict[str, Any],
    frames: dict[str, pd.DataFrame],
    val_endpoints: pd.DataFrame,
    seeds: list[int],
    n_trials: int,
    n_jobs: int,
    out_dir: Path,
    config_id: str,
) -> tuple[list[dict], list[pd.DataFrame], dict]:
    name = variant["name"]
    fcfg = FeatureConfig.from_dict(variant.get("features"))
    cap = variant.get("target_cap")
    pipe = FeaturePipeline(fcfg).fit(frames["train"])
    tr = pipe.transform(frames["train"])
    va_all = pipe.transform(frames["validation"])
    va = select_rows(va_all, val_endpoints)
    feats = pipe.feature_names_
    y_tr = cap_target(tr["rul"].to_numpy(), cap)
    y_va_fit = cap_target(va["rul"].to_numpy(), cap)  # early-stopping target, same policy
    y_va = va["rul"].to_numpy(float)  # raw labels for reported validation metrics

    var_dir = out_dir / "models" / name
    pipe_sha = pipe.save(var_dir / "feature_pipeline.pkl")
    write_json(var_dir / "feature_schema.json", pipe.schema())

    metric_rows, pred_frames = [], []
    best_params: dict[str, dict] = {}
    for family in variant["families"]:
        Xtr, Xva = _matrix(tr, family, feats), _matrix(va, family, feats)
        params = default_params(family)
        trials_run = 0
        if family in TUNABLE and n_trials > 0:

            def objective(trial: optuna.Trial, family=family, Xtr=Xtr, Xva=Xva) -> float:
                p = suggest_params(family, trial)
                m = build_model(family, p, seed=seeds[0], n_jobs=n_jobs)
                fit_model(m, family, Xtr, y_tr, Xva, y_va_fit)
                return float(np.sqrt(np.mean((predict_rul(m, Xva) - y_va) ** 2)))

            study = optuna.create_study(
                direction="minimize", sampler=optuna.samplers.TPESampler(seed=seeds[0])
            )
            study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
            params = suggest_params(family, optuna.trial.FixedTrial(study.best_params))
            trials_run = len(study.trials)
        best_params[family] = params

        for seed in seeds:
            set_seed(seed)
            model = build_model(family, params, seed=seed, n_jobs=n_jobs)
            t0 = time.perf_counter()
            fit_model(model, family, Xtr, y_tr, Xva, y_va_fit)
            train_s = time.perf_counter() - t0
            pred = predict_rul(model, Xva)
            rep = regression_report(y_va, pred)
            blob = pickle.dumps(model)
            metric_rows.append(
                {
                    "variant": name,
                    "model": family,
                    "seed": seed,
                    "split": "validation",
                    "endpoints": "sampled_cutoffs",
                    "label_space": "raw",
                    "train_target": f"capped_{cap}" if cap else "raw",
                    "normalization": fcfg.normalization,
                    **rep,
                    "train_seconds": round(train_s, 3),
                    "latency_ms_per_row": round(_latency_ms(model, family, Xva), 5),
                    "model_bytes": len(blob),
                    "n_features": Xtr.shape[1],
                    "optuna_trials": trials_run,
                    "config_id": config_id,
                }
            )
            pred_frames.append(
                pd.DataFrame(
                    {
                        "engine_key": va["engine_key"],
                        "cutoff": va["cycle"],
                        "observed_cycle": va["cycle"],
                        "y_true": y_va,
                        "y_pred": pred,
                        "model": family,
                        "variant": name,
                        "seed": seed,
                        "split": "validation",
                        "config_id": config_id,
                    }
                )
            )
            if seed == seeds[0]:
                path = var_dir / f"{family}.pkl"
                path.write_bytes(blob)
        log.info("%s/%s done", name, family)

    info = {
        "feature_pipeline_sha256": pipe_sha,
        "feature_schema_hash": pipe.schema()["schema_hash"],
        "dropped_sensors": pipe.dropped_sensors_,
        "regime_diagnostics": pipe.regime_diagnostics_,
        "best_params": best_params,
        "target_cap": cap,
        "model_sha256": {f: file_hash(var_dir / f"{f}.pkl") for f in variant["families"]},
    }
    return metric_rows, pred_frames, info


def train_rul(cfg: dict, data_root: Path, output_dir: Path, dry_run: bool = False) -> Path:
    subsets = cfg["subsets"]
    seeds = [int(s) for s in cfg.get("seeds", [42, 123, 2026])]
    n_trials = int(cfg.get("tuning", {}).get("n_trials", 20))
    n_jobs = int(cfg.get("n_jobs", 8))
    split = load_split(data_root / cfg["split_file"])
    ep_cfg = cfg.get("endpoints", {})

    if dry_run:
        log.info("dry run: config valid; subsets=%s variants=%s", subsets, cfg["variants"])
        return output_dir

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    run_id = new_run_id(cfg.get("name", "rul"))
    out_dir = Path(output_dir) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    config_id = json_hash(cfg)[:12]

    train_df = load_processed(data_root, subsets, "train")
    frames = split_frames(train_df, split)
    val_endpoints = sample_endpoints(
        frames["validation"],
        per_engine=int(ep_cfg.get("per_engine", 5)),
        max_rul=int(ep_cfg.get("max_rul", 200)),
        seed=int(ep_cfg.get("seed", 42)),
    )
    val_endpoints.to_csv(out_dir / "validation_endpoints.csv", index=False)

    all_metrics, all_preds, variant_info = [], [], {}
    t_start = time.perf_counter()
    for variant in cfg["variants"]:
        rows, preds, info = run_variant(
            variant, frames, val_endpoints, seeds, n_trials, n_jobs, out_dir, config_id
        )
        all_metrics += rows
        all_preds += preds
        variant_info[variant["name"]] = info

    metrics = pd.DataFrame(all_metrics)
    metrics.insert(0, "run_id", run_id)
    metrics.to_csv(out_dir / "metrics_seed_level.csv", index=False)
    summary = (
        metrics.groupby(["variant", "model"], sort=False)[["mae", "rmse", "r2", "nasa_score"]]
        .agg(["mean", "std"])
        .round(3)
    )
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary = summary.reset_index().sort_values("rmse_mean")
    summary.to_csv(out_dir / "metrics_validation_summary.csv", index=False)
    preds = pd.concat(all_preds, ignore_index=True)
    preds.insert(0, "run_id", run_id)
    preds.to_parquet(out_dir / "predictions_validation.parquet", index=False)

    champ = summary.iloc[0]
    baseline = summary[summary["model"] == "mean"]
    meta = run_metadata(
        run_id,
        cfg,
        data_manifest_sha256=file_hash(data_root / "manifest.json")
        if (data_root / "manifest.json").exists()
        else None,
        split_id=split["split_id"],
        n_validation_endpoints=len(val_endpoints),
        variants=variant_info,
        champion={"variant": champ["variant"], "model": champ["model"]},
        champion_beats_mean_baseline=bool(
            baseline.empty or champ["rmse_mean"] < baseline["rmse_mean"].min()
        ),
        wall_seconds=round(time.perf_counter() - t_start, 1),
        test_evaluated=False,
    )
    write_json(out_dir / "run.json", meta)
    log.info("run %s written to %s", run_id, out_dir)
    return out_dir


def evaluate_test(run_dir: Path, data_root: Path, variant: str | None = None) -> pd.DataFrame:
    """Score saved models of a frozen run on the official TEST terminal endpoints (raw labels)."""
    import json

    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "run.json").read_text())
    cfg = meta["config"]
    rows, preds = [], []
    for v in cfg["variants"]:
        if variant and v["name"] != variant:
            continue
        info = meta["variants"][v["name"]]
        vdir = run_dir / "models" / v["name"]
        pipe = FeaturePipeline.load(
            vdir / "feature_pipeline.pkl", expected_sha256=info["feature_pipeline_sha256"]
        )
        for subset in cfg["subsets"]:
            test = load_processed(data_root, [subset], "test")
            feats = terminal_rows(pipe.transform(test))
            y = feats["rul"].to_numpy(float)
            for family in v["families"]:
                path = vdir / f"{family}.pkl"
                if file_hash(path) != info["model_sha256"][family]:
                    raise ValueError(f"Checksum mismatch for {path}")
                model = pickle.loads(path.read_bytes())  # noqa: S301 - checksum verified
                pred = predict_rul(model, _matrix(feats, family, pipe.feature_names_))
                rows.append(
                    {
                        "run_id": meta["run_id"],
                        "variant": v["name"],
                        "model": family,
                        "subset": subset,
                        "split": "official_test_terminal",
                        "label_space": "raw",
                        "seed": cfg.get("seeds", [42])[0],
                        **regression_report(y, pred),
                    }
                )
                preds.append(
                    pd.DataFrame(
                        {
                            "run_id": meta["run_id"],
                            "engine_key": feats["engine_key"],
                            "cutoff": feats["cycle"],
                            "observed_cycle": feats["cycle"],
                            "y_true": y,
                            "y_pred": pred,
                            "model": family,
                            "variant": v["name"],
                            "split": "official_test_terminal",
                        }
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(run_dir / "metrics_test.csv", index=False)
    pd.concat(preds, ignore_index=True).to_parquet(
        run_dir / "predictions_test.parquet", index=False
    )
    meta["test_evaluated"] = True
    write_json(run_dir / "run.json", meta)
    return out

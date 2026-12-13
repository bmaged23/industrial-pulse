"""Task 1 sequence training (LSTM / GRU / compact Transformer) on past-only windows.

Same split, validation endpoints, raw-label validation metrics and selection protocol as the
tabular models. Training: AdamW, Huber loss on the (optionally capped) target scaled to ~[0, 1],
gradient clipping, early stopping on validation RMSE, best checkpoint kept.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
import torch
from torch import nn

from industrial_pulse.data.cmapss import terminal_rows
from industrial_pulse.data.prepare import load_processed
from industrial_pulse.data.splits import load_split
from industrial_pulse.evaluation.endpoints import sample_endpoints
from industrial_pulse.evaluation.metrics import regression_report
from industrial_pulse.features.pipeline import (
    FeatureConfig,
    FeaturePipeline,
    cap_target,
    make_windows,
)
from industrial_pulse.models.sequence import (
    build_sequence_model,
    count_parameters,
    suggest_sequence_params,
)
from industrial_pulse.training.rul_tabular import split_frames
from industrial_pulse.utils.runinfo import (
    file_hash,
    json_hash,
    new_run_id,
    run_metadata,
    set_seed,
    write_json,
)

log = logging.getLogger(__name__)
TARGET_SCALE = 125.0


def channels_for(pipe: FeaturePipeline) -> list[str]:
    """Sequence channels are the kept, normalised sensors. Raw operating settings are not
    used as channels (their scale is unnormalised); regime normalisation handles conditions."""
    return list(pipe.sensors_)


@torch.no_grad()
def predict(model: nn.Module, X: np.ndarray, M: np.ndarray, device: str, bs: int = 1024):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(X[i : i + bs]).to(device)
        mb = torch.from_numpy(M[i : i + bs]).to(device)
        out.append(model(xb, mb).float().cpu().numpy())
    return np.clip(np.concatenate(out) * TARGET_SCALE, 0.0, None)


def fit_sequence(
    family: str,
    params: dict[str, Any],
    data: dict[str, np.ndarray],
    seed: int,
    device: str,
    max_epochs: int,
    patience: int,
    progress: Callable[[int, int], None] | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """`progress(rounds_done, max_epochs)` is called after every epoch."""
    set_seed(seed)
    model = build_sequence_model(family, data["Xtr"].shape[2], params).to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=params.get("lr", 1e-3), weight_decay=params.get("weight_decay", 1e-4)
    )
    loss_fn = nn.HuberLoss(delta=0.1)
    gen = torch.Generator().manual_seed(seed)
    Xtr = torch.from_numpy(data["Xtr"])
    Mtr = torch.from_numpy(data["Mtr"])
    ytr = torch.from_numpy((data["ytr"] / TARGET_SCALE).astype(np.float32))
    bs = int(params.get("batch_size", 64))
    best_rmse, best_state, best_epoch, bad = float("inf"), None, -1, 0
    history = []
    t0 = time.perf_counter()
    for epoch in range(max_epochs):
        model.train()
        perm = torch.randperm(len(Xtr), generator=gen)
        total = 0.0
        for i in range(0, len(perm), bs):
            idx = perm[i : i + bs]
            xb, mb, yb = Xtr[idx].to(device), Mtr[idx].to(device), ytr[idx].to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb, mb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(idx)
        val_pred = predict(model, data["Xva"], data["Mva"], device)
        val_rmse = float(np.sqrt(np.mean((val_pred - data["yva"]) ** 2)))
        history.append({"epoch": epoch, "train_loss": total / len(Xtr), "val_rmse": val_rmse})
        log.info(
            "%s epoch %d/%d train_loss %.4f val_rmse %.3f best %.3f (epoch %d) elapsed %.0fs",
            family,
            epoch + 1,
            max_epochs,
            total / len(Xtr),
            val_rmse,
            min(best_rmse, val_rmse),
            epoch if val_rmse < best_rmse - 1e-4 else best_epoch,
            time.perf_counter() - t0,
        )
        if progress:
            progress(epoch + 1, max_epochs)
        if val_rmse < best_rmse - 1e-4:
            best_rmse, best_epoch, bad = val_rmse, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, {
        "best_val_rmse": best_rmse,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "train_seconds": round(time.perf_counter() - t0, 2),
        "history": history,
    }


def train_sequence(cfg: dict, data_root: Path, output_dir: Path, dry_run: bool = False) -> Path:
    subsets = cfg["subsets"]
    seeds = [int(s) for s in cfg.get("seeds", [42, 123, 2026])]
    device = cfg.get("device", "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is not available")
    log.info(
        "device %s%s; torch %s",
        device,
        f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else "",
        torch.__version__,
    )
    torch.set_num_threads(int(cfg.get("n_threads", 8)))
    tune = cfg.get("tuning", {})
    split = load_split(data_root / cfg["split_file"])
    if dry_run:
        log.info("dry run: config valid; subsets=%s families=%s", subsets, cfg["families"])
        return output_dir

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    run_id = new_run_id(cfg.get("name", "rul-seq"))
    out_dir = Path(output_dir) / run_id
    (out_dir / "models").mkdir(parents=True, exist_ok=True)
    config_id = json_hash(cfg)[:12]
    window = int(cfg.get("window", 30))
    cap = cfg.get("target_cap", 125)
    fcfg = FeatureConfig.from_dict(cfg.get("features", {"normalization": "global"}))

    train_df = load_processed(data_root, subsets, "train")
    frames = split_frames(train_df, split)
    ep = cfg.get("endpoints", {})
    val_endpoints = sample_endpoints(
        frames["validation"],
        per_engine=int(ep.get("per_engine", 5)),
        max_rul=int(ep.get("max_rul", 200)),
        seed=int(ep.get("seed", 42)),
    )
    val_endpoints.to_csv(out_dir / "validation_endpoints.csv", index=False)

    pipe = FeaturePipeline(fcfg).fit(frames["train"])
    pipe_sha = pipe.save(out_dir / "models" / "feature_pipeline.pkl")
    write_json(out_dir / "models" / "feature_schema.json", pipe.schema())
    channels = channels_for(pipe)

    Xtr, Mtr, tr_ends = make_windows(pipe.normalize(frames["train"]), channels, window)
    Xva, Mva, va_ends = make_windows(
        pipe.normalize(frames["validation"]), channels, window, val_endpoints
    )
    yva = va_ends.merge(
        frames["validation"][["engine_key", "cycle", "rul"]],
        on=["engine_key", "cycle"],
        how="left",
        validate="one_to_one",
    )["rul"].to_numpy(float)
    data = {
        "Xtr": Xtr,
        "Mtr": Mtr,
        "ytr": cap_target(tr_ends["rul"].to_numpy(), cap),
        "Xva": Xva,
        "Mva": Mva,
        "yva": yva,
    }
    max_epochs = int(cfg.get("max_epochs", 40))
    patience = int(cfg.get("patience", 6))

    rows, preds, info = [], [], {}
    t_start = time.perf_counter()
    for family in cfg["families"]:
        params = dict(cfg.get("default_params", {}).get(family, {}))
        n_trials = int(tune.get("n_trials", 0))
        if n_trials > 0:
            tune_epochs = int(tune.get("max_epochs", max_epochs))

            def objective(trial, family=family, tune_epochs=tune_epochs, n_trials=n_trials):
                p = suggest_sequence_params(family, trial)
                _, hist = fit_sequence(family, p, data, seeds[0], device, tune_epochs, patience)
                log.info(
                    "%s optuna trial %d/%d: val_rmse %.3f params %s",
                    family,
                    trial.number + 1,
                    n_trials,
                    hist["best_val_rmse"],
                    p,
                )
                return hist["best_val_rmse"]

            study = optuna.create_study(
                direction="minimize", sampler=optuna.samplers.TPESampler(seed=seeds[0])
            )
            study.optimize(objective, n_trials=n_trials)
            params = suggest_sequence_params(family, optuna.trial.FixedTrial(study.best_params))
        fam_info: dict[str, Any] = {"params": params, "optuna_trials": n_trials, "seeds": {}}
        for seed in seeds:
            model, hist = fit_sequence(family, params, data, seed, device, max_epochs, patience)
            t0 = time.perf_counter()
            pred = predict(model, Xva, Mva, device)
            latency = 1000 * (time.perf_counter() - t0) / len(Xva)
            rep = regression_report(yva, pred)
            ckpt = out_dir / "models" / f"{family}_seed{seed}.pt"
            torch.save(
                {
                    "family": family,
                    "params": params,
                    "n_channels": len(channels),
                    "state_dict": model.state_dict(),
                },
                ckpt,
            )
            fam_info["seeds"][seed] = {
                "checkpoint": ckpt.name,
                "sha256": file_hash(ckpt),
                **{k: v for k, v in hist.items() if k != "history"},
            }
            pd.DataFrame(hist["history"]).to_csv(
                out_dir / f"history_{family}_seed{seed}.csv", index=False
            )
            rows.append(
                {
                    "run_id": run_id,
                    "variant": cfg.get("variant", f"seq_w{window}"),
                    "model": family,
                    "seed": seed,
                    "split": "validation",
                    "endpoints": "sampled_cutoffs",
                    "label_space": "raw",
                    "train_target": f"capped_{cap}" if cap else "raw",
                    "normalization": fcfg.normalization,
                    **rep,
                    "train_seconds": hist["train_seconds"],
                    "epochs_run": hist["epochs_run"],
                    "latency_ms_per_row": round(latency, 5),
                    "n_parameters": count_parameters(model),
                    "model_bytes": ckpt.stat().st_size,
                    "optuna_trials": n_trials,
                    "device": device,
                    "config_id": config_id,
                }
            )
            preds.append(
                pd.DataFrame(
                    {
                        "run_id": run_id,
                        "engine_key": va_ends["engine_key"],
                        "cutoff": va_ends["cycle"],
                        "observed_cycle": va_ends["cycle"],
                        "y_true": yva,
                        "y_pred": pred,
                        "model": family,
                        "seed": seed,
                        "split": "validation",
                        "config_id": config_id,
                    }
                )
            )
            log.info("%s seed %s: val RMSE %.2f", family, seed, rep["rmse"])
        info[family] = fam_info

    metrics = pd.DataFrame(rows)
    metrics.to_csv(out_dir / "metrics_seed_level.csv", index=False)
    summary = (
        metrics.groupby(["variant", "model"], sort=False)[["mae", "rmse", "r2", "nasa_score"]]
        .agg(["mean", "std"])
        .round(3)
    )
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary.reset_index().sort_values("rmse_mean").to_csv(
        out_dir / "metrics_validation_summary.csv", index=False
    )
    pd.concat(preds, ignore_index=True).to_parquet(
        out_dir / "predictions_validation.parquet", index=False
    )
    meta = run_metadata(
        run_id,
        cfg,
        split_id=split["split_id"],
        n_validation_endpoints=len(val_endpoints),
        window=window,
        channels=channels,
        padding="left zero-padding with validity mask; warm-up windows shorter than W allowed",
        feature_pipeline_sha256=pipe_sha,
        feature_schema_hash=pipe.schema()["schema_hash"],
        families=info,
        wall_seconds=round(time.perf_counter() - t_start, 1),
        test_evaluated=False,
    )
    write_json(out_dir / "run.json", meta)
    return out_dir


def load_checkpoint(path: Path, expected_sha256: str | None = None) -> nn.Module:
    if expected_sha256 is not None and file_hash(path) != expected_sha256:
        raise ValueError(f"Checksum mismatch for {path}")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = build_sequence_model(ckpt["family"], ckpt["n_channels"], ckpt["params"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def evaluate_sequence_test(run_dir: Path, data_root: Path) -> pd.DataFrame:
    """Score every seed's checkpoint of a frozen run on official TEST terminal endpoints."""
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "run.json").read_text())
    cfg = meta["config"]
    pipe = FeaturePipeline.load(
        run_dir / "models" / "feature_pipeline.pkl", expected_sha256=meta["feature_pipeline_sha256"]
    )
    channels = meta["channels"]
    rows, preds = [], []
    for subset in cfg["subsets"]:
        test = load_processed(data_root, [subset], "test")
        ends = terminal_rows(test)[["engine_key", "cycle", "rul"]]
        X, M, e = make_windows(pipe.normalize(test), channels, meta["window"], ends)
        y = (
            ends.set_index(["engine_key", "cycle"])
            .loc[list(zip(e["engine_key"], e["cycle"], strict=True)), "rul"]
            .to_numpy(float)
        )
        for family, finfo in meta["families"].items():
            for seed, sinfo in finfo["seeds"].items():
                model = load_checkpoint(run_dir / "models" / sinfo["checkpoint"], sinfo["sha256"])
                pred = predict(model, X, M, "cpu")
                rows.append(
                    {
                        "run_id": meta["run_id"],
                        "model": family,
                        "seed": int(seed),
                        "subset": subset,
                        "split": "official_test_terminal",
                        "label_space": "raw",
                        **regression_report(y, pred),
                    }
                )
                preds.append(
                    pd.DataFrame(
                        {
                            "run_id": meta["run_id"],
                            "engine_key": e["engine_key"],
                            "cutoff": e["cycle"],
                            "observed_cycle": e["cycle"],
                            "y_true": y,
                            "y_pred": pred,
                            "model": family,
                            "seed": int(seed),
                            "split": "official_test_terminal",
                        }
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(run_dir / "metrics_test.csv", index=False)
    preds_df = pd.concat(preds, ignore_index=True)
    preds_df.to_parquet(run_dir / "predictions_test.parquet", index=False)
    meta["test_evaluated"] = True
    write_json(run_dir / "run.json", meta)
    return out

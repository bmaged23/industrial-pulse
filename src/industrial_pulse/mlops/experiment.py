"""Task 5 experiment driver: freeze monitoring thresholds on development streams, then replay the
identical shifted and no-drift streams to the static, periodic and drift-triggered policies."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import pandas as pd

from industrial_pulse.data.prepare import load_processed
from industrial_pulse.data.splits import load_split
from industrial_pulse.evaluation import plotting as P
from industrial_pulse.mlops.lifecycle import bootstrap_rmse_gain
from industrial_pulse.mlops.simulation import (
    POLICIES,
    Simulator,
    build_stream,
    performance_trigger_sequence,
    stream_manifest,
    summarize_run,
    trigger_sequence,
)
from industrial_pulse.mlops.tracking import Tracker
from industrial_pulse.utils.runinfo import (
    git_sha,
    hardware_info,
    json_hash,
    new_run_id,
    package_versions,
    set_seed,
    utc_now,
    write_json,
)

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- freezing stage
def select_thresholds(
    dev: dict[str, dict[str, Any]], cfg: dict[str, Any]
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Pick drift/performance thresholds on the development streams only.

    A grid point is acceptable when the no-drift dev stream never triggers, the shifted dev
    stream has no trigger before the shift, and the first trigger after the shift comes within
    `max_detection_delay_batches`. The first acceptable point in the configured order is frozen;
    if none is acceptable the specification defaults stay and the status says so.
    """
    d = cfg["dev"]
    consecutive = int(cfg["drift"]["consecutive"])
    rows = []
    chosen: tuple[float, float] | None = None
    for psi_thr, share in d["psi_grid"]:
        ctrl = trigger_sequence(dev["control"]["psi"], psi_thr, share, consecutive)
        shifted = trigger_sequence(dev["shifted"]["psi"], psi_thr, share, consecutive)
        onset = dev["shifted"]["onset"]
        first = next((i for i, t in enumerate(shifted) if t and i >= onset), None)
        row = {
            "kind": "drift",
            "psi_threshold": psi_thr,
            "feature_share": share,
            "control_false_trigger_batches": int(sum(ctrl)),
            "shifted_pre_onset_triggers": int(sum(shifted[:onset])),
            "shifted_first_trigger": first,
            "shifted_detection_delay": None if first is None else first - onset,
        }
        row["acceptable"] = bool(
            row["control_false_trigger_batches"] == 0
            and row["shifted_pre_onset_triggers"] == 0
            and first is not None
            and first - onset <= int(d["max_detection_delay_batches"])
        )
        rows.append(row)
        if row["acceptable"] and chosen is None:
            chosen = (psi_thr, share)
    pconsec = int(cfg["performance"]["consecutive"])
    delay = int(dev["shifted"]["label_delay"])
    pchosen: float | None = None
    for limit in d["ratio_grid"]:

        def matured(ratios: list[float], delay: int = delay) -> list[float | None]:
            return [None] * delay + ratios[: len(ratios) - delay]

        ctrl = performance_trigger_sequence(
            matured(dev["control"]["arrival_ratio"]), limit, pconsec
        )
        shifted = performance_trigger_sequence(
            matured(dev["shifted"]["arrival_ratio"]), limit, pconsec
        )
        onset = dev["shifted"]["onset"]
        first = next((i for i, t in enumerate(shifted) if t and i >= onset), None)
        row = {
            "kind": "performance",
            "ratio_limit": limit,
            "control_false_trigger_batches": int(sum(ctrl)),
            "shifted_pre_onset_triggers": int(sum(shifted[:onset])),
            "shifted_first_trigger": first,
            "shifted_detection_delay": None if first is None else first - onset,
        }
        row["acceptable"] = bool(
            row["control_false_trigger_batches"] == 0
            and row["shifted_pre_onset_triggers"] == 0
            and first is not None
        )
        rows.append(row)
        if row["acceptable"] and pchosen is None:
            pchosen = limit
    drift = dict(cfg["drift"])
    perf = dict(cfg["performance"])
    status = {"drift": "frozen_from_dev_grid", "performance": "frozen_from_dev_grid"}
    if chosen is None:
        status["drift"] = "no_grid_point_acceptable_kept_specification_defaults"
    else:
        drift["psi_threshold"], drift["feature_share"] = chosen
    if pchosen is None:
        status["performance"] = "no_grid_point_acceptable_kept_default"
    else:
        perf["ratio_limit"] = pchosen
    return {"drift": drift, "performance": perf, "status": status}, pd.DataFrame(rows)


def _frames_for(data_root: Path, subsets: list[str]) -> pd.DataFrame:
    return load_processed(data_root, sorted(set(subsets)), "train")


def freeze_stage(cfg: dict[str, Any], split: dict, data_root: Path, out: Path) -> dict[str, Any]:
    """Run the development streams and write the frozen configuration BEFORE policy runs."""
    d = cfg["dev"]
    dev_cfg = {
        **cfg,
        "stream": {**cfg["stream"], **{k: d[k] for k in ("old_subset", "new_subset")}},
    }
    frames = _frames_for(data_root, [d["old_subset"], d["new_subset"]])
    diag: dict[str, dict[str, Any]] = {}
    for kind in ("shifted", "control"):
        stream = build_stream(kind, split, dev_cfg["stream"], int(d["seed"]))
        sim = Simulator(
            frames, stream, split["split_id"], dev_cfg, out / "dev" / kind, tracker=None
        )
        diag[kind] = sim.diagnose()
        write_json(out / "dev" / f"{kind}_manifest.json", stream_manifest(stream))
        log.info("dev stream %s diagnosed (%d batches)", kind, len(stream.batches))
    selected, table = select_thresholds(diag, cfg)
    table.to_csv(out / "dev_threshold_grid.csv", index=False)
    batch_rows = []
    for kind, v in diag.items():
        for i, (psi, ratio) in enumerate(zip(v["psi"], v["arrival_ratio"], strict=True)):
            batch_rows.append(
                {
                    "stream": kind,
                    "batch": i,
                    "domain": v["domains"][i],
                    "n_features_psi_gt_0.2": None if psi is None else int((psi > 0.2).sum()),
                    "max_psi": None if psi is None else float(psi.max()),
                    "arrival_rmse_ratio": ratio,
                }
            )
    pd.DataFrame(batch_rows).to_csv(out / "dev_batch_statistics.csv", index=False)
    frozen = {
        "frozen_at": utc_now(),
        "drift": selected["drift"],
        "performance": selected["performance"],
        "status": selected["status"],
        "gates": cfg.get("gates", {}),
        "eligibility": cfg.get("eligibility", {}),
        "periodic_every": cfg.get("periodic_every", 5),
        "dev_stream_seed": d["seed"],
        "dev_subsets": [d["old_subset"], d["new_subset"]],
    }
    frozen["sha256"] = json_hash({k: v for k, v in frozen.items() if k != "frozen_at"})
    write_json(out / "frozen_config.json", frozen)
    return frozen


# --------------------------------------------------------------------------- policy stage
def run_stream(
    kind: str,
    seed: int,
    frames: pd.DataFrame,
    split: dict,
    cfg: dict[str, Any],
    out: Path,
    tracker: Tracker,
) -> dict[str, Any]:
    stream = build_stream(kind, split, cfg["stream"], seed)
    set_seed(seed)
    sim = Simulator(
        frames, stream, split["split_id"], cfg, out / "work" / f"{kind}_s{seed}", tracker
    )
    init_dir = sim.prepare()
    if tracker.enabled:
        tracker.log_initial(
            kind, seed, init_dir, _manifest(init_dir)["rul"]["validation"], list(cfg["policies"])
        )
    write_json(out / "streams" / f"{kind}_s{seed}.json", stream_manifest(stream))
    results = {}
    for pol in cfg["policies"]:
        t0 = time.perf_counter()
        results[pol] = sim.run(pol)
        log.info("%s seed %d policy %s done in %.1fs", kind, seed, pol, time.perf_counter() - t0)
    return {"stream": stream, "results": results}


def _manifest(release_dir: Path) -> dict[str, Any]:
    import json

    return json.loads((Path(release_dir) / "manifest.json").read_text())


def _comparisons(done: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    stream = done["stream"]
    pairs = [("A", "B"), ("A", "C"), ("B", "C")]
    for ref, alt in pairs:
        if ref not in done["results"] or alt not in done["results"]:
            continue
        for dom in ("old", "new"):
            ci = bootstrap_rmse_gain(
                done["results"][ref]["final_endpoints"][dom],
                done["results"][alt]["final_endpoints"][dom],
                n_boot=1000,
                seed=stream.seed,
            )
            rows.append(
                {
                    "stream": stream.name,
                    "seed": stream.seed,
                    "cohort": f"eval_{dom}",
                    "comparison": f"{ref}->{alt}",
                    "rmse_gain": ci["gain"],
                    "ci_low": ci["ci_low"],
                    "ci_high": ci["ci_high"],
                    "ci_excludes_zero": bool(ci["ci_low"] > 0 or ci["ci_high"] < 0),
                }
            )
    return rows


# --------------------------------------------------------------------------- charts
def _timeline_chart(
    tl: pd.DataFrame, column: str, title: str, ylabel: str, path: Path, onset: int | None
) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    table = []
    mean = tl.groupby(["policy", "batch"])[column].mean().reset_index()
    for i, pol in enumerate(sorted(tl["policy"].unique())):
        sub = mean[mean["policy"] == pol]
        ax.plot(sub["batch"], sub[column], color=P.SERIES[i], label=f"{pol} {POLICIES[pol]}")
        table.append(sub.assign(series=pol))
    if onset is not None:
        ax.axvline(onset - 0.5, color=P.INK_2, linewidth=1, linestyle=(0, (4, 3)))
        ax.annotate(
            "shift onset", (onset - 0.4, ax.get_ylim()[1]), color=P.INK_2, fontsize=8, va="top"
        )
    ax.set_title(title, loc="left")
    ax.set_xlabel("arrival batch")
    ax.set_ylabel(ylabel)
    ax.legend(loc="best")
    P.save(fig, path, pd.concat(table, ignore_index=True))


def make_charts(timeline: pd.DataFrame, summary: pd.DataFrame, out: Path) -> None:
    for stream, tl in timeline.groupby("stream"):
        onset = tl["domain"].eq("new").idxmax() if (tl["domain"] == "new").any() else None
        onset = int(tl.loc[onset, "batch"]) if onset is not None else None
        n = tl["seed"].nunique()
        _timeline_chart(
            tl,
            "preq_rmse",
            f"{stream}: prequential RMSE per arrival batch (mean of {n} seeds)",
            "RMSE (cycles)",
            out / f"timeline_{stream}_prequential_rmse.png",
            onset,
        )
        _timeline_chart(
            tl,
            "eval_new_rmse",
            f"{stream}: deployed model on reserved new-domain engines",
            "RMSE (cycles)",
            out / f"timeline_{stream}_eval_new_rmse.png",
            onset,
        )
        _timeline_chart(
            tl,
            "eval_old_rmse",
            f"{stream}: deployed model on reserved old-domain engines",
            "RMSE (cycles)",
            out / f"timeline_{stream}_eval_old_rmse.png",
            onset,
        )
        cost = (
            summary[summary["stream"] == stream]
            .groupby("policy")["train_cpu_s"]
            .agg(["mean", "std"])
        )
        P.hbar(
            [f"{p} {POLICIES[p]}" for p in cost.index],
            cost["mean"].to_numpy(),
            f"{stream}: training + gating CPU seconds (mean of {n} seeds)",
            "CPU seconds (proxy for cost; not money)",
            out / f"cost_{stream}.png",
            errors=cost["std"].fillna(0).to_numpy(),
        )


# --------------------------------------------------------------------------- entry point
def run_retraining(cfg: dict[str, Any], data_root: Path, output_dir: Path) -> Path:
    run_id = new_run_id(cfg["name"])
    out = Path(output_dir) / run_id
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    split = load_split(data_root / cfg["split_file"])
    frozen = freeze_stage(cfg, split, data_root, out)
    log.info("frozen configuration %s (%s)", frozen["sha256"][:12], frozen["status"])
    sim_cfg = {
        **cfg,
        "drift": frozen["drift"],
        "performance": frozen["performance"],
    }
    s = cfg["stream"]
    frames = _frames_for(data_root, [s["old_subset"], s["new_subset"]])
    tracker = Tracker(
        f"sqlite:///{(out / 'mlflow.db').resolve()}"
        if cfg.get("mlflow", {}).get("enabled")
        else None,
        run_id,
        {"split_id": split["split_id"], "frozen_config_sha256": frozen["sha256"]},
        artifact_root=out / "mlflow_artifacts",
    )
    timeline, candidates, summaries, comparisons = [], [], [], []
    for kind in cfg["streams"]:
        for seed in cfg["seeds"]:
            done = run_stream(kind, int(seed), frames, split, sim_cfg, out, tracker)
            for pol, res in done["results"].items():
                timeline += res["timeline"]
                candidates += res["candidates"]
                summaries.append(summarize_run(res, done["stream"], pol))
                audit = out / "audit" / f"{kind}_s{seed}_{pol}"
                audit.mkdir(parents=True, exist_ok=True)
                for name in ("HISTORY.json", "CURRENT"):
                    src = Path(res["releases_dir"]) / name
                    if src.is_file():
                        (audit / name).write_text(src.read_text())
            comparisons += _comparisons(done)
            pd.DataFrame(timeline).to_csv(out / "timeline.csv", index=False)  # incremental
    tl, cand, summ = pd.DataFrame(timeline), pd.DataFrame(candidates), pd.DataFrame(summaries)
    cmp_df = pd.DataFrame(comparisons)
    tl.to_csv(out / "timeline.csv", index=False)
    cand.to_csv(out / "candidates.csv", index=False)
    summ.to_csv(out / "summary_seed_level.csv", index=False)
    cmp_df.to_csv(out / "comparisons_paired_bootstrap.csv", index=False)
    keys = [
        "preq_rmse_all",
        "preq_rmse_post_onset",
        "final_new_rmse",
        "final_new_mae",
        "final_new_r2",
        "final_new_nasa_score_per_engine",
        "final_new_average_precision",
        "final_new_f1",
        "final_new_missed_events",
        "final_old_rmse",
        "final_old_nasa_score_per_engine",
        "final_old_average_precision",
        "n_candidates",
        "n_promotions",
        "n_rejections",
        "n_rollbacks",
        "train_cpu_s",
        "train_wall_s",
        "train_rows",
        "waiting_batches",
        "drift_trigger_batches",
        "false_drift_trigger_batches",
        "drift_detection_delay_batches",
    ]
    present = [k for k in keys if k in summ.columns]
    agg = summ.groupby(["stream", "policy", "name"])[present].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg.reset_index().to_csv(out / "summary_by_policy.csv", index=False)
    make_charts(tl, summ, out / "plots")
    registry = tracker.export_registry(out / "registry_export.json")
    write_json(
        out / "run.json",
        {
            "run_id": run_id,
            "config": cfg,
            "frozen_config_sha256": frozen["sha256"],
            "frozen_status": frozen["status"],
            "split_id": split["split_id"],
            "git_sha": git_sha(),
            "versions": package_versions(),
            "hardware": hardware_info(),
            "wall_seconds": time.perf_counter() - t_start,
            "mlflow_runs": len(registry.get("runs", [])) if registry else 0,
            "mlflow_registered_models": len(registry.get("models", [])) if registry else 0,
            "official_test_used": False,
            "notes": "Gates, eligibility and policy parameters were fixed before policy runs; "
            "decisions use matured labels and validation cohorts only.",
        },
    )
    log.info("retraining experiment written to %s", out)
    return out


__all__ = ["run_retraining", "freeze_stage", "select_thresholds", "make_charts"]

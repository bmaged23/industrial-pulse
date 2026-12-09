"""Task 3 experiment driver: explanations for the RUL and anomaly models plus the mandatory
sensor feature-selection study.

Inputs are a frozen Task 1 tabular run (and optionally a sequence run). Everything is computed
on training/validation engines; the official test is scored only for the locked feature-selection
choice, after `selection.json` has been written.
"""

from __future__ import annotations

import json
import logging
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from industrial_pulse.data.cmapss import terminal_rows
from industrial_pulse.data.prepare import load_processed
from industrial_pulse.data.splits import load_split
from industrial_pulse.evaluation import plotting as P
from industrial_pulse.evaluation.classification import (
    calibrate_threshold,
    proxy_labels,
    ranking_metrics,
    threshold_metrics,
)
from industrial_pulse.evaluation.endpoints import select_rows
from industrial_pulse.evaluation.metrics import regression_report
from industrial_pulse.features.pipeline import FeatureConfig, FeaturePipeline, cap_target
from industrial_pulse.models.rul import build_model, fit_model
from industrial_pulse.training.rul_tabular import split_frames
from industrial_pulse.utils.runinfo import (
    file_hash,
    new_run_id,
    run_metadata,
    utc_now,
    write_json,
)
from industrial_pulse.xai.attribution import (
    additivity_error,
    donor_permutation,
    engine_balanced_importance,
    explanation_records,
    group_by_sensor,
    sensor_of,
    template_text,
    tree_shap,
)

log = logging.getLogger(__name__)


def _window_of(feature: str) -> str:
    if "__" not in feature:
        return "setting"
    stat = feature.split("__", 1)[1]
    digits = "".join(ch for ch in stat if ch.isdigit())
    return "current" if stat == "cur" else f"w{digits}"


def _verified_pickle(path: Path, sha: str):
    if file_hash(path) != sha:
        raise ValueError(f"Checksum mismatch for {path}")
    with path.open("rb") as fh:
        return pickle.load(fh)  # noqa: S301 - checksum verified


def engine_sample(frame: pd.DataFrame, per_engine: int, seed: int) -> pd.DataFrame:
    parts = []
    for i, (_, g) in enumerate(frame.groupby("engine_key", sort=True)):
        parts.append(g.sample(min(per_engine, len(g)), random_state=seed + i))
    return pd.concat(parts).sort_values(["engine_key", "cycle"]).reset_index(drop=True)


# --------------------------------------------------------------------------- RUL tree model
def explain_rul_tree(ctx: dict[str, Any], cfg: dict[str, Any], out: Path) -> dict[str, Any]:
    model, names = ctx["model"], ctx["names"]
    tr, va, va_end = ctx["tr"], ctx["va"], ctx["va_end"]
    seed = cfg["seed"]
    bg = tr[names].sample(cfg["background_size"], random_state=seed).to_numpy(np.float32)
    ex = engine_sample(va, cfg["explain_per_engine"], seed)
    X = ex[names].to_numpy(np.float32)
    t0 = time.perf_counter()
    res = tree_shap(model, bg, X, output="raw")
    raw = np.asarray(model.predict(X), float)
    add_err = additivity_error(res["base"], res["values"], raw)
    phi = res["values"]
    signed_g, abs_g, sensors = group_by_sensor(phi, names)
    imp = engine_balanced_importance(abs_g, ex["engine_key"].to_numpy())
    glob = pd.DataFrame({"sensor": sensors, "mean_abs_shap_cycles": imp}).sort_values(
        "mean_abs_shap_cycles", ascending=False
    )
    glob.to_csv(out / "rul_global_importance_by_sensor.csv", index=False)
    P.hbar(
        glob["sensor"].head(15),
        glob["mean_abs_shap_cycles"].head(15),
        "RUL model: global importance by sensor",
        "engine-balanced mean |SHAP| (cycles, absolute sum of derived features)",
        out / "rul_global_importance_by_sensor.png",
    )
    # Time-window view: importance by window length (sum of |SHAP| over sensors).
    windows = [_window_of(f) for f in names]
    wdf = pd.DataFrame(np.abs(phi), columns=names)
    by_window = wdf.T.groupby(windows).sum().T
    w_imp = engine_balanced_importance(by_window.to_numpy(), ex["engine_key"].to_numpy())
    wtab = pd.DataFrame({"window": by_window.columns, "mean_abs_shap_cycles": w_imp})
    P.hbar(
        wtab["window"],
        wtab["mean_abs_shap_cycles"],
        "RUL model: importance by feature time window",
        "engine-balanced mean |SHAP| (cycles)",
        out / "rul_importance_by_window.png",
    )
    # sensor x window matrix
    sens = [sensor_of(f) for f in names]
    mat = (
        pd.DataFrame({"sensor": sens, "window": windows, "v": np.abs(phi).mean(axis=0)})
        .pivot_table(index="sensor", columns="window", values="v", aggfunc="sum")
        .fillna(0.0)
    )
    order = [c for c in ["current", "w5", "w10", "w20", "w30", "setting"] if c in mat.columns]
    mat = mat[order].loc[glob["sensor"]]
    P.heatmap(
        mat.to_numpy(),
        list(mat.index),
        order,
        "RUL model: mean |SHAP| by sensor and window",
        "feature window",
        out / "rul_sensor_window_heatmap.png",
        "mean |SHAP| (cycles)",
    )
    # Beeswarm (top engineered features), coloured on the single-hue ramp.
    import matplotlib.pyplot as plt
    import shap

    shap.summary_plot(
        phi,
        ex[names],
        feature_names=names,
        max_display=15,
        show=False,
        cmap=P.BLUE_RAMP,
        rng=np.random.default_rng(seed),
    )
    plt.title("RUL model: SHAP values of top engineered features (cycles)", loc="left")
    P.save(plt.gcf(), out / "rul_beeswarm.png")

    # Local explanation for a documented sample: the latest sampled endpoint of the first
    # validation engine (sorted keys) - chosen by rule, not by inspecting results.
    first = sorted(va_end["engine_key"].unique())[0]
    row = va_end[va_end["engine_key"] == first].sort_values("cycle").iloc[[-1]]
    xr = row[names].to_numpy(np.float32)
    loc = tree_shap(model, bg, xr, output="raw")
    s_loc, _, sensors_loc = group_by_sensor(loc["values"], names)
    pred_raw = float(model.predict(xr)[0])
    recs = explanation_records(
        engine_id=first,
        cycle=int(row["cycle"].iloc[0]),
        model_version=ctx["model_version"],
        output_space="rul_cycles_unclipped",
        prediction=pred_raw,
        baseline=loc["base"],
        feature_ids=sensors_loc,
        phi=s_loc[0],
        method="tree_shap_interventional_grouped_by_sensor",
        background_version=f"train_sample_{cfg['background_size']}_seed{seed}",
    )
    write_json(out / "local_explanation_records.json", recs)
    (out / "local_explanation_template.txt").write_text(template_text(recs) + "\n")
    top = pd.DataFrame(recs).head(10)
    P.hbar(
        top["feature_id"],
        top["signed_attribution"],
        f"Local explanation {first} @ cycle {int(row['cycle'].iloc[0])}: "
        f"baseline {loc['base']:.1f} -> {pred_raw:.1f} cycles",
        "signed SHAP, summed per sensor (cycles); red lowers predicted RUL",
        out / "rul_local_waterfall.png",
        signed=True,
        note=f"True RUL at this cycle: {int(row['rul'].iloc[0])} (validation engine, for audit).",
    )
    return {
        "shap_rows": len(X),
        "shap_seconds": round(time.perf_counter() - t0, 1),
        "additivity_max_abs_error": add_err,
        "base_value": res["base"],
        "local_sample": {"engine_key": first, "cycle": int(row["cycle"].iloc[0])},
        "top_sensors": glob["sensor"].head(10).tolist(),
        "ranking_global": glob,
    }


def permutation_importance(
    ctx: dict[str, Any], cfg: dict[str, Any], out: Path, ranking: list[str]
) -> pd.DataFrame:
    """Whole-trajectory donor permutation of each sensor group (all derived columns)."""
    model, names, va = ctx["model"], ctx["names"], ctx["va"]
    ends = ctx["endpoints"]
    base_end = select_rows(va, ends)
    y = base_end["rul"].to_numpy(float)
    base_rmse = regression_report(
        y, np.clip(model.predict(base_end[names].to_numpy(np.float32)), 0, None)
    )["rmse"]
    rows = []
    for sensor in ranking:
        cols = [f for f in names if sensor_of(f) == sensor]
        incs = []
        for r in range(cfg["permutation_repeats"]):
            perm = donor_permutation(va, cols, np.random.default_rng(1000 + r))
            pe = select_rows(perm, ends)
            pred = np.clip(model.predict(pe[names].to_numpy(np.float32)), 0, None)
            incs.append(regression_report(y, pred)["rmse"] - base_rmse)
        rows.append(
            {
                "sensor": sensor,
                "rmse_increase_mean": np.mean(incs),
                "rmse_increase_std": np.std(incs),
            }
        )
    tab = pd.DataFrame(rows).sort_values("rmse_increase_mean", ascending=False)
    tab["baseline_rmse"] = base_rmse
    tab.to_csv(out / "rul_permutation_importance.csv", index=False)
    P.hbar(
        tab["sensor"],
        tab["rmse_increase_mean"],
        "RUL model: permutation importance (whole-trajectory donor shuffle)",
        f"validation RMSE increase (cycles); baseline RMSE {base_rmse:.2f}",
        out / "rul_permutation_importance.png",
        errors=tab["rmse_increase_std"],
        note="Correlated sensors can mask each other's importance.",
    )
    return tab


def pdp_ice(ctx: dict[str, Any], cfg: dict[str, Any], out: Path, features: list[str]) -> list[dict]:
    model, names, tr, va_end = ctx["model"], ctx["names"], ctx["tr"], ctx["va_end"]
    rows = va_end.sample(min(cfg["ice_rows"], len(va_end)), random_state=cfg["seed"])
    X = rows[names].to_numpy(np.float32)
    summary = []
    for feat in features:
        j = names.index(feat)
        grid = np.quantile(tr[feat].to_numpy(), np.linspace(0.05, 0.95, cfg["pdp_grid"]))
        ice = np.zeros((len(X), len(grid)))
        for g, v in enumerate(grid):
            Xg = X.copy()
            Xg[:, j] = v
            ice[:, g] = model.predict(Xg)
        pdp = ice.mean(axis=0)
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        for i in range(len(X)):
            ax.plot(grid, ice[i], color=P.SERIES[0], alpha=0.15, linewidth=1)
        ax.plot(grid, pdp, color="#0e3d7e", linewidth=2.5, label="PDP (mean of ICE)")
        ax.plot([], [], color=P.SERIES[0], alpha=0.4, linewidth=1, label=f"ICE ({len(X)} rows)")
        ax.legend(loc="best")
        ax.set_title(f"PDP / ICE for {feat} (training 5-95% quantiles)", loc="left")
        ax.set_xlabel(f"{feat} (normalised units)")
        ax.set_ylabel("predicted RUL (cycles, unclipped)")
        table = pd.DataFrame({"grid": grid, "pdp": pdp})
        P.save(fig, out / f"pdp_ice_{feat}.png", table)
        summary.append({"feature": feat, "pdp_range_cycles": float(pdp.max() - pdp.min())})
    return summary


def lime_study(ctx: dict[str, Any], cfg: dict[str, Any], out: Path, sample: dict) -> dict:
    from lime.lime_tabular import LimeTabularExplainer

    model, names, tr, va_end = ctx["model"], ctx["names"], ctx["tr"], ctx["va_end"]
    train_sample = tr[names].sample(min(2000, len(tr)), random_state=cfg["seed"]).to_numpy()
    row = va_end[
        (va_end["engine_key"] == sample["engine_key"]) & (va_end["cycle"] == sample["cycle"])
    ]
    x = row[names].to_numpy(float)[0]

    def predict(Z):
        return model.predict(np.asarray(Z, dtype=np.float32))

    tops, scores, weights = [], [], None
    for s in cfg["lime_seeds"]:
        explainer = LimeTabularExplainer(
            train_sample,
            feature_names=names,
            mode="regression",
            random_state=s,
            discretize_continuous=True,
        )
        exp = explainer.explain_instance(
            x, predict, num_features=10, num_samples=cfg["lime_samples"]
        )
        local = sorted(next(iter(exp.local_exp.values())), key=lambda t: -abs(t[1]))
        tops.append({names[i] for i, _ in local[:5]})
        scores.append(float(exp.score))
        if weights is None:
            weights = pd.DataFrame(exp.as_list(), columns=["condition", "weight"])
    jacc = [len(a & b) / len(a | b) for i, a in enumerate(tops) for b in tops[i + 1 :] if a | b]
    weights.to_csv(out / "lime_weights_seed0.csv", index=False)
    P.hbar(
        weights["condition"],
        weights["weight"],
        f"LIME surrogate ({sample['engine_key']} @ {sample['cycle']}, seed {cfg['lime_seeds'][0]})",
        "local linear weight (cycles per unit indicator)",
        out / "lime_weights_seed0.png",
        signed=True,
    )
    return {
        "local_r2_fidelity": scores,
        "local_r2_mean": float(np.mean(scores)),
        "top5_jaccard_mean": float(np.mean(jacc)) if jacc else float("nan"),
        "seeds": cfg["lime_seeds"],
    }


# --------------------------------------------------------------------------- anomaly models
def explain_anomaly(ctx: dict[str, Any], cfg: dict[str, Any], out: Path) -> dict[str, Any]:
    from lightgbm import LGBMClassifier

    from industrial_pulse.models.anomaly import DenseAutoencoderDetector

    acfg = cfg["anomaly"]
    frames, seed = ctx["frames"], cfg["seed"]
    pipe = FeaturePipeline(FeatureConfig.from_dict(acfg["features"])).fit(frames["train"])
    names = pipe.feature_names_
    tr, va = pipe.transform(frames["train"]), pipe.transform(frames["validation"])
    scaler = StandardScaler().fit(tr[names].to_numpy())
    Xtr, Xva = scaler.transform(tr[names].to_numpy()), scaler.transform(va[names].to_numpy())
    H = acfg["horizon"]
    ytr, yva = proxy_labels(tr["rul"], H), proxy_labels(va["rul"], H)
    clf = LGBMClassifier(random_state=seed, n_jobs=4, verbose=-1, **acfg["params"]).fit(Xtr, ytr)
    rng = np.random.default_rng(seed)
    bg = Xtr[rng.choice(len(Xtr), cfg["background_size"], replace=False)]
    ex = engine_sample(va.assign(_i=np.arange(len(va))), cfg["explain_per_engine"], seed)
    Xe = Xva[ex["_i"].to_numpy()]
    res = tree_shap(clf, bg, Xe, output="raw")
    raw = clf.predict(Xe, raw_score=True)
    add_err = additivity_error(res["base"], res["values"], raw)
    _, abs_g, sensors = group_by_sensor(res["values"], names)
    imp = engine_balanced_importance(abs_g, ex["engine_key"].to_numpy())
    glob = pd.DataFrame({"sensor": sensors, "mean_abs_shap_logodds": imp}).sort_values(
        "mean_abs_shap_logodds", ascending=False
    )
    glob.to_csv(out / "anomaly_global_importance_by_sensor.csv", index=False)
    P.hbar(
        glob["sensor"].head(15),
        glob["mean_abs_shap_logodds"].head(15),
        f"Near-failure classifier (RUL <= {H}): importance by sensor",
        "engine-balanced mean |SHAP| in log-odds space",
        out / "anomaly_global_importance_by_sensor.png",
    )
    # Permutation: average-precision decrease on validation rows.
    base_ap = ranking_metrics(yva, clf.predict_proba(Xva)[:, 1])["average_precision"]
    perm_rows = []
    for sensor in glob["sensor"]:
        cols = [i for i, f in enumerate(names) if sensor_of(f) == sensor]
        decs = []
        for r in range(cfg["permutation_repeats"]):
            vperm = donor_permutation(
                va[["engine_key", "cycle"]].join(
                    pd.DataFrame(Xva[:, cols], columns=[names[i] for i in cols])
                ),
                [names[i] for i in cols],
                np.random.default_rng(2000 + r),
            )
            Xp = Xva.copy()
            Xp[:, cols] = vperm[[names[i] for i in cols]].to_numpy()
            decs.append(
                base_ap - ranking_metrics(yva, clf.predict_proba(Xp)[:, 1])["average_precision"]
            )
        perm_rows.append(
            {"sensor": sensor, "ap_decrease_mean": np.mean(decs), "ap_decrease_std": np.std(decs)}
        )
    perm = pd.DataFrame(perm_rows).sort_values("ap_decrease_mean", ascending=False)
    perm["baseline_ap"] = base_ap
    perm.to_csv(out / "anomaly_permutation_importance.csv", index=False)
    # Dense autoencoder: per-sensor reconstruction error (no TreeSHAP for autoencoders).
    healthy = tr["rul"].to_numpy() > acfg.get("healthy_min_rul", 80)
    ae = DenseAutoencoderDetector(seed=seed, epochs=30).fit(Xtr[healthy])
    err = ae.per_feature_error(Xva)
    err_g = pd.DataFrame(err, columns=[sensor_of(f) for f in names]).T.groupby(level=0).mean().T
    near = va["rul"].to_numpy() <= H
    calm = va["rul"].to_numpy() > acfg.get("healthy_min_rul", 80)
    ratio = (err_g[near].mean() / err_g[calm].mean().replace(0, np.nan)).sort_values(
        ascending=False
    )
    ae_tab = pd.DataFrame(
        {
            "sensor": ratio.index,
            "error_near_failure": err_g[near].mean()[ratio.index].to_numpy(),
            "error_healthy": err_g[calm].mean()[ratio.index].to_numpy(),
            "ratio": ratio.to_numpy(),
        }
    )
    ae_tab.to_csv(out / "autoencoder_per_sensor_error.csv", index=False)
    P.hbar(
        ae_tab["sensor"].head(15),
        ae_tab["ratio"].head(15),
        "Dense autoencoder: reconstruction error near failure vs healthy",
        f"mean per-sensor error ratio (RUL <= {H} vs RUL > {acfg.get('healthy_min_rul', 80)})",
        out / "autoencoder_per_sensor_error.png",
    )
    return {
        "additivity_max_abs_error_logodds": add_err,
        "output_space": "log-odds (raw margin); probabilities not explained",
        "validation_ap": base_ap,
        "top_sensors": glob["sensor"].head(10).tolist(),
        "permutation_top": perm["sensor"].head(5).tolist(),
        "autoencoder_top_ratio": ae_tab["sensor"].head(5).tolist(),
    }


# --------------------------------------------------------------------------- sequence model
def explain_sequence(seq_run: Path, cfg: dict[str, Any], frames, out: Path) -> dict[str, Any]:
    import torch

    from industrial_pulse.features.pipeline import make_windows
    from industrial_pulse.training.rul_sequence import TARGET_SCALE, load_checkpoint
    from industrial_pulse.xai.temporal import (
        integrated_gradients,
        occlusion_fidelity,
        sensor_window_occlusion,
        window_occlusion,
    )

    meta = json.loads((seq_run / "run.json").read_text())
    fam = cfg["sequence_family"]
    sinfo = meta["families"][fam]["seeds"][str(cfg["seed"])]
    model = load_checkpoint(seq_run / "models" / sinfo["checkpoint"], sinfo["sha256"])
    pipe = FeaturePipeline.load(
        seq_run / "models" / "feature_pipeline.pkl", expected_sha256=meta["feature_pipeline_sha256"]
    )
    channels, W = meta["channels"], meta["window"]
    ends = pd.read_csv(seq_run / "validation_endpoints.csv")
    ends = ends.groupby("engine_key").tail(cfg["sequence_endpoints_per_engine"])
    X, M, e = make_windows(pipe.normalize(frames["validation"]), channels, W, ends)
    # Healthy reference: mean of full training windows with RUL > 80 (training engines only).
    tr_norm = pipe.normalize(frames["train"])
    ftr = frames["train"]
    h_min = cfg.get("sequence_healthy_min_rul", 80)
    healthy_ends = ftr.loc[(ftr["rul"] > h_min) & (ftr["cycle"] >= W), ["engine_key", "cycle"]]
    if healthy_ends.empty:
        raise ValueError(f"No full training windows with RUL > {h_min} for the IG baseline")
    Xh, Mh, _ = make_windows(tr_norm, channels, W, healthy_ends)
    base_healthy = Xh[Mh.all(axis=1)].mean(axis=0)
    base_zero = np.zeros_like(base_healthy)  # = training mean reading in normalised space
    torch.set_num_threads(cfg.get("n_threads", 8))
    t0 = time.perf_counter()
    attr_h, delta_h = integrated_gradients(model, X, M, base_healthy, cfg["ig_steps"])
    attr_z, delta_z = integrated_gradients(model, X, M, base_zero, cfg["ig_steps"])
    ig_s = time.perf_counter() - t0
    scale = TARGET_SCALE  # model output units -> cycles
    attr_h, attr_z = attr_h * scale, attr_z * scale
    if not (np.isfinite(attr_h).all() and np.isfinite(attr_z).all()):
        raise FloatingPointError("non-finite Integrated Gradients attributions")
    heat = np.abs(attr_h).mean(axis=0).T  # channels x time
    tcols = [f"t-{W - 1 - i}" if i < W - 1 else "t" for i in range(W)]
    P.heatmap(
        heat,
        channels,
        tcols,
        f"{fam.upper()} Integrated Gradients: mean |attribution| by sensor and time",
        "cycle relative to prediction time",
        out / "sequence_ig_heatmap.png",
        "mean |IG| (cycles)",
    )
    sens_h = np.abs(attr_h).sum(axis=1).mean(axis=0)
    sens_z = np.abs(attr_z).sum(axis=1).mean(axis=0)
    from scipy.stats import spearmanr

    rho_baselines = float(spearmanr(sens_h, sens_z).statistic)
    occl = {}
    for width in cfg["occlusion_widths"]:
        ch, spans = window_occlusion(model, X, M, base_healthy, width=width)
        ch = ch * scale
        fid = occlusion_fidelity(model, X, M, base_healthy, ch / scale, spans, seed=cfg["seed"])
        ig_win = np.array([np.abs(attr_h[:, a:b]).sum(axis=(1, 2)).mean() for a, b in spans])
        occ_win = np.abs(ch).mean(axis=0)
        rho = float(spearmanr(ig_win, occ_win).statistic) if len(spans) > 2 else float("nan")
        occl[f"width_{width}"] = {
            "spans": spans,
            "mean_abs_change_cycles": occ_win.tolist(),
            "ig_window_mass_cycles": ig_win.tolist(),
            "spearman_ig_vs_occlusion": rho,
            "fidelity_top_vs_random_abs_change_cycles": {k: v * scale for k, v in fid.items()},
        }
    s_occ = np.abs(sensor_window_occlusion(model, X, M, base_healthy)).mean(axis=0) * scale
    rho_sensor = float(spearmanr(sens_h, s_occ).statistic)
    tab = pd.DataFrame(
        {
            "sensor": channels,
            "ig_healthy_baseline": sens_h,
            "ig_zero_baseline": sens_z,
            "sensor_occlusion_abs_change": s_occ,
        }
    ).sort_values("ig_healthy_baseline", ascending=False)
    tab.to_csv(out / "sequence_sensor_attribution.csv", index=False)
    P.hbar(
        tab["sensor"],
        tab["ig_healthy_baseline"],
        f"{fam.upper()} IG importance by sensor (healthy baseline)",
        "mean over samples of sum |IG| over the window (cycles)",
        out / "sequence_ig_by_sensor.png",
    )
    w5 = occl.get("width_5")
    if w5:
        lbl = [f"{a}-{b - 1}" for a, b in w5["spans"]]
        P.hbar(
            lbl,
            w5["mean_abs_change_cycles"],
            f"{fam.upper()} temporal occlusion (5-cycle windows, healthy replacement)",
            "mean |prediction change| (cycles); window index 0 = oldest",
            out / "sequence_occlusion_w5.png",
        )
    return {
        "family": fam,
        "checkpoint": sinfo["checkpoint"],
        "n_samples": len(X),
        "ig_steps": cfg["ig_steps"],
        "ig_seconds": round(ig_s, 1),
        "ig_convergence_delta_cycles": {
            "healthy_mean": float(delta_h.mean() * scale),
            "healthy_max": float(delta_h.max() * scale),
            "zero_mean": float(delta_z.mean() * scale),
        },
        "spearman_sensor_rank_healthy_vs_zero_baseline": rho_baselines,
        "spearman_sensor_rank_ig_vs_sensor_occlusion": rho_sensor,
        "occlusion": occl,
        "top_sensors_ig": tab["sensor"].head(5).tolist(),
        "output_space": "RUL cycles (model output x 125, before clipping)",
    }


# --------------------------------------------------------------------------- feature selection
def cv_sensor_ranking(
    ctx: dict[str, Any], cfg: dict[str, Any], params: dict, family: str
) -> pd.DataFrame:
    """Train-only GroupKFold TreeSHAP ranking of sensor groups (no validation/test data)."""
    names, tr = ctx["names"], ctx["tr"]
    cap = ctx["target_cap"]
    gkf = GroupKFold(n_splits=cfg["selection"]["cv_folds"])
    fold_imps = []
    for k, (a, b) in enumerate(gkf.split(tr, groups=tr["engine_key"])):
        fa, fb = tr.iloc[a], tr.iloc[b]
        m = build_model(family, params, seed=cfg["seed"], n_jobs=8)
        fit_model(m, family, fa[names].to_numpy(np.float32), cap_target(fa["rul"].to_numpy(), cap))
        held = engine_sample(fb, cfg["selection"]["shap_rows_per_engine"], cfg["seed"] + k)
        bg = fa[names].sample(cfg["background_size"], random_state=k).to_numpy(np.float32)
        res = tree_shap(m, bg, held[names].to_numpy(np.float32))
        _, abs_g, sensors = group_by_sensor(res["values"], names)
        fold_imps.append(engine_balanced_importance(abs_g, held["engine_key"].to_numpy()))
    imp = np.mean(fold_imps, axis=0)
    rank = pd.DataFrame(
        {"sensor": sensors, "cv_mean_abs_shap": imp, "fold_std": np.std(fold_imps, axis=0)}
    )
    rank = rank[rank["sensor"].str.startswith("sensor_")]  # settings are retained separately
    return rank.sort_values("cv_mean_abs_shap", ascending=False).reset_index(drop=True)


def feature_selection(
    ctx: dict[str, Any], cfg: dict[str, Any], out: Path, params: dict, family: str
) -> dict:
    from lightgbm import LGBMClassifier

    scfg = cfg["selection"]
    frames, cap = ctx["frames"], ctx["target_cap"]
    base_fcfg = ctx["pipe"].config.to_dict()
    kept = list(ctx["pipe"].sensors_)
    rank = cv_sensor_ranking(ctx, cfg, params, family)
    rank.to_csv(out / "selection_cv_ranking.csv", index=False)
    ranked = rank["sensor"].tolist()
    sizes = [k for k in scfg["sizes"] if k < len(kept)]
    subsets: dict[str, list[str]] = {"full": kept}
    for k in sizes:
        subsets[f"top{k}"] = ranked[:k]
        for r in range(scfg["random_controls"]):
            rng = np.random.default_rng(100 + r)
            subsets[f"random{k}_r{r}"] = sorted(rng.choice(kept, size=k, replace=False).tolist())
    ends = ctx["endpoints"]
    acfg = cfg["anomaly"]
    rows = []
    for name, sensors in subsets.items():
        fc = FeatureConfig.from_dict({**base_fcfg, "sensors": sensors})
        pipe = FeaturePipeline(fc).fit(frames["train"])
        t0 = time.perf_counter()
        va_all = pipe.transform(frames["validation"])
        feat_ms = 1000 * (time.perf_counter() - t0) / len(va_all)
        tr = pipe.transform(frames["train"])
        va = select_rows(va_all, ends)
        nm = pipe.feature_names_
        # anomaly classifier on the same sensors (anomaly feature config, same subset)
        apipe = FeaturePipeline(
            FeatureConfig.from_dict({**acfg["features"], "sensors": sensors})
        ).fit(frames["train"])
        atr, ava = apipe.transform(frames["train"]), apipe.transform(frames["validation"])
        sc = StandardScaler().fit(atr[apipe.feature_names_].to_numpy())
        for seed in cfg["selection"]["seeds"]:
            m = build_model(family, params, seed=seed, n_jobs=8)
            fit_model(m, family, tr[nm].to_numpy(np.float32), cap_target(tr["rul"].to_numpy(), cap))
            t1 = time.perf_counter()
            pred = np.clip(m.predict(va[nm].to_numpy(np.float32)), 0, None)
            lat = 1000 * (time.perf_counter() - t1) / len(va)
            rep = regression_report(va["rul"], pred)
            clf = LGBMClassifier(random_state=seed, n_jobs=4, verbose=-1, **acfg["params"]).fit(
                sc.transform(atr[apipe.feature_names_].to_numpy()),
                proxy_labels(atr["rul"], acfg["horizon"]),
            )
            s = clf.predict_proba(sc.transform(ava[apipe.feature_names_].to_numpy()))[:, 1]
            yv = proxy_labels(ava["rul"], acfg["horizon"])
            thr = calibrate_threshold(yv, s, 0.05)
            rows.append(
                {
                    "subset": name,
                    "n_sensors": len(sensors),
                    "sensors": " ".join(sensors),
                    "seed": seed,
                    **{k: rep[k] for k in ("mae", "rmse", "r2", "nasa_score")},
                    "anomaly_val_ap": ranking_metrics(yv, s)["average_precision"],
                    "anomaly_val_f1_at_val_threshold": threshold_metrics(yv, s >= thr)["f1"],
                    "n_features": len(nm),
                    "model_bytes": len(pickle.dumps(m)),
                    "latency_ms_per_row": lat,
                    "feature_ms_per_row": feat_ms,
                }
            )
        log.info("selection subset %s done", name)
    res = pd.DataFrame(rows)
    res.to_csv(out / "selection_validation_seed_level.csv", index=False)
    summ = (
        res.groupby(["subset", "n_sensors"], sort=False)[
            [
                "rmse",
                "mae",
                "r2",
                "nasa_score",
                "anomaly_val_ap",
                "latency_ms_per_row",
                "feature_ms_per_row",
                "model_bytes",
            ]
        ]
        .agg(["mean", "std"])
        .round(4)
    )
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index()
    summ.to_csv(out / "selection_validation_summary.csv", index=False)
    plot = summ.copy()
    P.hbar(
        plot["subset"],
        plot["rmse_mean"],
        "Feature selection: validation RMSE by sensor subset (3 seeds)",
        "validation RMSE (cycles, raw labels, sampled cutoffs)",
        out / "selection_validation_rmse.png",
        errors=plot["rmse_std"],
    )
    # Frozen rule: smallest ranked subset within tolerance of the full set, else full.
    full = summ.loc[summ["subset"] == "full", "rmse_mean"].iloc[0]
    chosen = "full"
    for k in sorted(sizes):
        r = summ.loc[summ["subset"] == f"top{k}", "rmse_mean"].iloc[0]
        if r <= full * (1 + scfg["tolerance"]):
            chosen = f"top{k}"
            break
    selection = {
        "rule": f"smallest top-k with mean validation RMSE <= full x (1 + {scfg['tolerance']})",
        "selected": chosen,
        "sensors": subsets[chosen],
        "full_sensors": kept,
        "zero_variance_sensors_dropped_on_train": ctx["pipe"].dropped_sensors_,
        "sizes_evaluated": sizes,
        "locked_at": utc_now(),
        "note": "Selected on validation only; no claim that a physical sensor can be removed.",
    }
    write_json(out / "selection.json", selection)
    # Only now, after locking: official test terminal endpoints for full vs selected.
    test_rows = []
    for name in dict.fromkeys(["full", chosen]):
        sensors = subsets[name]
        fc = FeatureConfig.from_dict({**base_fcfg, "sensors": sensors})
        pipe = FeaturePipeline(fc).fit(frames["train"])
        tr = pipe.transform(frames["train"])
        nm = pipe.feature_names_
        for subset in ctx["subsets"]:
            test = terminal_rows(pipe.transform(load_processed(ctx["data_root"], [subset], "test")))
            for seed in cfg["selection"]["seeds"]:
                m = build_model(family, params, seed=seed, n_jobs=8)
                fit_model(
                    m, family, tr[nm].to_numpy(np.float32), cap_target(tr["rul"].to_numpy(), cap)
                )
                pred = np.clip(m.predict(test[nm].to_numpy(np.float32)), 0, None)
                test_rows.append(
                    {
                        "subset_sensors": name,
                        "cmapss_subset": subset,
                        "seed": seed,
                        **regression_report(test["rul"], pred),
                    }
                )
    pd.DataFrame(test_rows).to_csv(out / "selection_test_terminal.csv", index=False)
    return {**selection, "validation_summary": summ.to_dict(orient="records")}


# --------------------------------------------------------------------------- driver
def run_xai(
    cfg: dict[str, Any],
    data_root: Path,
    output_dir: Path,
    rul_run: Path,
    seq_run: Path | None = None,
) -> Path:
    run_id = new_run_id(cfg.get("name", "xai"))
    out = Path(output_dir) / run_id
    out.mkdir(parents=True, exist_ok=True)
    rul_run = Path(rul_run)
    meta = json.loads((rul_run / "run.json").read_text())
    rcfg = meta["config"]
    variant, family = cfg["variant"], cfg["family"]
    info = meta["variants"][variant]
    vdir = rul_run / "models" / variant
    pipe = FeaturePipeline.load(
        vdir / "feature_pipeline.pkl", expected_sha256=info["feature_pipeline_sha256"]
    )
    model = _verified_pickle(vdir / f"{family}.pkl", info["model_sha256"][family])
    split = load_split(data_root / rcfg["split_file"])
    frames = split_frames(load_processed(data_root, rcfg["subsets"], "train"), split)
    endpoints = pd.read_csv(rul_run / "validation_endpoints.csv")
    tr, va = pipe.transform(frames["train"]), pipe.transform(frames["validation"])
    ctx = {
        "pipe": pipe,
        "model": model,
        "names": pipe.feature_names_,
        "tr": tr,
        "va": va,
        "va_end": select_rows(va, endpoints),
        "endpoints": endpoints,
        "frames": frames,
        "target_cap": info.get("target_cap"),
        "model_version": f"{meta['run_id']}:{variant}:{family}",
        "subsets": rcfg["subsets"],
        "data_root": data_root,
    }
    t0 = time.perf_counter()
    summary: dict[str, Any] = {}
    rul = explain_rul_tree(ctx, cfg, out)
    ranking = rul.pop("ranking_global")
    summary["rul_tree"] = rul
    summary["permutation_top"] = (
        permutation_importance(ctx, cfg, out, ranking["sensor"].tolist())["sensor"].head(5).tolist()
    )
    bg = tr[ctx["names"]].sample(cfg["background_size"], random_state=1).to_numpy(np.float32)
    res = tree_shap(model, bg, ctx["va_end"][ctx["names"]].to_numpy(np.float32))
    abs_by_feat = np.abs(res["values"]).mean(axis=0)
    top_feats = [ctx["names"][i] for i in np.argsort(-abs_by_feat)[: cfg["pdp_features"]]]
    summary["pdp_ice"] = pdp_ice(ctx, cfg, out, top_feats)
    summary["lime"] = lime_study(ctx, cfg, out, rul["local_sample"])
    summary["anomaly"] = explain_anomaly(ctx, cfg, out)
    if seq_run:
        summary["sequence"] = explain_sequence(Path(seq_run), cfg, frames, out)
    params = info["best_params"][family]
    summary["feature_selection"] = feature_selection(ctx, cfg, out, params, family)
    write_json(out / "summary.json", summary)
    write_json(
        out / "run.json",
        run_metadata(
            run_id,
            cfg,
            rul_run=meta["run_id"],
            seq_run=str(seq_run) if seq_run else None,
            split_id=split["split_id"],
            wall_seconds=round(time.perf_counter() - t0, 1),
        ),
    )
    return out

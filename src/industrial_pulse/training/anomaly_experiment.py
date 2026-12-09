"""Task 2: proxy near-failure detection under controlled label scarcity.

Protocol (per subset, label fraction and seed):
1. Engine-level split from the shared manifest. Labels are revealed for a seeded random fraction
   of TRAIN engines only; hidden labels go to a separate audit file used after fitting.
2. Novelty baselines fitted on healthy-proxy rows (RUL > 80) of revealed engines.
3. K-Means pseudo-labelling: clusters fitted on all TRAIN inputs, mapped with revealed labels
   only; k and margin threshold frozen on validation pseudo-label accuracy.
4. Same classifier family trained from scratch: A revealed only; B revealed + accepted
   pseudo-labels (weight 1); C revealed + same pseudo-labels with reduced weights (scheme
   selected on validation); D all training labels (oracle reference).
5. Thresholds calibrated on validation (max F1 with FPR cap) and evaluated on independent
   holdout engines (rows + trajectories) and official test terminal endpoints.
"""

from __future__ import annotations

import logging
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from industrial_pulse.data.cmapss import terminal_rows
from industrial_pulse.data.prepare import load_processed
from industrial_pulse.data.splits import load_split
from industrial_pulse.evaluation.classification import (
    calibrate_threshold,
    proxy_labels,
    ranking_metrics,
    threshold_metrics,
    trajectory_metrics,
)
from industrial_pulse.features.pipeline import FeatureConfig, FeaturePipeline, make_windows
from industrial_pulse.models.anomaly import DETECTORS
from industrial_pulse.models.pseudo_label import (
    KMeansPseudoLabeler,
    cap_pseudo_mass,
    pseudo_weights,
)
from industrial_pulse.training.rul_tabular import split_frames
from industrial_pulse.utils.runinfo import json_hash, new_run_id, run_metadata, write_json

log = logging.getLogger(__name__)


class LabelLeakageError(AssertionError):
    pass


def reveal_engines(train_keys: list[str], fraction: float, seed: int) -> list[str]:
    """Seeded random subset of TRAIN engines whose proxy labels are revealed (at least 2)."""
    keys = sorted(train_keys)
    n = max(2, math.ceil(fraction * len(keys)))
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(keys, size=n, replace=False).tolist())


def make_classifier(params: dict[str, Any], seed: int):
    from lightgbm import LGBMClassifier

    return LGBMClassifier(random_state=seed, n_jobs=8, verbose=-1, subsample_freq=1, **params)


def paired_ap_bootstrap(
    y: np.ndarray, s_a: np.ndarray, s_b: np.ndarray, engines: np.ndarray, n_boot: int, seed: int
) -> dict[str, float]:
    """Engine-level paired bootstrap of AP(b) - AP(a)."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(engines)
    groups = {e: np.flatnonzero(engines == e) for e in uniq}
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([groups[e] for e in rng.choice(uniq, len(uniq), replace=True)])
        if y[idx].min() == y[idx].max():
            continue
        diffs.append(
            average_precision_score(y[idx], s_b[idx]) - average_precision_score(y[idx], s_a[idx])
        )
    diffs = np.asarray(diffs)
    point = average_precision_score(y, s_b) - average_precision_score(y, s_a)
    return {
        "ap_diff": float(point),
        "ci_low": float(np.quantile(diffs, 0.025)),
        "ci_high": float(np.quantile(diffs, 0.975)),
        "p_b_better": float((diffs > 0).mean()),
    }


class SubsetData:
    """Features and labels for one subset; all fitted transforms use TRAIN engines only."""

    def __init__(self, cfg: dict, subset: str, data_root: Path, split: dict):
        self.subset = subset
        H = int(cfg["horizon"])
        norm = cfg.get("normalization", {}).get(subset, "global")
        fcfg = FeatureConfig.from_dict({**cfg["features"], "normalization": norm})
        train_df = load_processed(data_root, [subset], "train")
        frames = split_frames(train_df, split)
        self.pipe = FeaturePipeline(fcfg).fit(frames["train"])
        test = load_processed(data_root, [subset], "test")

        self.tables = {name: self.pipe.transform(frames[name]) for name in frames}
        self.tables["test"] = terminal_rows(self.pipe.transform(test))
        self.cols = self.pipe.feature_names_
        self.scaler = StandardScaler().fit(self.tables["train"][self.cols].to_numpy())
        self.X = {k: self.scaler.transform(v[self.cols].to_numpy()) for k, v in self.tables.items()}
        self.y = {k: proxy_labels(v["rul"], H) for k, v in self.tables.items()}
        pca_n = cfg.get("pseudo", {}).get("pca_components")
        self.pca = PCA(n_components=pca_n, random_state=0).fit(self.X["train"]) if pca_n else None
        self.Z = {k: self.pca.transform(v) if self.pca else v for k, v in self.X.items()}

        # Windows for the LSTM autoencoder (normalised kept sensors, W cycles).
        W = int(cfg.get("lstm_ae_window", 30))
        self.windows = {}
        for name in ("train", "validation", "holdout"):
            ends = self.tables[name][["engine_key", "cycle"]]
            Xw, Mw, _ = make_windows(self.pipe.normalize(frames[name]), self.pipe.sensors_, W, ends)
            self.windows[name] = (Xw, Mw)
        t_ends = self.tables["test"][["engine_key", "cycle"]]
        Xw, Mw, _ = make_windows(self.pipe.normalize(test), self.pipe.sensors_, W, t_ends)
        self.windows["test"] = (Xw, Mw)


def evaluate_scores(
    data: SubsetData,
    scores: dict[str, np.ndarray],
    cfg: dict,
    tag: dict[str, Any],
) -> list[dict]:
    """Calibrate on validation; report holdout rows, holdout trajectories and test endpoints."""
    thr = calibrate_threshold(data.y["validation"], scores["validation"], cfg["max_val_fpr"])
    rows = []
    for name in ("validation", "holdout", "test"):
        y, s = data.y[name], scores[name]
        rec = {
            **tag,
            "eval_set": {"test": "official_test_terminal"}.get(name, name),
            "n": len(y),
            "positives": int(y.sum()),
            "threshold": thr,
            **ranking_metrics(y, s),
            **threshold_metrics(y, s >= thr),
        }
        if name == "holdout":
            rec.update(
                trajectory_metrics(
                    data.tables["holdout"],
                    s >= thr,
                    horizon=cfg["horizon"],
                    lead_window=cfg["lead_window"],
                    k=cfg["persistence"],
                )
            )
        rows.append(rec)
    return rows


def run_novelty(
    data: SubsetData, revealed: set[str], cfg: dict, seed: int, tag: dict
) -> list[dict]:
    tr = data.tables["train"]
    healthy = (tr["engine_key"].isin(revealed) & (tr["rul"] > cfg["healthy_min_rul"])).to_numpy()
    rows = []
    for name in cfg["novelty_models"]:
        det = DETECTORS[name](seed=seed, **cfg.get("novelty_params", {}).get(name, {}))
        t0 = time.perf_counter()
        if name == "lstm_autoencoder":
            Xw, Mw = data.windows["train"]
            det.fit((Xw[healthy], Mw[healthy]))
            scores = {k: det.score(data.windows[k]) for k in ("validation", "holdout", "test")}
        else:
            det.fit(data.X["train"][healthy])
            scores = {k: det.score(data.X[k]) for k in ("validation", "holdout", "test")}
        fit_s = time.perf_counter() - t0
        for r in evaluate_scores(data, scores, cfg, {**tag, "method": name, "group": "novelty"}):
            r["fit_seconds"] = round(fit_s, 2)
            r["n_fit_rows"] = int(healthy.sum())
            rows.append(r)
    return rows


def pseudo_selection_scores(pseudo: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Score pseudo-labels (-1 = abstain) against independent validation labels.

    macro_f1 averages per-class F1 where abstentions count as misses for recall, so a labeller
    that only ever emits the majority class cannot score above 0.5.
    """
    accepted = pseudo >= 0
    out = {
        "val_coverage": float(accepted.mean()),
        "val_accuracy": float((pseudo[accepted] == y[accepted]).mean()) if accepted.any() else 0.0,
    }
    f1s = []
    for c in (0, 1):
        tp = float(((pseudo == c) & (y == c)).sum())
        n_pred, n_true = float((pseudo == c).sum()), float((y == c).sum())
        prec = tp / n_pred if n_pred else 0.0
        rec = tp / n_true if n_true else 0.0
        out[f"val_class{c}_recall"] = rec
        out[f"val_class{c}_precision"] = prec
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    out["val_macro_f1"] = float(np.mean(f1s))
    return out


def select_pseudo_labeler(
    data: SubsetData, lab_mask: np.ndarray, cfg: dict, seed: int
) -> tuple[KMeansPseudoLabeler, dict]:
    """Choose k and the margin threshold on VALIDATION labels only (independent of K-Means).

    Criterion (config `pseudo.selection_metric`): `macro_f1` (default) or `accuracy`;
    ties are broken by coverage. A coverage floor (`min_val_coverage`) is applied first.
    """
    pcfg = cfg["pseudo"]
    metric = "val_" + pcfg.get("selection_metric", "macro_f1")
    tr = data.tables["train"]
    Z = data.Z
    grid = []
    for k in pcfg["k_candidates"]:
        base = KMeansPseudoLabeler(
            k=k,
            min_support=pcfg["min_support"],
            min_engines=pcfg["min_engines"],
            min_purity=pcfg["min_purity"],
            seed=seed,
        ).fit(
            Z["train"], Z["train"][lab_mask], data.y["train"][lab_mask], tr["engine_key"][lab_mask]
        )
        for m in pcfg["margin_candidates"]:
            base.min_margin = m
            a = base.assign(Z["validation"])
            grid.append(
                {
                    "k": k,
                    "min_margin": m,
                    **pseudo_selection_scores(a["label"], data.y["validation"]),
                }
            )
    eligible = [g for g in grid if g["val_coverage"] >= pcfg.get("min_val_coverage", 0.0)]
    pool = eligible or grid  # if nothing reaches the floor, fall back to the full grid
    best = max(pool, key=lambda g: (g[metric], g["val_coverage"]))
    lab = KMeansPseudoLabeler(
        k=best["k"],
        min_support=pcfg["min_support"],
        min_engines=pcfg["min_engines"],
        min_purity=pcfg["min_purity"],
        min_margin=best["min_margin"],
        seed=seed,
    ).fit(Z["train"], Z["train"][lab_mask], data.y["train"][lab_mask], tr["engine_key"][lab_mask])
    return lab, {
        "selected": {"k": best["k"], "min_margin": best["min_margin"], "criterion": metric},
        "selected_scores": best,
        "grid": grid,
        "coverage_floor_met": bool(eligible),
    }


def run_pseudo_study(
    data: SubsetData,
    revealed: set[str],
    cfg: dict,
    seed: int,
    tag: dict,
    out_dir: Path,
) -> tuple[list[dict], list[dict], dict, dict[str, dict[str, np.ndarray]]]:
    tr = data.tables["train"]
    lab_mask = tr["engine_key"].isin(revealed).to_numpy()
    unl_mask = ~lab_mask
    y_train_visible = np.where(lab_mask, data.y["train"], -1)  # hidden labels never used below

    labeler, selection = select_pseudo_labeler(data, lab_mask, cfg, seed)
    a = labeler.assign(data.Z["train"][unl_mask])
    accepted = a["label"] >= 0

    # Audit (post-fit only): compare pseudo-labels with hidden proxy labels.
    hidden = data.y["train"][unl_mask]
    audit_df = pd.DataFrame(
        {
            "engine_key": tr["engine_key"].to_numpy()[unl_mask],
            "cycle": tr["cycle"].to_numpy()[unl_mask],
            "cluster": a["cluster"],
            "d1": a["d1"],
            "d2": a["d2"],
            "margin": a["margin"],
            "purity": a["purity"],
            "confidence": a["confidence"],
            "pseudo_label": a["label"],
            "decision": a["reason"],
        }
    )
    audit_dir = out_dir / "audit"
    audit_dir.mkdir(exist_ok=True)
    stem = f"{tag['subset']}_f{tag['label_fraction']}_s{seed}"
    audit_df.to_parquet(audit_dir / f"pseudo_labels_{stem}.parquet", index=False)
    pd.DataFrame(
        {"engine_key": audit_df["engine_key"], "cycle": audit_df["cycle"], "hidden_label": hidden}
    ).to_parquet(audit_dir / f"hidden_labels_{stem}.parquet", index=False)

    audit = {
        **tag,
        "k": labeler.k,
        "min_margin": labeler.min_margin,
        "selection_criterion": selection["selected"]["criterion"],
        "val_macro_f1_selected": selection["selected_scores"]["val_macro_f1"],
        "val_class1_recall_selected": selection["selected_scores"]["val_class1_recall"],
        "n_revealed_engines": len(revealed),
        "n_labeled_rows": int(lab_mask.sum()),
        "n_unlabeled_rows": int(unl_mask.sum()),
        "n_accepted": int(accepted.sum()),
        "coverage": float(accepted.mean()),
        "pseudo_accuracy": float((a["label"][accepted] == hidden[accepted]).mean())
        if accepted.any()
        else float("nan"),
        "pseudo_pos_rate": float(a["label"][accepted].mean()) if accepted.any() else float("nan"),
        "hidden_pos_rate_accepted": float(hidden[accepted].mean())
        if accepted.any()
        else float("nan"),
        "abstain_unmapped": int((a["reason"] == "unmapped_cluster").sum()),
        "abstain_low_margin": int((a["reason"] == "low_margin").sum()),
        "abstain_far": int((a["reason"] == "far_from_centroid").sum()),
    }
    clusters = {"clusters": labeler.summary(), **selection}

    X_lab, y_lab = data.X["train"][lab_mask], y_train_visible[lab_mask]
    if (y_lab < 0).any():
        raise LabelLeakageError("unrevealed label reached the labelled training set")
    X_ps = data.X["train"][unl_mask][accepted]
    y_ps = a["label"][accepted]
    conf = a["confidence"][accepted]
    params = cfg["classifier"]

    def fit_score(X, y, w):
        clf = make_classifier(params, seed).fit(X, y, sample_weight=w)
        return clf, {
            k: clf.predict_proba(data.X[k])[:, 1] for k in ("validation", "holdout", "test")
        }

    runs: dict[str, dict[str, np.ndarray]] = {}
    rows = []
    _, runs["A"] = fit_score(X_lab, y_lab, np.ones(len(y_lab)))
    Xb, yb = np.vstack([X_lab, X_ps]), np.concatenate([y_lab, y_ps])
    _, runs["B"] = fit_score(Xb, yb, np.ones(len(yb)))
    # C: same pseudo-set, reduced weights; scheme chosen on validation AP.
    c_scores, c_choice = {}, []
    for scheme in cfg["pseudo"]["weight_schemes"]:
        w_ps = cap_pseudo_mass(
            pseudo_weights(conf, scheme),
            float(len(y_lab)),
            cfg["pseudo"].get("max_pseudo_mass_ratio"),
        )
        _, sc = fit_score(Xb, yb, np.concatenate([np.ones(len(y_lab)), w_ps]))
        ap = ranking_metrics(data.y["validation"], sc["validation"])["average_precision"]
        c_choice.append({"scheme": str(scheme), "val_ap": ap, "pseudo_mass": float(w_ps.sum())})
        c_scores[str(scheme)] = sc
    best_scheme = max(c_choice, key=lambda r: r["val_ap"])["scheme"]
    runs["C"] = c_scores[best_scheme]
    audit["c_scheme_selected"] = best_scheme
    audit["c_scheme_grid"] = c_choice
    # D: oracle reference with all training labels revealed (reported separately).
    _, runs["D"] = fit_score(data.X["train"], data.y["train"], np.ones(len(tr)))

    run_desc = {
        "A": "revealed only",
        "B": "revealed + accepted pseudo (w=1)",
        "C": f"revealed + same pseudo (scheme {best_scheme})",
        "D": "oracle: all training labels",
    }
    for run, sc in runs.items():
        for r in evaluate_scores(
            data, sc, cfg, {**tag, "method": f"pseudo_{run}", "group": "pseudo_label_study"}
        ):
            r["description"] = run_desc[run]
            rows.append(r)

    # Paired engine-level uncertainty on holdout rows.
    y_h = data.y["holdout"]
    eng = data.tables["holdout"]["engine_key"].to_numpy()
    paired = []
    for a_name, b_name in (("A", "B"), ("B", "C"), ("A", "C")):
        paired.append(
            {
                **tag,
                "comparison": f"{a_name}->{b_name}",
                **paired_ap_bootstrap(
                    y_h,
                    runs[a_name]["holdout"],
                    runs[b_name]["holdout"],
                    eng,
                    cfg.get("n_bootstrap", 500),
                    seed,
                ),
            }
        )
    return rows, paired, {"audit": audit, "clusters": clusters}, runs


def run_anomaly_experiment(
    cfg: dict, data_root: Path, output_dir: Path, dry_run: bool = False
) -> Path:
    split = load_split(data_root / cfg["split_file"])
    if dry_run:
        log.info("dry run ok: %s", {k: cfg[k] for k in ("subsets", "label_fractions", "seeds")})
        return output_dir
    run_id = new_run_id(cfg.get("name", "anomaly"))
    out_dir = Path(output_dir) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    config_id = json_hash(cfg)[:12]
    all_rows, all_paired, audits, details = [], [], [], {}
    score_frames = []
    t_start = time.perf_counter()
    for subset in cfg["subsets"]:
        data = SubsetData(cfg, subset, data_root, split)
        train_keys = sorted(data.tables["train"]["engine_key"].unique())
        details[subset] = {
            "feature_schema_hash": data.pipe.schema()["schema_hash"],
            "n_features": len(data.cols),
            "positives": {k: int(v.sum()) for k, v in data.y.items()},
            "rows": {k: int(len(v)) for k, v in data.y.items()},
        }
        for fraction in cfg["label_fractions"]:
            for seed in cfg["seeds"]:
                revealed = set(reveal_engines(train_keys, fraction, seed))
                tag = {
                    "run_id": run_id,
                    "subset": subset,
                    "label_fraction": fraction,
                    "seed": seed,
                    "config_id": config_id,
                }
                t0 = time.perf_counter()
                if cfg.get("novelty_models"):
                    all_rows += run_novelty(data, revealed, cfg, seed, tag)
                rows, paired, info, runs = run_pseudo_study(data, revealed, cfg, seed, tag, out_dir)
                all_rows += rows
                all_paired += paired
                audits.append(info["audit"])
                details[f"{subset}_f{fraction}_s{seed}"] = info["clusters"]
                hold = data.tables["holdout"][["engine_key", "cycle", "rul"]]
                for run, sc in runs.items():
                    score_frames.append(
                        hold.assign(
                            y_true=data.y["holdout"],
                            score=sc["holdout"],
                            method=f"pseudo_{run}",
                            subset=subset,
                            label_fraction=fraction,
                            seed=seed,
                            split="holdout",
                        )
                    )
                log.info(
                    "%s f=%s seed=%s done in %.1fs",
                    subset,
                    fraction,
                    seed,
                    time.perf_counter() - t0,
                )

    pd.DataFrame(all_rows).to_csv(out_dir / "metrics.csv", index=False)
    pd.DataFrame(all_paired).to_csv(out_dir / "paired_bootstrap.csv", index=False)
    pd.DataFrame([{k: v for k, v in a.items() if k != "c_scheme_grid"} for a in audits]).to_csv(
        out_dir / "pseudo_label_audit.csv", index=False
    )
    pd.concat(score_frames, ignore_index=True).to_parquet(
        out_dir / "holdout_scores.parquet", index=False
    )
    write_json(out_dir / "details.json", {"subsets": details, "audits": audits})
    write_json(
        out_dir / "run.json",
        run_metadata(
            run_id,
            cfg,
            split_id=split["split_id"],
            wall_seconds=round(time.perf_counter() - t_start, 1),
            label_definition=f"y=1 if true RUL <= {cfg['horizon']} cycles (proxy, not fault onset)",
        ),
    )
    return out_dir

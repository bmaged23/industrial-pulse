"""Frozen foundation-model embeddings + ridge head for RUL (validation only, never touches official test).

Compares Timestral 209M, Chronos-2 and TimesFM 3.0 (all frozen, only a linear head is trained) with a
raw-window ridge baseline, under the same split, features, windows and validation endpoints as the LSTM and
Transformer runs (`train_sequence`). Per model and subset it writes one row of validation metrics.

    python scripts/training/foundation_models_frozen.py --subsets FD001 FD002 --models raw chronos2 timestral timesfm3 --out results/foundation-models
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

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
from industrial_pulse.training.rul_sequence import channels_for
from industrial_pulse.training.rul_tabular import split_frames

NORMALIZATION = {  # same choice as configs/rul/sequence_fd00*.yaml
    "FD001": {"normalization": "global"},
    "FD002": {"normalization": "regime", "n_regimes": 6},
    "FD003": {"normalization": "global"},
    "FD004": {"normalization": "regime", "n_regimes": 6},
}
WINDOW, CAP = 30, 125.0


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------ data (same as train_sequence)
def prepare(subset: str, root: Path, stride: int, max_train: int, seed: int = 42):
    t0 = time.time()
    log(f"{subset}: data preparation started (root {root})")
    split = load_split(root / "manifests/split_FD001-FD002-FD003-FD004_seed42.json")
    raw = load_processed(root, [subset], "train")
    log(f"{subset}: loaded {len(raw):,} rows, {raw['engine_key'].nunique()} engines ({time.time() - t0:.1f}s)")
    frames = split_frames(raw, split)
    log(f"{subset}: split -> train {frames['train']['engine_key'].nunique()} engines / "
        f"validation {frames['validation']['engine_key'].nunique()} engines")
    val_end = sample_endpoints(frames["validation"], per_engine=5, max_rul=200, seed=42)
    pipe = FeaturePipeline(FeatureConfig.from_dict(NORMALIZATION[subset])).fit(frames["train"])
    ch = channels_for(pipe)
    log(f"{subset}: feature pipeline fitted ({NORMALIZATION[subset]}), channels {ch}")
    Xtr, Mtr, tr_ends = make_windows(pipe.normalize(frames["train"]), ch, WINDOW)
    Xva, Mva, va_ends = make_windows(pipe.normalize(frames["validation"]), ch, WINDOW, val_end)
    yva = va_ends.merge(frames["validation"][["engine_key", "cycle", "rul"]], on=["engine_key", "cycle"],
                        how="left", validate="one_to_one")["rul"].to_numpy(float)
    ytr = cap_target(tr_ends["rul"].to_numpy(), CAP)
    keep = np.where(tr_ends["cycle"].to_numpy() % stride == 0)[0]  # strided training windows (time budget)
    if len(keep) > max_train:
        keep = np.sort(np.random.default_rng(seed).choice(keep, max_train, replace=False))
    log(f"{subset}: channels {len(ch)}, window {WINDOW}, train windows {len(Xtr)} -> {len(keep)} used "
        f"(stride {stride}, max {max_train}), validation endpoints {len(Xva)}")
    log(f"{subset}: train RUL (capped) mean {ytr[keep].mean():.1f} min {ytr[keep].min():.0f} max {ytr[keep].max():.0f}; "
        f"validation RUL mean {yva.mean():.1f} min {yva.min():.0f} max {yva.max():.0f}; "
        f"padded cells in train windows {100 * (1 - Mtr[keep].mean()):.1f}%; prepared in {time.time() - t0:.1f}s")
    return {"Xtr": Xtr[keep], "Mtr": Mtr[keep], "ytr": ytr[keep], "Xva": Xva, "Mva": Mva, "yva": yva, "channels": ch}


# ------------------------------------------------------------------ embedders: (N, T, C) -> (N, C, d)
def _progress(name: str, done: int, total: int, t0: float) -> None:
    el = time.time() - t0
    log(f"  {name}: {done}/{total} windows, elapsed {el:.0f}s, eta {el / max(done, 1) * (total - done):.0f}s")


def embed_chronos(X, M, bs: int = 32):
    from chronos import Chronos2Pipeline
    pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
    out, t0 = None, time.time()
    for i in range(0, len(X), bs):
        batch = []
        for k in range(i, min(i + bs, len(X))):
            a = X[k].T.copy()
            a[:, ~M[k]] = np.nan
            batch.append(torch.as_tensor(a, dtype=torch.float32))
        embs, _ = pipe.embed(batch, batch_size=512)
        e = np.stack([x.float().mean(dim=1).numpy() for x in embs])  # (b, C, d): mean over tokens
        if out is None:
            out = np.zeros((len(X), *e.shape[1:]), dtype=np.float32)
            log(f"  chronos2 embedding shape per window {e.shape[1:]}")
        out[i:i + len(e)] = e
        if (i // bs) % 10 == 0:
            _progress("chronos2", min(i + bs, len(X)), len(X), t0)
    return out


def embed_timestral(X, M, bs: int = 16):
    from timestral import TimestralForecaster
    model = TimestralForecaster.from_pretrained("mistralai/Timestral-209M", device="cpu").model.eval()
    patch = model.config.patch_size
    cap = {}
    model.head.register_forward_hook(lambda m, i, o: cap.__setitem__("h", i[0].detach()))  # decoder tokens
    out, t0 = None, time.time()
    for i in range(0, len(X), bs):
        xs, ms = X[i:i + bs], M[i:i + bs]
        b, t, c = xs.shape
        x = torch.as_tensor(xs.transpose(0, 2, 1).reshape(b * c, t), dtype=torch.float32)
        obs = torch.as_tensor(np.repeat(ms, c, axis=0))
        pad = (-t) % patch
        if pad:
            x, obs = torch.nn.functional.pad(x, (pad, 0)), torch.nn.functional.pad(obs, (pad, 0))
        groups = torch.arange(b).repeat_interleave(c)
        with torch.inference_mode():
            model.predict_block(torch.nan_to_num(x), obs, groups, 1)
        e = cap["h"].float().mean(dim=1).view(b, c, -1).numpy()
        if out is None:
            out = np.zeros((len(X), c, e.shape[-1]), dtype=np.float32)
            log(f"  timestral embedding shape per window {e.shape[1:]} (patch {patch})")
        out[i:i + b] = e
        if (i // bs) % 10 == 0:
            _progress("timestral", min(i + bs, len(X)), len(X), t0)
    return out


def embed_timesfm3(X, M, bs: int = 4):
    from timesfm3 import ModelConfig, TimesFM3Evaluator
    fc = TimesFM3Evaluator(ModelConfig(checkpoint_path="google/timesfm-3.0-pytorch", per_core_batch_size=1, device="cpu"))
    bb = fc.model.eval()
    patch = bb.input_patch_len
    cap = {}
    bb.output_head.register_forward_hook(lambda m, i, o: cap.__setitem__("h", i[0].detach()))
    n, t, c = X.shape
    padded = ((t + patch - 1) // patch) * patch
    out, t0 = None, time.time()
    for i in range(0, n, bs):
        embs = []
        for k in range(i, min(i + bs, n)):
            v = torch.as_tensor(X[k].T.copy(), dtype=torch.float32)  # (C, T): channels as a batch
            mk = torch.as_tensor(~np.repeat(M[k][None, :], c, axis=0))  # True = masked (padding)
            if padded != t:
                v, mk = torch.nn.functional.pad(v, (padded - t, 0)), torch.nn.functional.pad(mk, (padded - t, 0), value=True)
            v, mk = v.view(c, 1, padded // patch, patch), mk.view(c, 1, padded // patch, patch)
            p = padded // patch
            tgt = torch.ones((c, 1, p), dtype=torch.bool)
            pos = torch.arange(p).view(1, -1).expand(c, -1)
            inp = {"values": v, "masks": mk, "patch_segment_ids": torch.zeros_like(pos), "patch_positions": pos,
                   "patch_is_target": tgt, "patch_is_past_only": torch.zeros_like(tgt),
                   "patch_is_past_future_covariate": torch.zeros_like(tgt)}
            with torch.inference_mode():
                bb(inp)
            h = cap["h"].float()
            embs.append(h.reshape(c, -1, h.shape[-1])[:, -1, :].numpy())  # last patch token per channel
        e = np.stack(embs)
        if out is None:
            out = np.zeros((n, *e.shape[1:]), dtype=np.float32)
            log(f"  timesfm3 embedding shape per window {e.shape[1:]} (patch {patch})")
        out[i:i + len(e)] = e
        if (i // bs) % 50 == 0:
            _progress("timesfm3", min(i + bs, n), n, t0)
    return out


EMBED = {"chronos2": embed_chronos, "timestral": embed_timestral, "timesfm3": embed_timesfm3}


# ------------------------------------------------------------------ ridge head
def fit_head(Ftr, ytr, Fva, yva):
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Ftr)
    A, B = sc.transform(Ftr), sc.transform(Fva)
    best = None
    for alpha in (1.0, 10.0, 100.0, 1e3, 1e4, 1e5):  # alpha picked on the validation endpoints, as in the other models
        pred = np.clip(Ridge(alpha=alpha).fit(A, ytr).predict(B), 0, None)
        rep = regression_report(yva, pred)
        if best is None or rep["rmse"] < best[1]["rmse"]:
            best = (alpha, rep)
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subsets", nargs="+", default=["FD001", "FD002"])
    ap.add_argument("--models", nargs="+", default=["raw", "chronos2", "timestral", "timesfm3"])
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--max-train", type=int, default=2500)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: use this many train/validation windows")
    ap.add_argument("--time-budget-min", type=float, default=120.0, help="skip a model if its embedding would exceed this")
    ap.add_argument("--data-root", default=os.environ.get("INDUSTRIAL_PULSE_DATA", "data"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log(f"run: {vars(a)}; torch {torch.__version__}, threads {torch.get_num_threads()}")
    rows_path = out / "foundation_rul_validation.jsonl"
    for subset in a.subsets:
        d = prepare(subset, Path(a.data_root), a.stride, a.max_train)
        if a.limit:
            for k in ("Xtr", "Mtr", "ytr"):
                d[k] = d[k][:a.limit]
            for k in ("Xva", "Mva", "yva"):
                d[k] = d[k][:a.limit]
        for model in a.models:
            t0 = time.time()
            try:
                if model == "raw":
                    f = lambda X, M: (X * M[:, :, None]).reshape(len(X), -1)  # noqa: E731
                    Ftr, Fva, emb_s = f(d["Xtr"], d["Mtr"]), f(d["Xva"], d["Mva"]), 0.0
                else:
                    cache = out / f"emb_{subset}_{model}_{len(d['Xtr'])}_{len(d['Xva'])}.npz"
                    if cache.exists():
                        z = np.load(cache)
                        Etr, Eva = z["tr"], z["va"]
                        log(f"{subset} {model}: embeddings loaded from {cache.name}")
                    else:
                        log(f"{subset} {model}: embedding {len(d['Xtr'])} train + {len(d['Xva'])} validation windows")
                        Eva = EMBED[model](d["Xva"], d["Mva"])
                        t_va = time.time() - t0
                        est = t_va / max(len(d["Xva"]), 1) * len(d["Xtr"]) / 60
                        log(f"{subset} {model}: validation embedding took {t_va:.0f}s; training embedding estimated {est:.1f} min")
                        if est > a.time_budget_min:
                            raise TimeoutError(f"estimated {est:.0f} min exceeds the {a.time_budget_min:.0f} min budget")
                        Etr = EMBED[model](d["Xtr"], d["Mtr"])
                        np.savez_compressed(cache, tr=Etr, va=Eva)
                    Ftr, Fva, emb_s = Etr.reshape(len(Etr), -1), Eva.reshape(len(Eva), -1), time.time() - t0
                alpha, rep = fit_head(Ftr, d["ytr"], Fva, d["yva"])
                row = {"subset": subset, "model": model, "head": f"ridge(alpha={alpha:g})", "n_train": len(Ftr),
                       "n_val": len(Fva), "n_features": Ftr.shape[1], "embed_seconds": round(emb_s, 1),
                       "status": "ok", **{k: round(v, 4) for k, v in rep.items()}}
                log(f"RESULT {subset} {model}: val RMSE {rep['rmse']:.3f} MAE {rep['mae']:.3f} NASA/engine {rep['nasa_score_per_engine']:.1f} "
                    f"(alpha {alpha:g}, {Ftr.shape[1]} features, {time.time() - t0:.0f}s)")
            except Exception as exc:  # one model failing must not stop the others
                log(f"FAILED {subset} {model}: {type(exc).__name__}: {exc}")
                row = {"subset": subset, "model": model, "status": f"failed: {type(exc).__name__}: {exc}"[:300]}
            with rows_path.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
    log(f"done; results in {rows_path}")


if __name__ == "__main__":
    main()

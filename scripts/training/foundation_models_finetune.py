"""LoRA / full fine-tuning of Timestral 209M, Chronos-2 and TimesFM 3.0 for RUL (validation only, GPU).

Same data, windows, validation endpoints and metrics as `foundation_models_frozen.py` (frozen) and the LSTM/Transformer
runs. The backbone gives one embedding per sensor channel; the channels are concatenated and a small MLP
head predicts RUL/125 (Huber loss). Early stopping on validation RMSE. One seed, strided training windows and a
per-run time cap keep the GPU time short. The official test files are never read.

    python scripts/training/foundation_models_finetune.py --subsets FD001 FD002 --models chronos2 timestral timesfm3 --modes lora full --out OUT
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from foundation_models_frozen import CAP, log, prepare
from torch import nn

from industrial_pulse.evaluation.metrics import regression_report

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def mem() -> str:
    if DEV != "cuda":
        return "cpu"
    return (f"gpu mem {torch.cuda.memory_allocated() / 2**30:.2f} GiB used, "
            f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


# ------------------------------------------------------------------ backbones: (B,T,C) tensors -> (B,C,d), with grad
class Backbone:
    """`module` holds the parameters; `embed(X, M)` is differentiable."""

    module: nn.Module
    dim: int

    def embed(self, X: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


def add_lora(module: nn.Module, rank: int) -> nn.Module:
    from peft import LoraConfig, inject_adapter_in_model
    module = inject_adapter_in_model(
        LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05, target_modules="all-linear", bias="none"), module)
    for n, p in module.named_parameters():
        p.requires_grad_("lora_" in n)
    return module


class ChronosBB(Backbone):
    def __init__(self, mode: str, rank: int):
        from chronos import Chronos2Pipeline
        pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=DEV)
        self.module = pipe.model.float().to(DEV)
        self.patch = 16
        if mode == "lora":
            self.module = add_lora(self.module, rank)
        else:
            for p in self.module.parameters():
                p.requires_grad_(True)

    def embed(self, X, M):
        b, t, c = X.shape
        ctx = X.permute(0, 2, 1).reshape(b * c, t).clone()
        ctx[~M.repeat_interleave(c, dim=0)] = float("nan")
        pad = (-t) % self.patch
        if pad:
            ctx = torch.nn.functional.pad(ctx, (pad, 0), value=float("nan"))
        groups = torch.arange(b, device=X.device).repeat_interleave(c)
        enc = self.module.encode(context=ctx, group_ids=groups)[0]
        h = enc[0] if isinstance(enc, (tuple, list)) else getattr(enc, "last_hidden_state", enc)
        return h.mean(dim=1).view(b, c, -1)


class TimestralBB(Backbone):
    def __init__(self, mode: str, rank: int):
        from timestral import TimestralForecaster
        base = TimestralForecaster.from_pretrained("mistralai/Timestral-209M", device=DEV).model
        if mode == "lora":
            from peft import LoraConfig, get_peft_model
            wrapped = get_peft_model(base, LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05,
                                                      target_modules="all-linear", bias="none"))
            self.wrapped, self.model = wrapped, wrapped.get_base_model()
        else:
            self.wrapped, self.model = base, base
            for p in base.parameters():
                p.requires_grad_(True)
        self.module = self.wrapped
        self.patch = self.model.config.patch_size
        self.cap: dict = {}
        self.model.head.register_forward_hook(lambda m, i, o: self.cap.__setitem__("h", i[0]))

    def embed(self, X, M):
        b, t, c = X.shape
        x = X.permute(0, 2, 1).reshape(b * c, t)
        obs = M.repeat_interleave(c, dim=0)
        pad = (-t) % self.patch
        if pad:
            x, obs = torch.nn.functional.pad(x, (pad, 0)), torch.nn.functional.pad(obs, (pad, 0))
        groups = torch.arange(b, device=X.device).repeat_interleave(c)
        self.model.predict_block(torch.nan_to_num(x), obs, groups, 1)
        return self.cap["h"].mean(dim=1).reshape(b, c, -1)


class TimesFMBB(Backbone):
    def __init__(self, mode: str, rank: int):
        from timesfm3 import ModelConfig, TimesFM3Evaluator
        fc = TimesFM3Evaluator(ModelConfig(checkpoint_path="google/timesfm-3.0-pytorch", per_core_batch_size=1, device=DEV))
        self.module = fc.model
        self.patch = self.module.input_patch_len
        if mode == "lora":
            self.module = add_lora(self.module, rank)
        else:
            for p in self.module.parameters():
                p.requires_grad_(True)
        self.cap: dict = {}
        self.module.output_head.register_forward_hook(lambda m, i, o: self.cap.__setitem__("h", i[0]))

    def embed(self, X, M):
        b, t, c = X.shape
        v = X.permute(0, 2, 1).reshape(b * c, t)
        mk = (~M).repeat_interleave(c, dim=0)  # True = masked
        padded = ((t + self.patch - 1) // self.patch) * self.patch
        if padded != t:
            v, mk = torch.nn.functional.pad(v, (padded - t, 0)), torch.nn.functional.pad(mk, (padded - t, 0), value=True)
        p = padded // self.patch
        v, mk = v.reshape(b * c, 1, p, self.patch), mk.reshape(b * c, 1, p, self.patch)
        tgt = torch.ones((b * c, 1, p), dtype=torch.bool, device=X.device)
        pos = torch.arange(p, device=X.device).view(1, -1).expand(b * c, -1)
        self.module({"values": v, "masks": mk, "patch_segment_ids": torch.zeros_like(pos), "patch_positions": pos,
                     "patch_is_target": tgt, "patch_is_past_only": torch.zeros_like(tgt),
                     "patch_is_past_future_covariate": torch.zeros_like(tgt)})
        h = self.cap["h"]
        return h.reshape(b * c, -1, h.shape[-1])[:, -1, :].reshape(b, c, -1)


BACKBONES = {"chronos2": ChronosBB, "timestral": TimestralBB, "timesfm3": TimesFMBB}


# ------------------------------------------------------------------ training
def run_one(subset: str, d: dict, model_name: str, mode: str, a) -> dict:
    t_run = time.time()
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    log(f"{subset} {model_name} {mode}: loading backbone ...")
    if DEV == "cuda":
        torch.cuda.reset_peak_memory_stats()
    bb = BACKBONES[model_name](mode, a.rank)
    log(f"{subset} {model_name} {mode}: backbone loaded in {time.time() - t_run:.0f}s; {mem()}")
    c = d["Xtr"].shape[2]
    with torch.no_grad():  # discover the embedding width and warm up
        probe = bb.embed(*[torch.as_tensor(z[:2], device=DEV) for z in (d["Xtr"], d["Mtr"])])
    dim = probe.shape[-1]
    log(f"{subset} {model_name} {mode}: embedding per window {tuple(probe.shape[1:])}")
    head = nn.Sequential(nn.LayerNorm(c * dim), nn.Dropout(0.1), nn.Linear(c * dim, 256), nn.GELU(),
                         nn.Linear(256, 1)).to(DEV)
    bb_params = [p for p in bb.module.parameters() if p.requires_grad]
    n_bb = sum(p.numel() for p in bb_params)
    n_all = sum(p.numel() for p in bb.module.parameters())
    log(f"{subset} {model_name} {mode}: trainable backbone parameters {n_bb:,} of {n_all:,} "
        f"({100 * n_bb / max(n_all, 1):.2f}%), head {sum(p.numel() for p in head.parameters()):,}")
    log(f"{subset} {model_name} {mode}: {len(Xtr_ := d['Xtr'])} train windows, {len(d['Xva'])} validation endpoints, "
        f"batch {a.batch}, {(len(Xtr_) + a.batch - 1) // a.batch} steps/epoch, max {a.epochs} epochs, cap {a.max_minutes:.0f} min")
    opt = torch.optim.AdamW([{"params": bb_params, "lr": a.lr_lora if mode == "lora" else a.lr_full},
                             {"params": head.parameters(), "lr": a.lr_head}], weight_decay=0.01)
    Xtr, Mtr, ytr = d["Xtr"], d["Mtr"], d["ytr"] / CAP

    def predict(X, M, train=False):
        outs = []
        for i in range(0, len(X), a.batch):
            xb = torch.as_tensor(X[i:i + a.batch], device=DEV)
            mb = torch.as_tensor(M[i:i + a.batch], device=DEV)
            outs.append(head(bb.embed(xb, mb).flatten(1)).squeeze(-1))
        return torch.cat(outs)

    def val_report():
        t_v = time.time()
        log(f"  {subset} {model_name} {mode}: validating on {len(d['Xva'])} endpoints ...")
        bb.module.eval()
        head.eval()
        with torch.no_grad():
            pred = np.clip(predict(d["Xva"], d["Mva"]).float().cpu().numpy() * CAP, 0, None)
        r = regression_report(d["yva"], pred)
        err = pred - d["yva"]
        log(f"  {subset} {model_name} {mode}: eval RMSE {r['rmse']:.3f} MAE {r['mae']:.3f} R2 {r['r2']:.3f} "
            f"NASA/engine {r['nasa_score_per_engine']:.1f}; bias {err.mean():+.1f}, "
            f"late (over-estimate) {100 * (err > 0).mean():.0f}% / early {100 * (err < 0).mean():.0f}%, "
            f"worst abs error {np.abs(err).max():.1f}")
        log(f"  {subset} {model_name} {mode}: validation done in {time.time() - t_v:.0f}s "
            f"(pred mean {pred.mean():.1f}, true mean {d['yva'].mean():.1f}); {mem()}")
        return r

    best, best_state, stale, hist = None, None, 0, []
    n = len(Xtr)
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        bb.module.train()
        head.train()
        order = rng.permutation(n)
        losses = []
        for k, i in enumerate(range(0, n, a.batch), 1):
            ids = np.sort(order[i:i + a.batch])
            xb, mb = torch.as_tensor(Xtr[ids], device=DEV), torch.as_tensor(Mtr[ids], device=DEV)
            yb = torch.as_tensor(ytr[ids], dtype=torch.float32, device=DEV)
            pred = head(bb.embed(xb, mb).flatten(1)).squeeze(-1)
            loss = torch.nn.functional.huber_loss(pred, yb, delta=0.1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(bb_params + list(head.parameters()), 1.0))
            opt.step()
            losses.append(float(loss.detach().cpu()))
            steps = (n + a.batch - 1) // a.batch
            if k == 1 or k % 10 == 0 or k == steps:
                el = time.time() - t0
                if not np.isfinite(losses[-1]):
                    log(f"  WARNING non-finite loss at epoch {ep} step {k}")
                log(f"  {subset} {model_name} {mode} epoch {ep}/{a.epochs} step {k}/{steps} "
                    f"loss {np.mean(losses[-10:]):.4f} grad-norm {gn:.3f} "
                    f"{k * a.batch / max(el, 1e-9):.1f} windows/s, epoch elapsed {el:.0f}s eta {el / k * (steps - k):.0f}s, "
                    f"run elapsed {(time.time() - t_run) / 60:.1f} min; {mem()}")
        rep = val_report()
        hist.append({"epoch": ep, "train_loss": float(np.mean(losses)), "val_rmse": rep["rmse"], "seconds": time.time() - t0})
        log(f"{subset} {model_name} {mode} epoch {ep}: train loss {hist[-1]['train_loss']:.4f} val RMSE {rep['rmse']:.3f} "
            f"MAE {rep['mae']:.3f} ({hist[-1]['seconds']:.0f}s)")
        if best is None or rep["rmse"] < best["rmse"]:
            log(f"  new best val RMSE {rep['rmse']:.3f}" + (f" (was {best['rmse']:.3f})" if best else ""))
            best, stale = rep, 0
            best_state = {  # trainable weights of the best epoch (LoRA adapters or full backbone) + head, on CPU
                "backbone_trainable": {k: v.detach().cpu().clone() for k, v in bb.module.named_parameters() if v.requires_grad},
                "head": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}}
        else:
            stale += 1
            log(f"  no improvement ({stale}/{a.patience}); best still {best['rmse']:.3f}")
            if stale >= a.patience:
                log(f"  early stop after epoch {ep}")
                break
        if (time.time() - t_run) / 60 > a.max_minutes:
            log(f"  time cap of {a.max_minutes:.0f} min reached after epoch {ep}")
            break
    secs = time.time() - t_run
    return {"subset": subset, "model": model_name, "mode": mode, "head": "mlp", "n_train": n, "n_val": len(d["Xva"]),
            "trainable_backbone_params": n_bb, "epochs_run": len(hist), "minutes": round(secs / 60, 1),
            "status": "ok", **{k: round(v, 4) for k, v in best.items()}, "history": hist, "_state": best_state}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subsets", nargs="+", default=["FD001", "FD002"])
    ap.add_argument("--models", nargs="+", default=["chronos2", "timestral", "timesfm3"])
    ap.add_argument("--modes", nargs="+", default=["lora", "full"])
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--max-train", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--rank", type=int, default=4)
    ap.add_argument("--lr-lora", type=float, default=1e-4)
    ap.add_argument("--lr-full", type=float, default=1e-5)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--max-minutes", type=float, default=10.0, help="time cap per run (checked after each epoch)")
    ap.add_argument("--save-best", action="store_true", help="save weights of the best run per subset only")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: this many windows, 1 epoch")
    ap.add_argument("--data-root", default=os.environ.get("INDUSTRIAL_PULSE_DATA", "data"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.limit:
        a.epochs = 1
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log(f"run: {vars(a)}; device {DEV}" + (f" ({torch.cuda.get_device_name(0)})" if DEV == "cuda" else ""))
    rows = out / "foundation_rul_ft_validation.jsonl"
    best_by_subset: dict = {}
    total, done, t_all = len(a.subsets) * len(a.models) * len(a.modes), 0, time.time()
    for subset in a.subsets:
        d = prepare(subset, Path(a.data_root), a.stride, a.max_train)
        if a.limit:
            for k in ("Xtr", "Mtr", "ytr", "Xva", "Mva", "yva"):
                d[k] = d[k][:a.limit]
        for model_name in a.models:
            for mode in a.modes:
                el = (time.time() - t_all) / 60
                eta = f", about {el / done * (total - done):.0f} min left" if done else ""
                log(f"=== run {done + 1}/{total}: {subset} {model_name} {mode} (elapsed {el:.0f} min{eta})")
                done += 1
                try:
                    row = run_one(subset, d, model_name, mode, a)
                    state = row.pop("_state")
                    if subset not in best_by_subset or row["rmse"] < best_by_subset[subset][0]["rmse"]:
                        best_by_subset[subset] = (row, state)
                        log(f"  {subset}: new best fine-tuned model so far: {model_name} {mode} (val RMSE {row['rmse']:.3f})")
                    del state
                    log(f"RESULT {subset} {model_name} {mode}: val RMSE {row['rmse']:.3f} MAE {row['mae']:.3f} "
                        f"NASA/engine {row['nasa_score_per_engine']:.1f} ({row['minutes']} min, {row['epochs_run']} epochs)")
                except Exception as exc:  # one run failing must not stop the others
                    log(f"FAILED {subset} {model_name} {mode}: {type(exc).__name__}: {exc}")
                    row = {"subset": subset, "model": model_name, "mode": mode, "status": f"failed: {type(exc).__name__}: {exc}"[:300]}
                finally:
                    torch.cuda.empty_cache()
                with rows.open("a") as fh:
                    fh.write(json.dumps(row) + "\n")
    if a.save_best:  # only the single best fine-tuned run per subset is saved (selected on validation RMSE)
        for subset, (row, state) in best_by_subset.items():
            t0 = time.time()
            path = out / f"best_{subset}_{row['model']}_{row['mode']}.pt"
            torch.save({"subset": subset, "model": row["model"], "mode": row["mode"], "rank": a.rank,
                        "val": {k: row[k] for k in ("rmse", "mae", "nasa_score_per_engine")},
                        "args": vars(a), **state}, path)
            log(f"saved best {subset} model {row['model']} {row['mode']} -> {path.name} "
                f"({path.stat().st_size / 2**20:.0f} MiB, {time.time() - t0:.0f}s)")
    log(f"done; results in {rows}")


if __name__ == "__main__":
    main()

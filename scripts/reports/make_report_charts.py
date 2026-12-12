"""Draw the README and evaluation charts from the result files (no number is typed by hand).

    uv run python scripts/reports/make_report_charts.py

Writes PNG files (and the plotted values as CSV) to docs/images/charts/.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd

from industrial_pulse.evaluation import plotting as P

plt = P.plt
ROOT = Path(__file__).resolve().parents[2]
RES, OUT = ROOT / "results", ROOT / "docs" / "images" / "charts"
SUBSETS = ["FD001", "FD002", "FD003", "FD004"]


def one(pattern: str) -> Path:
    return sorted(RES.glob(pattern))[-1]


def training_curves() -> None:
    """Loss and validation error per epoch, FD001, one line per model (mean of the seeds)."""
    run = one("rul/rul-fd001-sequence-*")
    frames = []
    for f in sorted(run.glob("history_*_seed*.csv")):
        model, seed = f.stem.removeprefix("history_").split("_seed")
        frames.append(pd.read_csv(f).assign(model=model, seed=int(seed)))
    h = pd.concat(frames)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, col, title in zip(
        axes,
        ["train_loss", "val_rmse"],
        ["Training loss", "Validation error (RMSE, cycles)"],
        strict=True,
    ):
        for color, (model, name) in zip(
            P.SERIES, [("transformer", "Transformer"), ("lstm", "LSTM")], strict=False
        ):
            g = h[h.model == model]
            for _, s in g.groupby("seed"):
                ax.plot(s.epoch, s[col], color=color, linewidth=0.8, alpha=0.3)
            # mean only while all seeds still train (early stopping ends them at different epochs)
            m = g.groupby("epoch")[col].agg(["mean", "size"])
            m = m[m["size"] == g.seed.nunique()]["mean"]
            ax.plot(m.index, m.values, color=color, label=name)
        ax.set_title(title, loc="left")
        ax.set_xlabel("epoch")
    axes[0].set_yscale("log")
    axes[1].legend()
    fig.tight_layout()
    P.save(fig, OUT / "training_curves_fd001.png", h)


def grouped_bars(table: pd.DataFrame, title: str, path: Path, ylabel: str) -> None:
    """Rows are groups, columns are series."""
    fig, ax = plt.subplots(figsize=(9, 3.8))
    n = len(table.columns)
    width = 0.8 / n
    for i, col in enumerate(table.columns):
        x = [j - 0.4 + width * (i + 0.5) for j in range(len(table))]
        bars = ax.bar(x, table[col], width - 0.02, color=P.SERIES[i], label=col)
        ax.bar_label(bars, fmt="%.1f", fontsize=8, color=P.INK, padding=1)
    ax.set_xticks(range(len(table)), table.index)
    ax.set_title(title, loc="left")
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, table.max().max() * 1.22)
    ax.legend(ncols=n, loc="upper left")
    fig.tight_layout()
    P.save(fig, path, table.reset_index())


def remaining_life() -> None:
    val = {}
    for s in SUBSETS:
        low = s.lower()
        seq = (
            one("rul/rul-fd001-sequence-*/metrics_validation_summary.csv")
            if s == "FD001"
            else RES / f"rul/rul-fd002-fd004-sequence-gpu/{low}_metrics_validation_summary.csv"
        )
        q = pd.read_csv(seq).set_index("model").rmse_mean
        tab = pd.read_csv(one(f"rul/rul-{low}-tabular-*/metrics_validation_summary.csv"))
        val[s] = {
            "Transformer": q["transformer"],
            "LSTM": q["lstm"],
            "Best tabular": tab.rmse_mean.min(),
        }
    grouped_bars(
        pd.DataFrame(val).T,
        "Validation error by subset (lower is better)",
        OUT / "remaining_life_validation.png",
        "RMSE (cycles)",
    )
    test = pd.read_csv(RES / "rul/test_summary_frozen.csv")
    test["name"] = test.model.map(
        lambda m: "Transformer" if "transformer" in m else "LSTM" if "lstm" in m else "Best tabular"
    )
    table = test.pivot(index="subset", columns="name", values="rmse_mean")
    grouped_bars(
        table[["Transformer", "LSTM", "Best tabular"]],
        "Official test error by subset, frozen models (lower is better)",
        OUT / "remaining_life_test.png",
        "RMSE (cycles)",
    )


def foundation_models() -> None:
    rows = []
    for f in (RES / "foundation-models").glob("*.jsonl"):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if r.get("status") == "ok" and r["model"] != "raw":
                rows.append({**r, "mode": r.get("mode", "frozen")})
    d = pd.DataFrame(rows)
    names = {"chronos2": "Chronos-2", "timesfm3": "TimesFM 3.0", "timestral": "Timestral"}
    ours = {}
    for s, path in [
        ("FD001", one("rul/rul-fd001-sequence-*/metrics_validation_summary.csv")),
        ("FD002", RES / "rul/rul-fd002-fd004-sequence-gpu/fd002_metrics_validation_summary.csv"),
    ]:
        ours[s] = pd.read_csv(path).set_index("model").rmse_mean["transformer"]
    modes = {"frozen": "Frozen", "lora": "LoRA", "full": "Fully fine-tuned"}
    for subset in ["FD001", "FD002"]:
        t = d[d.subset == subset].pivot_table(index="model", columns="mode", values="rmse")
        t = t.rename(index=names, columns=modes)[list(modes.values())]
        fig, ax = plt.subplots(figsize=(8, 3.6))
        for i, col in enumerate(t.columns):
            x = [j - 0.4 + 0.8 / 3 * (i + 0.5) for j in range(len(t))]
            bars = ax.bar(x, t[col], 0.8 / 3 - 0.02, color=P.SERIES[i], label=col)
            ax.bar_label(bars, fmt="%.1f", fontsize=8, color=P.INK, padding=1)
        ax.axhline(ours[subset], color=P.INK, linewidth=1.2, linestyle="--")
        ax.text(
            len(t) - 0.5,
            ours[subset] - 0.8,
            f"our Transformer {ours[subset]:.1f}",
            ha="right",
            va="top",
            fontsize=8,
            color=P.INK,
            bbox={"facecolor": P.SURFACE, "edgecolor": "none", "pad": 1},
        )
        ax.set_xticks(range(len(t)), t.index)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, t.max().max() * 1.25)
        ax.set_title(
            f"Foundation models on {subset}, validation RMSE (lower is better)", loc="left"
        )
        ax.legend(ncols=3, loc="upper left")
        fig.tight_layout()
        P.save(fig, OUT / f"foundation_models_{subset.lower()}.png", t.reset_index())


def copies() -> None:
    """Figures the experiments already drew."""
    retrain = one("retraining/retraining-policies-*/plots")
    xai = RES / "explanations" / "xai-fd001-20261210T014059Z-0c4195"
    for src, dst in [
        (retrain / "timeline_shifted_eval_new_rmse.png", "retraining_error_over_time.png"),
        (retrain / "cost_shifted.png", "retraining_cost.png"),
        (xai / "rul_global_importance_by_sensor.png", "explain_sensor_importance.png"),
        (xai / "sequence_ig_heatmap.png", "explain_transformer_heatmap.png"),
    ]:
        shutil.copyfile(src, OUT / dst)


if __name__ == "__main__":
    training_curves()
    remaining_life()
    foundation_models()
    copies()
    print("\n".join(sorted(p.name for p in OUT.glob("*.png"))))

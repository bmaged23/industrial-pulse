"""Animated versions of the documentation charts and of the engine diagram, as looping GIFs.

    uv run python scripts/reports/animate_charts.py

Every number is read from a result file. Bars grow and lines draw themselves, then the finished
chart stays on screen before the loop starts again. Needs ffmpeg.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from collections.abc import Callable, Iterable
from pathlib import Path

import pandas as pd
from draw_engine_diagram import draw as draw_engine
from matplotlib.figure import Figure

from industrial_pulse.evaluation import plotting as P

plt = P.plt
ROOT = Path(__file__).resolve().parents[2]
RES, IMG = ROOT / "results", ROOT / "docs" / "images"
CHARTS = IMG / "charts"
XAI = RES / "explanations" / "xai-fd001-20261210T014059Z-0c4195"
SUBSETS = ["FD001", "FD002", "FD003", "FD004"]
FRAMES, FPS, HOLD_SECONDS = 28, 16, 3.5


def gif(path: Path, frames: Iterable[Figure], fps: float, hold: float) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        for i, fig in enumerate(frames):
            fig.savefig(Path(tmp) / f"f{i:03d}.png", dpi=100)
            plt.close(fig)
        palette = "split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=none"
        command = [shutil.which("ffmpeg") or "ffmpeg", "-y", "-loglevel", "error"]
        command += ["-framerate", str(fps), "-i", str(Path(tmp) / "f%03d.png"), "-vf", palette]
        command += ["-loop", "0", "-final_delay", str(int(hold * 100)), str(path)]
        subprocess.run(command, check=True)
    print(path.relative_to(ROOT))


def animate(path: Path, draw: Callable[[float], Figure]) -> None:
    """`draw(t)` draws the chart at progress t in 0..1."""
    steps = [(i + 1) / FRAMES for i in range(FRAMES)]
    gif(path, (draw(1 - (1 - t) ** 3) for t in steps), FPS, HOLD_SECONDS)


def figure(size=(10, 4.2), panels=1, **kw):
    fig, axes = plt.subplots(1, panels, figsize=size, **kw)
    return fig, axes


def grouped(table: pd.DataFrame, title: str, ylabel: str, line: tuple[float, str] | None = None):
    def draw(t: float) -> Figure:
        fig, ax = figure()
        n, top = len(table.columns), table.max().max()
        width = 0.8 / n
        for i, col in enumerate(table.columns):
            x = [j - 0.4 + width * (i + 0.5) for j in range(len(table))]
            bars = ax.bar(x, table[col] * t, width - 0.02, color=P.SERIES[i], label=col)
            if t > 0.999:
                ax.bar_label(bars, fmt="%.1f" if top > 2 else "%.2f", fontsize=8, padding=1)
        if line:
            ax.axhline(line[0], color=P.INK, linewidth=1.2, linestyle="--")
            ax.text(len(table) - 0.5, line[0] * 0.97, line[1], ha="right", va="top", fontsize=8)
        ax.set_xticks(range(len(table)), table.index)
        ax.set_ylim(0, top * 1.25)
        ax.set_title(title, loc="left")
        ax.set_ylabel(ylabel)
        ax.grid(axis="x", visible=False)
        ax.legend(ncols=n, loc="upper left")
        fig.tight_layout()
        return fig

    return draw


def lines(series: list[tuple[str, pd.Series, pd.Series]], ax, t: float) -> None:
    """Draw each (name, x, y) line up to progress t, with a dot at its moving end."""
    last = max(x.max() for _, x, _ in series)
    for i, (name, x, y) in enumerate(series):
        shown = x <= x.min() + (last - x.min()) * t
        ax.plot(x[shown], y[shown], color=P.SERIES[i], label=name, linewidth=2)
        if shown.any():
            ax.plot(x[shown].iloc[-1], y[shown].iloc[-1], "o", color=P.SERIES[i])


def training_curves():
    h = pd.read_csv(CHARTS / "training_curves_fd001.csv")

    def draw(t: float) -> Figure:
        fig, axes = figure(panels=2)
        for ax, col, title in zip(
            axes,
            ["train_loss", "val_rmse"],
            ["Training loss", "Validation error (RMSE, cycles)"],
            strict=True,
        ):
            series = []
            for model, name in [("transformer", "Transformer"), ("lstm", "LSTM")]:
                g = h[h.model == model]
                m = g.groupby("epoch")[col].agg(["mean", "size"])
                m = m[m["size"] == g.seed.nunique()]["mean"]
                series.append((name, m.index.to_series(), m))
            lines(series, ax, t)
            ax.set_xlim(0, max(x.max() for _, x, _ in series) + 1)
            ax.set_ylim(h[col].min() * 0.9, h[col].max() * 1.05)
            ax.set_title(title, loc="left")
            ax.set_xlabel("epoch")
        axes[0].set_yscale("log")
        axes[1].legend(loc="upper right")
        fig.suptitle("Learning on FD001 (mean of 3 seeds)", x=0.01, ha="left")
        fig.tight_layout()
        return fig

    return draw


def retraining():
    run = sorted(RES.glob("retraining/retraining-policies-*/plots"))[-1]
    d = pd.read_csv(run / "timeline_shifted_eval_new_rmse.csv")
    names = {"A": "Never retrain", "B": "Retrain on a timetable", "C": "Retrain on drift"}
    series = [(names[p], g.batch, g.eval_new_rmse) for p, g in d.groupby("policy")]
    cost = pd.read_csv(run / "cost_shifted.csv")

    def over_time(t: float) -> Figure:
        fig, ax = figure()
        lines(series, ax, t)
        ax.set_xlim(-0.3, d.batch.max() + 0.3)
        ax.set_ylim(0, d.eval_new_rmse.max() * 1.2)
        ax.set_title("Error on engines with new flying conditions (lower is better)", loc="left")
        ax.set_xlabel("batch of new engines")
        ax.set_ylabel("RMSE (cycles)")
        ax.legend(loc="lower left", ncols=3)
        fig.tight_layout()
        return fig

    def costs(t: float) -> Figure:
        fig, ax = figure((10, 3.2))
        labels = [names[x.split()[0]] for x in cost.label]
        bars = ax.barh(labels[::-1], cost.value[::-1] * t, color=P.SERIES[:3][::-1])
        if t > 0.999:
            ax.bar_label(bars, fmt="%.0f s", padding=4)
        ax.set_xlim(0, cost.value.max() * 1.15)
        ax.set_title("Training processor time used by each policy", loc="left")
        ax.grid(axis="y", visible=False)
        fig.tight_layout()
        return fig

    return over_time, costs


def streaming():
    d = pd.read_csv(CHARTS / "streaming_load_test.csv").set_index("label")
    panels = [
        (
            "Events stored per second",
            ["1 worker", "2 workers", "4 workers", "HTTP"],
            ["kafka_burst_1w", "kafka_burst_2w", "kafka_burst_4w", "sync_closed_50"],
            "throughput",
            "%.1f",
        ),
        (
            "Typical delay at 15 events/s (ms)",
            ["Kafka", "HTTP"],
            ["kafka_steady_15", "sync_steady_15"],
            "p50",
            "%.0f",
        ),
        (
            "Accepted at 60/s offered",
            ["Kafka", "HTTP"],
            ["kafka_over_60", "sync_over_60"],
            "stored",
            "%.0f",
        ),
    ]

    def draw(t: float) -> Figure:
        fig, axes = figure((11, 3.8), panels=3, width_ratios=[2, 1, 1])
        for ax, (title, names, rows, column, fmt) in zip(axes, panels, strict=True):
            values = d.loc[rows, column]
            colors = [P.SERIES[1] if r.startswith("sync") else P.SERIES[0] for r in rows]
            bars = ax.bar(names, values * t, color=colors)
            if t > 0.999:
                ax.bar_label(bars, fmt=fmt, padding=2)
            ax.set_ylim(0, values.max() * 1.18)
            ax.set_title(title, loc="left", fontsize=10)
            ax.grid(axis="x", visible=False)
            ax.tick_params(axis="x", labelsize=8)
        fig.suptitle("Kafka (blue) against plain HTTP (orange)", x=0.01, ha="left")
        fig.tight_layout()
        return fig

    return draw


def anomaly():
    d = pd.read_csv(RES / "anomaly" / "summary_holdout_by_subset.csv")
    d = d[(d.group == "pseudo_label_study") & (d.label_fraction == 0.25)]
    table = d.pivot_table(index="subset", columns="method", values="average_precision")
    table.columns = ["A: revealed only", "B: pseudo-labels", "C: pseudo-labels", "D: all labels"]
    title = "Early warning with 25% of the labels (higher is better)"
    return grouped(table, title, "average precision")


def explanations():
    by_sensor = pd.read_csv(XAI / "rul_global_importance_by_sensor.csv").sort_values("value")
    heat = pd.read_csv(XAI / "sequence_ig_heatmap.csv", index_col=0)

    def importance(t: float) -> Figure:
        fig, ax = figure((10, 4.6))
        ax.barh(by_sensor.label, by_sensor.value * t, color=P.SERIES[0])
        ax.set_xlim(0, by_sensor.value.max() * 1.08)
        ax.set_title("Which sensors matter to the tree model (mean effect in cycles)", loc="left")
        ax.grid(axis="y", visible=False)
        fig.tight_layout()
        return fig

    def heatmap(t: float) -> Figure:
        fig, ax = figure((10, 4.6))
        shown = heat.copy()
        shown.iloc[:, max(1, round(t * heat.shape[1])) :] = float("nan")
        image = ax.imshow(shown, aspect="auto", cmap="Blues", vmin=0, vmax=heat.values.max())
        ax.set_yticks(range(len(heat)), heat.index)
        ticks = list(range(0, heat.shape[1], 5)) + [heat.shape[1] - 1]
        ax.set_xticks(ticks, [heat.columns[i] for i in ticks])
        ax.set_title(
            "What moves the Transformer: sensors (rows) over the last 30 cycles", loc="left"
        )
        ax.grid(False)
        fig.colorbar(image, ax=ax)
        fig.tight_layout()
        return fig

    return importance, heatmap


def main() -> None:
    plt.rcParams["savefig.bbox"] = "standard"  # every frame must have the same size
    for kind in ["validation", "test"]:
        table = pd.read_csv(CHARTS / f"remaining_life_{kind}.csv", index_col=0)
        where = "Official test" if kind == "test" else "Validation"
        title = f"{where} error by subset (lower is better)"
        animate(CHARTS / f"remaining_life_{kind}.gif", grouped(table, title, "RMSE (cycles)"))
    for subset in ["fd001", "fd002"]:
        table = pd.read_csv(CHARTS / f"foundation_models_{subset}.csv", index_col=0)
        ours = pd.read_csv(CHARTS / "remaining_life_validation.csv", index_col=0)
        value = ours.loc[subset.upper(), "Transformer"]
        title = f"Large pretrained models on {subset.upper()} (lower is better)"
        draw = grouped(table, title, "RMSE (cycles)", (value, f"our Transformer {value:.1f}"))
        animate(CHARTS / f"foundation_models_{subset}.gif", draw)
    animate(CHARTS / "training_curves_fd001.gif", training_curves())
    over_time, costs = retraining()
    animate(CHARTS / "retraining_error_over_time.gif", over_time)
    animate(CHARTS / "retraining_cost.gif", costs)
    animate(CHARTS / "streaming_load_test.gif", streaming())
    animate(CHARTS / "anomaly_pseudo_labels.gif", anomaly())
    importance, heatmap = explanations()
    animate(CHARTS / "explain_sensor_importance.gif", importance)
    animate(CHARTS / "explain_transformer_heatmap.gif", heatmap)
    gif(IMG / "engine" / "turbofan_sensors.gif", (draw_engine(n) for n in range(1, 9)), 0.7, 1.4)


if __name__ == "__main__":
    main()

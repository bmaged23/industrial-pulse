"""Shared static chart style (matplotlib, Agg) for report figures.

Follows a validated reference palette: categorical slots in fixed order (validated with the
dataviz palette checker, adjacent pairs, light surface), a blue<->red diverging pair with a gray
midpoint for signed attributions, and a single-hue blue ramp for magnitudes. Thin marks,
hairline solid gridlines, text in text inks (never series colors), one y-axis per chart.
Every figure is saved next to a CSV with the plotted values (the table view).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
NEG, POS, MID = "#ec4647", "#257de0", "#efefef"  # diverging poles + neutral midpoint
INK, INK_2 = "#191919", "#666666"
GRID, AXIS, SURFACE = "#e7e7e7", "#c2c2c2", "#ffffff"
BLUE_RAMP = LinearSegmentedColormap.from_list(
    "ip_blue", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "axes.titlesize": 11,
        "axes.titleweight": "semibold",
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "grid.linestyle": "-",
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "lines.linewidth": 2,
        "lines.solid_capstyle": "round",
        "legend.frameon": False,
        "legend.labelcolor": INK,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
    }
)


def save(fig, path: Path, table: pd.DataFrame | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    if table is not None:
        table.to_csv(path.with_suffix(".csv"), index=False)
    return path


def hbar(
    labels,
    values,
    title: str,
    xlabel: str,
    path: Path,
    errors=None,
    signed: bool = False,
    note: str | None = None,
) -> Path:
    """Horizontal bars, largest at top. One series -> one colour; signed -> diverging pair."""
    labels, values = list(labels), np.asarray(values, float)
    order = np.argsort(np.abs(values))
    labels = [labels[i] for i in order]
    values = values[order]
    err = None if errors is None else np.asarray(errors, float)[order]
    colors = [NEG if v < 0 else POS for v in values] if signed else SERIES[0]
    h = max(2.2, 0.32 * len(labels) + 1.0)
    fig, ax = plt.subplots(figsize=(7, h))
    ax.barh(labels, values, height=0.6, color=colors, xerr=err, ecolor=INK_2, capsize=2)
    if signed:
        ax.axvline(0, color=AXIS, linewidth=1)
    ax.grid(axis="y", visible=False)
    ax.set_title(title, loc="left")
    ax.set_xlabel(xlabel)
    if note:
        fig.text(0.01, -0.02, note, color=INK_2, fontsize=8, ha="left", va="top", wrap=True)
    table = pd.DataFrame({"label": labels, "value": values})
    if err is not None:
        table["error"] = err
    return save(fig, path, table)


def lines(
    series: dict[str, tuple[np.ndarray, np.ndarray]],
    title: str,
    xlabel: str,
    ylabel: str,
    path: Path,
    hlines: dict[str, float] | None = None,
    note: str | None = None,
) -> Path:
    """Up to 8 series in fixed slot order; legend for >= 2 series, none for one."""
    fig, ax = plt.subplots(figsize=(7, 3.8))
    rows = []
    for i, (name, (x, y)) in enumerate(series.items()):
        ax.plot(x, y, color=SERIES[i % len(SERIES)], label=name)
        rows.append(pd.DataFrame({"series": name, "x": x, "y": y}))
    for name, yv in (hlines or {}).items():
        ax.axhline(yv, color=INK_2, linewidth=1, linestyle=(0, (4, 3)))
        ax.annotate(name, (ax.get_xlim()[1], yv), color=INK_2, fontsize=8, ha="right", va="bottom")
    if len(series) > 1:
        ax.legend(loc="best")
    ax.set_title(title, loc="left")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if note:
        fig.text(0.01, -0.02, note, color=INK_2, fontsize=8, ha="left", va="top", wrap=True)
    return save(fig, path, pd.concat(rows, ignore_index=True) if rows else None)


def scatter_truth(y_true, y_pred, title: str, path: Path, unit: str = "cycles") -> Path:
    fig, ax = plt.subplots(figsize=(4.8, 4.6))
    ax.scatter(y_true, y_pred, s=16, color=SERIES[0], alpha=0.7, edgecolors=SURFACE, linewidths=0.6)
    hi = float(max(np.max(y_true), np.max(y_pred))) * 1.05
    ax.plot([0, hi], [0, hi], color=INK_2, linewidth=1)
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.set_xlabel(f"true RUL ({unit})")
    ax.set_ylabel(f"predicted RUL ({unit})")
    ax.set_title(title, loc="left")
    return save(fig, path, pd.DataFrame({"y_true": y_true, "y_pred": y_pred}))


def heatmap(matrix: np.ndarray, rows, cols, title: str, xlabel: str, path: Path, cbar: str) -> Path:
    """Magnitude heatmap on the single-hue blue ramp with a scale legend."""
    fig, ax = plt.subplots(figsize=(8, max(2.5, 0.3 * len(rows) + 1.2)))
    im = ax.imshow(matrix, aspect="auto", cmap=BLUE_RAMP, interpolation="nearest")
    ax.set_yticks(range(len(rows)), rows)
    step = max(1, len(cols) // 10)
    ax.set_xticks(range(0, len(cols), step), [cols[i] for i in range(0, len(cols), step)])
    ax.grid(False)
    ax.set_title(title, loc="left")
    ax.set_xlabel(xlabel)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label(cbar, color=INK_2)
    cb.outline.set_visible(False)
    table = pd.DataFrame(matrix, index=list(rows), columns=[str(c) for c in cols]).reset_index()
    return save(fig, path, table)

"""Schematic of the simulated turbofan (C-MAPSS) with the places its 21 sensors measure.

    uv run python scripts/reports/draw_engine_diagram.py

An original drawing, not to scale. Sensor names follow Saxena et al., "Damage propagation modeling
for aircraft engine run-to-failure simulation" (2008), the paper that describes the dataset.
"""

from pathlib import Path

from matplotlib.patches import Circle, FancyBboxPatch, Polygon

from industrial_pulse.evaluation import plotting as P

plt = P.plt
OUT = Path(__file__).resolve().parents[2] / "docs" / "images" / "engine"


def shape(ax, points, color, label=None, at=None, text="#ffffff"):
    ax.add_patch(Polygon(points, closed=True, facecolor=color, edgecolor=P.INK, linewidth=1.0))
    if label:
        ax.text(*at, label, ha="center", va="center", fontsize=10, color=text, weight="bold")


def mirrored(x0, x1, top0, top1, inner=0.0):
    return [(x0, inner + top0), (x1, inner + top1), (x1, inner - top1), (x0, inner - top0)]


def draw(highlight: int | None = None):
    """The diagram; `highlight` marks one measuring station (used by the animation)."""
    fig, ax = plt.subplots(figsize=(12, 6.8))
    ax.set_xlim(0, 120)
    ax.set_ylim(-37, 31)
    ax.set_aspect("equal")
    ax.axis("off")

    # nacelle (outer duct) with the bypass stream between it and the core
    for sign in (1, -1):
        cowl = [(10, 21), (30, 22.5), (80, 18), (80, 16.5), (30, 19.5), (11, 19)]
        shape(ax, [(x, sign * y) for x, y in cowl], "#d9d9d9")
    ax.plot([2, 112], [0, 0], color=P.AXIS, linestyle=":", linewidth=1)
    shape(ax, [(7, 0), (15, 3.6), (15, -3.6)], "#8c8c8c")  # spinner
    shape(ax, mirrored(15, 22, 18.6, 18.6), "#1757ac", "Fan", (18.5, 9))
    shape(ax, mirrored(24, 38, 11, 8.5), "#257de0", "LPC", (31, 0))
    shape(ax, mirrored(39, 58, 8.5, 5.5), "#338ced", "HPC", (48.5, 0))
    shape(ax, mirrored(59, 70, 7.5, 7.5), "#f47230", "Combustor", (64.5, 0))
    shape(ax, mirrored(71, 79, 6, 8), "#c25a1f", "HPT", (75, 0))
    shape(ax, mirrored(80, 92, 8.5, 12), "#a14a18", "LPT", (86, 0))
    shape(ax, [(93, 11), (108, 7), (108, -7), (93, -11)], "#8c8c8c", "Nozzle", (100, 0))

    for y in (14.5, -14.5):
        ax.annotate(
            "", xy=(76, y), xytext=(27, y), arrowprops={"arrowstyle": "->", "color": "#6aabf1"}
        )
    ax.text(52, 13, "bypass air", ha="center", va="top", fontsize=9, color=P.INK_2)
    ax.annotate("", xy=(6, 10), xytext=(-1, 10), arrowprops={"arrowstyle": "->", "color": P.INK_2})
    ax.text(-1, 12, "air in", fontsize=9, color=P.INK_2)
    ax.annotate(
        "", xy=(118, 0), xytext=(109, 0), arrowprops={"arrowstyle": "->", "color": "#f47230"}
    )
    ax.text(113.5, 2, "exhaust", ha="center", fontsize=9, color=P.INK_2)

    # numbered measurement stations: (number, point on the engine, marker position)
    stations = [
        (1, (13, 7), (8, 26)),
        (2, (27, 14.5), (25, 26)),
        (3, (38.5, 8.2), (45, 26)),
        (4, (58.5, 5.5), (66, 26)),
        (5, (92, 11.5), (96, 26)),
        (6, (18.5, -12), (14, -22.5)),
        (7, (52, -5.9), (46, -22.5)),
        (8, (72, -5.8), (70, -22.5)),
    ]
    for n, point, marker in stations:
        ax.plot([point[0], marker[0]], [point[1], marker[1]], color=P.INK, linewidth=0.8)
        ax.add_patch(Circle(point, 0.6, color=P.INK, zorder=4))
        on = n == highlight
        if on:  # ring on the engine and a filled marker
            ax.add_patch(Circle(point, 2.6, fill=False, edgecolor="#f47230", lw=3, zorder=4))
        face = "#f47230" if on else "#ffffff"
        ax.add_patch(Circle(marker, 2.8 if on else 2.2, facecolor=face, edgecolor=P.INK, zorder=5))
        ax.text(*marker, str(n), ha="center", va="center", fontsize=9, weight="bold", zorder=6)

    ax.add_patch(
        FancyBboxPatch(
            (-1, -37), 121, 11.5, boxstyle="round,pad=0.3", facecolor="#f6f6f6", edgecolor=P.GRID
        )
    )
    left = [
        "1  Fan inlet: temperature s1, pressure s5",
        "2  Bypass duct: pressure s6, bypass ratio s15",
        "3  LPC outlet: temperature s2",
        "4  HPC outlet: temperature s3, pressure s7, s11",
    ]
    right = [
        "5  LPT outlet: temperature s4, engine pressure ratio s10",
        "6  Fan shaft: speed s8, corrected s13, demanded s18, s19",
        "7  Core shaft: speed s9, corrected s14",
        "8  Fuel and bleed air: s12, s16, s17, s20, s21",
    ]
    for i, (a, b) in enumerate(zip(left, right, strict=True)):
        for x, text, n in ((1, a, i + 1), (58, b, i + 5)):
            style = {"color": "#c2440e", "weight": "bold"} if n == highlight else {"color": P.INK}
            ax.text(x, -28 - 2.4 * i, text, fontsize=9.5, va="center", **style)
    ax.set_title(
        "The monitored engine: a simulated turbofan and its 21 sensors (s1 to s21)", loc="left"
    )
    return fig


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    draw().savefig(OUT / "turbofan_sensors.png")


if __name__ == "__main__":
    main()

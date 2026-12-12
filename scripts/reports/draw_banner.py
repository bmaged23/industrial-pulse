"""The banner at the top of the README.

uv run python scripts/reports/draw_banner.py
"""

from pathlib import Path

from matplotlib.patches import Polygon

from industrial_pulse.evaluation import plotting as P

plt = P.plt
OUT = Path(__file__).resolve().parents[2] / "docs" / "images" / "banner.png"
BACKGROUND = "#0e1726"


def main() -> None:
    fig = plt.figure(figsize=(12, 3.4), facecolor=BACKGROUND)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 34)
    ax.axis("off")

    def shape(points, color):
        ax.add_patch(Polygon(points, closed=True, facecolor=color, edgecolor="none"))

    def part(x0, x1, half0, half1, color):
        shape([(x0, 17 + half0), (x1, 17 + half1), (x1, 17 - half1), (x0, 17 - half0)], color)

    for sign in (1, -1):  # nacelle
        cowl = [(70, 13), (82, 14.5), (103, 11.5), (103, 10.3), (82, 12.6), (70.6, 11.6)]
        shape([(x, 17 + sign * y) for x, y in cowl], "#33425c")
    shape([(69, 17), (74, 19.4), (74, 14.6)], "#8c9ab3")
    part(74, 77.5, 11.3, 11.3, "#1757ac")
    part(78.5, 87, 7.2, 5.6, "#257de0")
    part(87.7, 97, 5.6, 3.6, "#338ced")
    part(97.7, 103, 4.8, 4.8, "#f47230")
    part(103.7, 107, 3.9, 5.2, "#c25a1f")
    part(107.7, 112, 5.5, 7.4, "#a14a18")
    part(112.7, 118, 6.8, 4.4, "#66748f")

    ax.text(5, 22.5, "IndustrialPulse", fontsize=44, weight="bold", color="#ffffff", va="center")
    ax.text(
        5.3,
        13.2,
        "Predictive maintenance for turbofan engines",
        fontsize=17,
        color="#cce3fd",
        va="center",
    )
    ax.text(
        5.3,
        8,
        "Remaining life  ·  early warning  ·  explanations  ·  live streaming",
        fontsize=12.5,
        color="#8c9ab3",
        va="center",
    )
    fig.savefig(OUT, facecolor=BACKGROUND, bbox_inches=None, dpi=150)


if __name__ == "__main__":
    main()

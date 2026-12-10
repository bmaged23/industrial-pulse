"""Server-rendered SVG charts for the engineer console (no chart library, no inline styles/JS).

Follows the project's validated palette (`dashboard/app.py`, `evaluation/plotting.py`): one hue
per measure (never a dual axis), 2 px lines, recessive grid, thresholds as labelled dashed lines,
signed attributions on the blue/red diverging pair. Values are escaped; hover readouts are driven
by `static/app.js` from `data-*` attributes, with an SVG <title> fallback and a table view.
"""

from __future__ import annotations

import json
import math
from html import escape
from typing import Any

RUL, ANOMALY = "#257de0", "#f47230"
POS, NEG = "#257de0", "#ec4647"
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
WARN, CRIT = "#b7791f", "#c53030"  # threshold rules (text-contrast safe on white)


def _ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    if not math.isfinite(lo) or not math.isfinite(hi) or hi <= lo:
        return [lo]
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = min((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw), default=raw)
    start = math.ceil(lo / step) * step
    out, v = [], start
    while v <= hi + 1e-9:
        out.append(round(v, 10))
        v += step
    return out


def _fmt(v: float) -> str:
    return f"{v:.0f}" if abs(v) >= 10 or v == int(v) else f"{v:.2f}"


def line_chart(
    xs: list[float],
    ys: list[float | None],
    *,
    title: str,
    y_label: str,
    color: str,
    unit: str = "",
    thresholds: list[tuple[float, str, str]] | None = None,
    y_min: float | None = 0.0,
    y_max: float | None = None,
    width: int = 560,
    height: int = 250,
) -> str:
    """One series over operating cycles. `thresholds`: (value, label, colour) dashed rules."""
    pts = [(x, y) for x, y in zip(xs, ys, strict=False) if y is not None and math.isfinite(y)]
    m = {"l": 48, "r": 84, "t": 14, "b": 36}
    pw, ph = width - m["l"] - m["r"], height - m["t"] - m["b"]
    label = escape(title)
    if not pts:
        return (
            f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="{label}">'
            f'<text x="{width / 2}" y="{height / 2}" text-anchor="middle" fill="{INK_2}" '
            f'font-size="13">No predictions yet</text></svg>'
        )
    x0, x1 = min(p[0] for p in pts), max(p[0] for p in pts)
    x1 = x1 if x1 > x0 else x0 + 1
    vals = [p[1] for p in pts] + [t[0] for t in thresholds or []]
    lo = min(vals) if y_min is None else y_min
    hi = max(vals) if y_max is None else y_max
    hi = hi * 1.08 if hi > 0 else hi + 1
    if hi <= lo:
        hi = lo + 1

    def sx(x: float) -> float:
        return m["l"] + (x - x0) / (x1 - x0) * pw

    def sy(y: float) -> float:
        return m["t"] + ph - (min(max(y, lo), hi) - lo) / (hi - lo) * ph

    parts = [
        f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="{label}" '
        f'data-chart="line" data-unit="{escape(unit)}" data-ylabel="{escape(y_label)}" '
        f'data-points="{escape(json.dumps([[p[0], round(p[1], 3)] for p in pts]))}" '
        f'data-x0="{x0}" data-x1="{x1}" data-plot="{m["l"]},{m["t"]},{pw},{ph}" '
        f'data-ylo="{lo}" data-yhi="{hi}" data-color="{color}">',
        f"<title>{label}</title>",
    ]
    for v in _ticks(lo, hi):
        y = sy(v)
        parts.append(
            f'<line x1="{m["l"]}" x2="{m["l"] + pw}" y1="{y:.1f}" y2="{y:.1f}" '
            f'stroke="{GRID}" stroke-width="1"/>'
            f'<text x="{m["l"] - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="11" '
            f'fill="{INK_2}">{_fmt(v)}</text>'
        )
    for v in _ticks(x0, x1, 6):
        x = sx(v)
        parts.append(
            f'<text x="{x:.1f}" y="{m["t"] + ph + 20}" text-anchor="middle" font-size="11" '
            f'fill="{INK_2}">{_fmt(v)}</text>'
        )
    parts.append(
        f'<line x1="{m["l"]}" x2="{m["l"] + pw}" y1="{m["t"] + ph}" y2="{m["t"] + ph}" '
        f'stroke="{AXIS}" stroke-width="1"/>'
        f'<text x="{m["l"] + pw / 2}" y="{height - 4}" text-anchor="middle" font-size="11" '
        f'fill="{INK_2}">Operating cycle</text>'
        f'<text x="14" y="{m["t"] + ph / 2}" text-anchor="middle" font-size="11" fill="{INK_2}" '
        f'transform="rotate(-90 14 {m["t"] + ph / 2})">{escape(y_label)}</text>'
    )
    label_ys: list[float] = []
    for value, name, col in sorted(thresholds or [], key=lambda t: -t[0]):
        y = sy(value)
        ty = y + 4
        for prev in label_ys:  # keep threshold labels at least 13 px apart
            if abs(ty - prev) < 13:
                ty = prev + 13
        label_ys.append(ty)
        parts.append(
            f'<line x1="{m["l"]}" x2="{m["l"] + pw}" y1="{y:.1f}" y2="{y:.1f}" stroke="{col}" '
            f'stroke-width="1.5" stroke-dasharray="5 4"/>'
            f'<text x="{m["l"] + pw + 6}" y="{ty:.1f}" font-size="11" fill="{col}">'
            f"{escape(name)} {_fmt(value)}</text>"
        )
    path = " ".join(
        f"{'M' if i == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for i, (x, y) in enumerate(pts)
    )
    parts.append(
        f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2" '
        f'stroke-linejoin="round" stroke-linecap="round"/>'
    )
    lx, ly = pts[-1]
    parts.append(
        f'<circle cx="{sx(lx):.1f}" cy="{sy(ly):.1f}" r="4.5" fill="{color}" stroke="#fff" '
        f'stroke-width="2"><title>cycle {_fmt(lx)}: {_fmt(ly)}{escape(unit)}</title></circle>'
        f'<text x="{sx(lx) - 8:.1f}" y="{sy(ly) - 10:.1f}" text-anchor="end" font-size="12" '
        f'font-weight="600" fill="{INK}" stroke="#fff" stroke-width="4" paint-order="stroke">'
        f"{_fmt(ly)}{escape(unit)}</text>"
    )
    parts.append(
        f'<g class="hover" visibility="hidden"><line class="hover-x" y1="{m["t"]}" '
        f'y2="{m["t"] + ph}" stroke="{AXIS}" stroke-width="1"/>'
        f'<circle class="hover-dot" r="5" fill="{color}" stroke="#fff" stroke-width="2"/></g>'
        f'<rect class="hit" x="{m["l"]}" y="{m["t"]}" width="{pw}" height="{ph}" '
        f'fill="transparent"/>'
    )
    parts.append("</svg>")
    return "".join(parts)


def attribution_chart(records: list[dict[str, Any]], width: int = 1040, top: int = 8) -> str:
    """Horizontal diverging bars: what pushed the predicted remaining life up or down."""
    recs = sorted(records, key=lambda r: -abs(float(r["signed_attribution"])))[:top]
    if not recs:
        return '<p class="muted">No attribution available.</p>'
    row, m = 30, {"l": 300, "r": 70, "t": 8}
    height = m["t"] + row * len(recs) + 24
    pw = width - m["l"] - m["r"]
    mx = max(abs(float(r["signed_attribution"])) for r in recs) or 1.0
    mid = m["l"] + pw / 2
    parts = [
        f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="Top factors behind this prediction">',
        f'<line x1="{mid}" x2="{mid}" y1="{m["t"]}" y2="{height - 20}" stroke="{AXIS}"/>',
    ]
    for i, r in enumerate(recs):
        v = float(r["signed_attribution"])
        y = m["t"] + i * row
        w = abs(v) / mx * (pw / 2 - 56)  # leave room for the value label
        x = mid if v >= 0 else mid - w
        col = POS if v >= 0 else NEG
        name = escape(str(r.get("label") or r.get("feature_id")))
        sign = "+" if v >= 0 else "−"
        tx, anchor = (mid + w + 6, "start") if v >= 0 else (mid - w - 6, "end")
        parts.append(
            f'<text x="{m["l"] - 10}" y="{y + 19}" text-anchor="end" font-size="12" '
            f'fill="{INK}">{name}</text>'
            f'<rect x="{x:.1f}" y="{y + 6}" width="{max(w, 1):.1f}" height="18" rx="3" '
            f'fill="{col}"><title>{name}: {sign}{abs(v):.1f} cycles</title></rect>'
            f'<text x="{tx:.1f}" y="{y + 19}" text-anchor="{anchor}" font-size="11" '
            f'fill="{INK_2}">{sign}{abs(v):.1f}</text>'
        )
    parts.append(
        f'<text x="{mid - 8}" y="{height - 4}" text-anchor="end" font-size="11" fill="{INK_2}">'
        f"◀ shortens remaining life</text>"
        f'<text x="{mid + 8}" y="{height - 4}" font-size="11" fill="{INK_2}">'
        f"lengthens remaining life ▶</text></svg>"
    )
    return "".join(parts)

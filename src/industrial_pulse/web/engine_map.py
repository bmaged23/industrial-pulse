"""Schematic of the turbofan, coloured by how strongly each group of sensors lowers the estimate.

It shows which readings drive the remaining-life estimate. It is not a fault diagnosis: the model
does not know which part is damaged. Server-rendered SVG; colours and the pulse come from app.css
(the content security policy forbids inline styles), and hover text uses SVG <title>.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from html import escape
from typing import Any

SOME, STRONG = 5.0, 20.0  # cycles taken off the estimate
RISE_FRACTION = 0.5  # a change below this many early standard deviations reads as "steady"

# Sensor names follow Saxena et al. (2008), the paper that describes the dataset.
SENSORS = {
    1: "Fan inlet temperature",
    2: "Low-pressure compressor outlet temperature",
    3: "High-pressure compressor outlet temperature",
    4: "Low-pressure turbine outlet temperature",
    5: "Fan inlet pressure",
    6: "Bypass duct pressure",
    7: "Compressor outlet pressure",
    8: "Fan speed",
    9: "Core speed",
    10: "Engine pressure ratio",
    11: "Compressor outlet static pressure",
    12: "Fuel flow ratio",
    13: "Corrected fan speed",
    14: "Corrected core speed",
    15: "Bypass ratio",
    16: "Burner fuel-air ratio",
    17: "Bleed air heat",
    18: "Demanded fan speed",
    19: "Demanded corrected fan speed",
    20: "High-pressure turbine cooling air",
    21: "Low-pressure turbine cooling air",
}

# (number, name, sensors, point on the engine, marker position)
STATIONS: list[tuple[int, str, tuple[int, ...], tuple[int, int], tuple[int, int]]] = [
    (1, "Fan inlet", (1, 5), (130, 130), (80, 28)),
    (2, "Bypass duct", (6, 15), (270, 72), (250, 28)),
    (3, "Low-pressure compressor outlet", (2,), (385, 123), (450, 28)),
    (4, "High-pressure compressor outlet", (3, 7, 11), (585, 150), (660, 28)),
    (5, "Low-pressure turbine outlet", (4, 10), (920, 100), (960, 28)),
    (6, "Fan shaft", (8, 13, 18, 19), (185, 315), (140, 412)),
    (7, "Core shaft", (9, 14), (520, 251), (460, 412)),
    (8, "Fuel and bleed air (not one place)", (12, 16, 17, 20, 21), (720, 250), (700, 412)),
]

# (label, polygon points, label position)
PARTS = [
    ("", "70,220 150,184 150,256", None),
    ("Fan", "150,80 220,80 220,360 150,360", (185, 150)),
    ("LPC", "240,110 380,135 380,305 240,330", (310, 225)),
    ("HPC", "390,135 580,165 580,275 390,305", (485, 225)),
    ("Burner", "590,145 700,145 700,295 590,295", (645, 225)),
    ("HPT", "710,160 790,140 790,300 710,280", (750, 225)),
    ("LPT", "800,135 920,100 920,340 800,305", (860, 225)),
    ("Nozzle", "930,110 1070,150 1070,290 930,330", (1000, 225)),
]


def plain_name(feature_id: str) -> str:
    found = re.match(r"sensor_(\d+)", feature_id)
    return f"{SENSORS[int(found.group(1))]} (s{int(found.group(1))})" if found else ""


def level(lowering: float) -> str:
    return "strong" if lowering >= STRONG else "some" if lowering >= SOME else "little"


def trend(values: Sequence[float]) -> str:
    """Latest 10 flights against the first 30 of this engine, as a word."""
    if len(values) < 40:
        return ""
    early, late = values[:30], values[-10:]
    mean = sum(early) / len(early)
    std = (sum((v - mean) ** 2 for v in early) / len(early)) ** 0.5
    change = sum(late) / len(late) - mean
    if abs(change) <= max(RISE_FRACTION * std, 1e-9):
        return "steady"
    return "rising" if change > 0 else "falling"


def stations(records: list[dict[str, Any]], readings: Mapping[str, Sequence[float]]) -> list[dict]:
    """Per measuring point: the cycles its sensors take off the estimate, and the detail lines."""
    effect: dict[int, float] = {}
    for r in records:
        found = re.match(r"sensor_(\d+)", str(r["feature_id"]))
        if found:  # tabular models have several features per sensor
            n = int(found.group(1))
            effect[n] = effect.get(n, 0.0) + float(r["signed_attribution"])
    out = []
    for number, name, sensors, point, marker in STATIONS:
        lines = []
        for n in sensors:
            if n not in effect:
                continue
            v = effect[n]
            verb = "takes off" if v < 0 else "adds"
            word = trend(readings.get(f"sensor_{n:02d}", []))
            line = f"{SENSORS[n]} (s{n}): {verb} {abs(v):.1f} flights"
            lines.append(line + (f", {word}" if word else ""))
        lowering = -sum(min(effect.get(n, 0.0), 0.0) for n in sensors)
        out.append(
            {
                "number": number,
                "name": name,
                "lowering": lowering,
                "level": level(lowering) if records else "none",
                "lines": lines or (["Not used by the model"] if records else []),
                "point": point,
                "marker": marker,
            }
        )
    return out


def diagram(items: list[dict]) -> str:
    out = [
        '<svg class="engine-map" viewBox="0 0 1120 450" role="img" '
        'aria-label="Engine diagram: which sensor readings lower the remaining-life estimate">',
        '<polygon class="duct" points="90,62 260,44 800,88 800,100 260,66 95,80"/>',
        '<polygon class="duct" points="90,378 260,396 800,352 800,340 260,374 95,360"/>',
        '<line class="axis" x1="40" y1="220" x2="1100" y2="220"/>',
    ]
    for label, points, at in PARTS:
        out.append(f'<polygon class="part" points="{points}"/>')
        if at:
            out.append(f'<text class="part-name" x="{at[0]}" y="{at[1]}">{label}</text>')
    for s in items:
        (px, py), (mx, my) = s["point"], s["marker"]
        head = f"{s['number']}. {s['name']}"
        tip = escape("\n".join([head, *s["lines"]]))
        out.append(f'<g class="station {s["level"]}" tabindex="0"><title>{tip}</title>')
        out.append(f'<line x1="{px}" y1="{py}" x2="{mx}" y2="{my}"/>')
        if s["level"] == "strong":
            out.append(f'<circle class="pulse" cx="{px}" cy="{py}" r="12"/>')
        out.append(f'<circle class="spot" cx="{px}" cy="{py}" r="11"/>')
        out.append(f'<circle class="num" cx="{mx}" cy="{my}" r="19"/>')
        out.append(f'<text x="{mx}" y="{my}">{s["number"]}</text></g>')
    return "".join(out) + "</svg>"

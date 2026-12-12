"""The animated "how it works" diagram (SVG with SMIL animation, plays on GitHub).

uv run python scripts/reports/draw_flow_diagram.py
"""

from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).resolve().parents[2] / "docs" / "images" / "architecture" / "data_flow.svg"

BLUE, ORANGE, GREEN, PURPLE = "#338ced", "#f47230", "#2fb67c", "#a07df0"

# key: (x, y, title, plain-words subtitle, accent)
BOXES = {
    "engine": (20, 120, "Engine", "21 sensors, every flight", BLUE),
    "stream": (260, 120, "Live stream", "Kafka or the web API", BLUE),
    "model": (500, 120, "Prediction models", "life left + warning score", ORANGE),
    "store": (740, 120, "Database", "every reading and answer", BLUE),
    "console": (980, 120, "Engineer's screen", "charts, alerts, reasons", GREEN),
    "explain": (740, 290, "Explainer", "which sensors mattered", GREEN),
    "retrain": (500, 290, "Retraining", "builds and tests a new model", PURPLE),
}
WIDTH, HEIGHT = 200, 84

# (path, colour, seconds, boxes lit, caption)
STEPS = [
    (
        "M220 162 H260",
        BLUE,
        1.6,
        ["engine", "stream"],
        "The engine sends its sensor readings after every flight.",
    ),
    (
        "M460 162 H500",
        BLUE,
        1.6,
        ["stream", "model"],
        "The readings travel through a live stream to the models.",
    ),
    (
        "M700 162 H740",
        ORANGE,
        1.6,
        ["model", "store"],
        "The models estimate the flights left and a warning score. Both are saved.",
    ),
    (
        "M940 162 H980",
        GREEN,
        1.6,
        ["store", "console"],
        "The engineer sees every engine, sorted by which needs attention.",
    ),
    (
        "M840 204 V290 M940 332 H1100 V204",
        GREEN,
        2.6,
        ["store", "explain", "console"],
        "One click explains a prediction: which sensors pushed it up or down.",
    ),
    (
        "M1050 204 V250 H600 V290 M600 290 V204",
        PURPLE,
        3.0,
        ["console", "retrain", "model"],
        "The engineer can ask for a new model. It is used only after they approve it.",
    ),
]
SECONDS = 4
LOOP = SECONDS * len(STEPS)


def box(key):
    x, y, title, sub, accent = BOXES[key]
    lit = [i for i, step in enumerate(STEPS) if key in step[3]]
    values = ";".join("1" if i in lit else "0" for i in range(len(STEPS)))
    return f"""
  <rect x="{x}" y="{y}" width="{WIDTH}" height="{HEIGHT}" rx="12" fill="#18243a" stroke="#33425c"/>
  <rect x="{x}" y="{y}" width="{WIDTH}" height="{HEIGHT}" rx="12" fill="none" stroke="{accent}"
        stroke-width="3.5" opacity="0">
    <animate attributeName="opacity" values="{values}" calcMode="discrete" dur="{LOOP}s"
             repeatCount="indefinite"/>
  </rect>
  <text x="{x + WIDTH / 2}" y="{y + 36}" class="title">{escape(title)}</text>
  <text x="{x + WIDTH / 2}" y="{y + 61}" class="sub">{escape(sub)}</text>"""


def dot(colour, seconds, delay, path):
    motion = f'dur="{seconds}s" begin="-{delay:.2f}s" repeatCount="indefinite" path="{path}"'
    return f'<circle r="5" fill="{colour}"><animateMotion {motion}/></circle>'


def flow(path, colour, seconds):
    parts = path.replace(" M", "|M").split("|")
    dots = "".join(
        dot(colour, seconds, seconds * (k + 0.5 * n) / 3, part)
        for n, part in enumerate(parts)
        for k in range(3)
    )
    line = f'fill="none" stroke="{colour}" stroke-width="2" opacity="0.45"'
    return f'<path d="{path}" {line}/>{dots}'


def caption(i, text):
    values = ";".join("1" if j == i else "0" for j in range(len(STEPS)))
    colour = STEPS[i][1]
    return f"""
  <g opacity="{1 if i == 0 else 0}">
    <animate attributeName="opacity" values="{values}" calcMode="discrete" dur="{LOOP}s"
             repeatCount="indefinite"/>
    <circle cx="62" cy="452" r="20" fill="{colour}"/>
    <text x="62" y="459" class="number">{i + 1}</text>
    <text x="98" y="459" class="caption">{escape(text)}</text>
  </g>"""


def main() -> None:
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 500"
  width="1200" height="500"
  font-family="Segoe UI, DejaVu Sans, Arial, sans-serif" role="img"
  aria-label="How IndustrialPulse works: {escape(" ".join(s[4] for s in STEPS))}">
  <style>
    .head {{ font-size: 26px; font-weight: 700; fill: #ffffff; }}
    .title {{ font-size: 18px; font-weight: 700; fill: #ffffff; text-anchor: middle; }}
    .sub {{ font-size: 13px; fill: #a9b8d1; text-anchor: middle; }}
    .number {{ font-size: 20px; font-weight: 700; fill: #0e1726; text-anchor: middle; }}
    .caption {{ font-size: 21px; fill: #ffffff; }}
  </style>
  <rect width="1200" height="500" rx="16" fill="#0e1726"/>
  <text x="30" y="56" class="head">How it works</text>
  {"".join(flow(s[0], s[1], s[2]) for s in STEPS)}
  {"".join(box(k) for k in BOXES)}
  <rect x="24" y="420" width="1152" height="64" rx="12" fill="#18243a"/>
  {"".join(caption(i, s[4]) for i, s in enumerate(STEPS))}
</svg>
"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(svg, encoding="utf-8")


if __name__ == "__main__":
    main()

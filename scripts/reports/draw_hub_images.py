"""Pictures for the Docker Hub pages, which cannot show the SVG diagram.

    uv run --with playwright python scripts/reports/draw_hub_images.py

Writes the data flow as an animated GIF and the retraining pipeline as a PNG.
`CHROME=/path/to/chrome` uses an existing browser instead of Playwright's own.
"""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

IMAGES = Path(__file__).resolve().parents[2] / "docs" / "images" / "architecture"
FPS, LOOP_SECONDS = 8, 24

# (title, plain-words line, colour)
STAGES = [
    ("1. Request", "The engineer asks for a new model", "#338ced"),
    ("2. Train", "Airflow trains a candidate", "#a07df0"),
    ("3. Check", "7 checks against the live model", "#f47230"),
    ("4. Approve", "A person says yes or no", "#2fb67c"),
    ("5. Go live", "Canary test, then switch; roll back on failure", "#2fb67c"),
]


def look(n: int, active: int | None, colour: str) -> str:
    """The step being shown glows; later steps are dimmed."""
    if active is None:
        return ""
    if n == active:
        return f"box-shadow:0 0 0 4px {colour}66;transform:translateY(-6px)"
    return "opacity:.35" if n > active else ""


def retraining_html(active: int | None = None) -> str:
    cards = "<div class='arrow'>&#10140;</div>".join(
        f"<div class='card' style='border-color:{colour};{look(n, active, colour)}'>"
        f"<b style='color:{colour}'>{title}</b><span>{line}</span></div>"
        for n, (title, line, colour) in enumerate(STAGES)
    )
    return f"""<style>
      body {{ margin:0; width:1200px; height:300px; background:#0e1726; color:#fff;
             font-family:DejaVu Sans,Segoe UI,Arial,sans-serif }}
      h1 {{ margin:0; padding:26px 30px 22px; font-size:24px }}
      .row {{ display:flex; align-items:center; gap:8px; padding:0 20px }}
      .card {{ box-sizing:border-box; width:194px; height:130px; padding:16px 12px;
              border:2px solid;
              border-radius:12px; background:#18243a; text-align:center }}
      .card b {{ display:block; font-size:18px; margin-bottom:10px }}
      .card span {{ display:block; font-size:13.5px; line-height:1.4; color:#cce3fd }}
      .arrow {{ color:#66748f; font-size:22px; width:40px; text-align:center }}
      p {{ margin:0; padding:24px 30px; font-size:15px; color:#a9b8d1 }}
    </style>
    <h1>Retraining: nothing changes until a person approves it</h1>
    <div class="row">{cards}</div>
    <p>A failed check, a "Reject" or a failed canary test keeps the current model in use.</p>"""


def draw_flow(page: Page) -> None:
    page.set_viewport_size({"width": 1200, "height": 500})
    page.goto((IMAGES / "data_flow.svg").as_uri())
    page.evaluate("document.documentElement.pauseAnimations()")
    with tempfile.TemporaryDirectory() as tmp:
        for frame in range(FPS * LOOP_SECONDS):
            page.evaluate(f"document.documentElement.setCurrentTime({frame / FPS + 0.01})")
            page.screenshot(path=Path(tmp) / f"f{frame:03d}.png")
        palette = (
            "scale=1000:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse=dither=none"
        )
        subprocess.run(
            [
                shutil.which("ffmpeg") or "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-framerate",
                str(FPS),
                "-i",
                str(Path(tmp) / "f%03d.png"),
                "-vf",
                palette,
                str(IMAGES / "data_flow.gif"),
            ],
            check=True,
        )


def main() -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.environ.get("CHROME"))
        page = browser.new_page()
        draw_flow(page)
        slide = browser.new_page(viewport={"width": 1200, "height": 300})  # not the SVG document
        slide.set_content(retraining_html())
        slide.screenshot(path=IMAGES / "retraining_pipeline.png")
        with tempfile.TemporaryDirectory() as tmp:
            for n, active in enumerate([*range(len(STAGES)), None]):
                slide.set_content(retraining_html(active))
                slide.screenshot(path=Path(tmp) / f"f{n}.png")
            subprocess.run(
                [
                    shutil.which("ffmpeg") or "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-framerate",
                    "0.8",
                    "-i",
                    str(Path(tmp) / "f%d.png"),
                    "-loop",
                    "0",
                    "-final_delay",
                    "300",
                    str(IMAGES / "retraining_pipeline.gif"),
                ],
                check=True,
            )
        browser.close()


if __name__ == "__main__":
    main()

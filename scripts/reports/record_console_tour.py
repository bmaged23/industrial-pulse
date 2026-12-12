"""Record the step-by-step tour of the engineer console from a running system.

Start the stack, create a sign-in that may see engines FD001/test/03*, then:

    TOUR_PASSWORD=... uv run --with playwright python scripts/reports/record_console_tour.py

Writes the numbered screenshots, the animated GIF, an MP4 and docs/guides/how-to-use.md.
`CHROME=/path/to/chrome` uses an existing browser instead of Playwright's own.
"""

import base64
import os
import shutil
import subprocess
import tempfile
from html import escape
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[2]
FRAMES = ROOT / "docs" / "images" / "tour"
DEMO = ROOT / "docs" / "images" / "demo"
GUIDE = ROOT / "docs" / "guides" / "how-to-use.md"
URL = os.environ.get("TOUR_URL", "http://127.0.0.1:8000/ui")
USER = os.environ.get("TOUR_USER", "demo.engineer")

# highlight and mouse pointer drawn on the page; position:fixed so the layout does not move
HIGHLIGHT = """(box) => {
  const root = document.createElement('div'); root.id = 'tour';
  root.style.cssText = 'position:fixed;left:0;top:0;z-index:9999';
  const add = (css) => { const d = document.createElement('div');
    d.style.cssText = css; root.appendChild(d); return d; };
  add(`position:fixed;left:${box.x-8}px;top:${box.y-8}px;width:${box.width+16}px;
       height:${box.height+16}px;border:4px solid #f47230;border-radius:12px;
       box-shadow:0 0 0 6px rgba(244,114,48,.28)`);
  const p = add(`position:fixed;left:${box.x+Math.min(box.width*0.7, box.width-6)}px;
       top:${box.y+box.height*0.6}px`);
  p.innerHTML = '<svg width="34" height="44" viewBox="0 0 17 22">'
    + '<path d="M1 1v17l4.5-4 3 7 3-1.3-3-6.7h6z" fill="#fff" stroke="#000" stroke-width="1.3"/>'
    + '</svg>';
  document.body.appendChild(root);
}"""

# one picture of the tour: the screenshot with the caption bar below it (nothing is covered)
FRAME = """<body style="margin:0;width:1280px;font-family:DejaVu Sans,Segoe UI,Arial,sans-serif">
<img src="data:image/png;base64,{image}" style="display:block;width:1280px;height:720px">
<div style="height:116px;background:#0e1726;border-top:4px solid #f47230;display:flex;
     align-items:center;gap:22px;padding:0 30px">
  <div style="flex:none;width:54px;height:54px;border-radius:50%;background:#f47230;color:#0e1726;
       font-size:24px;font-weight:700;display:flex;align-items:center;justify-content:center">{step}</div>
  <div><div style="color:#fff;font-size:23px;font-weight:700;margin-bottom:6px">{title}</div>
       <div style="color:#cce3fd;font-size:17px;line-height:1.35">{text}</div></div>
</div></body>"""

# only the newest retraining request; older ones are hidden in the pictures
NEWEST = "#retraining article:first-of-type"
ONLY_NEWEST = "#retraining article:not(:first-of-type) { display: none }"


class Tour:
    def __init__(self, page: Page) -> None:
        self.page = page
        self.composer = page.context.new_page()
        self.composer.set_viewport_size({"width": 1280, "height": 840})
        self.steps: list[tuple[str, str, str, float]] = []

    def shot(self, title: str, text: str, target: str | None = None, seconds: float = 6) -> None:
        page, box = self.page, None
        page.wait_for_timeout(500)
        if target:
            element = page.locator(target).first
            element.evaluate("e => e.scrollIntoView({block: 'center'})")
            box = element.bounding_box()
            box["height"] = min(box["height"], 710 - box["y"])  # tall targets: stay on screen
        else:
            page.evaluate("window.scrollTo(0, 0)")
        number = len(self.steps) + 1
        name = f"step-{number:02d}.png"
        if box:
            page.evaluate(HIGHLIGHT, box)
        image = base64.b64encode(page.screenshot()).decode()
        page.evaluate("document.getElementById('tour')?.remove()")
        words = {"step": number, "title": escape(title), "text": escape(text)}
        self.composer.set_content(FRAME.format(image=image, **words))
        self.composer.screenshot(path=FRAMES / name)
        self.steps.append((name, title, text, seconds))
        print(number, title, flush=True)


def run_tour(page: Page, password: str) -> list[tuple[str, str, str, float]]:
    t = Tour(page)
    page.goto(f"{URL}/login")
    page.fill("input[name=username]", USER)
    page.fill("input[name=password]", password)
    t.shot(
        "Sign in",
        "Type the username and password you were given, then press Sign in.",
        "button:has-text('Sign in')",
    )
    page.click("button:has-text('Sign in')")

    page.goto(f"{URL}/live")
    t.shot(
        "Feed in engine readings",
        "Open Live data. This page shows whether the parts of the system are working.",
        "a[href='/ui/live']",
    )
    page.select_option("select[name=subset]", "FD001")
    page.fill("input[name=engines]", "40")
    page.fill("input[name=rate]", "40")
    t.shot(
        "Start a replay",
        "Press Start replay. It sends recorded engine readings in, as if engines were flying now.",
        "button:has-text('Start replay')",
    )
    page.click("button:has-text('Start replay')")
    page.wait_for_selector("text=Replay started")
    t.shot(
        "Readings are arriving",
        "The system now works on its own. Give it a few minutes to process everything.",
        "text=Replay started",
    )
    page.wait_for_timeout(int(os.environ.get("TOUR_WAIT", "300")) * 1000)

    page.goto(f"{URL}/")
    page.wait_for_selector("table.table tbody tr")
    t.shot(
        "See all your engines at once",
        "Red needs action soon, yellow needs watching, green is fine. These are the counts.",
        ".tiles",
        7,
    )
    t.shot(
        "Read the list",
        "Remaining life = flights left before failure. Warning score: 0 is calm, 1 is alarming.",
        "table.table",
        8,
    )
    t.shot(
        "Open one engine",
        "Click Details on the engine you want to check.",
        "table.table tbody tr .link-arrow",
    )
    page.locator("table.table tbody tr .link-arrow").first.click()
    page.wait_for_selector(".kpis")
    t.shot(
        "The engine at a glance",
        "Flights left, warning score, and how many readings this engine has sent.",
        ".kpis",
        7,
    )
    t.shot(
        "Follow the trend",
        "The line going down means the engine is wearing out. Move the mouse to read any point.",
        ".grid-2 .chart-wrap",
        7,
    )
    t.shot(
        "Ask why",
        "Press Explain latest prediction to see what made the system say this.",
        "button:has-text('Explain latest')",
    )
    page.click("button:has-text('Explain latest')")
    page.wait_for_selector("#why .why", timeout=180_000)
    t.shot(
        "Read the reasons",
        "These sensors pushed the estimate down (worse) or up (better), measured in flights.",
        "#why",
        9,
    )

    page.goto(f"{URL}/alerts?show=open")
    page.wait_for_selector("table.table, .empty")
    t.shot(
        "Check the alerts",
        "Every time an engine got worse, an alert was raised. They wait here until someone acts.",
        "#alerts",
        7,
    )
    if page.locator("button:has-text('Acknowledge')").count():
        page.locator("input[name=note]").first.fill("Inspection booked")
        t.shot(
            "Say you have seen it",
            "Write a short note if you like, then press Acknowledge. It does not repair anything.",
            "button:has-text('Acknowledge')",
            7,
        )
        page.locator("button:has-text('Acknowledge')").first.click()
        page.wait_for_timeout(1500)

    page.goto(f"{URL}/model")
    page.wait_for_selector(".kpis")
    hidden = page.add_style_tag(content="#retraining { display: none }")
    t.shot(
        "The model in use",
        "This is the program making the estimates. Validation error: lower means more accurate.",
        ".kpis",
        7,
    )
    page.fill("input[name=reason]", "New engine data has arrived")
    t.shot(
        "Ask for a fresh model",
        "If estimates look wrong, write why and press Request retraining. Nothing changes yet.",
        "button:has-text('Request retraining')",
        7,
    )
    page.click("button:has-text('Request retraining')")
    hidden.evaluate("tag => tag.remove()")
    page.wait_for_selector(NEWEST)
    page.add_style_tag(content=ONLY_NEWEST)
    t.shot(
        "Wait while it learns",
        "A new model is built and tested in the background. This takes a few minutes.",
        NEWEST,
    )
    page.wait_for_selector(
        f"{NEWEST} button[value=approve], {NEWEST} header .badge.crit, "
        f"{NEWEST} header .badge.muted",
        timeout=900_000,
    )
    if page.locator("button[value=approve]").count():
        t.shot(
            "Check the test results",
            "The new model was tested against the current one. Every line should say Pass.",
            f"{NEWEST} table",
            9,
        )
        t.shot(
            "You decide",
            "Press Approve and go live to use the new model, or Reject to keep the old one.",
            "button[value=approve]",
            7,
        )
        page.click("button[value=approve]")
        page.wait_for_selector(f"{NEWEST} header .badge:has-text('Live')", timeout=600_000)
        t.shot("Done", "The new model is now in use. No restart is needed.", NEWEST)
    else:
        t.shot(
            "The new model was not good enough",
            "A line says Fail, so the old model stays in use. You do not need to do anything.",
            NEWEST,
            9,
        )

    page.goto(f"{URL}/activity")
    t.shot(
        "Everything is recorded",
        "My activity lists what you did and when.",
        "a[href='/ui/activity']",
        7,
    )
    t.shot(
        "Sign out",
        "Press this button when you finish, especially on a shared computer.",
        "button[title='Sign out']",
    )
    return t.steps


def write_video(steps: list[tuple[str, str, str, float]]) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        lines = [f"file '{FRAMES / name}'\nduration {seconds}" for name, _, _, seconds in steps]
        lines.append(f"file '{FRAMES / steps[-1][0]}'")
        playlist = Path(tmp) / "frames.txt"
        playlist.write_text("\n".join(lines), encoding="utf-8")
        ffmpeg = [shutil.which("ffmpeg") or "ffmpeg", "-y", "-loglevel", "error"]
        source = ["-f", "concat", "-safe", "0", "-i", str(playlist)]
        subprocess.run(
            [*ffmpeg, *source, "-vf", "fps=10,format=yuv420p", str(DEMO / "engineer_tour.mp4")],
            check=True,
        )
        gif_filter = "scale=1100:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse"
        subprocess.run(
            [*ffmpeg, *source, "-vf", gif_filter, str(DEMO / "engineer_console_tour.gif")],
            check=True,
        )


def write_guide(steps: list[tuple[str, str, str, float]]) -> None:
    parts = [
        "# How to use the engineer console",
        "",
        "[Back to the main README](../../README.md) | "
        "[Watch as a video](../images/demo/engineer_tour.mp4)",
        "",
        "For engineers. No programming is needed: you only use a web page.",
        "Someone technical starts the system once and gives you a username and password",
        "([how](docker.md)). Then open the address they give you, on their computer"
        " `http://127.0.0.1:8000/ui/`.",
        "",
        "The pictures use NASA's simulated engine data.",
        "",
    ]
    for number, (name, title, text, _) in enumerate(steps, 1):
        parts += [f"## {number}. {title}", "", text, "", f"![{title}](../images/tour/{name})", ""]
    GUIDE.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    password = os.environ["TOUR_PASSWORD"]
    FRAMES.mkdir(parents=True, exist_ok=True)
    DEMO.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.environ.get("CHROME"))
        # the console's strict content policy would block the highlight and caption overlay
        context = browser.new_context(viewport={"width": 1280, "height": 720}, bypass_csp=True)
        page = context.new_page()
        page.set_default_timeout(60_000)
        steps = run_tour(page, password)
        browser.close()
    write_video(steps)
    write_guide(steps)


if __name__ == "__main__":
    main()

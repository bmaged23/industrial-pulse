"""Take the step-by-step pictures of the engineer console from a running system.

Start the stack, create a sign-in that may see engines FD001/test/03*, then:

    TOUR_PASSWORD=... uv run --with playwright python scripts/reports/record_console_tour.py PART

PART is `before` (with readings in, before asking for a new model) or `after` (while a new model is
being trained). Neither presses anything that changes the system.
Writes the numbered screenshots and docs/guides/how-to-use.md (the video is
recorded by record_console_video.py).
`CHROME=/path/to/chrome` uses an existing browser instead of Playwright's own.
"""

import base64
import json
import os
import sys
from html import escape
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[2]
FRAMES = ROOT / "docs" / "images" / "tour"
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
NEWEST = "#retraining article.request:first-of-type"
ONLY_NEWEST = "#retraining article.request ~ details { display: none }"
SCREENS = ROOT / "docs" / "images" / "console"
DONE = Path(os.environ.get("TOUR_PARTS", "/tmp/console-tour")) / "steps.json"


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


def sign_in(t: Tour, password: str, picture: bool) -> None:
    page = t.page
    page.goto(f"{URL}/login")
    page.fill("input[name=username]", USER)
    page.fill("input[name=password]", password)
    if picture:
        page.screenshot(path=SCREENS / "login.png")
        t.shot(
            "Sign in",
            "Type the username and password you were given, then press Sign in.",
            "button:has-text('Sign in')",
        )
    page.click("button:has-text('Sign in')")
    page.wait_for_url(f"{URL}/")


def before(t: Tour, password: str) -> None:
    page = t.page
    sign_in(t, password, picture=True)
    page.goto(f"{URL}/live")
    t.shot(
        "No real engines? Use the Simulator",
        "It plays recorded engine readings in, as if your engines were flying.",
        "a[href='/ui/live']",
    )
    t.shot(
        "Press Play",
        "Readings start to arrive. With real engines this page is not needed.",
        "button:has-text('Play')",
    )

    page.goto(f"{URL}/")
    page.wait_for_selector(".engine-card")
    page.screenshot(path=SCREENS / "overview.png")
    t.shot(
        "See all your engines at once",
        "Needs attention now, keep an eye on it, or healthy. These are the counts.",
        ".tiles",
        7,
    )
    t.shot(
        "The worst engine comes first",
        "Each card shows the flights left and the likely range. Click a card to open the engine.",
        ".engine-card",
        8,
    )
    page.locator(".engine-card").first.click()
    page.wait_for_selector("#why .why", timeout=180_000)
    page.screenshot(path=SCREENS / "engine.png")
    t.shot(
        "Read the advice",
        "Flights left, the likely range and the next step. Plan around the lower number.",
        ".verdict",
        8,
    )
    t.shot(
        "See the reasons",
        "Which sensor readings took flights off the estimate, in order of how much.",
        "#why .reasons",
        8,
    )
    t.shot(
        "See them on the engine",
        "Red takes off the most. It shows what moved the estimate, not which part is broken.",
        "#why .engine-figure svg",
        8,
    )
    t.shot(
        "Follow the trend",
        "A line going down means the engine is wearing out. Move the mouse to read any flight.",
        ".grid-2 .chart-wrap",
        7,
    )

    page.goto(f"{URL}/alerts")
    page.wait_for_selector("#alerts .alert-card")
    t.shot(
        "Check the alerts",
        "Every time an engine gets worse you get an alert. It waits here until someone acts.",
        "#alerts .alert-card",
        7,
    )
    page.locator("#alerts .chips label").first.click()
    t.shot(
        "Say what you did",
        "Tick one answer, add a note if you like, then press Mark as done.",
        "#alerts button:has-text('Mark as done')",
        7,
    )

    page.goto(f"{URL}/model")
    page.wait_for_selector(".steps")
    hidden = page.add_style_tag(content="#retraining { display: none }")
    page.screenshot(path=SCREENS / "model.png")
    t.shot(
        "The model in use",
        "The program making the estimates, and how far off it typically is.",
        ".big-line",
        7,
    )
    t.shot(
        "Ask it to learn again",
        "Pick a reason and press Start retraining. Nothing changes until you approve.",
        "button:has-text('Start retraining')",
        7,
    )
    hidden.evaluate("tag => tag.remove()")


def after(t: Tour, password: str) -> None:
    page = t.page
    sign_in(t, password, picture=False)
    page.goto(f"{URL}/model")
    page.wait_for_selector(NEWEST)
    page.add_style_tag(content=ONLY_NEWEST)
    if page.locator(f"{NEWEST} .progress").count():
        t.shot(
            "Watch it learn",
            "The bar shows how far it is and about how long is left. You can leave the page.",
            NEWEST,
            7,
        )
    page.wait_for_selector(f"{NEWEST} .compare", timeout=900_000)
    page.add_style_tag(content=ONLY_NEWEST)
    page.screenshot(path=SCREENS / "retraining-approval.png")
    t.shot(
        "Compare old and new",
        "Both were tested on engines they did not learn from. Better or worse is written out.",
        f"{NEWEST} .compare",
        9,
    )
    if page.locator(f"{NEWEST} button[value=approve]").count():
        t.shot(
            "You decide",
            "Approve and go live to use the new model, or Reject to keep the current one.",
            f"{NEWEST} button[value=approve]",
            7,
        )

    page.goto(f"{URL}/help")
    t.shot("Help", "Your daily routine and what every word means.", "a[href='/ui/help']", 7)
    page.goto(f"{URL}/activity")
    page.wait_for_selector("table")
    page.screenshot(path=SCREENS / "activity.png")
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


def write_guide(steps: list[tuple[str, str, str, float]]) -> None:
    parts = [
        "# How to use the engineer console",
        "",
        "[Back to the main README](../../README.md) | "
        "[Watch the screen recording](../images/demo/engineer_tour.mp4)",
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
    part = sys.argv[1]
    password = os.environ["TOUR_PASSWORD"]
    FRAMES.mkdir(parents=True, exist_ok=True)
    DONE.parent.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.environ.get("CHROME"))
        # the console's strict content policy would block the highlight and caption overlay
        context = browser.new_context(viewport={"width": 1280, "height": 720}, bypass_csp=True)
        page = context.new_page()
        page.set_default_timeout(90_000)
        tour = Tour(page)
        if part == "after":
            tour.steps = [tuple(x) for x in json.loads(DONE.read_text())]
        {"before": before, "after": after}[part](tour, password)
        browser.close()
    DONE.write_text(json.dumps(tour.steps))
    if part == "after":
        for extra in FRAMES.glob("step-*.png"):
            if extra.name not in {step[0] for step in tour.steps}:
                extra.unlink()  # left over from a longer tour
        write_guide(tour.steps)


if __name__ == "__main__":
    main()

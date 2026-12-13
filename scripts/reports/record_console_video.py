"""Screen-record an engineer working in the console: the pointer moves, types, clicks and scrolls.

Start the stack and create a sign-in for engines FD001/test/03*, then:

    TOUR_PASSWORD=... uv run --with playwright python scripts/reports/record_console_video.py PART

The parts, in order: `setup` (not filmed: erases the demo engines' history with Start fresh),
`play` (sign in and press Play), then once the readings have arrived `work` (up to asking for a new
model), and `decide` when the new model has been tested. `join` puts the parts together as the MP4
and the GIF.
`CHROME=/path/to/chrome` uses an existing browser, `TOUR_PARTS` sets where the parts are kept.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

from playwright.sync_api import Locator, Page, sync_playwright

ROOT = Path(__file__).resolve().parents[2]
DEMO = ROOT / "docs" / "images" / "demo"
PARTS = Path(os.environ.get("TOUR_PARTS", "/tmp/console-tour"))
URL = os.environ.get("TOUR_URL", "http://127.0.0.1:8000/ui")
USER = os.environ.get("TOUR_USER", "demo.engineer")
SIZE = {"width": 1280, "height": 720}
NEWEST = "#retraining article.request:first-of-type"

# Pointer, click ripple and a short caption, drawn on every page. They sit on <html>, outside the
# page layout, and the pointer position and caption survive a page change.
OVERLAY = """(() => {
  const start = () => {
    const root = document.documentElement;
    const make = (css) => { const d = document.createElement('div');
      d.style.cssText = css + ';position:fixed;pointer-events:none;z-index:99999';
      root.appendChild(d); return d; };
    const style = document.createElement('style');
    style.textContent = '#retraining article.request ~ details{display:none}';
    root.appendChild(style);
    const pointer = make('left:0;top:0;width:26px;height:34px');
    pointer.innerHTML = '<svg width="26" height="34" viewBox="0 0 17 22">'
      + '<path d="M1 1v17l4.5-4 3 7 3-1.3-3-6.7h6z" fill="#111" stroke="#fff"/></svg>';
    // in the empty part of the sidebar, so it never covers the page
    const caption = make('left:14px;top:352px;width:184px;background:#f47230;color:#111;'
      + 'border-radius:12px;padding:14px 15px;line-height:1.4;'
      + 'font:700 16px DejaVu Sans,Segoe UI,Arial,sans-serif;'
      + 'box-shadow:0 6px 18px rgba(0,0,0,.35)');
    const place = (x, y) => { pointer.style.left = x + 'px'; pointer.style.top = y + 'px';
      sessionStorage.setItem('tourPointer', JSON.stringify([x, y])); };
    window.tourSay = (text) => { caption.textContent = text;
      caption.style.display = text ? 'block' : 'none';
      sessionStorage.setItem('tourCaption', text); };
    place(...JSON.parse(sessionStorage.getItem('tourPointer') || '[640,420]'));
    window.tourSay(sessionStorage.getItem('tourCaption') || '');
    addEventListener('mousemove', (e) => place(e.clientX, e.clientY), true);
    addEventListener('mousedown', (e) => { const r = make('width:14px;height:14px;'
      + 'border-radius:50%;border:3px solid #f47230;left:' + (e.clientX - 10) + 'px;top:'
      + (e.clientY - 10) + 'px');
      r.animate([{transform: 'scale(1)', opacity: 1}, {transform: 'scale(3.4)', opacity: 0}],
        {duration: 520, easing: 'ease-out'}).onfinish = () => r.remove(); }, true);
  };
  if (document.readyState === 'loading') addEventListener('DOMContentLoaded', start);
  else start();
})();"""


class Engineer:
    """Drives the page at a human pace."""

    def __init__(self, page: Page) -> None:
        self.page = page
        self.x, self.y = 640.0, 420.0

    def wait(self, seconds: float) -> None:
        self.page.wait_for_timeout(int(seconds * 1000))

    def say(self, text: str, seconds: float = 1.6) -> None:
        self.page.evaluate("t => window.tourSay(t)", text)
        self.wait(seconds)

    def glide(self, x: float, y: float, seconds: float = 0.7) -> None:
        x0, y0, n = self.x, self.y, max(int(seconds * 30), 2)
        for i in range(1, n + 1):
            k = i / n
            k = k * k * (3 - 2 * k)  # ease in and out
            self.page.mouse.move(x0 + (x - x0) * k, y0 + (y - y0) * k)
            self.wait(1 / 40)
        self.x, self.y = x, y

    def show(self, selector: str) -> Locator:
        """Scroll smoothly until the element is in view."""
        element = self.page.locator(selector).first
        element.wait_for()
        box = element.bounding_box()
        if box["y"] < 70 or box["y"] + min(box["height"], 500) > 690:
            element.evaluate("e => e.scrollIntoView({behavior: 'smooth', block: 'center'})")
            self.wait(1.0)
        return element

    def hover(self, selector: str, rx: float = 0.5, ry: float = 0.5, seconds: float = 0.7) -> None:
        box = self.show(selector).bounding_box()
        self.glide(box["x"] + box["width"] * rx, box["y"] + box["height"] * ry, seconds)

    def click(self, selector: str) -> None:
        self.hover(selector)
        self.wait(0.25)
        self.page.mouse.down()
        self.wait(0.08)
        self.page.mouse.up()
        self.wait(0.5)

    def type(self, selector: str, text: str) -> None:
        self.click(selector)
        field = self.page.locator(selector).first
        field.fill("")
        field.press_sequentially(text, delay=65)
        self.wait(0.4)

    def scroll(self, y: int) -> None:
        self.page.evaluate("y => window.scrollTo({top: y, behavior: 'smooth'})", y)
        self.wait(1.2)


def sign_in(page: Page, password: str) -> None:
    page.goto(f"{URL}/login")
    page.fill("input[name=username]", USER)
    page.fill("input[name=password]", password)
    page.click("button:has-text('Sign in')")
    page.wait_for_url(f"{URL}/")


def setup(e: Engineer, password: str) -> None:
    page = e.page
    sign_in(page, password)
    page.goto(f"{URL}/live")
    page.click("summary:has-text('Start fresh')")
    page.check("input[name=sure]")
    page.click("button:has-text('Start fresh')")
    page.wait_for_selector("text=Started fresh")


def play(e: Engineer, password: str) -> None:
    page = e.page
    page.goto(f"{URL}/login")
    e.say("An engineer starts the day: sign in", 1.6)
    e.type("input[name=username]", USER)
    e.type("input[name=password]", password)
    e.click("button:has-text('Sign in')")

    page.wait_for_url(f"{URL}/")
    e.say("No readings yet. Open the Simulator", 1.6)
    e.click("aside nav a[href='/ui/live']")
    page.wait_for_selector("button:has-text('Play')")
    e.say("No real engines here: Play sends recorded flights in", 2.4)
    e.click("summary:has-text('Change how many')")
    e.click(".chips label:has-text('Fast')")
    e.click("button:has-text('Play')")
    page.wait_for_selector("text=Replay started")
    e.say("The readings are arriving", 1.0)
    e.show("#live .flight")
    e.wait(6.0)


def work(e: Engineer, password: str) -> None:
    page = e.page
    sign_in(page, password)
    e.say("Which engine needs attention? The worst comes first", 1.6)
    e.hover(".tiles .tile:nth-child(1)", 0.5, 0.5, 0.5)
    e.wait(0.8)
    for i in range(3):
        e.hover(f".engine-card:nth-child({i + 1})", 0.5, 0.45, 0.6)
        e.wait(0.8)
    e.say("Open the worst engine", 0.8)
    e.click(".engine-card:nth-child(1)")

    page.wait_for_selector(".verdict")
    e.say("How many flights are left, and the likely range", 1.0)
    e.hover(".verdict .range", 0.3, 0.5)
    e.wait(2.6)
    page.wait_for_selector("#why .why", timeout=180_000)
    e.say("Which readings make the computer think so", 1.0)
    e.show("#why .why .reasons")
    for i in range(1, 4):
        e.hover(f"#why .reasons li:nth-child({i})", 0.3, 0.5, 0.5)
        e.wait(0.8)
    e.show("#why .engine-figure svg")
    e.say("The same, shown on the engine", 2.8)

    e.scroll(0)
    e.say("Now the alerts", 0.8)
    e.click("aside nav a[href='/ui/alerts']")
    page.wait_for_selector("#alerts .alert-card")
    e.say("Tick what you did, then mark it as done", 1.2)
    e.click("#alerts .alert-card .chips label:has-text('Inspection booked')")
    e.click("#alerts .alert-card button:has-text('Mark as done')")
    e.wait(2.0)

    e.scroll(0)
    e.say("Ask the computer to learn again", 0.8)
    e.click("aside nav a[href='/ui/model']")
    page.wait_for_selector(".steps")
    e.hover(".big-line")
    e.wait(1.6)
    e.click("button:has-text('Start retraining')")
    page.wait_for_selector("text=Retraining requested")
    e.show(f"{NEWEST} .progress")
    e.say("The bar grows as it learns. Nothing changes yet", 9.0)


def decide(e: Engineer, password: str) -> None:
    page = e.page
    sign_in(page, password)
    page.goto(f"{URL}/model")
    page.wait_for_selector(f"{NEWEST} .compare")
    e.say("A few minutes later: tested, and compared with the model in use", 2.0)
    e.show(f"{NEWEST} .compare")
    rows = page.locator(f"{NEWEST} .compare tbody tr").count()
    for i in range(1, rows + 1):
        e.hover(f"{NEWEST} .compare tbody tr:nth-child({i})", 0.9, 0.5, 0.4)
        e.wait(0.5)
    e.show(f"{NEWEST} .compare .big-line")
    e.wait(1.8)
    if page.locator(f"{NEWEST} button[value=approve]").count():
        better = "is more accurate" in page.locator(f"{NEWEST} .compare").inner_text()
        e.say("The engineer decides", 1.4)
        if better:
            e.click(f"{NEWEST} button[value=approve]")
            page.wait_for_selector(f"{NEWEST} header .badge.ok", timeout=600_000)
            e.say("Live. No restart needed", 2.5)
        else:
            e.say("Not better, so keep the current one", 1.6)
            e.click(f"{NEWEST} button[value=reject]")
            page.wait_for_selector(f"{NEWEST} header .badge:has-text('Rejected')")
            e.wait(2.0)
    else:
        e.say("A safety check failed, so the current model stays", 3.5)
    e.scroll(0)
    e.say("Stuck? Help explains every word", 0.8)
    e.click("aside nav a[href='/ui/help']")
    e.wait(2.6)
    e.say("Everything done here is recorded", 0.8)
    e.click("aside nav a[href='/ui/activity']")
    page.wait_for_selector("table")
    e.hover("table tbody tr:nth-child(1)", 0.4)
    e.wait(2.0)
    e.say("Finished: sign out", 1.0)
    e.click("button[title='Sign out']")
    page.wait_for_selector("input[name=username]")
    e.wait(1.5)


def record(part: str) -> None:
    PARTS.mkdir(parents=True, exist_ok=True)
    parts = {"setup": setup, "play": play, "work": work, "decide": decide}
    password = os.environ.get("TOUR_PASSWORD", "")
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.environ.get("CHROME"))
        filming = (
            {}
            if part == "setup"
            else {"record_video_dir": str(PARTS / "raw"), "record_video_size": SIZE}
        )
        # the console's strict content policy would block the drawn pointer
        context = browser.new_context(viewport=SIZE, bypass_csp=True, **filming)
        context.add_init_script(OVERLAY)
        page = context.new_page()
        page.set_default_timeout(90_000)
        parts[part](Engineer(page), password)
        video = page.video
        context.close()
        if video:
            video.save_as(PARTS / f"{part}.webm")
        browser.close()
    print("recorded", part)


def join() -> None:
    ffmpeg = [shutil.which("ffmpeg") or "ffmpeg", "-y", "-loglevel", "error"]
    inputs = []
    for part, skip in (("play", "1.0"), ("work", "2.5"), ("decide", "2.5")):
        inputs += ["-ss", skip, "-i", str(PARTS / f"{part}.webm")]
    both = "[0:v][1:v][2:v]concat=n=3:v=1:a=0"
    mp4 = ["-c:v", "libx264", "-crf", "26", "-preset", "slow", "-pix_fmt", "yuv420p"]
    subprocess.run(
        [
            *ffmpeg,
            *inputs,
            "-filter_complex",
            f"{both},fps=25[v]",
            "-map",
            "[v]",
            *mp4,
            "-movflags",
            "+faststart",
            str(DEMO / "engineer_tour.mp4"),
        ],
        check=True,
    )
    gif = (
        f"{both},setpts=PTS/1.5,fps=6,scale=820:-1:flags=lanczos,split[a][b];"
        "[a]palettegen=max_colors=64:stats_mode=diff[p];"
        "[b][p]paletteuse=dither=none:diff_mode=rectangle[v]"
    )
    subprocess.run(
        [
            *ffmpeg,
            *inputs,
            "-filter_complex",
            gif,
            "-map",
            "[v]",
            str(DEMO / "engineer_console_tour.gif"),
        ],
        check=True,
    )


if __name__ == "__main__":
    join() if sys.argv[1] == "join" else record(sys.argv[1])

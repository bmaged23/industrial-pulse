"""Record the product demo: the real console, driven at a human pace, framed for a 1080p video.

The console is filmed sharp (Chrome screencast frames at 1600x900, 1:1 on the final 1920x1080
frame), placed in a browser window on a dark background, with captions in a band below it, a
title card before and a results card after. Only the waiting for training is cut out.

Start the stack, sign-in `demo.engineer` for engines FD001/test/03* (with readings and open
alerts) and Airflow up, then:

    TOUR_PASSWORD=... uv run --with playwright python scripts/reports/record_console_video.py PART

Parts, in order: `before` (triage, understand, act, ask for a new model), `after` (when the new
model has been tested: compare, decide, audit) and `join` (cards, captions, MP4 and GIF).
`CHROME=/path/to/chrome` uses an existing browser, `TOUR_PARTS` sets where the parts are kept.
"""

import base64
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from playwright.sync_api import Locator, Page, sync_playwright

ROOT = Path(__file__).resolve().parents[2]
DEMO = ROOT / "docs" / "images" / "demo"
PARTS = Path(os.environ.get("TOUR_PARTS", "/tmp/console-demo"))
URL = os.environ.get("TOUR_URL", "http://127.0.0.1:8000/ui")
USER = os.environ.get("TOUR_USER", "demo.engineer")
REPO = "github.com/bmaged23/industrial-pulse"
SIZE = {"width": 1600, "height": 900}
APP_X, APP_Y = 160, 58  # where the console sits on the 1920x1080 frame
FPS = 30
NEWEST = "#retraining article.request:first-of-type"
FONT = "Inter, DejaVu Sans, Segoe UI, Arial, sans-serif"

# A pointer, a click ripple and a highlight ring, drawn on every page outside the page layout.
OVERLAY = """(() => {
  const start = () => {
    const root = document.documentElement;
    const make = (css) => { const d = document.createElement('div');
      d.style.cssText = css + ';position:fixed;pointer-events:none;z-index:99999';
      root.appendChild(d); return d; };
    const style = document.createElement('style');
    style.textContent = '#retraining article.request ~ details, #live .flight ~ .flight'
      + '{display:none} html{scroll-behavior:auto}';
    root.appendChild(style);
    const ring = make('left:0;top:0;width:0;height:0;border-radius:12px;opacity:0;'
      + 'border:3px solid #3b82f6;box-shadow:0 0 0 6px rgba(59,130,246,.18),'
      + '0 10px 30px rgba(15,23,42,.18);transition:opacity .35s ease');
    let target = null;
    const follow = () => { if (target && target.isConnected) {
        const r = target.getBoundingClientRect();
        ring.style.left = (r.left - 8) + 'px'; ring.style.top = (r.top - 8) + 'px';
        ring.style.width = (r.width + 16) + 'px'; ring.style.height = (r.height + 16) + 'px';
      } else if (target) { ring.style.opacity = 0; target = null; }
      requestAnimationFrame(follow); };
    follow();
    window.tourFocus = (el) => { target = el; ring.style.opacity = el ? 1 : 0; };
    const pointer = make('left:0;top:0;width:28px;height:36px;'
      + 'filter:drop-shadow(0 2px 3px rgba(0,0,0,.35))');
    pointer.innerHTML = '<svg width="28" height="36" viewBox="0 0 17 22">'
      + '<path d="M1 1v17l4.5-4 3 7 3-1.3-3-6.7h6z" fill="#111" stroke="#fff"/></svg>';
    const place = (x, y) => { pointer.style.left = x + 'px'; pointer.style.top = y + 'px';
      sessionStorage.setItem('tourPointer', JSON.stringify([x, y])); };
    place(...JSON.parse(sessionStorage.getItem('tourPointer') || '[800,450]'));
    addEventListener('mousemove', (e) => place(e.clientX, e.clientY), true);
    addEventListener('mousedown', (e) => { const r = make('width:16px;height:16px;'
      + 'border-radius:50%;border:3px solid #3b82f6;left:' + (e.clientX - 11) + 'px;top:'
      + (e.clientY - 11) + 'px');
      r.animate([{transform: 'scale(1)', opacity: 1}, {transform: 'scale(3.2)', opacity: 0}],
        {duration: 500, easing: 'ease-out'}).onfinish = () => r.remove(); }, true);
  };
  if (document.readyState === 'loading') addEventListener('DOMContentLoaded', start);
  else start();
})();"""


class Engineer:
    """Drives the page at a human pace and logs captions and cuts on the wall clock."""

    def __init__(self, page: Page) -> None:
        self.page = page
        self.x, self.y = 800.0, 450.0
        self.captions: list[list] = []  # [time, step, text]
        self.cuts: list[list[float]] = []  # [from, to]

    def wait(self, seconds: float) -> None:
        self.page.wait_for_timeout(int(seconds * 1000))

    def say(self, step: str, text: str, seconds: float = 0.6) -> None:
        self.captions.append([time.time(), step, text])
        self.wait(seconds)

    def cut_from_here(self) -> None:
        self.cuts.append([time.time(), time.time()])

    def cut_to_here(self) -> None:
        self.cuts[-1][1] = time.time()

    def glide(self, x: float, y: float, seconds: float = 0.6) -> None:
        x0, y0, n = self.x, self.y, max(int(seconds * 40), 2)
        for i in range(1, n + 1):
            k = i / n
            k = k * k * (3 - 2 * k)  # ease in and out
            self.page.mouse.move(x0 + (x - x0) * k, y0 + (y - y0) * k)
            self.wait(1 / 45)
        self.x, self.y = x, y

    def show(self, selector: str, block: str = "center") -> Locator:
        """Scroll smoothly until the element is comfortably in view."""
        element = self.page.locator(selector).first
        element.wait_for()
        box = element.bounding_box()
        if box["y"] < 80 or box["y"] + min(box["height"], 640) > SIZE["height"] - 40:
            element.evaluate("(e, b) => e.scrollIntoView({behavior: 'smooth', block: b})", block)
            self.wait(0.9)
        return element

    def focus(self, selector: str | None, block: str = "center") -> None:
        if selector is None:
            self.page.evaluate("() => window.tourFocus(null)")
            return
        self.show(selector, block).evaluate("e => window.tourFocus(e)")
        self.wait(0.35)

    def hover(self, selector: str, rx: float = 0.5, ry: float = 0.5, seconds: float = 0.6) -> None:
        box = self.show(selector).bounding_box()
        self.glide(box["x"] + box["width"] * rx, box["y"] + box["height"] * ry, seconds)

    def click(self, selector: str) -> None:
        self.hover(selector)
        self.wait(0.2)
        self.page.mouse.down()
        self.wait(0.07)
        self.page.mouse.up()
        self.wait(0.45)

    def type(self, selector: str, text: str) -> None:
        self.click(selector)
        field = self.page.locator(selector).first
        field.fill("")
        field.press_sequentially(text, delay=55)
        self.wait(0.3)

    def top(self) -> None:
        self.page.evaluate("() => window.scrollTo({top: 0, behavior: 'smooth'})")
        self.wait(0.9)


def sign_in(page: Page, password: str) -> None:
    page.goto(f"{URL}/login")
    page.fill("input[name=username]", USER)
    page.fill("input[name=password]", password)
    page.click("button:has-text('Sign in')")
    page.wait_for_url(f"{URL}/")


TRIAGE, UNDERSTAND, ACT = "1 · Triage", "2 · Understand", "3 · Act"
IMPROVE, AUDIT = "4 · Improve safely", "5 · Audit"


def before(e: Engineer) -> None:
    page = e.page
    page.wait_for_selector("#warnings .toast", state="visible")
    e.say(TRIAGE, "A warning appears the moment one of your engines needs attention", 0.4)
    e.focus("#warnings .toast")
    e.wait(2.4)
    e.say(TRIAGE, "Engines are ranked by urgency, so the worst one is always first", 0.3)
    e.focus(".tiles")
    e.hover(".tiles .tile:nth-child(1)", 0.5, 0.5, 0.6)
    e.wait(1.0)
    e.focus(".engine-card:nth-child(1)")
    for i in range(3):
        e.hover(f".engine-card:nth-child({i + 1})", 0.5, 0.45, 0.5)
        e.wait(0.45)
    e.focus(None)
    e.click("#warnings .toast a:has-text('Open engine')")

    page.wait_for_selector(".verdict")
    e.say(UNDERSTAND, "Flights left, with a likely range to plan maintenance around", 0.3)
    e.focus(".verdict")
    e.hover(".verdict .range", 0.3, 0.5)
    e.wait(2.4)
    e.say(UNDERSTAND, "Every prediction is on the chart: point at any flight to read it", 0.3)
    e.focus("svg[data-chart='line']")
    chart = "svg[data-chart='line'] .hit"
    e.hover(chart, 0.2, 0.5)
    for rx in (0.45, 0.7, 0.9, 0.99):
        e.hover(chart, rx, 0.5, 0.8)
        e.wait(0.35)
    e.say(
        UNDERSTAND,
        "A second model raises the near-failure alarm: failure likely within 30 flights",
        0.3,
    )
    e.focus(".score-note")
    e.hover(".score-note", 0.4, 0.5)
    e.wait(2.2)
    page.wait_for_selector("#why .why", timeout=180_000)
    e.say(UNDERSTAND, "Why: Integrated Gradients on the live Transformer, sensor by sensor", 0.3)
    e.focus("#why .why .reasons")
    for i in range(1, 4):
        e.hover(f"#why .reasons li:nth-child({i})", 0.3, 0.5, 0.45)
        e.wait(0.6)
    e.say(UNDERSTAND, "The same reasons, mapped onto the engine", 0.3)
    e.focus("#why .engine-figure svg")
    e.wait(2.4)
    e.focus(None)

    e.top()
    e.say(ACT, "Record what was done, then close the alert", 0.3)
    e.click("aside nav a[href='/ui/alerts']")
    page.wait_for_selector("#alerts .alert-card")
    e.focus("#alerts .alert-card")
    e.click("#alerts .alert-card .chips label:has-text('Inspection booked')")
    e.type("#alerts .alert-card input[name=note]", "Borescope inspection on Tuesday")
    e.click("#alerts .alert-card button:has-text('Mark as done')")
    e.focus(None)
    e.wait(1.6)

    e.top()
    e.say(IMPROVE, "Retraining is one click, and nothing changes until a person approves", 0.3)
    e.click("aside nav a[href='/ui/model']")
    page.wait_for_selector("button:has-text('Start retraining'):not([disabled])")
    e.focus("#model-now")
    e.wait(2.2)
    e.say(IMPROVE, "It explains what is retrained, on which data, and how it is checked", 0.3)
    e.focus("section.card:has(h2:has-text('What retraining does'))", "start")
    for i in range(1, 6):
        e.hover(f".words dt:nth-of-type({i})", 0.2, 0.5, 0.4)
        e.wait(0.55)
    e.focus(None)
    e.show("button:has-text('Start retraining')")
    e.click(".chips label:has-text('The estimates look wrong')")
    e.type("input[placeholder^='Leave empty']", "Estimates look high on engine 34")
    e.click("button:has-text('Start retraining')")
    page.wait_for_selector(f"{NEWEST} .progress")
    e.say(
        IMPROVE, "Airflow trains a candidate in the background. The live model keeps working", 0.3
    )
    e.focus(NEWEST)
    e.wait(6.0)


def after(e: Engineer) -> None:
    page = e.page
    page.wait_for_selector(f"{NEWEST} .compare")
    e.show(NEWEST, "start")
    e.say(IMPROVE, "Minutes later: judged on 15 engines that neither model ever learned from", 0.3)
    e.focus(f"{NEWEST} .compare table")
    rows = page.locator(f"{NEWEST} .compare tbody tr").count()
    for i in range(1, rows + 1):
        e.hover(f"{NEWEST} .compare tbody tr:nth-child({i})", 0.9, 0.5, 0.4)
        e.wait(0.6)
    approve = page.locator(f"{NEWEST} button[value=approve]").count() > 0
    better = "is more accurate" in page.locator(f"{NEWEST} .compare").inner_text()
    if approve and better:
        e.say(IMPROVE, "More accurate, and all 7 safety checks passed. The engineer approves", 0.3)
        e.focus(f"{NEWEST} .compare")
        e.wait(1.4)
        e.focus(None)
        e.click(f"{NEWEST} button[value=approve]")
        e.cut_from_here()
        page.wait_for_selector(f"{NEWEST} header .badge.ok", timeout=600_000)
        e.wait(1.0)
        e.cut_to_here()
        e.top()
        e.say(
            IMPROVE,
            "Live in seconds, without a restart. Rollback is automatic if it misbehaves",
            0.3,
        )
        e.focus("#model-now")
        e.wait(3.0)
    elif approve:
        e.say(IMPROVE, "Not better on unseen engines, so the engineer keeps the current model", 0.3)
        e.click(f"{NEWEST} button[value=reject]")
        page.wait_for_selector(f"{NEWEST} header .badge:has-text('Rejected')")
        e.wait(2.0)
    else:
        e.say(IMPROVE, "A safety check failed, so the current model stays. Nothing changed", 0.3)
        e.focus(f"{NEWEST} .compare")
        e.wait(3.0)
    e.focus(None)
    e.top()
    e.say(AUDIT, "Every request, decision and alert action is recorded with who and when", 0.3)
    e.click("aside nav a[href='/ui/activity']")
    page.wait_for_selector("table tbody tr")
    e.focus("table")
    e.hover("table tbody tr:nth-child(1)", 0.4)
    e.wait(2.8)
    e.focus(None)


def record(part: str) -> None:
    out = PARTS / part
    shutil.rmtree(out, ignore_errors=True)
    (out / "frames").mkdir(parents=True)
    password = os.environ.get("TOUR_PASSWORD", "")
    first = {"before": "/", "after": "/model"}[part]
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.environ.get("CHROME"))
        hidden = browser.new_context(viewport=SIZE)
        signer = hidden.new_page()
        signer.set_default_timeout(90_000)
        sign_in(signer, password)
        seen = ""
        if part == "after":  # the warning was already seen in the first part
            signer.wait_for_selector("#warnings .toast", state="attached")
            seen = signer.locator("#warnings .toast").get_attribute("data-ids") or ""
        state = hidden.storage_state()
        hidden.close()
        # the console's strict content policy would block the drawn pointer
        context = browser.new_context(viewport=SIZE, bypass_csp=True, storage_state=state)
        context.add_init_script(OVERLAY)
        if seen:
            context.add_init_script(f"sessionStorage.setItem('seenWarnings', {json.dumps(seen)})")
        page = context.new_page()
        page.set_default_timeout(90_000)
        page.goto(f"{URL}{first}")
        page.wait_for_load_state("networkidle")
        page.wait_for_timeout(1500)

        frames: list[list] = []
        cdp = context.new_cdp_session(page)

        def on_frame(ev: dict) -> None:
            path = out / "frames" / f"{len(frames):06d}.jpg"
            path.write_bytes(base64.b64decode(ev["data"]))
            frames.append([ev["metadata"]["timestamp"], path.name])
            cdp.send("Page.screencastFrameAck", {"sessionId": ev["sessionId"]})

        cdp.on("Page.screencastFrame", on_frame)
        cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 95})
        engineer = Engineer(page)
        started = time.time()
        page.wait_for_timeout(400)
        {"before": before, "after": after}[part](engineer)
        ended = time.time()
        cdp.send("Page.stopScreencast")
        log = {
            "start": started,
            "end": ended,
            "frames": frames,
            "captions": engineer.captions,
            "cuts": engineer.cuts,
        }
        (out / "log.json").write_text(json.dumps(log))
        context.close()
        browser.close()
    print("recorded", part, len(frames), "frames", round(ended - started, 1), "s")


# ------------------------------------------------------------------ post-production
def card_html(kind: str) -> str:
    base = f"""<html><head><style>
      body {{ margin:0; width:1920px; height:1080px; font-family:{FONT}; color:#e2e8f0;
        background: radial-gradient(1200px 700px at 20% 10%, #1e3a8a 0%, transparent 60%),
          radial-gradient(900px 600px at 90% 90%, #0f766e 0%, transparent 55%), #0b1220; }}
      .wrap {{ box-sizing:border-box; height:1080px; padding:0 160px 60px; display:flex;
        flex-direction:column; justify-content:center; }}
      .brand {{ font-size:30px; font-weight:600; letter-spacing:.3px; color:#93c5fd; }}
      .brand b {{ color:#fff; }}
      h1 {{ font-size:76px; line-height:1.08; margin:34px 0 22px; color:#fff; font-weight:700;
        letter-spacing:-1.5px; max-width:1500px; }}
      p.lead {{ font-size:32px; line-height:1.45; color:#cbd5e1; max-width:1420px; margin:0; }}
      .pills {{ display:flex; flex-wrap:wrap; gap:16px; margin-top:54px; }}
      .pill {{ font-size:24px; padding:14px 22px; border-radius:999px; color:#e0f2fe;
        background:rgba(59,130,246,.16); border:1px solid rgba(147,197,253,.35); }}
      .foot {{ position:absolute; left:160px; bottom:84px; font-size:22px; color:#94a3b8; }}
      .grid {{ display:grid; grid-template-columns:repeat(4, 1fr); gap:26px; margin-top:56px; }}
      .tile {{ background:rgba(15,23,42,.72); border:1px solid rgba(148,163,184,.25);
        border-radius:20px; padding:30px 30px 28px; }}
      .num {{ font-size:58px; font-weight:700; color:#fff; letter-spacing:-1px; }}
      .lbl {{ font-size:22px; line-height:1.4; color:#cbd5e1; margin-top:10px; }}
      .stack {{ margin-top:46px; font-size:25px; color:#cbd5e1; line-height:1.6; }}
      .stack b {{ color:#fff; font-weight:600; }}
      .repo {{ margin-top:40px; font-size:34px; color:#fff; font-weight:600; }}
      .repo span {{ color:#93c5fd; }}
    </style></head><body>"""
    if kind == "title":
        return (
            base
            + """<div class="wrap">
          <div class="brand">Industrial<b>Pulse</b></div>
          <h1>Predictive maintenance console for jet engines</h1>
          <p class="lead">Streaming sensor data in, remaining-life estimates and early warnings
          out, with the reason behind every prediction and retraining that a person approves.</p>
          <div class="pills">
            <span class="pill">Remaining life with a likely range</span>
            <span class="pill">Near-failure alarm</span>
            <span class="pill">Explanation per prediction</span>
            <span class="pill">Human-approved retraining</span>
            <span class="pill">Full audit trail</span>
          </div></div>
          <div class="foot">Real application, recorded live · engine data: NASA C-MAPSS
          (simulated turbofan engines) · research prototype</div></body></html>"""
        )
    return (
        base
        + f"""<div class="wrap">
      <div class="brand">Industrial<b>Pulse</b> · measured, not claimed</div>
      <div class="grid">
        <div class="tile"><div class="num">14.9–25.1</div><div class="lbl">flights of error
          (RMSE) on NASA's official test sets</div></div>
        <div class="tile"><div class="num">0 lost</div><div class="lbl">readings lost or stored
          twice across 5 failure tests</div></div>
        <div class="tile"><div class="num">55 ms</div><div class="lbl">sensor to stored
          prediction through Kafka, at 15 readings/s</div></div>
        <div class="tile"><div class="num">51 → 29</div><div class="lbl">error on new engines
          after a gated retraining</div></div>
      </div>
      <div class="stack"><b>Stack</b> · PyTorch Transformer · LightGBM · Integrated Gradients ·
        FastAPI + HTMX · Kafka · PostgreSQL · Redis · Airflow · MLflow · Prometheus + Grafana ·
        Docker Compose · GitHub Actions</div>
      <div class="repo">Try it in a browser: <span>{REPO}</span></div>
      </div></body></html>"""
    )


def frame_html() -> str:
    w, h = SIZE["width"], SIZE["height"]
    return f"""<html><head><style>
      body {{ margin:0; width:1920px; height:1080px; font-family:{FONT};
        background: radial-gradient(1100px 600px at 15% 0%, #1e3a8a 0%, transparent 60%),
                    radial-gradient(900px 500px at 100% 100%, #0f766e 0%, transparent 50%),
                    #0b1220; }}
      .win {{ position:absolute; left:{APP_X}px; top:{APP_Y - 38}px; width:{w}px;
        height:{h + 38}px; border-radius:14px; background:#1e293b;
        box-shadow:0 30px 80px rgba(0,0,0,.55), 0 0 0 1px rgba(148,163,184,.25); }}
      .bar {{ height:38px; display:flex; align-items:center; gap:9px; padding:0 16px; }}
      .dot {{ width:12px; height:12px; border-radius:50%; }}
      .url {{ margin-left:22px; flex:0 0 560px; height:24px; border-radius:7px;
        background:#0f172a; color:#94a3b8; font-size:14px; line-height:24px; padding:0 12px; }}
      .tag {{ margin-left:auto; font-size:14px; color:#94a3b8; }}
    </style></head><body><div class="win"><div class="bar">
      <span class="dot" style="background:#ef4444"></span>
      <span class="dot" style="background:#f59e0b"></span>
      <span class="dot" style="background:#22c55e"></span>
      <span class="url">IndustrialPulse · engineer console</span>
      <span class="tag">Real application · NASA C-MAPSS simulated engine data</span></div></div>
      </body></html>"""


def render_png(html: str, path: Path) -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.environ.get("CHROME"))
        page = browser.new_page(viewport={"width": 1920, "height": 1080})
        page.set_content(html)
        page.wait_for_timeout(300)
        page.screenshot(path=str(path))
        browser.close()


def film_time(t: float, start: float, cuts: list[list[float]]) -> float | None:
    """Seconds into the film for wall time t; None inside a cut."""
    removed = 0.0
    for a, b in cuts:
        if a <= t < b:
            return None
        if t >= b:
            removed += b - a
    return t - start - removed


def ass_time(s: float) -> str:
    h, rem = divmod(max(s, 0.0), 3600)
    m, sec = divmod(rem, 60)
    return f"{int(h)}:{int(m):02d}:{sec:05.2f}"


def build_app_video(tmp: Path) -> tuple[Path, list[tuple[float, str, str]]]:
    """Frames of both parts -> one sharp 30 fps video, plus captions in film time."""
    lines, captions, offset = [], [], 0.0
    for part in ("before", "after"):
        log = json.loads((PARTS / part / "log.json").read_text())
        start, end, cuts = log["start"], log["end"], log["cuts"]
        kept: list[tuple[float, str]] = []
        last_before_cut: dict[int, tuple[float, str]] = {}
        for ts, name in log["frames"]:
            t = film_time(ts, start, cuts)
            if t is None:  # remember the newest frame inside each cut, shown when it ends
                for i, (a, b) in enumerate(cuts):
                    if a <= ts < b:
                        last_before_cut[i] = (ts, name)
                continue
            kept.append((max(t, 0.0), name))
        for i, (_a, b) in enumerate(cuts):  # the screen as it is when the cut ends
            if i in last_before_cut:
                kept.append((film_time(b, start, cuts) or 0.0, last_before_cut[i][1]))
        kept.sort()
        length = film_time(end, start, cuts) or kept[-1][0] + 1
        for i, (t, name) in enumerate(kept):
            nxt = kept[i + 1][0] if i + 1 < len(kept) else length
            if nxt - t <= 0:
                continue
            lines.append(f"file '{(PARTS / part / 'frames' / name).as_posix()}'")
            lines.append(f"duration {nxt - t:.4f}")
        for ts, step, text in log["captions"]:
            t = film_time(ts, start, cuts)
            if t is not None:
                captions.append((offset + t, step, text))
        offset += length
    lines.append(lines[-2])  # the concat demuxer needs the last file twice
    (tmp / "frames.txt").write_text("\n".join(lines) + "\n")
    video = tmp / "app.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
         "-i", str(tmp / "frames.txt"), "-vf", f"fps={FPS},format=yuv420p",
         "-c:v", "libx264", "-crf", "12", "-preset", "medium", str(video)],
        check=True,
    )  # fmt: skip
    return video, captions


def write_ass(captions: list[tuple[float, str, str]], total: float, path: Path) -> None:
    y_step, y_text = APP_Y + SIZE["height"] + 40, APP_Y + SIZE["height"] + 84
    head = """[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Step,Inter,25,&H00FDC593,&H00FFFFFF,&H00000000,&H00000000,1,0,0,0,100,100,1.5,0,1,0,0,1,0,0,0,1
Style: Text,Inter,36,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,1,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""  # noqa: E501
    rows = []
    for i, (t, step, text) in enumerate(captions):
        end = captions[i + 1][0] if i + 1 < len(captions) else total
        span = f"{ass_time(t)},{ass_time(end)}"
        rows.append(
            f"Dialogue: 0,{span},Step,,0,0,0,,{{\\pos({APP_X},{y_step})\\fad(180,120)}}"
            f"{step.upper()}"
        )
        rows.append(
            f"Dialogue: 0,{span},Text,,0,0,0,,{{\\pos({APP_X},{y_text})\\fad(180,120)}}{text}"
        )
    path.write_text(head + "\n".join(rows) + "\n")


def seconds(path: Path) -> float:
    probe = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0"]
    return float(subprocess.run([*probe, str(path)], capture_output=True, text=True).stdout)


def join() -> None:
    tmp = PARTS / "post"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    render_png(card_html("title"), tmp / "title.png")
    render_png(card_html("end"), tmp / "end.png")
    render_png(frame_html(), tmp / "frame.png")
    app, captions = build_app_video(tmp)
    total = seconds(app)
    write_ass(captions, total, tmp / "captions.ass")
    title_s, end_s, fade = 4.5, 7.0, 0.6
    graph = (
        f"[0:v]loop=-1:1,fps={FPS},trim=duration={title_s},format=yuv420p,setsar=1[t];"
        f"[1:v]loop=-1:1,fps={FPS},trim=duration={total},format=yuv420p,setsar=1[bg];"
        f"[bg][2:v]overlay={APP_X}:{APP_Y}:shortest=1,subtitles={tmp / 'captions.ass'},"
        f"format=yuv420p,setsar=1[m];"
        f"[3:v]loop=-1:1,fps={FPS},trim=duration={end_s},format=yuv420p,setsar=1[e];"
        f"[t][m]xfade=transition=fade:duration={fade}:offset={title_s - fade}[tm];"
        f"[tm][e]xfade=transition=fade:duration={fade}:offset={title_s + total - 2 * fade}[v]"
    )
    movie = DEMO / "engineer_tour.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error",
         "-i", str(tmp / "title.png"), "-i", str(tmp / "frame.png"), "-i", str(app),
         "-i", str(tmp / "end.png"), "-filter_complex", graph, "-map", "[v]",
         "-c:v", "libx264", "-crf", "20", "-preset", "slow", "-profile:v", "high",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(movie)],
        check=True,
    )  # fmt: skip
    # README / Docker Hub: the whole demo as a looping GIF, 1024 px at 10 fps. Ordered dithering
    # and a palette from the whole picture keep it near 7 MB (error diffusion made it 24 MB)
    # without specks in the gradients.
    palette, scale = tmp / "palette.png", "fps=10,scale=1024:-1:flags=lanczos"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(movie), "-vf",
         f"{scale},palettegen=max_colors=128:stats_mode=full:reserve_transparent=0", str(palette)],
        check=True,
    )  # fmt: skip
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(movie), "-i", str(palette), "-lavfi",
         f"{scale}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle",
         "-loop", "0", str(DEMO / "engineer_console_tour.gif")],
        check=True,
    )  # fmt: skip
    print("demo", round(seconds(movie), 1), "s ->", movie)


if __name__ == "__main__":
    join() if sys.argv[1] == "join" else record(sys.argv[1])

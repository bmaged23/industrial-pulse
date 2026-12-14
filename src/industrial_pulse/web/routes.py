"""Engineer console: server-rendered HTML + HTMX on top of the API's own functions.

Security model
- Session: the login token lives only in an HttpOnly, SameSite=Strict cookie (Secure unless
  COOKIE_SECURE=0 for plain-http tests). Every page re-validates it against the database.
- CSRF: every POST except login carries a per-session token (HMAC of the session token) in the
  `X-CSRF-Token` header (HTMX) or a `csrf` form field; it is compared in constant time.
- Scope and audit: pages call the same route functions as the JSON API with the signed-in
  `Principal`, so engine scoping, 404-on-foreign-engine and audit logging are shared, not copied.
- Headers: strict CSP (self only, no inline script or style), frame-ancestors none, nosniff,
  no-referrer, no-store for pages.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Form, Request
from fastapi.exceptions import HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates
from markupsafe import Markup

from industrial_pulse.api import security as sec
from industrial_pulse.web import charts, engine_map, ranges

HERE = Path(__file__).parent
templates = Jinja2Templates(directory=HERE / "templates")
router = APIRouter(prefix="/ui", include_in_schema=False)
COOKIE = "ip_session"

LEVELS = {
    "normal": ("ok", "✔", "Normal"),
    "warning": ("warn", "▲", "Warning"),
    "critical": ("crit", "✖", "Critical"),
}
RETRAIN_STATUS = {
    "queued": ("info", "Queued in Airflow"),
    "training": ("info", "Training candidate"),
    "awaiting_approval": ("warn", "Waiting for your approval"),
    "promoting": ("info", "Going live (canary check)"),
    "approved": ("ok", "Live"),
    "rejected": ("muted", "Rejected"),
    "failed": ("crit", "Failed"),
}
CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
    "connect-src 'self'; form-action 'self'; frame-ancestors 'none'; base-uri 'none'; "
    "object-src 'none'"
)


def api():  # the API module imports this router, so import it lazily
    from industrial_pulse.api import app as module

    return module


def secure_headers(response: Response) -> Response:
    response.headers["Content-Security-Policy"] = CSP
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cache-Control"] = "no-store"
    return response


def csrf_token(session_token: str) -> str:
    return hmac.new(session_token.encode(), b"ip-csrf-v1", hashlib.sha256).hexdigest()


class NotSignedIn(Exception):
    pass


def current(request: Request) -> tuple[sec.Principal, str]:
    token = request.cookies.get(COOKIE)
    if not token:
        raise NotSignedIn
    who = sec.principal_for_token(api().state.db, token)
    if who is None:
        raise NotSignedIn
    return who, token


def check_csrf(request: Request, token: str, form_value: str | None = None) -> None:
    sent = request.headers.get("X-CSRF-Token") or form_value or ""
    if not hmac.compare_digest(sent, csrf_token(token)):
        raise HTTPException(403, "invalid or missing CSRF token; reload the page")


def page(request: Request, name: str, who: sec.Principal | None, token: str | None, **ctx: Any):
    ctx.update(
        request=request,
        who=who,
        csrf=csrf_token(token) if token else "",
        nav=request.url.path,
        LEVELS=LEVELS,
        RETRAIN_STATUS=RETRAIN_STATUS,
    )
    return secure_headers(templates.TemplateResponse(request, name, ctx))


def partial(request: Request, name: str, **ctx: Any):
    ctx.update(request=request, LEVELS=LEVELS, RETRAIN_STATUS=RETRAIN_STATUS)
    return secure_headers(templates.TemplateResponse(request, name, ctx))


def feature_label(fid: str) -> str:
    """sensor_11__mean10 -> 'Sensor 11 · average, last 10 cycles' (plain words for engineers)."""
    m = re.fullmatch(r"sensor_(\d+)__(cur|mean|std|slope|min|max|window)(\d*)", fid)
    if not m:
        return fid.replace("_", " ").capitalize()
    num, stat, w = int(m.group(1)), m.group(2), m.group(3)
    words = {
        "cur": "current reading",
        "mean": f"average, last {w} cycles",
        "std": f"variability, last {w} cycles",
        "slope": f"trend, last {w} cycles",
        "min": f"lowest, last {w} cycles",
        "max": f"highest, last {w} cycles",
        "window": f"last {w} cycles",
    }[stat]
    return f"Sensor {num} · {words}"


def _num(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


# ---------------------------------------------------------------- sign in / out
@router.get("/login", response_class=HTMLResponse)
def login_form(request: Request, error: str | None = None):
    return page(request, "login.html", None, None, error=error)


@router.post("/login")
def login_submit(request: Request, username: str = Form(...), password: str = Form(...)):
    try:
        out = sec.login(api().state.db, username.strip(), password)
    except sec.LoginError as exc:
        resp = page(request, "login.html", None, None, error=str(exc), username=username)
        resp.status_code = 401
        return resp
    resp = RedirectResponse("/ui/", status_code=303)
    resp.set_cookie(
        COOKIE,
        out["token"],
        httponly=True,
        samesite="strict",
        secure=os.environ.get("COOKIE_SECURE", "1") != "0",
        max_age=int(float(os.environ.get("SESSION_HOURS", "8")) * 3600),
        path="/",
    )
    return secure_headers(resp)


@router.post("/logout")
def logout(request: Request, csrf: str = Form("")):
    try:
        who, token = current(request)
        check_csrf(request, token, csrf)
        sec.logout(api().state.db, token, who.username)
    except NotSignedIn:
        pass
    resp = RedirectResponse("/ui/login", status_code=303)
    resp.delete_cookie(COOKIE, path="/")
    return secure_headers(resp)


# ---------------------------------------------------------------- overview (Tasks 1 + 2)
def _soonest(engine: dict[str, Any]) -> float:
    """Sort key inside a level. 0 flights is the most urgent, not a missing value."""
    left = _num(engine.get("rul_pred"))
    return math.inf if left is None else left


def _score_lines(warning: float, critical: float) -> list[tuple[float, str, str]]:
    if warning == critical:  # one label instead of two printed over each other
        return [(critical, "alarm", charts.CRIT)]
    return [(warning, "warning", charts.WARN), (critical, "critical", charts.CRIT)]


def _score_note(preds: list[dict[str, Any]], alarm: float, label: str) -> dict[str, str] | None:
    """One plain sentence under the early-warning chart, so a flat 0 line does not look broken."""
    m = re.search(r"RUL <= (\d+)", label or "")
    horizon = m.group(1) if m else "30"
    pts = [(p["cycle"], v) for p in preds if (v := _num(p["anomaly_score"])) is not None]
    if not pts:
        return None
    latest, peak = pts[-1][1], max(v for _, v in pts)
    if latest >= alarm:
        first = next(c for c, v in pts if v >= alarm)
        return {
            "cls": "crit",
            "text": f"Alarm on since flight {first}: the model thinks this engine is likely "
            f"to fail within about {horizon} flights.",
        }
    if peak >= alarm:
        first = next(c for c, v in pts if v >= alarm)
        return {
            "cls": "warn",
            "text": f"The score crossed the alarm line at flight {first} and is below it now. "
            "Keep an eye on it.",
        }
    if peak < 0.05:
        return {
            "cls": "ok",
            "text": f"Quiet: no near-failure signs up to flight {pts[-1][0]}. "
            f"This alarm only switches on in roughly the last {horizon} flights before a "
            "failure, so a flat line at 0 is normal for a healthy engine.",
        }
    return {
        "cls": "warn",
        "text": f"Rising, but still below the alarm line ({alarm:.2f}). It switches on in "
        f"roughly the last {horizon} flights before a failure.",
    }


def _fleet(who: sec.Principal) -> dict[str, Any]:
    data = api().engines(who=who, subset=None, level=None, limit=500, offset=0)
    order = {"critical": 0, "warning": 1, "normal": 2}
    items = sorted(
        data["items"],
        key=lambda e: (order.get(e["level"], 3), _soonest(e)),
    )
    counts = {k: sum(1 for e in items if e["level"] == k) for k in LEVELS}
    # the range of the version that made each estimate, so both pages agree
    items = [{**e, "likely": _range(e.get("rul_pred"), e.get("release_id"))} for e in items]
    return {"items": items, "counts": counts}


@router.get("/", response_class=HTMLResponse)
def overview(request: Request):
    who, token = current(request)
    return page(request, "overview.html", who, token, **_fleet(who))


@router.get("/partials/fleet", response_class=HTMLResponse)
def fleet_partial(request: Request):
    who, _ = current(request)
    return partial(request, "partials/fleet.html", **_fleet(who))


# ---------------------------------------------------------------- engine detail (1, 2, 3)
@router.get("/engines/{engine_key:path}", response_class=HTMLResponse)
def engine_page(request: Request, engine_key: str):
    who, token = current(request)
    a = api()
    try:
        h = a.history(engine_key, who=who, cycle_from=1, cycle_to=None, max_points=2000)
    except HTTPException:
        resp = page(request, "error.html", who, token, message="Engine not found.")
        resp.status_code = 404
        return resp
    preds = [p for p in h["predictions"] if p["status"] == "ok"]
    m = a.state.processor.bundle.manifest
    pol = m.get("alert_policy", {})
    thr = m["anomaly"]["thresholds"]
    xs = [p["cycle"] for p in preds]
    rul_svg = charts.line_chart(
        xs,
        [None if (v := _num(p["rul_pred"])) is None else max(0.0, v) for p in preds],
        title=f"Predicted remaining life, {engine_key}",
        y_label="Remaining life",
        unit=" flights",
        color=charts.RUL,
        thresholds=[
            (float(pol.get("warning_rul", 50)), "warning", charts.WARN),
            (float(pol.get("critical_rul", 20)), "critical", charts.CRIT),
        ],
    )
    anom_svg = charts.line_chart(
        xs,
        [_num(p["anomaly_score"]) for p in preds],
        title=f"Early-warning score, {engine_key}",
        y_label="Warning score",
        color=charts.ANOMALY,
        thresholds=_score_lines(float(thr["warning"]), float(thr.get("critical", thr["warning"]))),
        y_max=1.0,
    )
    alerts = a.list_alerts(
        who=who,
        severity=None,
        engine_key=engine_key,
        status=None,
        cycle_from=None,
        limit=20,
        offset=0,
    )["items"]
    latest = preds[-1] if preds else None
    level = next((e["level"] for e in _fleet(who)["items"] if e["engine_key"] == engine_key), None)
    return page(
        request,
        "engine.html",
        who,
        token,
        engine_key=engine_key,
        VERDICTS=VERDICTS,
        likely=_range(latest["rul_pred"], latest["release_id"]) if latest else None,
        alarm=_alarm(latest, thr, pol, level or "normal"),
        latest=latest,
        level=level or "normal",
        rul_svg=rul_svg,
        anom_svg=anom_svg,
        anom_note=_score_note(preds, float(thr["warning"]), m["anomaly"].get("label", "")),
        alerts=alerts,
        table=preds[-10:][::-1],
        n_readings=len(h["readings"]),
        **_engine_map([], {}),
    )


VERDICTS = {
    "critical": {
        "cls": "crit",
        "face": "🚨",
        "title": "This engine needs attention now",
        "next": "Next step: check its alerts and plan an inspection.",
    },
    "warning": {
        "cls": "warn",
        "face": "👀",
        "title": "Keep an eye on this engine",
        "next": "Next step: plan a check soon.",
    },
    "normal": {
        "cls": "ok",
        "face": "✅",
        "title": "This engine looks healthy",
        "next": "Nothing to do right now.",
    },
}


def _alarm(latest, thresholds: dict[str, float], policy: dict, level: str) -> dict[str, str]:
    """The near-failure alarm in words. It is a different signal from the remaining life."""
    if not latest:
        return {"word": "—", "note": ""}
    score = float(latest["anomaly_score"])
    ringing = score >= float(thresholds["warning"])
    word = "Ringing" if ringing else "Rising" if score >= 0.3 else "Quiet"
    note = ""
    rings = int(policy.get("persistence", 3))
    if ringing and level != "critical":
        note = (
            f"The near-failure alarm has started ringing. After {rings} flights in a row this "
            "engine is marked as needing attention now. Do not wait for that to plan a check."
        )
    elif not ringing and float(latest["rul_pred"]) <= float(policy.get("warning_rul", 50)):
        note = (
            f"Flagged because fewer than {policy.get('warning_rul', 50):.0f} flights are left. "
            "The near-failure alarm is a second check that reacts only in about the last 30."
        )
    return {"word": word, "note": note}


def flights(value: float, digits: int = 0) -> str:
    """A number of flights for the screen: never negative, and never "-0"."""
    return f"{max(0.0, float(value)):.{digits}f}"


def when(value: datetime | None) -> Markup:
    """A timestamp the browser shows in local time."""
    if value is None:
        return Markup("")
    value = value if value.tzinfo else value.replace(tzinfo=UTC)
    value = value.astimezone(UTC)
    return Markup('<time datetime="{}" data-local>{} UTC</time>').format(
        value.isoformat(), value.strftime("%d %b %H:%M")
    )


templates.env.globals["when"] = when
templates.env.filters["flights"] = flights


def _range(estimate: float | None, release_id: str | None) -> dict[str, Any] | None:
    if estimate is None or not release_id:
        return None
    return ranges.likely(float(estimate), ranges.offsets_for(api().releases_dir(), release_id))


def _engine_map(records: list[dict[str, Any]], readings: dict[str, list[float]]) -> dict[str, Any]:
    items = engine_map.stations(records, readings)
    return {
        "map_svg": engine_map.diagram(items),
        "points": items if records else [],
        "some": engine_map.SOME,
        "strong": engine_map.STRONG,
    }


def _sensor_series(engine_key: str, cycle: int, who: sec.Principal) -> dict[str, list[float]]:
    """Readings up to the explained cycle, one list per sensor."""
    history = api().history(engine_key, who=who, cycle_from=1, cycle_to=cycle, max_points=2000)
    series: dict[str, list[float]] = {}
    for row in history["readings"]:
        for n, value in enumerate(row["sensors"], start=1):  # stored as s1..s21
            series.setdefault(f"sensor_{n:02d}", []).append(float(value))
    return series


@router.get("/partials/explanation/{prediction_id}", response_class=HTMLResponse)
def explanation_partial(request: Request, prediction_id: str):
    who, _ = current(request)
    try:
        out = api().explanation(prediction_id, method="auto", who=who)
    except HTTPException:
        return partial(request, "partials/explanation.html", status="missing")
    if isinstance(out, JSONResponse) or out.get("status") == "pending":
        return partial(request, "partials/explanation.html", status="pending", pid=prediction_id)
    recs = (out.get("payload") or {}).get("records") or []
    for r in recs:
        r["label"] = feature_label(str(r["feature_id"]))
        r["plain"] = engine_map.plain_name(str(r["feature_id"])) or r["label"]
    top = sorted(recs, key=lambda r: -abs(float(r["signed_attribution"])))[:3]
    return partial(
        request,
        "partials/explanation.html",
        status=out.get("status"),
        svg=charts.attribution_chart(recs),
        top=top,
        baseline=recs[0].get("baseline") if recs else None,
        method=recs[0].get("attribution_method") if recs else None,
        prediction=recs[0].get("prediction") if recs else None,
        **_engine_map(
            recs,
            _sensor_series(recs[0]["engine_id"], recs[0]["cycle"], who) if recs else {},
        ),
    )


# ---------------------------------------------------------------- alerts (Tasks 2 + 4)
ALERTS_SHOWN, ALERTS_ALL = 200, 20_000  # on the Alerts page; for the count and the pop-up


def _alerts(who: sec.Principal, show: str, limit: int = ALERTS_SHOWN) -> list[dict[str, Any]]:
    return api().list_alerts(
        who=who,
        severity=None,
        engine_key=None,
        status="open" if show == "open" else None,
        cycle_from=None,
        limit=limit,
        offset=0,
    )["items"]


@router.get("/alerts", response_class=HTMLResponse)
def alerts_page(request: Request, show: str = "open"):
    who, token = current(request)
    return page(request, "alerts.html", who, token, alerts=_alerts(who, show), show=show)


def _warnings(who: sec.Principal, alerts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Engines with an open warning, in the Overview's order and with today's numbers."""
    waiting: dict[str, list[str]] = {}
    for a in alerts:
        if a["kind"] != "cleared":
            waiting.setdefault(a["engine_key"], []).append(a["alert_id"])
    return [
        {**e, "alert_ids": waiting[e["engine_key"]]}
        for e in _fleet(who)["items"]
        if e["engine_key"] in waiting and e["level"] in ("critical", "warning")
    ]


@router.get("/partials/warnings", response_class=HTMLResponse)
def warnings_partial(request: Request):
    who, _ = current(request)
    alerts = _alerts(who, "open", ALERTS_ALL)
    return partial(
        request, "partials/warnings.html", warnings=_warnings(who, alerts), open=len(alerts)
    )


@router.get("/partials/alerts", response_class=HTMLResponse)
def alerts_partial(request: Request, show: str = "open"):
    who, _ = current(request)
    return partial(request, "partials/alerts_table.html", alerts=_alerts(who, show), show=show)


@router.post("/alerts/{alert_id}/ack", response_class=HTMLResponse)
def alerts_ack(
    request: Request,
    alert_id: str,
    note: str = Form(""),
    choice: str = Form(""),
    show: str = Form("open"),
):
    who, token = current(request)
    check_csrf(request, token)
    a = api()
    text = ": ".join(p for p in (choice.strip(), note.strip()) if p)  # picked, typed, or both
    a.ack_alert(alert_id, a.AckIn(note=text[:1000]), who=who)
    return partial(
        request,
        "partials/alerts_table.html",
        alerts=_alerts(who, show),
        show=show,
        flash="Alert acknowledged.",
    )


# ---------------------------------------------------------------- live data (Task 4, Kafka)
def _live() -> dict[str, Any]:
    a = api()
    ready = a.readyz()
    import json as _json

    body = _json.loads(ready.body)
    replays = a.list_replays(limit=10)["items"]
    stuck = a.readings_stuck()
    return {"ready": body, "replays": replays, "arriving": a.readings_arriving(), "stuck": stuck}


@router.get("/live", response_class=HTMLResponse)
def live_page(request: Request):
    who, token = current(request)
    return page(request, "live.html", who, token, **_live())


@router.get("/partials/live", response_class=HTMLResponse)
def live_partial(request: Request):
    current(request)
    return partial(request, "partials/live_status.html", **_live())


@router.post("/live/replay", response_class=HTMLResponse)
def live_replay(
    request: Request,
    background: BackgroundTasks,
    subset: str = Form("FD001"),
    engines: int = Form(10),
    rate: float = Form(20.0),
):
    who, token = current(request)
    check_csrf(request, token)
    a = api()
    try:
        req = a.ReplayRequest(subset=subset, partition="test", engines=engines, rate=rate)
        a.start_replay(req, background, who=who)
        flash = f"Replay started: {engines} {subset} engines are on their way."
        error = None
    except HTTPException as exc:
        flash, error = None, str(exc.detail)
    except ValueError as exc:
        flash, error = None, f"Invalid replay settings: {exc}"
    return partial(request, "partials/live_status.html", flash=flash, error=error, **_live())


@router.post("/live/reset", response_class=HTMLResponse)
def live_reset(request: Request, sure: str = Form("")):
    who, token = current(request)
    check_csrf(request, token)
    flash = error = None
    if sure != "yes":
        error = "Tick the box first to confirm that the history may be erased."
    else:
        try:
            n = api().reset_simulation(who=who)["engines"]
            flash = f"Started fresh: the history of {n} engines was erased. Press Play."
        except HTTPException as exc:
            error = str(exc.detail)
    return partial(request, "partials/live_status.html", flash=flash, error=error, **_live())


# ---------------------------------------------------------------- model + retraining (Task 5)
DEFAULT_TRAINING_S, OVERHEAD_S = 300.0, 60.0  # no history yet; queueing and testing
STAGE_BOUNDS = {0: (1, 5), 1: (5, 12), 2: (12, 88), 3: (88, 97)}  # percent per real stage


def _typical_seconds(items: list[dict[str, Any]]) -> float:
    """How long a retraining usually takes here: the median of the earlier runs."""
    times = sorted(
        float(g["value"])
        for r in items
        for g in (r.get("gates") or {}).get("gates", [])
        if g["check"].startswith("Training time") and g["value"] is not None
    )
    return (times[len(times) // 2] if times else DEFAULT_TRAINING_S) + OVERHEAD_S


def _estimate(step: int, elapsed: float, typical: float) -> dict[str, Any]:
    """Percent grows with time but stays inside the stage the training has really reached."""
    low, high = STAGE_BOUNDS.get(step, STAGE_BOUNDS[0])
    left = typical - elapsed
    if step >= 3:
        text = "almost done"
    elif left > 90:
        text = f"about {round(left / 60)} minutes left"
    elif left > 0:
        text = "less than 2 minutes left"
    else:
        text = "taking a little longer than usual"
    return {
        "step": step,
        "percent": int(min(max(100 * elapsed / typical, low), high)),
        "left": text,
        "elapsed": f"{int(elapsed // 60)} min {int(elapsed % 60)} s",
    }


def _retraining(who: sec.Principal) -> list[dict[str, Any]]:
    a = api()
    a.follow_release()
    items = [dict(r) for r in a.list_retraining(who=who, limit=10)["items"]]
    typical = _typical_seconds(items)
    for r in items:
        # approved once, but another model is in use now (rolled back or replaced): not "Live"
        r["replaced"] = (
            r["status"] == "approved" and r.get("candidate_release") != a.state.release_id
        )
        if r["status"] in ("queued", "training") and r.get("created_at"):
            created = r["created_at"]
            created = created if created.tzinfo else created.replace(tzinfo=UTC)
            step = ((r.get("gates") or {}).get("progress") or {}).get("step", 0)
            elapsed = max(0.0, (datetime.now(UTC) - created).total_seconds())
            r["progress"] = _estimate(step, elapsed, typical)
    return items


@router.get("/model", response_class=HTMLResponse)
def model_page(request: Request):
    who, token = current(request)
    a = api()
    try:
        model = a.model_summary(who=who)
    except HTTPException as exc:
        model = {"error": exc.detail}
    from industrial_pulse.api import retrain

    return page(
        request,
        "model.html",
        who,
        token,
        model=model,
        requests=_retraining(who),
        can_retrain=retrain.airflow_available(),
    )


@router.get("/partials/retraining", response_class=HTMLResponse)
def retraining_partial(request: Request):
    who, _ = current(request)
    try:  # refresh "The model you use now" too, so an approval shows the new number at once
        model = api().model_summary(who=who)
    except HTTPException:
        model = None
    return partial(request, "partials/retraining.html", requests=_retraining(who), live_model=model)


def _retrain_error(exc: HTTPException) -> str:
    """503 means the retraining service (Airflow) did not answer: say that in plain words."""
    if exc.status_code == 503:
        return (
            "Retraining is not available right now. Nothing changed. "
            "Try again in a few minutes, or ask your administrator."
        )
    return str(exc.detail)


@router.post("/model/retrain", response_class=HTMLResponse)
def model_retrain(request: Request, reason: str = Form(""), choice: str = Form("")):
    who, token = current(request)
    check_csrf(request, token)
    a = api()
    flash = error = None
    try:
        # a picked reason, typed detail, or both
        parts = [p for p in (choice.strip(), reason.strip()) if p]
        a.request_retraining(a.RetrainIn(reason=": ".join(parts)), who=who)
        flash = "Retraining requested. Airflow is training a candidate."
    except HTTPException as exc:
        error = _retrain_error(exc)
    except ValueError:
        error = "Please give a short reason (at least 3 characters)."
    return partial(
        request, "partials/retraining.html", requests=_retraining(who), flash=flash, error=error
    )


@router.post("/model/retrain/{request_id}/decision", response_class=HTMLResponse)
def model_decision(
    request: Request, request_id: str, decision: str = Form(...), note: str = Form("")
):
    who, token = current(request)
    check_csrf(request, token)
    a = api()
    flash = error = None
    try:
        out = a.decide_retraining(request_id, a.DecisionIn(decision=decision, note=note), who=who)
        flash = (
            "Approved. Airflow is putting the new model live."
            if out["status"] == "promoting"
            else "Candidate rejected; the current model stays live."
        )
    except HTTPException as exc:
        error = _retrain_error(exc)
    return partial(
        request, "partials/retraining.html", requests=_retraining(who), flash=flash, error=error
    )


# ---------------------------------------------------------------- activity (audit)
@router.get("/help", response_class=HTMLResponse)
def help_page(request: Request):
    who, token = current(request)
    return page(request, "help.html", who, token)


@router.get("/activity", response_class=HTMLResponse)
def activity_page(request: Request):
    who, token = current(request)
    # normal sign-ins and sign-outs only bury the decisions; they stay in the audit log
    routine = {"login", "logout"}
    items = [a for a in api().my_audit(who=who, limit=500)["items"] if a["action"] not in routine]
    items = items[:100]
    return page(request, "activity.html", who, token, items=items)

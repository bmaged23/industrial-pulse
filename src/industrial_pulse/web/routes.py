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
from pathlib import Path
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Form, Request
from fastapi.exceptions import HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates

from industrial_pulse.api import security as sec
from industrial_pulse.web import charts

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
def _fleet(who: sec.Principal) -> dict[str, Any]:
    data = api().engines(who=who, subset=None, level=None, limit=500, offset=0)
    order = {"critical": 0, "warning": 1, "normal": 2}
    items = sorted(
        data["items"],
        key=lambda e: (order.get(e["level"], 3), _num(e.get("rul_pred")) or 1e9),
    )
    counts = {k: sum(1 for e in items if e["level"] == k) for k in LEVELS}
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
        [_num(p["rul_pred"]) for p in preds],
        title=f"Predicted remaining life, {engine_key}",
        y_label="Remaining life",
        unit=" cycles",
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
        thresholds=[
            (float(thr["warning"]), "warning", charts.WARN),
            (float(thr.get("critical", thr["warning"])), "critical", charts.CRIT),
        ],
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
        latest=latest,
        level=level or "normal",
        rul_svg=rul_svg,
        anom_svg=anom_svg,
        alerts=alerts,
        table=preds[-10:][::-1],
        n_readings=len(h["readings"]),
    )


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
    )


# ---------------------------------------------------------------- alerts (Tasks 2 + 4)
def _alerts(who: sec.Principal, show: str) -> list[dict[str, Any]]:
    return api().list_alerts(
        who=who,
        severity=None,
        engine_key=None,
        status="open" if show == "open" else None,
        cycle_from=None,
        limit=200,
        offset=0,
    )["items"]


@router.get("/alerts", response_class=HTMLResponse)
def alerts_page(request: Request, show: str = "open"):
    who, token = current(request)
    return page(request, "alerts.html", who, token, alerts=_alerts(who, show), show=show)


@router.get("/partials/alerts", response_class=HTMLResponse)
def alerts_partial(request: Request, show: str = "open"):
    who, _ = current(request)
    return partial(request, "partials/alerts_table.html", alerts=_alerts(who, show), show=show)


@router.post("/alerts/{alert_id}/ack", response_class=HTMLResponse)
def alerts_ack(request: Request, alert_id: str, note: str = Form(""), show: str = Form("open")):
    who, token = current(request)
    check_csrf(request, token)
    a = api()
    a.ack_alert(alert_id, a.AckIn(note=note[:1000]), who=who)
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
    return {"ready": body, "replays": a.list_replays(limit=10)["items"]}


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
        flash, error = f"Replay started: {engines} {subset} engines into Kafka.", None
    except HTTPException as exc:
        flash, error = None, str(exc.detail)
    except ValueError as exc:
        flash, error = None, f"Invalid replay settings: {exc}"
    return partial(request, "partials/live_status.html", flash=flash, error=error, **_live())


# ---------------------------------------------------------------- model + retraining (Task 5)
def _retraining(who: sec.Principal) -> list[dict[str, Any]]:
    return api().list_retraining(who=who, limit=10)["items"]


@router.get("/model", response_class=HTMLResponse)
def model_page(request: Request):
    who, token = current(request)
    a = api()
    try:
        model = a.model_summary(who=who)
    except HTTPException as exc:
        model = {"error": exc.detail}
    return page(request, "model.html", who, token, model=model, requests=_retraining(who))


@router.get("/partials/retraining", response_class=HTMLResponse)
def retraining_partial(request: Request):
    who, _ = current(request)
    return partial(request, "partials/retraining.html", requests=_retraining(who))


@router.post("/model/retrain", response_class=HTMLResponse)
def model_retrain(request: Request, reason: str = Form("")):
    who, token = current(request)
    check_csrf(request, token)
    a = api()
    flash = error = None
    try:
        a.request_retraining(a.RetrainIn(reason=reason.strip()), who=who)
        flash = "Retraining requested. Airflow is training a candidate."
    except HTTPException as exc:
        error = str(exc.detail)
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
        error = str(exc.detail)
    return partial(
        request, "partials/retraining.html", requests=_retraining(who), flash=flash, error=error
    )


# ---------------------------------------------------------------- activity (audit)
@router.get("/activity", response_class=HTMLResponse)
def activity_page(request: Request):
    who, token = current(request)
    items = api().my_audit(who=who, limit=100)["items"]
    return page(request, "activity.html", who, token, items=items)

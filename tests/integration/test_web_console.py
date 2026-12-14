"""HTML/HTMX engineer console (M12): sign-in, cookie + CSRF protection, security headers,
engine scoping and the alert / retraining actions, on SQLite with a SYNTHETIC release."""

import re

import pytest
from sqlalchemy import select

from industrial_pulse.api import retrain
from industrial_pulse.registry.bundle import current_release
from industrial_pulse.storage import schema as t
from tests.integration.test_engineer_ui_api import PW, _feed, env  # noqa: F401  (fixture)


@pytest.fixture
def web(env, monkeypatch):  # noqa: F811
    monkeypatch.setenv("COOKIE_SECURE", "0")  # TestClient speaks plain http
    return env


def _sign_in(c, user="eng1", pw=PW):
    r = c.post("/ui/login", data={"username": user, "password": pw}, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/ui/"
    cookie = r.headers["set-cookie"]
    assert "HttpOnly" in cookie and "SameSite=strict" in cookie.replace("Strict", "strict")
    page = c.get("/ui/")
    token = re.search(r'name="csrf" value="([0-9a-f]{64})"', page.text).group(1)
    return page, {"X-CSRF-Token": token, "HX-Request": "true"}


def test_pages_require_sign_in(web):
    c, *_ = web
    for path in ["/ui/", "/ui/alerts", "/ui/live", "/ui/model", "/ui/activity", "/ui/help"]:
        r = c.get(path, follow_redirects=False)
        assert r.status_code == 303 and r.headers["location"] == "/ui/login", path
    frag = c.get("/ui/partials/fleet", headers={"HX-Request": "true"})
    assert frag.headers.get("HX-Redirect") == "/ui/login"
    assert c.get("/", follow_redirects=False).headers["location"] == "/ui/"


def test_login_page_and_bad_password(web):
    c, *_ = web
    page = c.get("/ui/login")
    assert page.status_code == 200 and "Engine health console" in page.text
    csp = page.headers["content-security-policy"]
    assert "script-src 'self'" in csp and "frame-ancestors 'none'" in csp
    assert page.headers["x-frame-options"] == "DENY"
    bad = c.post("/ui/login", data={"username": "eng1", "password": "nope-nope-nope"})
    assert bad.status_code == 401 and "invalid username or password" in bad.text
    assert "set-cookie" not in bad.headers


def test_no_inline_script_or_style(web):
    c, _, df, engines, *_ = web
    _feed(c, df, engines[0])
    _sign_in(c)
    for path in [
        "/ui/",
        f"/ui/engines/{engines[0]}",
        "/ui/alerts",
        "/ui/live",
        "/ui/model",
        "/ui/activity",
        "/ui/help",
    ]:
        html = c.get(path).text
        assert not re.search(r"<script(?![^>]*\bsrc=)", html), path  # only external scripts
        assert " style=" not in html and "<style" not in html, path  # CSP style-src 'self'


def test_overview_is_scoped_and_engine_page_renders(web):
    c, _, df, engines, *_ = web
    _feed(c, df, engines[0])
    _feed(c, df, engines[1])
    page, _ = _sign_in(c)
    assert engines[0] in page.text and engines[1] not in page.text
    assert "Engineer One" in page.text
    eng = c.get(f"/ui/engines/{engines[0]}")
    assert eng.status_code == 200 and 'data-chart="line"' in eng.text
    assert "Remaining life" in eng.text and "Early-warning score" in eng.text
    assert c.get(f"/ui/engines/{engines[1]}").status_code == 404  # not this engineer's engine


def test_ack_needs_csrf_and_is_audited(web):
    c, _, df, engines, *_ = web
    _feed(c, df, engines[0])
    _, hx = _sign_in(c)
    page = c.get("/ui/alerts")
    alert_id = re.search(r'hx-post="/ui/alerts/([^/]+)/ack"', page.text).group(1)
    no_csrf = c.post(f"/ui/alerts/{alert_id}/ack", data={"note": "x"})
    assert no_csrf.status_code == 403
    ok = c.post(f"/ui/alerts/{alert_id}/ack", data={"note": "inspection booked"}, headers=hx)
    assert ok.status_code == 200 and "Alert acknowledged" in ok.text
    activity = c.get("/ui/activity").text
    assert "You marked an alert as done" in activity and "inspection booked" in activity


def test_retraining_flow_in_the_console(web, monkeypatch):
    c, state, _, _, releases, calls = web
    from industrial_pulse.mlops.gates import GateConfig

    monkeypatch.setattr(
        retrain,
        "GateConfig",
        lambda: GateConfig(
            max_old_degradation=10, max_nasa_regression=10, max_recall_drop=1, max_latency_ratio=1e3
        ),
    )
    _, hx = _sign_in(c)
    r = c.post("/ui/model/retrain", data={"reason": "warning score drift"}, headers=hx)
    assert "Airflow is training a candidate" in r.text and calls[-1][0] == "ip_engineer_retraining"
    assert 'hx-trigger="every 4s"' in r.text  # polls while Airflow works
    rid = calls[-1][1]["request_id"]
    retrain.build_and_gate(state.db, rid, releases)
    page = c.get("/ui/model").text
    assert "Waiting for your approval" in page and "Approve and go live" in page
    assert page.count("✔</span> Pass") == 7
    live = retrain.saved_scores(releases)[current_release(releases)]["rmse"]
    assert page.count('id="model-now"') == 1  # the box appears once on a full page
    assert f"about <b>{live:.1f} flights</b>" in page  # same judge as the comparison table
    assert "on the 15 hold-out engines" in page
    d = c.post(f"/ui/model/retrain/{rid}/decision", data={"decision": "approve"}, headers=hx)
    retrain.promote(state.db, rid, releases, "eng1", "")  # Airflow task
    new = retrain.saved_scores(releases)[current_release(releases)]["rmse"]
    box = c.get("/ui/partials/retraining").text  # the open page updates its top box itself
    assert 'id="model-now" hx-swap-oob="true"' in box and f"about <b>{new:.1f} flights</b>" in box
    page = c.get("/ui/model").text  # no wait for the 10 s release check
    assert f"about <b>{new:.1f} flights</b>" in page and current_release(releases) in page
    assert "Was live, not in use now" not in page  # the approved version is the live one
    from industrial_pulse.registry.bundle import rollback

    rollback(releases, "test")
    state.watcher._next = 0.0
    page = c.get("/ui/model").text  # rolled back: the old request is no longer called live
    assert "Was live, not in use now" in page
    assert "Airflow is putting the new model live" in d.text
    assert calls[-1][0] == "ip_engineer_promotion"


def test_logout_clears_session(web):
    c, *_ = web
    page, hx = _sign_in(c)
    r = c.post("/ui/logout", data={"csrf": hx["X-CSRF-Token"]}, follow_redirects=False)
    assert r.status_code == 303
    c.cookies.clear()
    assert c.get("/ui/", follow_redirects=False).status_code == 303


def test_dead_airflow_run_is_marked_failed_and_polling_stops(web, monkeypatch):
    c, state, *_ = web
    _, hx = _sign_in(c)
    c.post("/ui/model/retrain", data={"reason": "drift"}, headers=hx)
    asked = []

    def run_state(dag_id, run_id):
        asked.append((dag_id, run_id))
        return "running"

    monkeypatch.setattr(retrain, "dag_run_state", run_state)
    monkeypatch.setattr(retrain, "_last_reconcile", 0.0)
    assert 'hx-trigger="every 4s"' in c.get("/ui/partials/retraining").text  # still running
    assert asked == [("ip_engineer_retraining", "run-1")]

    monkeypatch.setattr(retrain, "dag_run_state", lambda d, r: "failed")
    monkeypatch.setattr(retrain, "_last_reconcile", 0.0)
    frag = c.get("/ui/partials/retraining").text
    assert "Failed" in frag and "live model is unchanged" in frag
    assert 'hx-trigger="every 4s"' not in frag  # no endless polling


def test_reconcile_leaves_rows_alone_when_airflow_is_down(web, monkeypatch):
    c, state, *_ = web
    _, hx = _sign_in(c)
    c.post("/ui/model/retrain", data={"reason": "drift"}, headers=hx)

    def down(d, r):
        raise retrain.AirflowError("Airflow unreachable: ConnectError")

    monkeypatch.setattr(retrain, "dag_run_state", down)
    monkeypatch.setattr(retrain, "_last_reconcile", 0.0)
    assert retrain.reconcile(state.db) == 0
    assert "Queued in Airflow" in c.get("/ui/partials/retraining").text


def test_start_fresh_waits_until_readings_stop_arriving(web):
    c, state, df, engines, _, _ = web
    _feed(c, df, engines[0])
    _, hx = _sign_in(c)
    assert "Still working on the readings" in c.get("/ui/live").text
    r = c.post("/ui/live/reset", data={"sure": "yes"}, headers=hx)
    assert "Readings are still arriving" in r.text
    assert f"/ui/engines/{engines[0]}" in c.get("/ui/").text  # nothing erased


def test_start_fresh_waits_for_the_queue(web, monkeypatch):
    c, state, df, engines, _, _ = web
    monkeypatch.setattr("industrial_pulse.api.app.RESET_QUIET_S", 0.0)
    monkeypatch.setattr("industrial_pulse.api.app.queued_readings", lambda: 7)
    _feed(c, df, engines[0])
    _, hx = _sign_in(c)
    r = c.post("/ui/live/reset", data={"sure": "yes"}, headers=hx)
    assert "Readings are still arriving" in r.text


def test_start_fresh_erases_only_my_engines_and_needs_the_tick(web, monkeypatch):
    monkeypatch.setattr("industrial_pulse.api.app.RESET_QUIET_S", 0.0)
    c, state, df, engines, _, _ = web
    for key in engines[:2]:
        _feed(c, df, key)
    _, hx = _sign_in(c)
    no = c.post("/ui/live/reset", data={}, headers=hx)
    assert "Tick the box first" in no.text and engines[0] in c.get("/ui/").text
    ok = c.post("/ui/live/reset", data={"sure": "yes"}, headers=hx)
    assert ok.status_code == 200 and "Started fresh" in ok.text
    assert f"/ui/engines/{engines[0]}" not in c.get("/ui/").text  # no card any more
    with state.db.connect() as conn:  # the other engineer's engine is untouched
        left = set(conn.execute(select(t.engines.c.engine_key)).scalars())
    assert left == {engines[1]}
    assert "You erased the played history" in c.get("/ui/activity").text
    _feed(c, df, engines[0])  # playing the same readings again must work
    assert f"/ui/engines/{engines[0]}" in c.get("/ui/").text


def test_an_engine_with_zero_flights_left_comes_first():
    from industrial_pulse.web.routes import _soonest

    engines = [{"rul_pred": v} for v in (13.0, None, 0.0, 14.0)]
    assert [e["rul_pred"] for e in sorted(engines, key=_soonest)] == [0.0, 13.0, 14.0, None]


def test_flights_are_never_shown_as_negative():
    from industrial_pulse.web.routes import flights

    assert [flights(-0.4), flights(-3), flights(0.6), flights(12.34, 1)] == ["0", "0", "1", "12.3"]


def test_warnings_follow_the_overview_order(monkeypatch):
    from industrial_pulse.web import routes

    def alert(engine, alert_id, kind="warning"):
        return {"engine_key": engine, "alert_id": alert_id, "kind": kind}

    fleet = [
        {"engine_key": "b", "level": "critical"},
        {"engine_key": "a", "level": "warning"},
        {"engine_key": "c", "level": "normal"},
    ]
    monkeypatch.setattr(routes, "_fleet", lambda who: {"items": fleet})
    rows = [alert("a", "1"), alert("b", "2", "critical"), alert("a", "3"), alert("c", "4")]
    got = routes._warnings(None, rows)
    assert [(w["engine_key"], w["alert_ids"]) for w in got] == [("b", ["2"]), ("a", ["1", "3"])]


def test_warning_popup_and_menu_count(web):
    c, _, df, engines, *_ = web
    _feed(c, df, engines[0])
    page, _ = _sign_in(c)
    assert 'hx-get="/ui/partials/warnings"' in page.text and 'id="alert-count"' in page.text
    r = c.get("/ui/partials/warnings")
    assert r.status_code == 200 and 'class="toast' in r.text and "Open engine" in r.text
    assert " style=" not in r.text and "<script" not in r.text


def test_retraining_service_down_is_said_plainly(web, monkeypatch):
    c, *_ = web
    _, hx = _sign_in(c)

    def down(dag_id, conf):
        raise retrain.AirflowError("Airflow unreachable: ConnectError")

    monkeypatch.setattr(retrain, "trigger_dag", down)
    r = c.post("/ui/model/retrain", data={"reason": "drift"}, headers=hx)
    assert "Retraining is not available right now" in r.text and "ConnectError" not in r.text


def test_menu_count_is_not_capped_at_what_the_alerts_page_shows(web, monkeypatch):
    from industrial_pulse.web import routes

    c, *_ = web
    _sign_in(c)
    rows = [
        {"engine_key": f"e{i}", "alert_id": str(i), "kind": "warning", "severity": "warning"}
        for i in range(250)
    ]
    monkeypatch.setattr(routes, "_alerts", lambda who, show, limit=200: rows[:limit])
    assert ">250</span>" in c.get("/ui/partials/warnings").text


def test_activity_hides_routine_sign_ins(web):
    c, *_ = web
    _sign_in(c)
    c.post("/ui/login", data={"username": "eng1", "password": "wrong-password-1"})
    _sign_in(c)
    page = c.get("/ui/activity").text
    assert "You signed in" not in page and "A sign-in failed" in page


def test_retrain_button_is_off_when_the_service_is_down(web, monkeypatch):
    c, *_ = web
    _sign_in(c)
    monkeypatch.setattr(retrain, "airflow_available", lambda: False)
    page = c.get("/ui/model").text
    assert "Retraining is switched off right now" in page
    assert re.search(r"<button class=\"btn primary\" disabled>Start retraining", page)
    monkeypatch.setattr(retrain, "airflow_available", lambda: True)
    page = c.get("/ui/model").text
    assert "switched off" not in page and '<button class="btn primary">Start retraining' in page


def test_simulator_says_when_nothing_works_on_the_readings(web, monkeypatch):
    c, *_ = web
    _sign_in(c)
    monkeypatch.setattr("industrial_pulse.api.app.queued_readings", lambda: 50)
    monkeypatch.setattr("industrial_pulse.api.app.STUCK_S", -1.0)
    assert "nothing is working on them" in c.get("/ui/live").text
    monkeypatch.setattr("industrial_pulse.api.app.queued_readings", lambda: 0)
    assert "nothing is working on them" not in c.get("/ui/live").text


def test_broken_page_speaks_plainly(web, monkeypatch):
    from fastapi.testclient import TestClient

    from industrial_pulse.api import app as api_app
    from industrial_pulse.web import routes

    def boom(who):
        raise RuntimeError("database gone")

    c, *_ = web
    _sign_in(c)
    monkeypatch.setattr(routes, "_fleet", boom)
    quiet = TestClient(api_app.app, raise_server_exceptions=False)
    quiet.cookies = c.cookies
    r = quiet.get("/ui/")
    assert (
        r.status_code == 500
        and "not answering right now" in r.text
        and "internal_error" not in r.text
    )


def test_warning_score_note_explains_a_flat_line():
    from industrial_pulse.web.routes import _score_note

    label = "proxy y=1 if RUL <= 30 cycles"
    quiet = _score_note([{"cycle": c, "anomaly_score": 0.0} for c in range(1, 144)], 0.89, label)
    assert (
        quiet["cls"] == "ok"
        and "up to flight 143" in quiet["text"]
        and "last 30 flights" in quiet["text"]
    )
    on = [{"cycle": c, "anomaly_score": 0.95 if c >= 5 else 0.0} for c in range(1, 8)]
    assert _score_note(on, 0.89, label)["text"].startswith("Alarm on since flight 5")
    was = [{"cycle": 1, "anomaly_score": 0.95}, {"cycle": 2, "anomaly_score": 0.1}]
    assert _score_note(was, 0.89, label)["cls"] == "warn"
    assert _score_note([], 0.89, label) is None


def test_failed_go_live_says_so_plainly(web, monkeypatch):
    """Approved, then the promotion run died: not 'learning did not finish', and no raw text."""
    from industrial_pulse.mlops.gates import GateConfig

    c, state, _, _, releases, _ = web
    monkeypatch.setattr(
        retrain,
        "GateConfig",
        lambda: GateConfig(
            max_old_degradation=10, max_nasa_regression=10, max_recall_drop=1, max_latency_ratio=1e3
        ),
    )
    _, hx = _sign_in(c)
    c.post("/ui/model/retrain", data={"reason": "drift"}, headers=hx)
    rid = c.get("/v1/retraining", headers={"X-API-Key": "test-key"}).json()["items"][0][
        "request_id"
    ]
    retrain.build_and_gate(state.db, rid, releases)
    c.post(f"/ui/model/retrain/{rid}/decision", data={"decision": "approve"}, headers=hx)
    monkeypatch.setattr(retrain, "dag_run_state", lambda d, r: "failed")
    monkeypatch.setattr(retrain, "_last_reconcile", 0.0)
    frag = c.get("/ui/partials/retraining").text
    assert "approved, but putting it into use did not finish" in frag
    assert "Learning did not finish" not in frag
    plain, tech = frag.split("Technical details", 1)
    assert "Airflow promotion run" not in plain and "Airflow promotion run" in tech

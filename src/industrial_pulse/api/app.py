"""FastAPI service: health, synchronous prediction path, fleet/history/alerts and explanations.

Configuration (environment):
  DATABASE_URL          SQLAlchemy URL (default: sqlite file under ./artifacts)
  RELEASES_DIR          release bundles directory (default: ./artifacts/releases)
  API_KEY               if set, required in the X-API-Key header for machine clients on /v1/*
                        (engineers use `Authorization: Bearer <session token>` from /v1/auth/login)
  METRICS_TOKEN         if set, required as ?token= for /metrics (not public by default)
  KAFKA_BOOTSTRAP       if set, /readyz also checks the broker
"""

from __future__ import annotations

import hmac
import logging
import os
import secrets
import threading
import time
import uuid
from collections.abc import Mapping
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel, Field
from sqlalchemy import and_, create_engine, delete, func, insert, select, text, update
from sqlalchemy.exc import IntegrityError

from industrial_pulse import __version__
from industrial_pulse.api import security as sec
from industrial_pulse.config import data_dir, project_root
from industrial_pulse.metrics import PREDICTIONS as PRED
from industrial_pulse.registry.bundle import ModelBundle, ReleaseWatcher, current_release
from industrial_pulse.storage import schema as t
from industrial_pulse.streaming.events import TOPICS, PredictionOut, SensorEvent
from industrial_pulse.streaming.processor import StreamProcessor

log = logging.getLogger(__name__)

try:
    from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

    REQS = Counter("ip_http_requests_total", "HTTP requests", ["route", "status"])
    LAT = Histogram("ip_http_latency_seconds", "HTTP latency", ["route"])
except ImportError:  # pragma: no cover
    REQS = LAT = None


class State:
    db = None
    processor: StreamProcessor | None = None
    release_id: str | None = None
    load_error: str | None = None
    watcher: ReleaseWatcher | None = None
    # One prediction at a time per process. The work is CPU-bound Python (GIL), so running many
    # requests at once in the thread pool only adds switching cost: under 20 concurrent clients
    # it doubled the CPU per request. Queued requests wait here instead (see
    # docs/streaming-benchmark.md); the Kafka worker gets the same behaviour from its serial loop.
    compute = threading.Lock()


state = State()


def _settings() -> dict[str, Any]:
    root = project_root()
    return {
        "db_url": os.environ.get(
            "DATABASE_URL", f"sqlite+pysqlite:///{root / 'artifacts' / 'local.db'}"
        ),
        "releases": Path(os.environ.get("RELEASES_DIR", root / "artifacts" / "releases")),
        "api_key": os.environ.get("API_KEY") or None,
        "metrics_token": os.environ.get("METRICS_TOKEN") or None,
        "kafka": os.environ.get("KAFKA_BOOTSTRAP") or None,
    }


def load_release(settings: dict[str, Any]) -> None:
    rid = current_release(settings["releases"])
    if rid is None:
        state.processor, state.load_error = (
            None,
            "no active release (run `industrial-pulse release build`)",
        )
        return
    bundle = ModelBundle.load(settings["releases"] / rid)  # verifies checksums + compatibility
    state.processor = StreamProcessor(state.db, bundle)
    state.release_id, state.load_error = rid, None
    state.watcher = ReleaseWatcher(settings["releases"], rid)


def follow_release() -> None:
    """Pick up a release promoted by Airflow (or the CLI) without restarting the API."""
    if state.watcher is not None and state.processor is not None:
        new = state.watcher.check()
        if new is not None:
            state.processor.bundle = new
            state.release_id = new.release_id
            log.info("API now serving release %s", new.release_id)


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = _settings()
    if s["db_url"].startswith("sqlite"):
        Path(s["db_url"].split("///", 1)[1]).parent.mkdir(parents=True, exist_ok=True)
    state.db = create_engine(s["db_url"], pool_pre_ping=True)
    if s["db_url"].startswith("sqlite"):
        t.metadata.create_all(state.db)  # Postgres uses Alembic migrations instead
    try:
        load_release(s)
    except Exception as exc:  # stay alive; /readyz reports not ready
        state.processor, state.load_error = None, f"release load failed: {exc}"
        log.error(state.load_error)
    yield
    state.db.dispose()


app = FastAPI(title="IndustrialPulse API", version=__version__, lifespan=lifespan)


UI_DOWN = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Not available</title>
<link rel="stylesheet" href="/static/app.css"><main class="error-page">
<h1>The system is not answering right now</h1>
<p>Nothing you did caused this. Wait a minute, then reload the page.</p>
<p>If it stays like this, tell your administrator and give them this code:
<span class="mono">{rid}</span></p></main></html>"""


@app.middleware("http")
async def request_context(request: Request, call_next):
    rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex
    t0 = time.perf_counter()
    follow_release()
    try:
        response = await call_next(request)
    except Exception:
        log.exception("unhandled error request_id=%s", rid)
        if request.url.path.startswith("/ui"):  # a person, not a program: plain words
            response = HTMLResponse(UI_DOWN.format(rid=rid), status_code=500)
        else:
            response = JSONResponse(
                {
                    "error": {
                        "code": "internal_error",
                        "message": "internal error",
                        "request_id": rid,
                    }
                },
                status_code=500,
            )
    response.headers["X-Request-ID"] = rid
    route = request.scope.get("route")
    name = getattr(route, "path", "unmatched")
    if REQS is not None:
        REQS.labels(name, str(response.status_code)).inc()
        LAT.labels(name).observe(time.perf_counter() - t0)
    return response


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    # Do not echo inputs back (they may contain non-finite numbers or large payloads).
    details = [{"loc": list(e.get("loc", ())), "msg": e.get("msg")} for e in exc.errors()]
    return JSONResponse(
        {
            "error": {
                "code": 422,
                "message": "validation failed",
                "details": details,
                "request_id": request.headers.get("X-Request-ID"),
            }
        },
        status_code=422,
    )


@app.exception_handler(HTTPException)
async def http_error(request: Request, exc: HTTPException):
    return JSONResponse(
        {
            "error": {
                "code": exc.status_code,
                "message": exc.detail,
                "request_id": request.headers.get("X-Request-ID"),
            }
        },
        status_code=exc.status_code,
    )


def auth(
    x_api_key: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
) -> sec.Principal:
    """Engineer session (Bearer token) or machine client (X-API-Key).

    Without API_KEY configured, requests with no credentials are treated as a local machine client
    (development mode); a Bearer token, when sent, is always validated.
    """
    if authorization:
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() != "bearer" or not token:
            raise HTTPException(401, "invalid authorization header")
        who = sec.principal_for_token(state.db, token.strip())
        if who is None:
            raise HTTPException(401, "session expired or invalid; please sign in again")
        return who
    key = _settings()["api_key"]
    if key and (x_api_key is None or not hmac.compare_digest(x_api_key, key)):
        raise HTTPException(401, "missing or invalid API key")
    return sec.Principal("machine", "machine", "API client", machine=True)


def person(who: sec.Principal = Depends(auth)) -> sec.Principal:
    """Routes that change state on behalf of a person require a signed-in engineer."""
    if who.machine:
        raise HTTPException(403, "this action requires a signed-in engineer")
    return who


def _check_engine(who: sec.Principal, engine_key: str) -> None:
    if not who.can_see(engine_key):  # same answer as "unknown engine": no information leak
        raise HTTPException(404, f"no history for engine {engine_key}")


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "alive"}


@app.get("/readyz")
def readyz():
    checks: dict[str, Any] = {}
    try:
        with state.db.connect() as c:
            c.execute(text("SELECT 1"))
        checks["database"] = "ok"
    except Exception as exc:
        checks["database"] = f"error: {exc.__class__.__name__}"
    checks["model"] = "ok" if state.processor else (state.load_error or "not loaded")
    kafka = _settings()["kafka"]
    if kafka:
        try:
            from confluent_kafka.admin import AdminClient

            AdminClient({"bootstrap.servers": kafka}).list_topics(timeout=3)
            checks["broker"] = "ok"
        except Exception as exc:
            checks["broker"] = f"error: {exc.__class__.__name__}"
    ready = all(v == "ok" for v in checks.values())
    body = {"ready": ready, "release_id": state.release_id, "checks": checks}
    return JSONResponse(body, status_code=200 if ready else 503)


@app.post("/v1/predict", response_model=PredictionOut, dependencies=[Depends(auth)])
def predict(event: SensorEvent) -> PredictionOut:
    """Synchronous comparison path: same processor and persistence as the Kafka worker."""
    if state.processor is None:
        raise HTTPException(503, state.load_error or "model not loaded")
    with state.compute:
        res = state.processor.process(event.stamped(), path="sync")
    if PRED is not None:
        PRED.labels(res.status, "sync").inc()
    if res.status == "late":
        raise HTTPException(409, res.reason)
    p = res.prediction
    return PredictionOut(
        **{k: p[k] for k in PredictionOut.model_fields if k in p},
        duplicate=res.status == "duplicate",
    )


@app.get("/v1/engines")
def engines(
    who: sec.Principal = Depends(auth),
    subset: str | None = None,
    level: str | None = Query(None, pattern="^(normal|warning|critical)$"),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
):
    latest = (
        select(t.predictions.c.engine_key, func.max(t.predictions.c.cycle).label("cycle"))
        .group_by(t.predictions.c.engine_key)
        .subquery()
    )
    q = (
        select(
            t.engines.c.engine_key,
            t.engines.c.subset,
            t.engines.c.last_cycle,
            t.engines.c.alert_state,
            t.predictions.c.rul_pred,
            t.predictions.c.anomaly_score,
            t.predictions.c.status,
            t.predictions.c.release_id,
        )
        .select_from(t.engines)
        .join(latest, latest.c.engine_key == t.engines.c.engine_key, isouter=True)
        .join(
            t.predictions,
            and_(
                t.predictions.c.engine_key == latest.c.engine_key,
                t.predictions.c.cycle == latest.c.cycle,
            ),
            isouter=True,
        )
        .order_by(t.engines.c.engine_key)
    )
    if subset:
        q = q.where(t.engines.c.subset == subset)
    with state.db.connect() as c:
        rows = [dict(r) for r in c.execute(q).mappings().all()]
    seen, items = set(), []
    for r in rows:  # one row per engine even if both paths predicted the same cycle
        if r["engine_key"] in seen or not who.can_see(r["engine_key"]):
            continue
        seen.add(r["engine_key"])
        r["level"] = (r.pop("alert_state") or {}).get("level", "normal")
        if level is None or r["level"] == level:
            items.append(r)
    return {
        "total": len(items),
        "offset": offset,
        "limit": limit,
        "items": items[offset : offset + limit],
    }


@app.get("/v1/engines/{engine_key:path}/history")
def history(
    engine_key: str,
    who: sec.Principal = Depends(auth),
    cycle_from: int = Query(1, ge=1),
    cycle_to: int | None = Query(None, ge=1),
    max_points: int = Query(500, ge=1, le=2000),
):
    _check_engine(who, engine_key)
    cond = [t.predictions.c.engine_key == engine_key, t.predictions.c.cycle >= cycle_from]
    if cycle_to:
        cond.append(t.predictions.c.cycle <= cycle_to)
    with state.db.connect() as c:
        preds = (
            c.execute(
                select(
                    t.predictions.c.prediction_id,
                    t.predictions.c.cycle,
                    t.predictions.c.status,
                    t.predictions.c.rul_pred,
                    t.predictions.c.anomaly_score,
                    t.predictions.c.release_id,
                    t.predictions.c.path,
                )
                .where(*cond)
                .order_by(t.predictions.c.cycle)
                .limit(max_points)
            )
            .mappings()
            .all()
        )
        readings = (
            c.execute(
                select(
                    t.sensor_readings.c.cycle,
                    t.sensor_readings.c.sensors,
                    t.sensor_readings.c.settings,
                )
                .where(
                    t.sensor_readings.c.engine_key == engine_key,
                    t.sensor_readings.c.cycle >= cycle_from,
                )
                .order_by(t.sensor_readings.c.cycle)
                .limit(max_points)
            )
            .mappings()
            .all()
        )
    if not preds and not readings:
        raise HTTPException(404, f"no history for engine {engine_key}")
    bundle = state.processor.bundle
    return {
        "engine_key": engine_key,
        "predictions": [dict(p) for p in preds],
        "readings": [dict(r) for r in readings],
        "anomaly_threshold": bundle.manifest["anomaly"]["thresholds"]["warning"],
        "score_type": bundle.manifest["anomaly"]["score_type"],
    }


@app.get("/v1/predictions/{prediction_id}/explanation")
def explanation(prediction_id: str, method: str = "auto", who: sec.Principal = Depends(auth)):
    with state.db.connect() as c:
        pred = (
            c.execute(select(t.predictions).where(t.predictions.c.prediction_id == prediction_id))
            .mappings()
            .first()
        )
        if pred is None or not who.can_see(pred["engine_key"]):
            raise HTTPException(404, "prediction not found")
        row = (
            c.execute(
                select(t.explanations).where(
                    t.explanations.c.prediction_id == prediction_id,
                    t.explanations.c.method == method,
                )
            )
            .mappings()
            .first()
        )
    if row is None:  # on-demand request: enqueue and return pending
        try:
            with state.db.begin() as c:
                c.execute(
                    insert(t.explanations).values(
                        prediction_id=prediction_id,
                        method=method,
                        model_version=pred["rul_model_version"],
                        status="pending",
                    )
                )
        except IntegrityError:
            pass
        return JSONResponse({"prediction_id": prediction_id, "status": "pending"}, status_code=202)
    return {
        "prediction_id": prediction_id,
        "status": row["status"],
        "method": method,
        "payload": row["payload"],
    }


@app.get("/v1/alerts")
def list_alerts(
    who: sec.Principal = Depends(auth),
    severity: str | None = None,
    engine_key: str | None = None,
    status: str | None = None,
    cycle_from: int | None = None,
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
):
    q = select(t.alerts).order_by(t.alerts.c.created_at.desc(), t.alerts.c.alert_id)
    if severity:
        q = q.where(t.alerts.c.severity == severity)
    if engine_key:
        q = q.where(t.alerts.c.engine_key == engine_key)
    if status:
        q = q.where(t.alerts.c.status == status)
    if cycle_from:
        q = q.where(t.alerts.c.cycle >= cycle_from)
    with state.db.connect() as c:
        if who.machine or who.role == "admin":
            items = [dict(r) for r in c.execute(q.limit(limit).offset(offset)).mappings().all()]
        else:  # scope by the engineer's engine patterns, then page
            rows = c.execute(q.limit(20000)).mappings().all()
            items = [dict(r) for r in rows if who.can_see(r["engine_key"])][offset : offset + limit]
    return {"offset": offset, "limit": limit, "items": items}


@app.get("/metrics")
def metrics(request: Request, token: str | None = None):
    expected = _settings()["metrics_token"]
    if expected:
        # Prometheus sends the token as a bearer header; ?token= also works for a manual look
        bearer = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
        given = (bearer, token or "")
        if not any(secrets.compare_digest(g.encode(), expected.encode()) for g in given):
            raise HTTPException(403, "metrics token required")
    if REQS is None:
        raise HTTPException(501, "prometheus_client not installed")
    if os.environ.get("PROMETHEUS_MULTIPROC_DIR"):
        # Several uvicorn processes: add up their counters, or each scrape sees only one of them
        from prometheus_client import CollectorRegistry, multiprocess

        registry = CollectorRegistry()
        multiprocess.MultiProcessCollector(registry)
        data = generate_latest(registry)
    else:
        data = generate_latest()
    return PlainTextResponse(data.decode(), media_type=CONTENT_TYPE_LATEST)


def releases_dir() -> Path:
    return _settings()["releases"]


RESET_QUIET_S = 20.0


def queued_readings() -> int:
    """Readings sent to Kafka that the workers have not finished yet (0 without Kafka)."""
    kafka = _settings()["kafka"]
    if not kafka:
        return 0
    from confluent_kafka import Consumer, TopicPartition

    topic = TOPICS["sensor"]
    group = os.environ.get("KAFKA_GROUP", "ip-worker")
    consumer = Consumer(
        {"bootstrap.servers": kafka, "group.id": group, "enable.auto.commit": False}
    )  # never subscribes, so it does not join the workers' group
    try:
        found = consumer.list_topics(topic, timeout=5).topics[topic].partitions
        waiting = 0
        for done in consumer.committed([TopicPartition(topic, p) for p in found], timeout=5):
            low, high = consumer.get_watermark_offsets(done, timeout=5)
            waiting += max(0, high - (done.offset if done.offset >= 0 else low))
        return waiting
    finally:
        consumer.close()


def readings_arriving() -> bool:
    """True while readings are being sent or still wait to be worked through. A replay is "done"
    once it is SENT; the workers may need minutes more."""
    if any(r["status"] == "running" for r in list_replays(limit=10)["items"]):
        return True
    try:
        if queued_readings():
            return True
    except Exception:  # cannot tell, so do not risk erasing under a backlog
        log.warning("could not read the Kafka backlog", exc_info=True)
        return True
    # readings can also arrive over HTTP, without Kafka
    newest = (
        select(t.sensor_readings.c.ingest_time).order_by(t.sensor_readings.c.id.desc()).limit(1)
    )
    with state.db.connect() as c:
        last = c.execute(newest).scalar()
    if last is None:
        return False
    if last.tzinfo is None:  # SQLite drops the zone; the values are stored in UTC
        last = last.replace(tzinfo=UTC)
    return (datetime.now(UTC) - last).total_seconds() < RESET_QUIET_S


STUCK_S = 90.0  # readings queued but nothing stored for this long: the workers are not running


def _age_s(value: datetime | None) -> float:
    if value is None:
        return float("inf")
    if value.tzinfo is None:  # SQLite drops the zone; the values are stored in UTC
        value = value.replace(tzinfo=UTC)
    return (datetime.now(UTC) - value).total_seconds()


def readings_stuck() -> bool:
    """Readings wait in Kafka, but none has been stored for a while: nobody is working on them."""
    try:
        if not queued_readings():
            return False
    except Exception:
        return False  # the broker check on the page already reports this
    with state.db.connect() as c:
        last = c.execute(select(func.max(t.sensor_readings.c.ingest_time))).scalar()
        started = c.execute(select(func.max(t.replay_runs.c.created_at))).scalar()
    return min(_age_s(last), _age_s(started)) > STUCK_S


@app.post("/v1/simulator/reset")
def reset_simulation(who: sec.Principal = Depends(person)):
    """Demo control: erase the played history of the engines this engineer is responsible for, so
    a replay shows them arriving again. Audit records are kept."""
    # erasing now would leave the queued readings to rebuild the history from the middle
    if readings_arriving():
        raise HTTPException(409, "Readings are still arriving. Wait a minute and try again.")
    with state.db.begin() as c:
        mine = [k for k in c.execute(select(t.engines.c.engine_key)).scalars() if who.can_see(k)]
        if mine:
            predictions = select(t.predictions.c.prediction_id).where(
                t.predictions.c.engine_key.in_(mine)
            )
            c.execute(delete(t.explanations).where(t.explanations.c.prediction_id.in_(predictions)))
            # queued messages too: their ids repeat when the same readings are played again
            c.execute(delete(t.outbox).where(t.outbox.c.key.in_(mine)))
            for table in (t.alerts, t.predictions, t.sensor_readings, t.engines):
                c.execute(delete(table).where(table.c.engine_key.in_(mine)))
        sec.audit(c, who.username, "simulator.reset", None, {"engines": len(mine)})
    for key in mine:
        state.processor.cache.drop(key)
    return {"engines": len(mine)}


class ReplayRequest(BaseModel):
    subset: Literal["FD001", "FD002", "FD003", "FD004"] = "FD001"
    partition: Literal["test", "train"] = "test"
    engines: int = Field(10, ge=1, le=1000)
    rate: float | None = Field(None, gt=0, le=100000, description="events/s; None = unthrottled")
    namespace: str | None = Field(
        None, pattern=r"^sim\d{0,4}$", description="replay as new engines"
    )


# A replay is sent from a background thread of this process, so a restart ends it silently.
# While sending it leaves a heartbeat; a "running" replay that stopped beating was interrupted.
REPLAY_SILENT_S = 120.0
REPLAY_INTERRUPTED = "Stopped: the application restarted while it was sending. Start it again."


def _save_replay(replay_id: str, **values: Any) -> None:
    with state.db.begin() as c:
        c.execute(
            update(t.replay_runs).where(t.replay_runs.c.replay_id == replay_id).values(**values)
        )


def _replay_view(row: Mapping[str, Any], now: float) -> dict[str, Any]:
    item = dict(row)
    if item["status"] != "running":
        return item
    beat = item["config"].get("heartbeat")
    if beat is None and (created := item["created_at"]) is not None:
        beat = (created if created.tzinfo else created.replace(tzinfo=UTC)).timestamp()
    if beat is not None and now - beat > REPLAY_SILENT_S:
        item.update(status="failed", note=REPLAY_INTERRUPTED)
    return item


def _run_replay(replay_id: str, req: ReplayRequest, kafka: str) -> None:
    from industrial_pulse.data.prepare import load_processed
    from industrial_pulse.streaming.kafka_io import producer, replay_events, run_replay

    sent = total = 0

    def beat(n: int) -> None:
        nonlocal sent
        sent = n
        try:
            config = {**req.model_dump(), "heartbeat": time.time(), "total": total}
            _save_replay(replay_id, events_sent=n, config=config)
        except Exception:  # progress is only for display; never stop sending for it
            log.warning("could not record progress of %s", replay_id, exc_info=True)

    status, note = "done", None
    try:
        beat(0)
        frame = load_processed(data_dir(), [req.subset], req.partition)
        keys = sorted(frame["engine_key"].unique())[: req.engines]
        total = int(frame["engine_key"].isin(keys).sum())  # readings this flight will send
        beat(0)
        events = replay_events(frame, replay_id, engines=req.engines, key_namespace=req.namespace)
        sent = run_replay(producer(kafka), events, rate=req.rate, progress=beat)
    except Exception as exc:  # recorded for the operator; the API stays up
        status, note = "failed", str(exc)[:500]
    _save_replay(replay_id, status=status, events_sent=sent, note=note)


@app.post("/v1/replays", status_code=202)
def start_replay(
    req: ReplayRequest, background: BackgroundTasks, who: sec.Principal = Depends(auth)
):
    """Start a replay of C-MAPSS trajectories into Kafka (demo control; no labels are sent)."""
    kafka = _settings()["kafka"]
    if not kafka:
        raise HTTPException(503, "KAFKA_BOOTSTRAP is not configured")
    from industrial_pulse.utils.runinfo import new_run_id

    rid = new_run_id("replay")
    with state.db.begin() as c:
        c.execute(
            insert(t.replay_runs).values(
                replay_id=rid, config=req.model_dump(), events_sent=0, status="running"
            )
        )
        sec.audit(c, who.username, "replay.start", rid, req.model_dump())
    background.add_task(_run_replay, rid, req, kafka)
    return {"replay_id": rid, "status": "running"}


@app.get("/v1/replays", dependencies=[Depends(auth)])
def list_replays(limit: int = Query(20, ge=1, le=200)):
    with state.db.connect() as c:
        rows = (
            c.execute(
                select(t.replay_runs).order_by(t.replay_runs.c.created_at.desc()).limit(limit)
            )
            .mappings()
            .all()
        )
    now = time.time()
    return {"items": [_replay_view(r, now) for r in rows]}


# ---------------------------------------------------------------- M12: engineer UI support
class LoginIn(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


@app.post("/v1/auth/login")
def auth_login(body: LoginIn):
    try:
        return sec.login(state.db, body.username, body.password)
    except sec.LoginError as exc:
        raise HTTPException(401, str(exc)) from None


@app.post("/v1/auth/logout", status_code=204)
def auth_logout(authorization: str = Header(...), who: sec.Principal = Depends(person)):
    sec.logout(state.db, authorization.partition(" ")[2].strip(), who.username)


@app.get("/v1/me")
def me(who: sec.Principal = Depends(person)):
    return who.public()


@app.get("/v1/audit")
def my_audit(who: sec.Principal = Depends(person), limit: int = Query(50, ge=1, le=500)):
    """The signed-in engineer's own recent actions (admins see everyone's)."""
    q = select(t.audit_log).order_by(t.audit_log.c.id.desc()).limit(limit)
    if who.role != "admin":
        q = q.where(t.audit_log.c.username == who.username)
    with state.db.connect() as c:
        return {"items": [dict(r) for r in c.execute(q).mappings().all()]}


class AckIn(BaseModel):
    note: str = Field("", max_length=1000)


@app.post("/v1/alerts/{alert_id}/ack")
def ack_alert(alert_id: str, body: AckIn, who: sec.Principal = Depends(person)):
    with state.db.begin() as c:
        row = c.execute(select(t.alerts).where(t.alerts.c.alert_id == alert_id)).mappings().first()
        if row is None or not who.can_see(row["engine_key"]):
            raise HTTPException(404, "alert not found")
        if row["status"] == "acknowledged":
            return {"alert_id": alert_id, "status": "acknowledged", "changed": False}
        c.execute(
            update(t.alerts).where(t.alerts.c.alert_id == alert_id).values(status="acknowledged")
        )
        sec.audit(c, who.username, "alert.ack", alert_id, {"note": body.note})
    return {"alert_id": alert_id, "status": "acknowledged", "changed": True}


@app.get("/v1/model")
def model_summary(who: sec.Principal = Depends(auth)):
    """The live release in plain terms: what it predicts and how good it is on the hold-out
    engines (the same judge as the retraining comparison), else on validation."""
    from industrial_pulse.api import retrain

    if state.watcher is not None:  # just approved? show the new model, not the old one
        state.watcher._next = 0.0
    follow_release()
    if state.processor is None:
        raise HTTPException(503, state.load_error or "model not loaded")
    m = state.processor.bundle.manifest
    holdout = retrain.saved_scores(_settings()["releases"]).get(m["release_id"])
    if holdout is None:
        _score_later(state.processor.bundle)
    hist_path = _settings()["releases"] / "HISTORY.json"
    import json as _json

    history = _json.loads(hist_path.read_text())[-10:] if hist_path.is_file() else []
    return {
        "release_id": m["release_id"],
        "created_at": m.get("created_at"),
        "subsets": m.get("subsets"),
        "rul": {
            k: m["rul"].get(k)
            for k in ("family", "kind", "validation", "output", "input", "window", "n_parameters")
        },
        "anomaly": {
            k: m["anomaly"].get(k) for k in ("family", "label", "thresholds", "validation")
        },
        "alert_policy": m.get("alert_policy"),
        "holdout": holdout,
        "history": history[::-1],
    }


_scoring: set[str] = set()


def _score_later(bundle) -> None:
    """Score a release on the hold-out engines once, in the background (a few seconds)."""
    import threading

    from industrial_pulse.api import retrain

    if bundle.release_id in _scoring:
        return
    _scoring.add(bundle.release_id)

    def run() -> None:
        try:
            retrain.score_release(_settings()["releases"], bundle)
        except Exception:  # display only: the page falls back to the validation number
            log.warning("hold-out score for %s failed", bundle.release_id, exc_info=True)

    threading.Thread(target=run, name="holdout-score", daemon=True).start()


class RetrainIn(BaseModel):
    reason: str = Field(min_length=3, max_length=1000)


@app.post("/v1/retraining", status_code=202)
def request_retraining(body: RetrainIn, who: sec.Principal = Depends(person)):
    """Record the request and hand the work to Airflow (DAG ip_engineer_retraining)."""
    from industrial_pulse.api import retrain
    from industrial_pulse.utils.runinfo import new_run_id

    with state.db.begin() as c:
        busy = c.execute(
            select(t.retrain_requests.c.request_id).where(
                t.retrain_requests.c.status.in_(
                    ["queued", "training", "awaiting_approval", "promoting"]
                )
            )
        ).first()
        if busy:
            raise HTTPException(409, f"request {busy[0]} is still open; finish it first")
        rid = new_run_id("retrain")
        c.execute(
            insert(t.retrain_requests).values(
                request_id=rid, requested_by=who.username, reason=body.reason, status="queued"
            )
        )
        sec.audit(c, who.username, "retrain.request", rid, {"reason": body.reason})
    try:
        run_id = retrain.trigger_dag("ip_engineer_retraining", {"request_id": rid})
    except retrain.AirflowError as exc:
        with state.db.begin() as c:
            c.execute(
                update(t.retrain_requests)
                .where(t.retrain_requests.c.request_id == rid)
                .values(status="failed", note=str(exc))
            )
        raise HTTPException(503, str(exc)) from None
    with state.db.begin() as c:
        c.execute(
            update(t.retrain_requests)
            .where(t.retrain_requests.c.request_id == rid)
            .values(airflow_dag="ip_engineer_retraining", airflow_run_id=run_id)
        )
    return {"request_id": rid, "status": "queued", "airflow_run_id": run_id}


@app.get("/v1/retraining")
def list_retraining(who: sec.Principal = Depends(auth), limit: int = Query(20, ge=1, le=200)):
    from industrial_pulse.api import retrain

    retrain.reconcile(state.db)  # surfaces Airflow runs that died before our task code ran
    q = select(t.retrain_requests).order_by(t.retrain_requests.c.created_at.desc()).limit(limit)
    with state.db.connect() as c:
        return {"items": [dict(r) for r in c.execute(q).mappings().all()]}


class DecisionIn(BaseModel):
    decision: Literal["approve", "reject"]
    note: str = Field("", max_length=1000)


@app.post("/v1/retraining/{request_id}/decision")
def decide_retraining(request_id: str, body: DecisionIn, who: sec.Principal = Depends(person)):
    from industrial_pulse.api import retrain

    req = retrain.get_request(state.db, request_id)
    if req is None:
        raise HTTPException(404, "request not found")
    if req["status"] != "awaiting_approval":
        raise HTTPException(409, f"request is {req['status']}, not awaiting approval")
    if body.decision == "reject":
        with state.db.begin() as c:
            c.execute(
                update(t.retrain_requests)
                .where(t.retrain_requests.c.request_id == request_id)
                .values(status="rejected", decided_by=who.username, note=body.note or None)
            )
            sec.audit(c, who.username, "retrain.reject", request_id, {"note": body.note})
        return {"request_id": request_id, "status": "rejected"}
    with state.db.begin() as c:  # approve: Airflow promotes (canary + rollback)
        c.execute(
            update(t.retrain_requests)
            .where(t.retrain_requests.c.request_id == request_id)
            .values(status="promoting", decided_by=who.username)
        )
        sec.audit(c, who.username, "retrain.approve", request_id, {"note": body.note})
    try:
        run_id = retrain.trigger_dag(
            "ip_engineer_promotion",
            {"request_id": request_id, "approver": who.username, "note": body.note},
        )
    except retrain.AirflowError as exc:
        with state.db.begin() as c:  # back to the engineer: nothing changed
            c.execute(
                update(t.retrain_requests)
                .where(t.retrain_requests.c.request_id == request_id)
                .values(status="awaiting_approval", decided_by=None)
            )
        raise HTTPException(503, str(exc)) from None
    with state.db.begin() as c:
        c.execute(
            update(t.retrain_requests)
            .where(t.retrain_requests.c.request_id == request_id)
            .values(airflow_dag="ip_engineer_promotion", airflow_run_id=run_id)
        )
    return {"request_id": request_id, "status": "promoting", "airflow_run_id": run_id}


# ---------------------------------------------------------------- engineer console (HTML + HTMX)
from fastapi.responses import RedirectResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from industrial_pulse.web import routes as web  # noqa: E402

app.mount("/static", StaticFiles(directory=web.HERE / "static"), name="static")
app.include_router(web.router)


@app.exception_handler(web.NotSignedIn)
async def not_signed_in(request: Request, exc: web.NotSignedIn):
    if request.headers.get("HX-Request"):  # HTMX fragment: send the whole page to the login
        return web.secure_headers(Response(status_code=204, headers={"HX-Redirect": "/ui/login"}))
    return web.secure_headers(RedirectResponse("/ui/login", status_code=303))


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/ui/", status_code=307)

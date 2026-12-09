"""FastAPI service: health, synchronous prediction path, fleet/history/alerts and explanations.

Configuration (environment):
  DATABASE_URL          SQLAlchemy URL (default: sqlite file under ./artifacts)
  RELEASES_DIR          release bundles directory (default: ./artifacts/releases)
  API_KEY               if set, required in the X-API-Key header for /v1/* routes
  METRICS_TOKEN         if set, required as ?token= for /metrics (not public by default)
  KAFKA_BOOTSTRAP       if set, /readyz also checks the broker
"""

from __future__ import annotations

import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field
from sqlalchemy import and_, create_engine, func, insert, select, text, update
from sqlalchemy.exc import IntegrityError

from industrial_pulse.config import data_dir, project_root
from industrial_pulse.registry.bundle import ModelBundle, current_release
from industrial_pulse.storage import schema as t
from industrial_pulse.streaming.events import PredictionOut, SensorEvent
from industrial_pulse.streaming.processor import StreamProcessor

log = logging.getLogger(__name__)

try:
    from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

    REQS = Counter("ip_http_requests_total", "HTTP requests", ["route", "status"])
    LAT = Histogram("ip_http_latency_seconds", "HTTP latency", ["route"])
    PRED = Counter("ip_predictions_total", "Predictions by status", ["status", "path"])
except ImportError:  # pragma: no cover
    REQS = LAT = PRED = None


class State:
    db = None
    processor: StreamProcessor | None = None
    release_id: str | None = None
    load_error: str | None = None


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


app = FastAPI(title="IndustrialPulse API", version="0.1.0", lifespan=lifespan)


@app.middleware("http")
async def request_context(request: Request, call_next):
    rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex
    t0 = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        log.exception("unhandled error request_id=%s", rid)
        response = JSONResponse(
            {"error": {"code": "internal_error", "message": "internal error", "request_id": rid}},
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


def auth(x_api_key: str | None = Header(default=None)) -> None:
    key = _settings()["api_key"]
    if key and x_api_key != key:
        raise HTTPException(401, "missing or invalid API key")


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


@app.get("/v1/engines", dependencies=[Depends(auth)])
def engines(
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
        if r["engine_key"] in seen:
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


@app.get("/v1/engines/{engine_key:path}/history", dependencies=[Depends(auth)])
def history(
    engine_key: str,
    cycle_from: int = Query(1, ge=1),
    cycle_to: int | None = Query(None, ge=1),
    max_points: int = Query(500, ge=1, le=2000),
):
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


@app.get("/v1/predictions/{prediction_id}/explanation", dependencies=[Depends(auth)])
def explanation(prediction_id: str, method: str = "tree_shap"):
    with state.db.connect() as c:
        pred = (
            c.execute(select(t.predictions).where(t.predictions.c.prediction_id == prediction_id))
            .mappings()
            .first()
        )
        if pred is None:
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


@app.get("/v1/alerts", dependencies=[Depends(auth)])
def list_alerts(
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
        items = [dict(r) for r in c.execute(q.limit(limit).offset(offset)).mappings().all()]
    return {"offset": offset, "limit": limit, "items": items}


@app.get("/metrics")
def metrics(token: str | None = None):
    expected = _settings()["metrics_token"]
    if expected and token != expected:
        raise HTTPException(403, "metrics token required")
    if REQS is None:
        raise HTTPException(501, "prometheus_client not installed")
    return PlainTextResponse(generate_latest().decode(), media_type=CONTENT_TYPE_LATEST)


class ReplayRequest(BaseModel):
    subset: Literal["FD001", "FD002", "FD003", "FD004"] = "FD001"
    partition: Literal["test", "train"] = "test"
    engines: int = Field(10, ge=1, le=1000)
    rate: float | None = Field(None, gt=0, le=100000, description="events/s; None = unthrottled")
    namespace: str | None = Field(
        None, pattern=r"^sim\d{0,4}$", description="replay as new engines"
    )


def _run_replay(replay_id: str, req: ReplayRequest, kafka: str) -> None:
    from industrial_pulse.data.prepare import load_processed
    from industrial_pulse.streaming.kafka_io import producer, replay_events, run_replay

    status, n, note = "done", 0, None
    try:
        frame = load_processed(data_dir(), [req.subset], req.partition)
        events = replay_events(frame, replay_id, engines=req.engines, key_namespace=req.namespace)
        n = run_replay(producer(kafka), events, rate=req.rate)
    except Exception as exc:  # recorded for the operator; the API stays up
        status, note = "failed", str(exc)[:500]
    with state.db.begin() as c:
        c.execute(
            update(t.replay_runs)
            .where(t.replay_runs.c.replay_id == replay_id)
            .values(status=status, events_sent=n, note=note)
        )


@app.post("/v1/replays", status_code=202, dependencies=[Depends(auth)])
def start_replay(req: ReplayRequest, background: BackgroundTasks):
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
    return {"items": [dict(r) for r in rows]}

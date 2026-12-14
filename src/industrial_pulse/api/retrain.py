"""Engineer-requested retraining (Task 5 from the UI), executed by Apache Airflow.

The API only records the request and triggers an Airflow DAG run; training and promotion run in
Airflow tasks (`airflow/dags/ip_engineer_retraining.py`, `ip_engineer_promotion.py`), never in
an HTTP handler or the browser:

    UI request -> API row "queued" -> DAG ip_engineer_retraining: build_and_gate
        -> "awaiting_approval" (all gates pass) | "rejected" (a gate failed) | "failed" (error)
    UI approve -> API row "promoting" -> DAG ip_engineer_promotion: promote
        -> "approved" (live; API and stream worker hot-reload it) | "failed" (rolled back)
    UI reject  -> "rejected" (candidate stays inactive)

The candidate is trained with the configured release recipe (`RELEASE_CONFIG`, default
``configs/mlops/release_transformer.yaml``) on the same split, with a new seed, and is never
activated before an explicit approval. Gates compare candidate and champion on the hold-out
engines of that split, which neither model trained on or used to stop training (both stop early on
the validation engines, so those would flatter whichever model they picked); never the official
test: RMSE and per-engine NASA score may not get
worse than the `GateConfig` limits, anomaly recall may not drop more than its limit, the
online/offline parity smoke test must pass, median latency stays within the ratio budget, and
the bundle stays within its size budget. Promotion uses `promote_release` (canary replay,
automatic rollback).
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.engine import Engine

from industrial_pulse.config import data_dir, load_config, project_root
from industrial_pulse.mlops.gates import GateConfig
from industrial_pulse.storage import schema as t

log = logging.getLogger(__name__)


def release_config_path() -> Path:
    default = project_root() / "configs" / "mlops" / "release_transformer.yaml"
    return Path(os.environ.get("RELEASE_CONFIG", default))


def _set(db: Engine, request_id: str, **values: Any) -> None:
    with db.begin() as c:
        c.execute(
            update(t.retrain_requests)
            .where(t.retrain_requests.c.request_id == request_id)
            .values(**values)
        )


def _finite(x: Any) -> float | None:
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return f if f == f and abs(f) != float("inf") else None


def compare(
    champ: dict[str, float],
    cand: dict[str, float],
    smoke: dict[str, Any],
    champ_latency_ms: float,
    size_mb: float,
    train_s: float,
    cfg: GateConfig,
) -> dict[str, Any]:
    """Single-domain release gates. A gate whose inputs are not finite fails."""

    def rel(new: Any, old: Any) -> float | None:
        n, o = _finite(new), _finite(old)
        return None if n is None or o in (None, 0.0) else (n - o) / o  # type: ignore[operator]

    rmse = rel(cand["rmse"], champ["rmse"])
    nasa = rel(cand["nasa_score_per_engine"], champ["nasa_score_per_engine"])
    rc, rp = _finite(cand.get("recall")), _finite(champ.get("recall"))
    recall_drop = None if rc is None or rp is None else rp - rc
    lat = rel(smoke.get("latency_median_ms"), champ_latency_ms)
    lat_ratio = None if lat is None else 1.0 + lat
    rows = [
        (
            "Prediction error (RMSE) not worse",
            rmse,
            f"≤ +{cfg.max_old_degradation:.0%}",
            rmse is not None and rmse <= cfg.max_old_degradation,
        ),
        (
            "NASA risk score not worse",
            nasa,
            f"≤ +{cfg.max_nasa_regression:.0%}",
            nasa is not None and nasa <= cfg.max_nasa_regression,
        ),
        (
            "Early-warning recall kept",
            recall_drop,
            f"drop ≤ {cfg.max_recall_drop:.2f}",
            recall_drop is not None and recall_drop <= cfg.max_recall_drop,
        ),
        (
            "Live and offline predictions match",
            _finite(smoke.get("max_abs_diff")),
            "≤ 1e-5",
            bool(smoke.get("ok")),
        ),
        (
            "Speed within budget",
            lat_ratio,
            f"≤ {cfg.max_latency_ratio:g}× current",
            lat_ratio is not None and lat_ratio <= cfg.max_latency_ratio,
        ),
        (
            "Model size within budget",
            size_mb,
            f"≤ {cfg.max_model_mb:g} MB",
            size_mb <= cfg.max_model_mb,
        ),
        (
            "Training time within budget",
            train_s,
            f"≤ {cfg.max_train_seconds:g} s",
            train_s <= cfg.max_train_seconds,
        ),
    ]
    gates = [{"check": n, "value": v, "limit": lim, "passed": bool(p)} for n, v, lim, p in rows]
    return {
        "passed": all(g["passed"] for g in gates),
        "gates": gates,
        "champion": champ,
        "candidate": cand,
        "smoke_error": smoke.get("error"),
    }


SCORES_FILE = "holdout_scores.json"
_SCORE_KEYS = ("rmse", "mae", "nasa_score_per_engine", "recall", "n", "n_engines")


def _holdout(cfg: dict[str, Any] | None = None):
    """The hold-out engines of the release split and their fixed endpoints (the judge)."""
    from industrial_pulse.data.prepare import load_processed
    from industrial_pulse.data.splits import load_split
    from industrial_pulse.evaluation.endpoints import sample_endpoints
    from industrial_pulse.training.rul_tabular import split_frames

    cfg = cfg or load_config(release_config_path())
    root = data_dir()
    split = load_split(root / cfg["split_file"])
    judge = split_frames(load_processed(root, cfg["subsets"], "train"), split)["holdout"]
    ends = sample_endpoints(judge, per_engine=5, max_rul=200, seed=42)[["engine_key", "cycle"]]
    return judge, ends


def saved_scores(releases_dir: Path) -> dict[str, dict[str, float]]:
    import json

    path = Path(releases_dir) / SCORES_FILE
    try:
        return json.loads(path.read_text()) if path.is_file() else {}
    except (OSError, ValueError):
        return {}


def save_scores(releases_dir: Path, scores: dict[str, dict[str, Any]]) -> None:
    """Remember each release's hold-out score, so the Model page shows the same number as the
    retraining comparison. Written atomically into the shared releases folder."""
    import json

    merged = saved_scores(releases_dir)
    for rid, m in scores.items():
        merged[rid] = {k: _finite(m.get(k)) for k in _SCORE_KEYS if k in m}
    path = Path(releases_dir) / SCORES_FILE
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(merged, indent=1, sort_keys=True))
    tmp.replace(path)


def score_release(releases_dir: Path, bundle) -> dict[str, float]:
    """Hold-out score of one release (a few seconds); saved for next time."""
    from industrial_pulse.mlops.lifecycle import cohort_metrics

    judge, ends = _holdout()
    m, _ = cohort_metrics(bundle, judge, ends)
    save_scores(releases_dir, {bundle.release_id: m})
    return saved_scores(releases_dir)[bundle.release_id]


def _progress(db: Engine, request_id: str, step: int, percent: float, detail: str = "") -> None:
    """What the console's progress bar shows. Kept in `gates` until the results replace it."""
    try:
        value = {"step": step, "percent": round(percent), "detail": detail}
        _set(db, request_id, gates={"progress": value})
    except Exception:  # only for display; never fail a training run for it
        log.warning("could not record progress of %s", request_id, exc_info=True)


def build_and_gate(db: Engine, request_id: str, releases_dir: Path) -> str:
    """Airflow task: train a candidate and gate it. Returns the final status; an error is
    recorded on the request row and re-raised so Airflow marks the task failed."""
    from industrial_pulse.data.prepare import load_processed
    from industrial_pulse.data.splits import load_split
    from industrial_pulse.evaluation.endpoints import sample_endpoints
    from industrial_pulse.mlops.lifecycle import cohort_metrics, release_size_mb, smoke_test
    from industrial_pulse.registry.bundle import ModelBundle, current_release
    from industrial_pulse.registry.release import build_release_from_frames
    from industrial_pulse.training.rul_tabular import split_frames
    from industrial_pulse.utils.runinfo import new_run_id

    try:
        champion_id = current_release(releases_dir)
        if champion_id is None:
            raise RuntimeError("no active release to compare against")
        _set(db, request_id, status="training", champion_release=champion_id)
        _progress(db, request_id, 1, 5)
        cfg = load_config(release_config_path())
        root = data_dir()
        split = load_split(root / cfg["split_file"])
        frames = split_frames(load_processed(root, cfg["subsets"], "train"), split)
        seed = int(cfg.get("seed", 42)) + 1 + int(time.time()) % 1000
        _progress(db, request_id, 2, 10)

        def learning(done: int, most: int) -> None:
            detail = f"round {done} of at most {most}"
            _progress(db, request_id, 2, 10 + 75 * done / most, detail)

        t0 = time.perf_counter()
        cand_dir = build_release_from_frames(
            {**cfg, "seed": seed},
            frames,
            releases_dir,
            split_id=split["split_id"],
            release_id=new_run_id("release"),
            extra_fields={"retrain_request": request_id},
            activate=False,
            progress=learning,
        )
        _progress(db, request_id, 3, 90)
        train_s = time.perf_counter() - t0
        champ = ModelBundle.load(releases_dir / champion_id)
        cand = ModelBundle.load(cand_dir)
        judge = frames["holdout"]  # untouched by both models; see the module docstring
        ends = sample_endpoints(judge, per_engine=5, max_rul=200, seed=42)[["engine_key", "cycle"]]
        m_champ, _ = cohort_metrics(champ, judge, ends)
        m_cand, _ = cohort_metrics(cand, judge, ends)
        try:
            save_scores(releases_dir, {champion_id: m_champ, cand.release_id: m_cand})
        except OSError:  # display only; never fail a training run for it
            log.warning("could not save hold-out scores", exc_info=True)
        champ_smoke = smoke_test(champ, judge)
        cand_smoke = smoke_test(cand, judge)
        result = compare(
            m_champ,
            m_cand,
            cand_smoke,
            champ_smoke.get("latency_median_ms", float("nan")),
            release_size_mb(cand_dir),
            train_s,
            GateConfig(),
        )
        status = "awaiting_approval" if result["passed"] else "rejected"
        _set(
            db,
            request_id,
            status=status,
            candidate_release=cand.release_id,
            gates=_jsonable(result),
            note=None if result["passed"] else "automatic gates failed; current model kept",
        )
        return status
    except Exception as exc:  # recorded for the engineer; the champion stays live
        log.exception("retraining request %s failed", request_id)
        _set(db, request_id, status="failed", note=f"{type(exc).__name__}: {exc}"[:500])
        raise


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, float):
        return _finite(obj)
    if hasattr(obj, "item"):
        return _jsonable(obj.item())
    return obj


def get_request(db: Engine, request_id: str) -> dict[str, Any] | None:
    with db.connect() as c:
        row = (
            c.execute(
                select(t.retrain_requests).where(t.retrain_requests.c.request_id == request_id)
            )
            .mappings()
            .first()
        )
    return dict(row) if row else None


def promote(db: Engine, request_id: str, releases_dir: Path, approver: str, note: str) -> str:
    """Airflow task: canary-checked atomic promotion with automatic rollback."""
    from industrial_pulse.data.prepare import load_processed
    from industrial_pulse.data.splits import load_split
    from industrial_pulse.mlops.lifecycle import promote_release
    from industrial_pulse.training.rul_tabular import split_frames

    req = get_request(db, request_id)
    if req is None or req["status"] != "promoting":
        raise RuntimeError(f"request {request_id} is not waiting for promotion")
    try:
        cfg = load_config(release_config_path())
        root = data_dir()
        split = load_split(root / cfg["split_file"])
        canary = split_frames(load_processed(root, cfg["subsets"], "train"), split)["validation"]
        out = promote_release(
            releases_dir,
            req["candidate_release"],
            canary,
            detail={"request_id": request_id, "approved_by": approver, "note": note},
        )
    except Exception as exc:
        _set(db, request_id, status="failed", note=f"{type(exc).__name__}: {exc}"[:500])
        raise
    status = "approved" if out["promoted"] else "failed"
    _set(
        db,
        request_id,
        status=status,
        note=note or None if out["promoted"] else f"promotion rolled back: {out.get('error')}",
        gates={**(req["gates"] or {}), "promotion": _jsonable(out)},
    )
    return status


# ---------------------------------------------------------------- Airflow REST client
class AirflowError(RuntimeError):
    pass


def _airflow_call(method: str, path: str, timeout: float = 15.0, **kwargs: Any) -> Any:
    """One authenticated call to the Airflow 3 REST API (JWT from /auth/token).

    Configured by AIRFLOW_URL, AIRFLOW_USER and AIRFLOW_PASSWORD; the password is never logged.
    """
    import httpx

    url = os.environ.get("AIRFLOW_URL")
    user, pwd = os.environ.get("AIRFLOW_USER"), os.environ.get("AIRFLOW_PASSWORD")
    if not (url and user and pwd):
        raise AirflowError(
            "Airflow is not configured (AIRFLOW_URL / AIRFLOW_USER / AIRFLOW_PASSWORD)"
        )
    try:
        with httpx.Client(base_url=url.rstrip("/"), timeout=timeout) as client:
            tok = client.post("/auth/token", json={"username": user, "password": pwd})
            tok.raise_for_status()
            headers = {"Authorization": f"Bearer {tok.json()['access_token']}"}
            resp = client.request(method, path, headers=headers, **kwargs)
            resp.raise_for_status()
            return resp.json()
    except httpx.HTTPStatusError as exc:
        raise AirflowError(f"Airflow refused the call: HTTP {exc.response.status_code}") from None
    except httpx.HTTPError as exc:
        raise AirflowError(f"Airflow unreachable: {type(exc).__name__}") from None


_available: tuple[float, bool] = (0.0, False)


def airflow_available(max_age: float = 20.0) -> bool:
    """Can the retraining service be reached right now? Asked at most every `max_age` seconds."""
    global _available
    import time

    checked, ok = _available
    if time.monotonic() - checked < max_age:
        return ok
    try:
        _airflow_call("GET", "/api/v2/version", timeout=3.0)
        ok = True
    except AirflowError:
        ok = False
    _available = (time.monotonic(), ok)
    return ok


def trigger_dag(dag_id: str, conf: dict[str, Any], timeout: float = 15.0) -> str:
    """Start a DAG run through the Airflow REST API. Returns the run id."""
    body = {"logical_date": None, "conf": conf}
    run = _airflow_call("POST", f"/api/v2/dags/{dag_id}/dagRuns", timeout, json=body)
    return str(run["dag_run_id"])


def dag_run_state(dag_id: str, run_id: str, timeout: float = 5.0) -> str:
    """queued | running | success | failed (Airflow's DagRunState)."""
    run = _airflow_call("GET", f"/api/v2/dags/{dag_id}/dagRuns/{run_id}", timeout)
    return str(run["state"])


_OPEN = ("queued", "training", "promoting")
_last_reconcile = 0.0


def reconcile(db: Engine, min_interval_s: float = 15.0) -> int:
    """Mark open requests failed when their Airflow run died before our task code could.

    A task that fails inside `build_and_gate` / `promote` records `failed` itself; this covers
    the rest (worker lost, task never started, timeout kill), so the console never waits forever.
    Rate-limited; Airflow being unreachable leaves rows untouched. Returns rows changed.
    """
    global _last_reconcile
    if time.monotonic() - _last_reconcile < min_interval_s:
        return 0
    _last_reconcile = time.monotonic()
    rr = t.retrain_requests
    with db.connect() as c:
        rows = c.execute(
            select(rr.c.request_id, rr.c.status, rr.c.airflow_dag, rr.c.airflow_run_id).where(
                rr.c.status.in_(_OPEN), rr.c.airflow_run_id.is_not(None)
            )
        ).all()
    changed = 0
    for rid, status, dag_id, run_id in rows:
        try:
            if dag_run_state(dag_id, run_id) != "failed":
                continue
        except AirflowError:
            return changed  # Airflow down: try again later, change nothing
        what = "promotion" if status == "promoting" else "training"
        with db.begin() as c:  # only if our task code has not already moved it on
            changed += c.execute(
                update(rr)
                .where(rr.c.request_id == rid, rr.c.status == status)
                .values(
                    status="failed",
                    note=f"Airflow {what} run {run_id} failed; the live model is unchanged. "
                    "See the task log in Airflow.",
                )
            ).rowcount
    return changed

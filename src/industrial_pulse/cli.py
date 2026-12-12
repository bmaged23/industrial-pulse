"""Command-line interface: `industrial-pulse <group> <command>`."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import typer

from industrial_pulse.config import data_dir, load_config, project_root

app = typer.Typer(no_args_is_help=True, help="IndustrialPulse predictive maintenance CLI")
data_app = typer.Typer(no_args_is_help=True, help="Data acquisition and preparation")
train_app = typer.Typer(no_args_is_help=True, help="Model training")
evaluate_app = typer.Typer(no_args_is_help=True, help="Model evaluation")
experiment_app = typer.Typer(no_args_is_help=True, help="Experiments (anomaly, retraining)")
app.add_typer(data_app, name="data")
app.add_typer(train_app, name="train")
app.add_typer(evaluate_app, name="evaluate")
app.add_typer(experiment_app, name="experiment")
mlops_app = typer.Typer(no_args_is_help=True, help="Monitoring and retraining operations")
app.add_typer(mlops_app, name="mlops")
release_app = typer.Typer(no_args_is_help=True, help="Model release bundles")
stream_app = typer.Typer(no_args_is_help=True, help="Streaming services (Kafka, DB, workers)")
app.add_typer(release_app, name="release")
app.add_typer(stream_app, name="stream")


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


@app.callback()
def main(verbose: bool = typer.Option(False, "--verbose", "-v")) -> None:
    _setup_logging(verbose)


@data_app.command("fetch")
def data_fetch(
    subset: str = typer.Option("all", help="Kept for interface parity; the archive holds all four"),
    archive: Path | None = typer.Option(None, help="Use a manually downloaded CMAPSSData.zip"),
    data_root: Path = typer.Option(None, help="Data directory (default: ./data)"),
) -> None:
    """Download (or accept) and verify the C-MAPSS archive, then extract it."""
    from industrial_pulse.data.acquire import fetch

    root = data_root or data_dir()
    manifest = fetch(root / "raw", root / "manifest.json", archive=archive)
    typer.echo(json.dumps({k: manifest[k] for k in ("md5", "sha256", "bytes", "source_url")}))


@data_app.command("prepare")
def data_prepare(
    config: Path = typer.Option(..., exists=True, dir_okay=False),
    data_root: Path = typer.Option(None),
) -> None:
    """Parse/validate subsets, write processed Parquet and engine-level split manifests."""
    from industrial_pulse.data.prepare import prepare

    summary = prepare(load_config(config), data_root or data_dir())
    typer.echo(json.dumps({k: summary[k] for k in ("subsets", "split_id", "split_counts")}))


@train_app.command("rul")
def train_rul_cmd(
    config: Path = typer.Option(..., exists=True, dir_okay=False),
    output_dir: Path = typer.Option(None, help="Default: results/rul"),
    data_root: Path = typer.Option(None),
    seed: int | None = typer.Option(None, help="Override the seed list with one seed"),
    device: str | None = typer.Option(
        None, help="cpu | cuda (sequence models only); default: config value, else cpu"
    ),
    dry_run: bool = typer.Option(False, "--dry-run"),
) -> None:
    """Train RUL models (tabular or sequence) defined by a config."""
    cfg = load_config(config)
    if seed is not None:
        cfg["seeds"] = [seed]
    out = output_dir or project_root() / "results" / "rul"
    root = data_root or data_dir()
    if cfg.get("kind", "tabular") == "sequence":
        from industrial_pulse.training.rul_sequence import train_sequence

        if device is not None:
            cfg["device"] = device
        run_dir = train_sequence(cfg, root, out, dry_run=dry_run)
    else:
        from industrial_pulse.training.rul_tabular import train_rul

        run_dir = train_rul(cfg, root, out, dry_run=dry_run)
    typer.echo(str(run_dir))


@evaluate_app.command("rul")
def evaluate_rul_cmd(
    run_dir: Path = typer.Option(..., exists=True, file_okay=False),
    split: str = typer.Option("validation", help="validation | test"),
    data_root: Path = typer.Option(None),
) -> None:
    """Show validation metrics, or score a frozen run on the official test endpoints."""
    import pandas as pd

    if split == "validation":
        typer.echo(pd.read_csv(run_dir / "metrics_validation_summary.csv").to_string(index=False))
    elif split == "test":
        meta = json.loads((run_dir / "run.json").read_text())
        if meta["config"].get("kind", "tabular") == "sequence":
            from industrial_pulse.training.rul_sequence import evaluate_sequence_test as ev
        else:
            from industrial_pulse.training.rul_tabular import evaluate_test as ev
        out = ev(run_dir, data_root or data_dir())
        typer.echo(out.round(3).to_string(index=False))
    else:
        raise typer.BadParameter("split must be validation or test")


@experiment_app.command("anomaly")
def experiment_anomaly(
    config: Path = typer.Option(..., exists=True, dir_okay=False),
    output_dir: Path = typer.Option(None, help="Default: results/anomaly"),
    data_root: Path = typer.Option(None),
    seed: int | None = typer.Option(None, help="Override the seed list with one seed"),
    dry_run: bool = typer.Option(False, "--dry-run"),
) -> None:
    """Task 2: novelty baselines and the K-Means pseudo-label A/B/C/D study."""
    from industrial_pulse.training.anomaly_experiment import run_anomaly_experiment

    cfg = load_config(config)
    if seed is not None:
        cfg["seeds"] = [seed]
    out = output_dir or project_root() / "results" / "anomaly"
    typer.echo(str(run_anomaly_experiment(cfg, data_root or data_dir(), out, dry_run=dry_run)))


@experiment_app.command("retraining")
def experiment_retraining(
    config: Path = typer.Option(..., exists=True, dir_okay=False),
    output_dir: Path = typer.Option(None, help="Default: results/retraining"),
    data_root: Path = typer.Option(None),
    seed: int | None = typer.Option(None, help="Override the seed list with one seed"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate the config and the streams"),
) -> None:
    """Task 5: static vs periodic vs drift-triggered full retraining on identical streams."""
    cfg = load_config(config)
    if seed is not None:
        cfg["seeds"] = [seed]
    root = data_root or data_dir()
    if dry_run:
        from industrial_pulse.data.splits import load_split
        from industrial_pulse.mlops.simulation import build_stream

        split = load_split(root / cfg["split_file"])
        for kind in cfg["streams"]:
            for sd in cfg["seeds"]:
                st = build_stream(kind, split, cfg["stream"], int(sd))
                typer.echo(
                    f"dry run ok: {kind} seed {sd}: {len(st.initial)} initial engines, "
                    f"{len(st.batches)} batches, onset={st.onset}"
                )
        return
    from industrial_pulse.mlops.experiment import run_retraining

    out = output_dir or project_root() / "results" / "retraining"
    typer.echo(str(run_retraining(cfg, root, out)))


@app.command("explain")
def explain_cmd(
    config: Path = typer.Option(..., exists=True, dir_okay=False),
    rul_run: Path = typer.Option(
        ..., exists=True, file_okay=False, help="Frozen Task 1 tabular run"
    ),
    seq_run: Path = typer.Option(None, exists=True, file_okay=False, help="Task 1 sequence run"),
    output_dir: Path = typer.Option(None, help="Default: results/explanations"),
    data_root: Path = typer.Option(None),
) -> None:
    """Task 3: SHAP/permutation/PDP/ICE/LIME/IG/occlusion and the sensor-selection study."""
    from industrial_pulse.xai.experiment import run_xai

    out = output_dir or project_root() / "results" / "xai"
    typer.echo(str(run_xai(load_config(config), data_root or data_dir(), out, rul_run, seq_run)))


def _releases_dir() -> Path:
    import os

    return Path(os.environ.get("RELEASES_DIR", project_root() / "artifacts" / "releases"))


def _db():
    import os

    from sqlalchemy import create_engine

    url = os.environ.get("DATABASE_URL")
    if not url:
        raise typer.BadParameter("DATABASE_URL is not set")
    return create_engine(url, pool_pre_ping=True)


@release_app.command("build")
def release_build(
    config: Path = typer.Option(..., exists=True, dir_okay=False),
    data_root: Path = typer.Option(None),
    releases_dir: Path = typer.Option(None),
    if_missing: bool = typer.Option(False, help="Do nothing if an active release exists"),
) -> None:
    """Build (and activate) a checksum-verified release bundle."""
    from industrial_pulse.registry.bundle import current_release
    from industrial_pulse.registry.release import build_release

    rdir = releases_dir or _releases_dir()
    if if_missing and current_release(rdir):
        typer.echo(f"active release exists: {current_release(rdir)}")
        return
    typer.echo(str(build_release(load_config(config), data_root or data_dir(), rdir)))


@release_app.command("rollback")
def release_rollback(
    reason: str = typer.Option(...), releases_dir: Path = typer.Option(None)
) -> None:
    from industrial_pulse.registry.bundle import rollback

    typer.echo(rollback(releases_dir or _releases_dir(), reason))


@stream_app.command("init")
def stream_init(partitions: int = 6) -> None:
    """Create Kafka topics (idempotent). Database schema is created by Alembic."""
    import os

    from industrial_pulse.streaming.kafka_io import ensure_topics

    ensure_topics(os.environ["KAFKA_BOOTSTRAP"], partitions)


@stream_app.command("replay")
def stream_replay(
    subset: str = typer.Option("FD001"),
    partition: str = typer.Option("test", help="Which official partition to replay"),
    engines: int = typer.Option(10, help="Number of engines"),
    rate: float = typer.Option(0.0, help="Events per second (0 = unthrottled)"),
    replay_id: str = typer.Option(None),
    namespace: str = typer.Option(None, help="Rewrite keys to FD00x/<namespace>/NNN, e.g. sim"),
    data_root: Path = typer.Option(None),
) -> None:
    """Replay trajectories in ascending cycle order, engines interleaved. No labels are sent."""
    import os

    from industrial_pulse.data.prepare import load_processed
    from industrial_pulse.streaming.kafka_io import producer, replay_events, run_replay
    from industrial_pulse.utils.runinfo import new_run_id

    frame = load_processed(data_root or data_dir(), [subset], partition)
    rid = replay_id or new_run_id("replay")
    events = replay_events(frame, rid, engines=engines, key_namespace=namespace)
    n = run_replay(producer(os.environ["KAFKA_BOOTSTRAP"]), events, rate=rate or None)
    typer.echo(json.dumps({"replay_id": rid, "events_sent": n}))


@stream_app.command("worker")
def stream_worker(
    group: str = typer.Option("ip-worker"),
    max_messages: int = typer.Option(None),
    idle_timeout: float = typer.Option(None),
    metrics_port: int = typer.Option(9100, help="Prometheus port (0 = off)"),
) -> None:
    """Kafka consumer: stateful inference, durable writes, then offset commit."""
    import os

    from industrial_pulse.registry.bundle import ModelBundle, ReleaseWatcher, current_release
    from industrial_pulse.streaming.events import TOPICS
    from industrial_pulse.streaming.kafka_io import consumer, producer, run_worker
    from industrial_pulse.streaming.processor import StreamProcessor

    rdir = _releases_dir()
    rid = current_release(rdir)
    if not rid:
        raise typer.BadParameter("no active release")
    cache = None
    if os.environ.get("REDIS_URL"):
        from industrial_pulse.streaming.processor import RedisHistoryCache

        cache = RedisHistoryCache(os.environ["REDIS_URL"])
    if metrics_port:
        from prometheus_client import start_http_server

        start_http_server(metrics_port)
    proc = StreamProcessor(_db(), ModelBundle.load(rdir / rid), cache=cache)
    boot = os.environ["KAFKA_BOOTSTRAP"]
    stats = run_worker(
        proc,
        consumer(boot, group, [TOPICS["sensor"]]),
        producer(boot),
        max_messages=max_messages,
        idle_timeout=idle_timeout,
        watcher=ReleaseWatcher(rdir, rid),
    )
    typer.echo(json.dumps(stats))


@stream_app.command("outbox")
def stream_outbox(interval: float = 1.0, once: bool = False) -> None:
    """Publish outbox rows to Kafka (at-least-once)."""
    import os
    import time

    from industrial_pulse.streaming.kafka_io import producer, publish_outbox

    db, prod = _db(), producer(os.environ["KAFKA_BOOTSTRAP"])
    while True:
        n = publish_outbox(db, prod)
        if once:
            typer.echo(json.dumps({"published": n}))
            return
        if n == 0:
            time.sleep(interval)


@stream_app.command("explain-worker")
def stream_explain_worker(interval: float = 2.0, once: bool = False) -> None:
    """Compute pending explanations asynchronously."""
    import time

    from industrial_pulse.xai.service import Explainer, process_pending

    db, ex = _db(), Explainer(_releases_dir())
    while True:
        n = process_pending(db, ex)
        if once:
            typer.echo(json.dumps({"explained": n}))
            return
        if n == 0:
            time.sleep(interval)


if __name__ == "__main__":
    app()


# ----------------------------------------------------------------------------- mlops
def _mlops_base(base_dir: Path | None) -> Path:
    import os

    return base_dir or Path(os.environ.get("IP_MLOPS_DIR", project_root() / "artifacts" / "mlops"))


@mlops_app.command("init")
def mlops_init(
    config: Path = typer.Option(..., exists=True, dir_okay=False),
    base_dir: Path = typer.Option(None, help="Default: $IP_MLOPS_DIR or artifacts/mlops"),
    kind: str = typer.Option("shifted", help="shifted | control"),
    seed: int = typer.Option(42),
    data_root: Path = typer.Option(None),
) -> None:
    """Create the arrival scenario and train the initial champion (explicit baseline)."""
    from industrial_pulse.mlops.service import init_scenario

    out = init_scenario(
        load_config(config), data_root or data_dir(), _mlops_base(base_dir), kind, seed
    )
    typer.echo(json.dumps(out))


@mlops_app.command("monitor-step")
def mlops_monitor_step(
    config: Path = typer.Option(..., exists=True, dir_okay=False),
    base_dir: Path = typer.Option(None),
    data_root: Path = typer.Option(None),
) -> None:
    """Process the next arrival batch (drift, matured performance, eligibility)."""
    from industrial_pulse.mlops.service import monitor_step

    rec = monitor_step(load_config(config), data_root or data_dir(), _mlops_base(base_dir))
    typer.echo(json.dumps(rec, default=float))


@mlops_app.command("retrain")
def mlops_retrain(
    config: Path = typer.Option(..., exists=True, dir_okay=False),
    reason: str = typer.Option("manual", help="drift | performance | periodic | manual"),
    base_dir: Path = typer.Option(None),
    data_root: Path = typer.Option(None),
) -> None:
    """Run the full retraining pipeline once (the Airflow DAG runs the same steps)."""
    from industrial_pulse.mlops.service import retrain_once

    res = retrain_once(load_config(config), data_root or data_dir(), _mlops_base(base_dir), reason)
    typer.echo(json.dumps(res))


@mlops_app.command("step")
def mlops_step(
    config: Path = typer.Option(..., exists=True, dir_okay=False),
    step: str = typer.Option(
        ..., help="acquire_lock|snapshot|validate|version_data|train|gate|..."
    ),
    run_id: str = typer.Option(None),
    reason: str = typer.Option("manual"),
    base_dir: Path = typer.Option(None),
    data_root: Path = typer.Option(None),
) -> None:
    """Run ONE retraining pipeline step (what a DAG task does)."""
    from industrial_pulse.mlops.service import run_step

    res = run_step(
        load_config(config), data_root or data_dir(), _mlops_base(base_dir), step, run_id, reason
    )
    typer.echo(json.dumps({k: v for k, v in res.items() if k != "pool"}, default=str))


# ---------------------------------------------------------------- M12: engineer accounts
users_app = typer.Typer(no_args_is_help=True, help="Engineer accounts for the UI (admin only)")
app.add_typer(users_app, name="users")


@users_app.command("add")
def users_add(
    username: str = typer.Option(..., help="login name"),
    name: str = typer.Option(..., help="display name"),
    engines: list[str] = typer.Option(
        [], "--engine", help="engine-key pattern this engineer is responsible for, e.g. FD001/*"
    ),
    role: str = typer.Option("engineer", help="engineer | admin"),
    password: str = typer.Option(
        ..., prompt=True, hide_input=True, confirmation_prompt=True, help="at least 10 characters"
    ),
) -> None:
    """Create an account. The password is prompted (hidden) and stored only as a scrypt hash."""
    from industrial_pulse.api.security import create_user

    create_user(_db(), username, password, name, engines, role)
    typer.echo(f"created {role} {username!r} for engines {engines or ['*']}")


@users_app.command("set-password")
def users_set_password(
    username: str = typer.Option(...),
    password: str = typer.Option(..., prompt=True, hide_input=True, confirmation_prompt=True),
) -> None:
    """Reset a password; signs the user out everywhere."""
    from industrial_pulse.api.security import set_password

    set_password(_db(), username, password)
    typer.echo(f"password reset for {username!r}")


@users_app.command("list")
def users_list() -> None:
    from sqlalchemy import select

    from industrial_pulse.storage import schema as t

    with _db().connect() as c:
        for r in c.execute(
            select(t.users.c.username, t.users.c.role, t.users.c.engines, t.users.c.active)
        ):
            typer.echo(f"{r.username:20s} {r.role:9s} active={r.active} engines={r.engines}")

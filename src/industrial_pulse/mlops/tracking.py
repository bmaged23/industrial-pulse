"""MLflow tracking and registry wrapper (optional; the lifecycle code works without it).

Every trained candidate becomes one MLflow run (parameters, gate values, decision, tags with
git SHA and split ID) and one registered model VERSION in the lineage of its deployment
(`industrial-pulse-<stream>-s<seed>-<policy>`). A version's artifact is the complete release
directory (paired RUL + anomaly models, thresholds, background, manifest) for promoted releases
and the manifest for rejected ones, so a version can never mix mismatched members. Aliases
`candidate` and `champion` are mutable pointers: `candidate` follows the newest version,
`champion` moves only on a successful promotion and returns to the previous version on a
rollback. Serving loads an immutable version and logs it.
"""

from __future__ import annotations

import contextlib
import json
import math
from pathlib import Path
from typing import Any

from industrial_pulse.utils.runinfo import git_sha

MODEL_PREFIX = "industrial-pulse"


def _clean(value: Any) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


class Tracker:
    """Thin wrapper; `Tracker(None, ...)` is a disabled no-op instance."""

    def __init__(
        self,
        tracking_uri: str | None,
        experiment: str,
        extra_tags: dict | None = None,
        artifact_root: Path | None = None,
    ):
        self.enabled = tracking_uri is not None
        self.tags = {"git_sha": git_sha(), **(extra_tags or {})}
        self.run_ids: list[dict[str, Any]] = []
        self._champion: dict[str, str] = {}  # registered model -> version holding `champion`
        if not self.enabled:
            return
        import mlflow
        from mlflow import MlflowClient

        self.mlflow = mlflow
        mlflow.set_tracking_uri(tracking_uri)
        self.client = MlflowClient()
        if self.client.get_experiment_by_name(experiment) is None:
            location = Path(artifact_root).resolve().as_uri() if artifact_root else None
            mlflow.create_experiment(experiment, artifact_location=location)
        mlflow.set_experiment(experiment)

    @staticmethod
    def model_name(stream: str, seed: int, policy: str) -> str:
        return f"{MODEL_PREFIX}-{stream}-s{seed}-{policy}"

    def log_candidate(self, rec: dict[str, Any], release_dir: Path, outcome: str) -> None:
        if not self.enabled:
            return
        promoted = outcome == "promoted"
        mlflow = self.mlflow
        name = f"{rec['stream']}-s{rec['seed']}-{rec['candidate']}"
        with mlflow.start_run(run_name=name) as run:
            mlflow.set_tags(
                {
                    **self.tags,
                    "stream": rec["stream"],
                    "policy": rec["policy"],
                    "outcome": rec["outcome"],
                    "trigger_reason": rec["trigger_reason"],
                    "champion_before": rec["champion"],
                }
            )
            mlflow.log_params(
                {
                    "seed": rec["seed"],
                    "batch": rec["batch"],
                    "n_train_engines": rec["n_train_engines"],
                    "n_new_engines": rec["n_new_engines"],
                    "n_train_rows": rec["n_train_rows"],
                }
            )
            metrics = {
                k: v
                for k, v in ((k, _clean(v)) for k, v in rec.items())
                if v is not None
                and isinstance(rec[k], (int, float))
                and not isinstance(rec[k], bool)
                and k not in {"seed", "batch"}
            }
            mlflow.log_metrics(metrics)
            mlflow.log_dict(
                {
                    k: (None if _clean(v) is None and isinstance(v, float) else v)
                    for k, v in rec.items()
                },
                "decision.json",
            )
            artifact_path = "release"
            if promoted:  # keep the registry small: full bundles only for promoted releases
                mlflow.log_artifacts(str(release_dir), artifact_path=artifact_path)
            else:
                mlflow.log_artifact(str(Path(release_dir) / "manifest.json"), artifact_path)
            self.run_ids.append({"candidate": rec["candidate"], "run_id": run.info.run_id})
            name = self.model_name(rec["stream"], rec["seed"], rec["policy"])
            self._register(name, run.info.run_id, rec["candidate"], artifact_path, outcome=outcome)

    def log_initial(
        self, stream: str, seed: int, release_dir: Path, validation: dict, policies: list[str]
    ) -> None:
        if not self.enabled:
            return
        mlflow = self.mlflow
        with mlflow.start_run(run_name=f"{stream}-s{seed}-initial") as run:
            mlflow.set_tags({**self.tags, "stream": stream, "role": "initial_champion"})
            mlflow.log_params({"seed": seed})
            mlflow.log_metrics(
                {k: v for k, v in ((k, _clean(v)) for k, v in validation.items()) if v is not None}
            )
            mlflow.log_artifacts(str(release_dir), artifact_path="release")
            self.run_ids.append({"candidate": release_dir.name, "run_id": run.info.run_id})
            for pol in policies:  # every policy starts from the same immutable initial release
                name = self.model_name(stream, seed, pol)
                self._register(
                    name, run.info.run_id, release_dir.name, "release", outcome="initial"
                )

    def _register(
        self, name: str, run_id: str, release_id: str, artifact_path: str, outcome: str
    ) -> None:
        client = self.client
        with contextlib.suppress(Exception):  # already registered
            client.create_registered_model(name)
        version = client.create_model_version(
            name,
            source=f"runs:/{run_id}/{artifact_path}",
            run_id=run_id,
            tags={"release_id": release_id, "outcome": outcome},
        )
        if outcome != "initial":
            client.set_registered_model_alias(name, "candidate", version.version)
        if outcome in {"initial", "promoted"}:
            client.set_registered_model_alias(name, "champion", version.version)
            self._champion[name] = version.version
        elif outcome == "rolled_back" and name in self._champion:  # pointer returns to previous
            client.set_registered_model_alias(name, "champion", self._champion[name])

    def mark_promoted(self, stream: str, seed: int, policy: str, release_id: str) -> None:
        """Move `champion` to the registered version of an already-registered release."""
        if not self.enabled:
            return
        name = self.model_name(stream, seed, policy)
        for v in self.client.search_model_versions(f"name='{name}'"):
            if v.tags.get("release_id") == release_id:
                self.client.set_registered_model_alias(name, "champion", v.version)
                self._champion[name] = str(v.version)
                return
        raise KeyError(f"{release_id} is not registered in {name}")

    def export_registry(self, path: Path) -> dict[str, Any]:
        """Dump models, versions and aliases (audit evidence; the DB itself is not committed)."""
        if not self.enabled:
            return {}
        models = []
        for rm in self.client.search_registered_models():
            if not rm.name.startswith(MODEL_PREFIX):
                continue
            versions = self.client.search_model_versions(f"name='{rm.name}'")
            models.append(
                {
                    "name": rm.name,
                    "aliases": {
                        alias: str(version)  # MLflow returns ints or strings by version
                        for alias, version in self.client.get_registered_model(
                            rm.name
                        ).aliases.items()
                    },
                    "versions": sorted(
                        (
                            {
                                "version": v.version,
                                "run_id": v.run_id,
                                "release_id": v.tags.get("release_id"),
                                "outcome": v.tags.get("outcome"),
                                "source": v.source,
                            }
                            for v in versions
                        ),
                        key=lambda v: int(v["version"]),
                    ),
                }
            )
        data = {"models": sorted(models, key=lambda m: m["name"]), "runs": self.run_ids}
        Path(path).write_text(json.dumps(data, indent=2))
        return data

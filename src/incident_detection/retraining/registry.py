"""Detector versions in the MLflow model registry.

Every candidate model is registered as a new version with its evaluation metrics. The
version that serves traffic carries the ``production`` alias; the service resolves that
alias at start-up, so promoting a model is a registry change, not a configuration edit.

Example:
    python -m incident_detection.retraining.registry register --weights best.pt --promote
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from incident_detection.experiments import setup_mlflow

MODEL_NAME = "traffic-vehicle-detector"
PRODUCTION = "production"
EXPERIMENT = "model-registry"


@dataclass(frozen=True)
class ModelVersion:
    name: str
    version: str
    weights: Path
    metrics: dict[str, float]

    @property
    def label(self) -> str:
        return f"{self.name} v{self.version}"


def _client():
    from mlflow import MlflowClient

    setup_mlflow(EXPERIMENT)
    return MlflowClient()


def register(
    weights: Path,
    metrics: dict[str, float],
    params: dict[str, str] | None = None,
    name: str = MODEL_NAME,
) -> str:
    """Log the weights and metrics in a run and register them as a new model version."""
    import mlflow

    client = _client()
    if not client.search_registered_models(filter_string=f"name = '{name}'"):
        client.create_registered_model(name)
    with mlflow.start_run(run_name=f"register_{weights.stem}") as run:
        mlflow.log_params(params or {})
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(weights), artifact_path="weights")
        source = f"{run.info.artifact_uri}/weights"
    version = client.create_model_version(name, source, run_id=run.info.run_id)
    client.set_model_version_tag(name, version.version, "metrics", json.dumps(metrics))
    return str(version.version)


def promote(version: str, name: str = MODEL_NAME) -> None:
    _client().set_registered_model_alias(name, PRODUCTION, version)


def production(name: str = MODEL_NAME) -> ModelVersion | None:
    """The production version with a local copy of its weights, or None if there is none."""
    import mlflow

    client = _client()
    try:
        version = client.get_model_version_by_alias(name, PRODUCTION)
    except mlflow.exceptions.MlflowException:
        return None
    local = Path(mlflow.artifacts.download_artifacts(artifact_uri=version.source))
    weights = next(iter(sorted(local.glob("*.pt"))), None) if local.is_dir() else local
    if weights is None:
        return None
    metrics = json.loads(version.tags.get("metrics", "{}"))
    return ModelVersion(name, str(version.version), weights, metrics)


def main() -> None:
    parser = argparse.ArgumentParser(description="Register or promote detector versions.")
    sub = parser.add_subparsers(dest="command", required=True)
    reg = sub.add_parser("register")
    reg.add_argument("--weights", type=Path, required=True)
    reg.add_argument("--metrics", default="{}", help="JSON object of metric values")
    reg.add_argument("--promote", action="store_true")
    pro = sub.add_parser("promote")
    pro.add_argument("--version", required=True)
    sub.add_parser("show")
    args = parser.parse_args()
    if args.command == "register":
        version = register(args.weights, json.loads(args.metrics))
        print(f"registered {MODEL_NAME} v{version}")
        if args.promote:
            promote(version)
            print(f"v{version} is now {PRODUCTION}")
    elif args.command == "promote":
        promote(args.version)
        print(f"v{args.version} is now {PRODUCTION}")
    else:
        current = production()
        print("no production model" if current is None else f"{current.label}: {current.weights}")


if __name__ == "__main__":
    main()

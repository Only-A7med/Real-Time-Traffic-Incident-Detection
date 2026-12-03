"""MLflow set-up shared by training, evaluation and retraining.

The store is local: a SQLite database for runs and the model registry, and a folder for
artifacts, both under ``$TID_DATA_ROOT/mlruns``. MLflow 3 keeps its plain file store in
maintenance mode and the registry needs a database, hence SQLite rather than files.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from incident_detection.config import data_root

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow  # noqa: E402  (the environment variable must be set before import)

REPO_ROOT = Path(__file__).resolve().parents[2]
SPLIT_FILE = REPO_ROOT / "configs" / "splits" / "detrac.yaml"


def mlflow_dir() -> Path:
    return data_root() / "mlruns"


def tracking_uri() -> str:
    configured = os.environ.get("MLFLOW_TRACKING_URI")
    if configured:
        return configured
    return f"sqlite:///{(mlflow_dir() / 'mlflow.db').as_posix()}"


def setup_mlflow(experiment: str) -> None:
    directory = mlflow_dir()
    (directory / "artifacts").mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(tracking_uri())
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=(directory / "artifacts").as_uri())
    mlflow.set_experiment(experiment)


def dataset_version(dataset_dir: Path) -> str:
    """Hash of the split file and the build's own version stamp.

    The split file fixes which sequences are in which split; the build stamp also covers
    the frame step and the converter version.
    """
    digest = hashlib.sha256(SPLIT_FILE.read_bytes())
    stamp = dataset_dir / "version.txt"
    if stamp.is_file():
        digest.update(stamp.read_bytes())
    return digest.hexdigest()[:12]

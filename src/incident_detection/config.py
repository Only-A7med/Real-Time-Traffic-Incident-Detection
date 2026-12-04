"""Configuration models for the application, the detector and each camera scene.

Every YAML file under ``configs/`` is loaded through these pydantic models so that a typo
or a missing field fails at start-up rather than in the middle of a video.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

Point = tuple[float, float]
_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def load_dotenv_if_present(path: Path | None = None) -> None:
    """Read ``KEY=value`` lines from a ``.env`` file into the environment.

    Existing environment variables win, so a shell setting overrides the file.
    """
    env_path = path or Path.cwd() / ".env"
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def data_root() -> Path:
    """Root folder for datasets, runs, models and clips (``TID_DATA_ROOT``)."""
    load_dotenv_if_present()
    value = os.environ.get("TID_DATA_ROOT")
    if value:
        return Path(value).expanduser()
    return Path.home() / "traffic-data"


def expand_env(value: Any) -> Any:
    """Replace ``${NAME}`` in strings, recursively through lists and dictionaries."""
    if isinstance(value, str):

        def replace(match: re.Match[str]) -> str:
            name = match.group(1)
            if name == "TID_DATA_ROOT":
                return data_root().as_posix()
            return os.environ.get(name, match.group(0))

        return _ENV_PATTERN.sub(replace, value)
    if isinstance(value, list):
        return [expand_env(item) for item in value]
    if isinstance(value, dict):
        return {key: expand_env(item) for key, item in value.items()}
    return value


def read_yaml(path: Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        content = yaml.safe_load(handle) or {}
    if not isinstance(content, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    return expand_env(content)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())


class Zone(_Strict):
    name: str
    polygon: list[Point] = Field(min_length=3)


class LaneZone(Zone):
    # None until the calibration script has estimated it from tracks.
    direction: Point | None = None

    @field_validator("direction")
    @classmethod
    def _non_zero(cls, value: Point | None) -> Point | None:
        if value is not None and value[0] == 0 and value[1] == 0:
            raise ValueError("direction must be a non-zero vector")
        return value


class CongestionRegion(Zone):
    capacity: int = Field(default=8, ge=1)


class SceneConfig(_Strict):
    camera_id: str
    source: str
    frame_size: tuple[int, int]
    road_polygon: list[Point] = Field(min_length=3)
    lane_zones: list[LaneZone] = Field(default_factory=list)
    congestion_regions: list[CongestionRegion] = Field(default_factory=list)
    stop_allowed_zones: list[Zone] = Field(default_factory=list)
    # Per-rule overrides, for example {"stopped_vehicle": {"min_duration_s": 12}}.
    thresholds: dict[str, dict[str, float]] = Field(default_factory=dict)


class ModelConfig(_Strict):
    backend: Literal["pytorch", "onnx", "openvino"] = "pytorch"
    weights: str
    # When set, the production version of this registered model replaces ``weights``.
    registry_model: str | None = None
    image_size: int = Field(default=640, ge=32)
    confidence: float = Field(default=0.25, ge=0.0, le=1.0)
    iou: float = Field(default=0.5, ge=0.0, le=1.0)
    device: str = "cpu"
    class_names: list[str] = Field(default_factory=lambda: ["car", "bus", "van", "truck"])


class AppConfig(_Strict):
    scenes: list[str] = Field(default_factory=list)
    model_config_path: str = "configs/model.yaml"
    thresholds_path: str = "configs/events.yaml"
    tracker: Literal["bytetrack", "botsort", "botsort_fixed"] = "botsort_fixed"
    clip_seconds_before: float = 5.0
    clip_seconds_after: float = 5.0
    # Scenes without lane zones learn lane directions from this many seconds of traffic.
    calibrate_seconds: float = Field(default=30.0, ge=0)
    database: str = "${TID_DATA_ROOT}/service/alerts.sqlite"
    clips_dir: str = "${TID_DATA_ROOT}/clips"
    drift_reference: str = "${TID_DATA_ROOT}/models/drift_reference.json"
    drift_threshold: float = Field(default=0.25, gt=0)
    # Traffic lights change the number of vehicles in view over a cycle of one to two
    # minutes, so the window covers about two minutes (at 25 FPS) and the camera's own
    # baseline, used for vehicle count and box size, about six.
    drift_window_frames: int = Field(default=3000, ge=10)
    drift_baseline_frames: int = Field(default=9000, ge=0)
    labelling_queue: str = "${TID_DATA_ROOT}/labelling_queue"


def load_scene(path: Path) -> SceneConfig:
    return SceneConfig.model_validate(read_yaml(path))


def load_model_config(path: Path) -> ModelConfig:
    return ModelConfig.model_validate(read_yaml(path))


def load_app_config(path: Path) -> AppConfig:
    return AppConfig.model_validate(read_yaml(path))

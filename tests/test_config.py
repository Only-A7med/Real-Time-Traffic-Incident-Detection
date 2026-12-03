from pathlib import Path

import pytest
from pydantic import ValidationError

from incident_detection.config import (
    SceneConfig,
    expand_env,
    load_app_config,
    load_model_config,
    load_scene,
)

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_shipped_configs_validate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TID_DATA_ROOT", "/srv/traffic")
    app = load_app_config(CONFIGS / "app.yaml")
    model = load_model_config(CONFIGS / "model.yaml")
    assert app.database == "/srv/traffic/service/alerts.sqlite"
    assert model.class_names == ["car", "bus", "van", "truck"]
    for scene_path in (CONFIGS / "scenes").glob("*.yaml"):
        scene = load_scene(scene_path)
        assert scene.source.startswith("/srv/traffic/")


def test_unknown_environment_variable_is_left_untouched() -> None:
    assert expand_env({"a": ["${NOT_SET_ANYWHERE_123}"]}) == {"a": ["${NOT_SET_ANYWHERE_123}"]}


def _scene(**overrides: object) -> dict:
    base: dict = {
        "camera_id": "cam",
        "source": "video.mp4",
        "frame_size": [960, 540],
        "road_polygon": [[0, 0], [10, 0], [10, 10]],
    }
    base.update(overrides)
    return base


def test_scene_rejects_unknown_keys() -> None:
    with pytest.raises(ValidationError):
        SceneConfig.model_validate(_scene(road_poly=[[0, 0]]))


def test_lane_direction_must_be_non_zero() -> None:
    zone = {"name": "lane", "polygon": [[0, 0], [1, 0], [1, 1]], "direction": [0, 0]}
    with pytest.raises(ValidationError):
        SceneConfig.model_validate(_scene(lane_zones=[zone]))


def test_lane_direction_may_be_omitted_before_calibration() -> None:
    zone = {"name": "lane", "polygon": [[0, 0], [1, 0], [1, 1]]}
    scene = SceneConfig.model_validate(_scene(lane_zones=[zone]))
    assert scene.lane_zones[0].direction is None

"""The service processes a short video end to end and raises the expected alert.

A stand-in detector reports one vehicle standing still, so the test needs no model
weights and runs in continuous integration.
"""

import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from incident_detection.detection.base import Detection
from incident_detection.service.app import create_app

FPS = 10.0
SIZE = (160, 120)


class StillCarDetector:
    model_version = "stand-in"

    def predict(self, frame: np.ndarray) -> list[Detection]:
        return [Detection((60.0, 50.0, 90.0, 70.0), 0.9, 0)]


@pytest.fixture
def service_config(tmp_path: Path) -> Path:
    video = tmp_path / "still.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), FPS, SIZE)
    for i in range(int(14 * FPS)):
        frame = np.full((SIZE[1], SIZE[0], 3), 90, dtype=np.uint8)
        cv2.putText(frame, str(i), (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        writer.write(frame)
    writer.release()
    scene = tmp_path / "scene.yaml"
    scene.write_text(
        f"""camera_id: test_cam
source: {video.as_posix()}
frame_size: [{SIZE[0]}, {SIZE[1]}]
road_polygon: [[0, 0], [{SIZE[0]}, 0], [{SIZE[0]}, {SIZE[1]}], [0, {SIZE[1]}]]
""",
        encoding="utf-8",
    )
    model = tmp_path / "model.yaml"
    model.write_text("weights: none.pt\n", encoding="utf-8")
    app_config = tmp_path / "app.yaml"
    app_config.write_text(
        f"""scenes: [{scene.as_posix()}]
model_config_path: {model.as_posix()}
thresholds_path: {(tmp_path / "no_thresholds.yaml").as_posix()}
database: {(tmp_path / "alerts.sqlite").as_posix()}
clips_dir: {(tmp_path / "clips").as_posix()}
labelling_queue: {(tmp_path / "queue").as_posix()}
drift_reference: {(tmp_path / "no_reference.json").as_posix()}
clip_seconds_before: 2.0
clip_seconds_after: 1.0
""",
        encoding="utf-8",
    )
    return app_config


def wait_for(condition, timeout=60.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.2)
    return False


def test_service_raises_stopped_vehicle_alert_with_clip(service_config):
    app = create_app(
        service_config,
        detector_factory=lambda _: StillCarDetector(),
        realtime=False,
        loop_sources=False,
    )
    with TestClient(app) as client:
        worker = app.state.service.workers["test_cam"]
        assert wait_for(lambda: worker.finished)
        assert worker.status == "stopped", worker.error

        health = client.get("/health").json()
        assert health["model_version"] == "stand-in"
        cameras = client.get("/cameras").json()
        assert cameras[0]["camera_id"] == "test_cam"
        assert cameras[0]["frames"] == int(14 * FPS)

        alerts = client.get("/alerts").json()
        assert [a["event_type"] for a in alerts] == ["stopped_vehicle"]
        alert = alerts[0]
        assert alert["start_ts"] == pytest.approx(10.0, abs=0.2)
        assert alert["end_ts"] is not None

        assert wait_for(lambda: client.get(f"/alerts/{alert['id']}/clip").status_code == 200)
        assert client.get("/alerts", params={"type": "accident"}).json() == []
        assert client.get("/").status_code == 200
        assert client.get("/cameras/test_cam/snapshot").headers["content-type"] == "image/jpeg"

        metrics = client.get("/metrics").text
        assert 'tid_frames_processed_total{camera="test_cam"} 140.0' in metrics
        assert 'tid_alerts_total{camera="test_cam",type="stopped_vehicle"} 1.0' in metrics
        assert 'tid_model_info{version="stand-in"} 1.0' in metrics
        assert client.get("/drift").json()["reference_loaded"] is False

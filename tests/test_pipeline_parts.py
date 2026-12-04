from pathlib import Path

import cv2
import numpy as np
import pytest

from incident_detection.evaluation.events import Label, match
from incident_detection.events.base import Event
from incident_detection.pipeline.reader import FrameReader
from incident_detection.scene.calibration import (
    MotionSample,
    dominant_direction,
    estimate_zone_directions,
    grid_lane_zones,
)
from incident_detection.scene.geometry import Region, point_in_polygon
from tests.synthetic import rectangle


@pytest.fixture
def tiny_video(tmp_path: Path) -> Path:
    path = tmp_path / "tiny.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48))
    for i in range(30):
        writer.write(np.full((48, 64, 3), i * 8, dtype=np.uint8))
    writer.release()
    return path


def test_reader_keeps_every_frame_offline(tiny_video):
    reader = FrameReader(tiny_video, drop_oldest=False).start()
    frames = list(reader)
    reader.stop()
    assert len(frames) == 30
    assert frames[10].timestamp == pytest.approx(1.0)
    assert reader.dropped == 0


def test_live_reader_drops_old_frames_when_consumer_is_slow(tiny_video):
    reader = FrameReader(tiny_video, queue_size=2, drop_oldest=True)
    reader.start()
    reader._thread.join(timeout=10)  # let the reader run ahead of a consumer that waits
    frames = list(reader)
    reader.stop()
    assert reader.dropped > 0
    # The newest frames survive, which is the point of dropping the oldest.
    assert frames[-1].index == 29


def test_reader_stops_at_max_seconds(tiny_video):
    reader = FrameReader(tiny_video, drop_oldest=False, max_seconds=1.0).start()
    frames = list(reader)
    reader.stop()
    assert frames[-1].timestamp <= 1.0


def test_reader_resizes_to_scene_size(tiny_video):
    reader = FrameReader(tiny_video, drop_oldest=False, resize_to=(32, 24)).start()
    first = next(iter(reader))
    reader.stop()
    assert first.image.shape == (24, 32, 3)


def event(event_type, start, event_id):
    return Event(event_id, event_type, "cam", start, start + 5, [1], (0, 0, 1, 1), 0.9)


def test_match_within_tolerance_and_counts_duplicates():
    labels = [Label("v", "accident", 10.0, 20.0)]
    events = [
        event("accident", 8.0, "a"),
        event("accident", 12.0, "b"),
        event("accident", 30.0, "c"),
    ]
    pairs, unmatched, duplicates = match(labels, events, tolerance=3.0)
    assert pairs[0][1].event_id == "a"
    assert [e.event_id for e in unmatched] == ["c"]
    assert duplicates == 1


def test_match_rejects_detection_too_early():
    pairs, unmatched, _ = match([Label("v", "accident", 10.0, 20.0)], [event("accident", 6.0, "a")])
    assert pairs[0][1] is None
    assert len(unmatched) == 1


def test_dominant_direction_and_consistency():
    estimate = dominant_direction(np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]))
    assert estimate.samples == 3
    assert estimate.direction[0] > estimate.direction[1] > 0
    two_way = dominant_direction(np.array([[1.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [-1.0, 0.0]]))
    assert two_way is None or two_way.consistency < 0.1


def test_zone_directions_from_samples():
    zone = Region("left", rectangle(0, 0, 100, 100))
    samples = [MotionSample((50, 50), (0.0, -1.0))] * 5 + [MotionSample((500, 50), (1.0, 0.0))]
    estimates = estimate_zone_directions(samples, [zone])
    assert estimates["left"].direction == pytest.approx((0.0, -1.0))
    assert estimates["left"].samples == 5


def test_grid_keeps_only_consistent_busy_cells():
    road = rectangle(0, 0, 200, 100)
    rng = np.random.default_rng(0)
    samples = [
        MotionSample((rng.uniform(0, 100), rng.uniform(0, 100)), (1.0, 0.0)) for _ in range(50)
    ]
    # Right half: traffic both ways, which must not become a lane zone.
    for i in range(50):
        heading = (1.0, 0.0) if i % 2 else (-1.0, 0.0)
        samples.append(MotionSample((rng.uniform(100, 200), rng.uniform(0, 100)), heading))
    zones = grid_lane_zones(road, samples, rows=1, cols=2, min_samples=20)
    assert [name for name, _, _ in zones] == ["cell_r0_c0"]


def test_point_in_polygon():
    square = rectangle(0, 0, 10, 10)
    assert point_in_polygon((5, 5), square)
    assert not point_in_polygon((15, 5), square)
    triangle = np.array([[0, 0], [10, 0], [0, 10]], dtype=float)
    assert not point_in_polygon((8, 8), triangle)


def test_pipeline_learns_lane_directions_from_the_first_seconds():
    from incident_detection.pipeline.reader import Frame
    from incident_detection.pipeline.runner import Pipeline
    from incident_detection.scene.geometry import Scene

    class Rightward:
        """A car in every grid cell, all moving right at 1 px per frame."""

        def __init__(self):
            self.n = 0

        def predict_array(self, image):
            self.n += 1
            rows = [
                [x + self.n, y, x + self.n + 40, y + 30, 0.9, 0]
                for x in range(10, 900, 120)
                for y in range(20, 500, 90)
            ]
            return np.array(rows, dtype=np.float32)

    scene = Scene.whole_frame("cam", (960, 540))
    pipeline = Pipeline(Rightward(), scene, [], frame_rate=25, draw=False, calibrate_s=16.0)
    image = np.zeros((540, 960, 3), dtype=np.uint8)
    for i in range(410):
        pipeline.process(Frame(i, i / 25, image))
    assert scene.lanes
    assert all(lane.direction[0] > 0.9 for lane in scene.lanes)


def test_shared_detector_never_runs_two_predictions_at_once(monkeypatch):
    import threading
    import time
    from types import SimpleNamespace

    import ultralytics

    from incident_detection.detection.ultralytics_backend import UltralyticsDetector

    state = {"inside": 0, "most": 0}
    guard = threading.Lock()

    class FakeYOLO:
        def __init__(self, *args, **kwargs):
            pass

        def predict(self, frame, **kwargs):
            with guard:
                state["inside"] += 1
                state["most"] = max(state["most"], state["inside"])
            time.sleep(0.005)
            with guard:
                state["inside"] -= 1
            boxes = SimpleNamespace(data=_Tensor(np.zeros((0, 6), dtype=np.float32)))
            return [SimpleNamespace(boxes=boxes)]

    monkeypatch.setattr(ultralytics, "YOLO", FakeYOLO)
    detector = UltralyticsDetector("fake.pt")
    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    threads = [
        threading.Thread(target=lambda: [detector.predict_array(frame) for _ in range(10)])
        for _ in range(3)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert state["most"] == 1


class _Tensor:
    def __init__(self, array):
        self.array = array

    def cpu(self):
        return self

    def numpy(self):
        return self.array

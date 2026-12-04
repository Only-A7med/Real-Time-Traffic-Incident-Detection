"""One camera's processing chain: detect, track, update kinematics, run the rules, draw."""

from __future__ import annotations

import json
import logging
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import IO

import numpy as np

from incident_detection.detection.base import Detector
from incident_detection.events.base import Event, EventRule
from incident_detection.events.engine import EventEngine, EventUpdate
from incident_detection.pipeline.drawing import annotate
from incident_detection.pipeline.reader import Frame
from incident_detection.scene.calibrate import learn_lanes
from incident_detection.scene.geometry import Scene
from incident_detection.tracking.store import TrackState, TrackStore
from incident_detection.tracking.tracker import TrackedBox, Tracker, TrackerName

log = logging.getLogger(__name__)

STAGES = ("detect", "track", "rules", "draw")


@dataclass
class FrameResult:
    frame: Frame
    detections: np.ndarray
    tracks: list[TrackState]
    updates: list[EventUpdate]
    active_events: list[Event]
    annotated: np.ndarray | None
    timings: dict[str, float]  # seconds per stage


@dataclass
class StageStats:
    samples: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))

    def add(self, timings: dict[str, float]) -> None:
        for stage, seconds in timings.items():
            self.samples[stage].append(seconds)

    def summary(self) -> dict[str, dict[str, float]]:
        out = {}
        for stage, values in self.samples.items():
            array = np.asarray(values) * 1000
            out[stage] = {
                "mean_ms": round(float(array.mean()), 2),
                "p95_ms": round(float(np.percentile(array, 95)), 2),
            }
        return out


def detect_array(detector: Detector, image: np.ndarray) -> np.ndarray:
    """Detections as (N, 6); uses the backend's array output when it has one."""
    predict_array = getattr(detector, "predict_array", None)
    if predict_array is not None:
        return predict_array(image)
    rows = [[*d.box, d.score, d.class_id] for d in detector.predict(image)]
    return np.asarray(rows, dtype=np.float32).reshape(-1, 6)


class Pipeline:
    def __init__(
        self,
        detector: Detector,
        scene: Scene,
        rules: list[EventRule],
        tracker: TrackerName = "botsort_fixed",
        frame_rate: float = 25.0,
        class_names: list[str] | None = None,
        draw: bool = True,
        calibrate_s: float = 0.0,
    ) -> None:
        """``calibrate_s`` > 0 on a scene without lane zones learns the lane directions
        from the first seconds of traffic; wrong-way detection is off until then."""
        self.detector = detector
        self.scene = scene
        self.tracker = Tracker(tracker, frame_rate=frame_rate)
        self.store = TrackStore()
        self.engine = EventEngine(scene, rules)
        self.class_names = class_names or ["car", "bus", "van", "truck"]
        self.draw = draw
        self.stats = StageStats()
        self.calibrate_s = calibrate_s if not scene.lanes else 0.0
        self._calibration: list[tuple[float, list[TrackedBox]]] = []

    def process(self, frame: Frame, status: str = "") -> FrameResult:
        timings: dict[str, float] = {}
        t0 = time.perf_counter()
        detections = detect_array(self.detector, frame.image)
        t1 = time.perf_counter()
        boxes = self.tracker.update(detections, frame.image)
        tracks = self.store.update(frame.timestamp, boxes)
        if self.calibrate_s > 0:
            self._calibrate(frame.timestamp, boxes)
        t2 = time.perf_counter()
        updates = self.engine.update(frame.timestamp, tracks)
        t3 = time.perf_counter()
        active = self.engine.active_events
        annotated = None
        if self.draw:
            annotated = annotate(frame.image, self.scene, tracks, active, self.class_names, status)
        t4 = time.perf_counter()
        timings = {"detect": t1 - t0, "track": t2 - t1, "rules": t3 - t2, "draw": t4 - t3}
        self.stats.add(timings)
        return FrameResult(frame, detections, tracks, updates, active, annotated, timings)

    def _calibrate(self, timestamp: float, boxes: list[TrackedBox]) -> None:
        if timestamp <= self.calibrate_s:
            self._calibration.append((timestamp, boxes))
            return
        zones = learn_lanes(self.scene, self._calibration)
        log.info("learned %d lane direction zones from %.0f s of traffic", zones, timestamp)
        self.calibrate_s = 0.0
        self._calibration = []

    def finish(self) -> list[EventUpdate]:
        return self.engine.close()


def event_record(update: EventUpdate) -> dict[str, object]:
    record = asdict(update.event)
    record["phase"] = update.phase
    return record


class AlertLog:
    """Writes event starts and ends as JSON lines."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._handle: IO[str] = path.open("w", encoding="utf-8")

    def write(self, updates: list[EventUpdate]) -> None:
        for update in updates:
            if update.phase in ("started", "upgraded", "ended"):
                self._handle.write(json.dumps(event_record(update)) + "\n")
        self._handle.flush()

    def close(self) -> None:
        self._handle.close()

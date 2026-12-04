"""Prometheus metrics for the running service."""

from __future__ import annotations

from collections import deque

import numpy as np
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

from incident_detection.pipeline.runner import FrameResult

LOW_CONFIDENCE = 0.4
ROLLING_FRAMES = 250


class ServiceMetrics:
    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()
        r = self.registry
        self.frames = Counter(
            "tid_frames_processed_total", "Frames processed", ["camera"], registry=r
        )
        self.fps = Gauge("tid_fps", "Processed frames per second", ["camera"], registry=r)
        self.latency = Histogram(
            "tid_stage_latency_seconds",
            "Per-frame latency of each pipeline stage",
            ["camera", "stage"],
            buckets=(0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.2, 0.5, 1.0),
            registry=r,
        )
        self.detections = Histogram(
            "tid_detections_per_frame",
            "Detections per frame",
            ["camera"],
            buckets=(0, 1, 2, 5, 10, 15, 20, 30, 50, 100),
            registry=r,
        )
        self.confidence = Gauge(
            "tid_detection_confidence_mean",
            f"Mean detection confidence over the last {ROLLING_FRAMES} frames",
            ["camera"],
            registry=r,
        )
        self.low_confidence = Gauge(
            "tid_low_confidence_ratio",
            f"Share of detections below {LOW_CONFIDENCE} confidence, last {ROLLING_FRAMES} frames",
            ["camera"],
            registry=r,
        )
        self.alerts = Counter("tid_alerts_total", "Alerts raised", ["camera", "type"], registry=r)
        self.dropped = Gauge(
            "tid_dropped_frames", "Frames dropped by the reader", ["camera"], registry=r
        )
        self.model = Gauge("tid_model_info", "Model in use", ["version"], registry=r)
        self.drift_psi = Gauge(
            "tid_drift_psi",
            "Population stability index against the reference",
            ["camera", "feature"],
            registry=r,
        )
        self.drift_flag = Gauge(
            "tid_drift_flag", "1 while drift is above the threshold", ["camera"], registry=r
        )
        self.queue_size = Gauge(
            "tid_labelling_queue_frames", "Frames waiting in the labelling queue", registry=r
        )
        self._scores: dict[str, deque[np.ndarray]] = {}

    def set_model(self, version: str) -> None:
        self.model.clear()
        self.model.labels(version=version).set(1)

    def observe_frame(self, camera: str, result: FrameResult, fps: float, dropped: int) -> None:
        self.frames.labels(camera).inc()
        self.fps.labels(camera).set(fps)
        self.dropped.labels(camera).set(dropped)
        for stage, seconds in result.timings.items():
            self.latency.labels(camera, stage).observe(seconds)
        scores = result.detections[:, 4] if len(result.detections) else np.zeros(0)
        self.detections.labels(camera).observe(len(scores))
        window = self._scores.setdefault(camera, deque(maxlen=ROLLING_FRAMES))
        window.append(scores)
        recent = np.concatenate(list(window)) if window else np.zeros(0)
        if len(recent):
            self.confidence.labels(camera).set(float(recent.mean()))
            self.low_confidence.labels(camera).set(float((recent < LOW_CONFIDENCE).mean()))

    def observe_alert(self, camera: str, event_type: str) -> None:
        self.alerts.labels(camera, event_type).inc()

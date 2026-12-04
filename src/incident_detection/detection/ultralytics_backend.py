"""Detector backed by Ultralytics, which loads PyTorch, ONNX and OpenVINO exports alike."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

from incident_detection.detection.base import Detection


class UltralyticsDetector:
    def __init__(
        self,
        weights: str | Path,
        image_size: int = 640,
        confidence: float = 0.25,
        iou: float = 0.7,
        device: str = "cpu",
        model_version: str | None = None,
    ) -> None:
        from ultralytics import YOLO

        self.model = YOLO(str(weights), task="detect")
        self.image_size = image_size
        self.confidence = confidence
        self.iou = iou
        self.device = device
        self.model_version = model_version or Path(weights).stem
        # The service shares one detector between its camera threads. An Ultralytics model
        # keeps per-call state in its predictor and is not safe to call from several
        # threads at once, so calls are serialised; the CPU is the limit either way, and
        # each call already uses several cores.
        self._lock = threading.Lock()

    def predict_array(self, frame: np.ndarray) -> np.ndarray:
        """(N, 6) array of x1, y1, x2, y2, score, class, in frame pixels."""
        with self._lock:
            result = self.model.predict(
                frame,
                imgsz=self.image_size,
                conf=self.confidence,
                iou=self.iou,
                device=self.device,
                verbose=False,
            )[0]
            return result.boxes.data.cpu().numpy().astype(np.float32)[:, :6]

    def predict(self, frame: np.ndarray) -> list[Detection]:
        return [
            Detection((float(r[0]), float(r[1]), float(r[2]), float(r[3])), float(r[4]), int(r[5]))
            for r in self.predict_array(frame)
        ]

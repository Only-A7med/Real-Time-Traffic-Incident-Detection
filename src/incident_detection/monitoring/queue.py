"""Labelling queue: frames sampled for a person to label when the input drifts.

Each queued frame is saved as a JPEG of the raw (not annotated) image plus a JSON file with
the model's detections, which later become pre-annotations in Label Studio.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np

UNCERTAIN = (0.25, 0.6)  # detections in this confidence range are the informative ones


class LabellingQueue:
    def __init__(
        self, directory: Path, max_frames: int = 2000, min_interval_s: float = 2.0
    ) -> None:
        self.directory = directory
        self.max_frames = max_frames
        self.min_interval_s = min_interval_s
        self._last: dict[str, float] = {}
        self._lock = threading.Lock()
        directory.mkdir(parents=True, exist_ok=True)

    def size(self) -> int:
        return sum(1 for _ in self.directory.glob("*.jpg"))

    def offer(
        self,
        camera_id: str,
        timestamp: float,
        image: np.ndarray,
        detections: np.ndarray,
        model_version: str,
        reason: str = "drift",
        require_uncertain: bool = True,
    ) -> Path | None:
        """Queue the frame if it holds uncertain detections and the camera's rate allows."""
        scores = detections[:, 4] if len(detections) else np.zeros(0)
        uncertain = np.any((scores >= UNCERTAIN[0]) & (scores < UNCERTAIN[1]))
        if require_uncertain and not uncertain:
            return None
        now = time.monotonic()
        with self._lock:
            if now - self._last.get(camera_id, float("-inf")) < self.min_interval_s:
                return None
            if self.size() >= self.max_frames:
                return None
            self._last[camera_id] = now
        stem = f"{camera_id}_{int(time.time() * 1000)}_{timestamp:09.2f}"
        image_path = self.directory / f"{stem}.jpg"
        cv2.imwrite(str(image_path), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
        record = {
            "camera_id": camera_id,
            "timestamp": timestamp,
            "reason": reason,
            "model_version": model_version,
            "width": int(image.shape[1]),
            "height": int(image.shape[0]),
            "detections": [
                {"box": [float(v) for v in d[:4]], "score": float(d[4]), "class_id": int(d[5])}
                for d in detections
            ],
        }
        (self.directory / f"{stem}.json").write_text(json.dumps(record), encoding="utf-8")
        return image_path

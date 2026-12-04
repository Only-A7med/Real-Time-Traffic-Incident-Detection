"""Build the configured detector."""

from __future__ import annotations

from pathlib import Path

from incident_detection.config import ModelConfig
from incident_detection.detection.base import Detector


def create_detector(config: ModelConfig) -> Detector:
    from incident_detection.detection.ultralytics_backend import UltralyticsDetector

    return UltralyticsDetector(
        weights=config.weights,
        image_size=config.image_size,
        confidence=config.confidence,
        iou=config.iou,
        device=config.device,
        model_version=Path(config.weights).stem,
    )

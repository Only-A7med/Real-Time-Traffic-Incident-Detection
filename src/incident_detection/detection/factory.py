"""Build the configured detector."""

from __future__ import annotations

import logging
from pathlib import Path

from incident_detection.config import ModelConfig
from incident_detection.detection.base import Detector

log = logging.getLogger(__name__)


def resolve_weights(config: ModelConfig) -> tuple[Path, str]:
    """Weights to load and a version label: the registry's production model if the
    configuration names one and it exists, otherwise the configured file."""
    if config.registry_model:
        try:
            from incident_detection.retraining.registry import production

            current = production(config.registry_model)
        except Exception:  # the registry being unreachable must not stop the service
            log.exception("model registry lookup failed; using %s", config.weights)
            current = None
        if current is not None:
            return current.weights, current.label
    weights = Path(config.weights)
    return weights, weights.stem


def create_detector(config: ModelConfig) -> Detector:
    from incident_detection.detection.ultralytics_backend import UltralyticsDetector

    weights, version = resolve_weights(config)
    return UltralyticsDetector(
        weights=weights,
        image_size=config.image_size,
        confidence=config.confidence,
        iou=config.iou,
        device=config.device,
        model_version=version,
    )

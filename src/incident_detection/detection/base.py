"""Detector interface shared by every runtime backend."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

Box = tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels


@dataclass(frozen=True)
class Detection:
    box: Box
    score: float
    class_id: int


class Detector(Protocol):
    """Anything that turns one BGR frame into detections in that frame's pixels."""

    model_version: str

    def predict(self, frame: np.ndarray) -> list[Detection]: ...


def detections_to_array(detections: list[Detection]) -> np.ndarray:
    """Pack detections into an (N, 6) float32 array: x1, y1, x2, y2, score, class."""
    if not detections:
        return np.zeros((0, 6), dtype=np.float32)
    return np.array([[*d.box, d.score, d.class_id] for d in detections], dtype=np.float32)


def array_to_detections(array: np.ndarray) -> list[Detection]:
    return [
        Detection(
            box=(float(r[0]), float(r[1]), float(r[2]), float(r[3])),
            score=float(r[4]),
            class_id=int(r[5]),
        )
        for r in array
    ]

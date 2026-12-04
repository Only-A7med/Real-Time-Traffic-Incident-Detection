"""Multi-object tracker wrapper around the Ultralytics ByteTrack and BoT-SORT implementations.

The trackers take detections as an array, not an Ultralytics result, so any detector
backend (PyTorch, ONNX Runtime, OpenVINO) can feed them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

TrackerName = Literal["bytetrack", "botsort", "botsort_fixed"]
TRACKER_NAMES: tuple[str, ...] = ("bytetrack", "botsort", "botsort_fixed")

# BoT-SORT estimates camera motion between frames (sparse optical flow on the whole
# image) and warps its predictions accordingly. For a fixed camera that work only adds
# noise and time, so "botsort_fixed" is BoT-SORT without it.
VARIANTS: dict[str, tuple[str, dict[str, Any]]] = {
    "bytetrack": ("bytetrack", {}),
    "botsort": ("botsort", {}),
    "botsort_fixed": ("botsort", {"gmc_method": "none"}),
}


def needs_frames(name: str) -> bool:
    """Whether the tracker uses the image itself (camera motion compensation)."""
    base, overrides = VARIANTS[name]
    return base == "botsort" and overrides.get("gmc_method", "sparseOptFlow") not in ("none", None)


@dataclass(frozen=True)
class TrackedBox:
    track_id: int
    box: tuple[float, float, float, float]
    score: float
    class_id: int


def tracker_settings(name: TrackerName, overrides: dict[str, Any] | None = None) -> Any:
    from ultralytics.utils import YAML, IterableSimpleNamespace
    from ultralytics.utils.checks import check_yaml

    base, variant = VARIANTS[name]
    values = YAML.load(check_yaml(f"{base}.yaml"))
    values.update(variant)
    values.update(overrides or {})
    return IterableSimpleNamespace(**values)


class Tracker:
    def __init__(
        self,
        name: TrackerName = "botsort_fixed",
        frame_rate: float = 25.0,
        overrides: dict[str, Any] | None = None,
    ) -> None:
        from ultralytics.trackers.bot_sort import BOTSORT
        from ultralytics.trackers.byte_tracker import BYTETracker

        settings = tracker_settings(name, overrides)
        # track_buffer is counted in frames at 30 fps in the original ByteTrack; scale it so
        # a lost track survives the same time at other frame rates.
        settings.track_buffer = max(1, round(settings.track_buffer * frame_rate / 30.0))
        self.name = name
        self._impl = BOTSORT(settings) if VARIANTS[name][0] == "botsort" else BYTETracker(settings)

    def update(self, detections: np.ndarray, frame: np.ndarray | None = None) -> list[TrackedBox]:
        """Advance one frame. ``detections`` is (N, 6): x1, y1, x2, y2, score, class."""
        from ultralytics.engine.results import Boxes

        shape = frame.shape[:2] if frame is not None else (1, 1)
        boxes = Boxes(np.asarray(detections, dtype=np.float32).reshape(-1, 6), shape)
        rows = self._impl.update(boxes, frame)
        return [
            TrackedBox(
                track_id=int(r[4]),
                box=(float(r[0]), float(r[1]), float(r[2]), float(r[3])),
                score=float(r[5]),
                class_id=int(r[6]),
            )
            for r in rows
        ]

    def reset(self) -> None:
        self._impl.reset()

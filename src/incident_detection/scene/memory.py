"""What a camera learns about its own scene while it runs: where vehicles normally stop
and where traffic crosses.

A red light or a bus stop is a place where vehicles stop and then drive off again; a
crash is a place where they stop and stay. So a grid cell becomes a *normal-stopping
zone* once several different vehicles have stopped in it and later left. A *junction*
cell is one with plenty of moving traffic that does not agree on a direction. Both are
learned causally from the tracks seen so far, so a new camera needs no hand-drawn stop
lines, and both keep growing for as long as the camera runs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from incident_detection.tracking.store import TrackState, bottom_centre

Point = tuple[float, float]


@dataclass(frozen=True)
class MemorySettings:
    rows: int = 9
    cols: int = 16
    sample_every_s: float = 0.5
    stop_speed: float = 0.1  # heights per second
    stop_min_s: float = 3.0  # a stop shorter than this is not counted
    leave_speed: float = 0.5  # moving again at this speed, after a counted stop
    leave_distance: float = 1.0  # box heights away from where it stopped
    min_released: int = 2  # distinct vehicles that stopped and left before a cell is normal
    junction_min_samples: int = 40
    junction_max_consistency: float = 0.5
    moving_speed: float = 0.5


@dataclass
class _Stop:
    since: float
    point: Point
    counted: bool = False


@dataclass
class SceneMemory:
    frame_size: tuple[int, int]
    settings: MemorySettings = field(default_factory=MemorySettings)

    def __post_init__(self) -> None:
        s = self.settings
        self.released = np.zeros((s.rows, s.cols), dtype=int)
        self.heading_sum = np.zeros((s.rows, s.cols, 2))
        self.heading_count = np.zeros((s.rows, s.cols), dtype=int)
        self._stops: dict[int, _Stop] = {}
        self._last_sample = float("-inf")

    def cell(self, point: Point) -> tuple[int, int]:
        s = self.settings
        width, height = self.frame_size
        col = int(np.clip(point[0] / width * s.cols, 0, s.cols - 1))
        row = int(np.clip(point[1] / height * s.rows, 0, s.rows - 1))
        return row, col

    def update(self, now: float, tracks: list[TrackState]) -> None:
        s = self.settings
        if now - self._last_sample < s.sample_every_s:
            return
        self._last_sample = now
        alive = set()
        for track in tracks:
            alive.add(track.track_id)
            point = bottom_centre(track.box)
            speed = track.norm_speed(1.0)
            stop = self._stops.get(track.track_id)
            if speed < s.stop_speed:
                if stop is None:
                    self._stops[track.track_id] = _Stop(now, point)
                elif not stop.counted and now - stop.since >= s.stop_min_s:
                    stop.counted = True
            elif stop is not None:
                moved = np.hypot(point[0] - stop.point[0], point[1] - stop.point[1])
                left = speed >= s.leave_speed and moved >= s.leave_distance * track.height()
                if stop.counted and left:
                    self.released[self.cell(stop.point)] += 1
                if left or not stop.counted:
                    del self._stops[track.track_id]
            if speed >= s.moving_speed:
                heading = track.heading(1.0)
                if heading is not None:
                    row, col = self.cell(point)
                    self.heading_sum[row, col] += heading
                    self.heading_count[row, col] += 1
        for track_id in [t for t in self._stops if t not in alive]:
            del self._stops[track_id]

    def normal_stop(self, row: int, col: int) -> bool:
        return bool(self.released[row, col] >= self.settings.min_released)

    def junction(self, row: int, col: int) -> bool:
        s = self.settings
        count = self.heading_count[row, col]
        if count < s.junction_min_samples:
            return False
        consistency = np.linalg.norm(self.heading_sum[row, col]) / count
        return bool(consistency < s.junction_max_consistency)

    def stopping_expected(self, point: Point, heading: np.ndarray | None) -> bool:
        """True if the cell at ``point`` or the next one along ``heading`` is a learned
        normal-stopping zone or a junction: the place a queue would wait for."""
        row, col = self.cell(point)
        cells = [(row, col)]
        if heading is not None and np.linalg.norm(heading) > 0:
            width, height = self.frame_size
            step = np.array([width / self.settings.cols, height / self.settings.rows])
            ahead = np.asarray(point) + heading / np.linalg.norm(heading) * step
            cells.append(self.cell((float(ahead[0]), float(ahead[1]))))
        return any(self.normal_stop(r, c) or self.junction(r, c) for r, c in cells)

    def summary(self) -> dict[str, int]:
        s = self.settings
        cells = [(r, c) for r in range(s.rows) for c in range(s.cols)]
        return {
            "normal_stop_cells": sum(self.normal_stop(r, c) for r, c in cells),
            "junction_cells": sum(self.junction(r, c) for r, c in cells),
        }

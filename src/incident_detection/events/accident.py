"""Accident: an abrupt change in motion or shape, confirmed by the vehicle staying stopped.

Each trigger alone is common in normal traffic (hard braking, boxes overlapping in
perspective, a box changing shape during occlusion). What separates an accident is that
a vehicle involved then stays stopped while the traffic around it does not: a trigger
only opens a candidate, and the candidate becomes a signal once an involved track has
stood still for long enough without other slow vehicles around it. Braking into a queue
at a junction passes every other test, which is why the queue check exists.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

from incident_detection.events.base import (
    EventType,
    RuleSettings,
    RuleSignal,
    track_point,
    union_box,
)
from incident_detection.scene.geometry import Scene
from incident_detection.tracking.store import TrackState, box_centre

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class AccidentSettings(RuleSettings):
    debounce_s: float = 0.0
    end_grace_s: float = 5.0
    cooldown_s: float = 60.0
    min_age_s: float = 1.0
    moving_speed: float = 0.5  # heights per second
    # Boxes shorter than this fraction of the frame height are ignored: one pixel of jitter
    # on a 16 px car reads as a large change in speed.
    min_box_height: float = 0.0
    # How long the vehicle must have been moving before a sudden deceleration counts.
    moving_window_s: float = 0.5
    # Sudden deceleration
    decel_drop: float = 0.7
    decel_window_s: float = 0.5
    # Collision overlap
    collision_iou: float = 0.1
    collision_relative_speed: float = 0.5
    # Abnormal position
    aspect_change: float = 0.6
    min_aspect_history_s: float = 2.0
    heading_deviation_deg: float = 60.0
    # Confirmation
    stop_speed: float = 0.1
    confirm_s: float = 3.0
    confirm_max_drift: float = 0.5  # box heights over confirm_s
    candidate_ttl_s: float = 10.0
    # Queue check: a vehicle that stops among other stopped vehicles is waiting in traffic.
    queue_min_others: int = 2
    queue_max_speed: float = 0.3  # heights per second
    queue_radius: float = 5.0  # box heights around the stopped vehicle


TRIGGERS = ("sudden_deceleration", "collision", "abnormal_shape", "abnormal_heading")


def iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


@dataclass
class Candidate:
    """One possible accident. Triggers on any of its tracks are merged into it, so a
    crash that fires a collision and a deceleration trigger is one candidate. ``key``
    stays fixed after creation so the engine follows a single event."""

    key: str
    track_ids: set[int]
    triggered_at: float
    triggers: set[str] = field(default_factory=set)


class AccidentRule:
    name: ClassVar[EventType] = "accident"

    def __init__(self, settings: AccidentSettings | None = None) -> None:
        self.settings = settings or AccidentSettings()
        self.candidates: list[Candidate] = []

    def reset(self) -> None:
        self.candidates.clear()

    def _speed_before(self, track: TrackState, now: float) -> float:
        s = self.settings
        return track.norm_speed(s.moving_window_s, now - s.decel_window_s)

    def _single_triggers(self, track: TrackState, now: float, scene: Scene) -> set[str]:
        s = self.settings
        found: set[str] = set()
        before = self._speed_before(track, now)
        after = track.norm_speed(s.decel_window_s)
        if before > s.moving_speed and after < (1 - s.decel_drop) * before:
            found.add("sudden_deceleration")
        if track.age >= s.min_aspect_history_s:
            median = track.median_aspect_ratio()
            if median > 0 and abs(track.aspect_ratio() - median) / median > s.aspect_change:
                found.add("abnormal_shape")
        lane = scene.lane_at(track_point(track))
        heading = track.heading(s.decel_window_s)
        if (
            lane is not None
            and lane.direction is not None
            and heading is not None
            and after > s.moving_speed
        ):
            angle = np.degrees(np.arccos(np.clip(heading @ lane.direction, -1.0, 1.0)))
            # Beyond 120 degrees is wrong-way driving, a separate rule.
            if s.heading_deviation_deg < angle < 180 - s.heading_deviation_deg:
                found.add("abnormal_heading")
        return found

    def _collides(self, a: TrackState, b: TrackState, now: float) -> bool:
        s = self.settings
        if iou(a.box, b.box) <= s.collision_iou:
            return False
        w = s.decel_window_s
        relative = a.velocity(w, now - w) - b.velocity(w, now - w)
        height = (a.height(w) + b.height(w)) / 2
        if height <= 0 or np.linalg.norm(relative) / height <= s.collision_relative_speed:
            return False
        # They must have been closing in, not drifting apart after overlapping.
        offset = np.array(box_centre(b.box)) - np.array(box_centre(a.box))
        return float(relative @ offset) > 0

    def _confirmed(self, track: TrackState, candidate: Candidate) -> bool:
        s = self.settings
        if track.last_seen - candidate.triggered_at < s.confirm_s:
            return False
        if track.norm_speed(1.0) >= s.stop_speed:
            return False
        samples = track.window(s.confirm_s)
        if len(samples) < 2:
            return False
        start = np.array(box_centre(samples[0][1]))
        drift = max(np.linalg.norm(np.array(box_centre(b)) - start) for _, b in samples)
        return drift / max(track.height(s.confirm_s), 1e-6) < s.confirm_max_drift

    def _in_queue(self, track: TrackState, involved: set[int], tracks: list[TrackState]) -> bool:
        s = self.settings
        height = max(track.height(1.0), 1e-6)
        centre = np.array(box_centre(track.box))
        slow_neighbours = sum(
            1
            for other in tracks
            if other.track_id not in involved
            and np.linalg.norm(np.array(box_centre(other.box)) - centre) / height <= s.queue_radius
            and other.norm_speed(1.0) < s.queue_max_speed
        )
        return slow_neighbours >= s.queue_min_others

    def update(self, now: float, tracks: list[TrackState], scene: Scene) -> list[RuleSignal]:
        s = self.settings
        min_height = s.min_box_height * scene.frame_size[1]
        eligible = [t for t in tracks if t.age >= s.min_age_s and t.box[3] - t.box[1] >= min_height]
        by_id = {t.track_id: t for t in eligible}

        for track in eligible:
            found = self._single_triggers(track, now, scene)
            if found:
                self._open((track.track_id,), now, found)
        for i, a in enumerate(eligible):
            for b in eligible[i + 1 :]:
                if self._collides(a, b, now):
                    self._open(tuple(sorted((a.track_id, b.track_id))), now, {"collision"})

        signals = []
        for candidate in list(self.candidates):
            involved = [by_id[i] for i in sorted(candidate.track_ids) if i in by_id]
            stopped = [
                t
                for t in involved
                if self._confirmed(t, candidate)
                and not self._in_queue(t, candidate.track_ids, eligible)
            ]
            if stopped:
                signals.append(
                    RuleSignal(
                        event_type=self.name,
                        key=candidate.key,
                        track_ids=tuple(sorted(candidate.track_ids)),
                        region=union_box([t.box for t in involved]),
                        confidence=round(min(1.0, 0.4 + 0.2 * len(candidate.triggers)), 3),
                        details={"triggers": sorted(candidate.triggers)},
                    )
                )
            elif now - candidate.triggered_at > s.candidate_ttl_s:
                self.candidates.remove(candidate)
        return signals

    def _open(self, track_ids: tuple[int, ...], now: float, triggers: set[str]) -> None:
        for candidate in self.candidates:
            if candidate.track_ids & set(track_ids):
                candidate.track_ids |= set(track_ids)
                candidate.triggers |= triggers
                return
        key = "tracks:" + "-".join(map(str, track_ids)) + f"@{now:.2f}"
        self.candidates.append(Candidate(key, set(track_ids), now, set(triggers)))

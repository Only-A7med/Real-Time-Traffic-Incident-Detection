"""Stopped vehicle: a vehicle standing still on the road where stopping is not expected."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from incident_detection.events.base import EventType, RuleSettings, RuleSignal, track_point
from incident_detection.events.congestion import region_status
from incident_detection.scene.geometry import Scene
from incident_detection.tracking.store import TrackState, box_centre


@dataclass(frozen=True)
class StoppedVehicleSettings(RuleSettings):
    debounce_s: float = 1.0
    end_grace_s: float = 3.0
    cooldown_s: float = 60.0
    max_speed: float = 0.1  # heights per second, over speed_window_s
    speed_window_s: float = 1.0
    min_duration_s: float = 10.0
    max_displacement: float = 0.5  # box heights over min_duration_s
    # In a congestion region, this many other slow vehicles form a queue (a red light or
    # a jam), and a stopped vehicle in a queue is not an incident.
    queue_min_others: int = 2
    queue_max_speed: float = 0.3


def max_drift(track: TrackState, window_s: float) -> float:
    """Largest distance of the box centre from where it was at the window's start, in heights."""
    samples = track.window(window_s)
    if len(samples) < 2:
        return 0.0
    centres = np.array([box_centre(b) for _, b in samples])
    distances = np.linalg.norm(centres - centres[0], axis=1)
    return float(distances.max() / max(track.height(window_s), 1e-6))


class StoppedVehicleRule:
    name: ClassVar[EventType] = "stopped_vehicle"

    def __init__(self, settings: StoppedVehicleSettings | None = None) -> None:
        self.settings = settings or StoppedVehicleSettings()

    def _in_queue(self, track: TrackState, tracks: list[TrackState], scene: Scene) -> bool:
        s = self.settings
        point = track_point(track)
        for region in scene.congestion_at(point):
            status = region_status(region, tracks, s.queue_max_speed, s.speed_window_s)
            if status.congested:
                return True
            slow_others = [
                t
                for t in status.tracks
                if t.track_id != track.track_id
                and t.norm_speed(s.speed_window_s) < s.queue_max_speed
            ]
            if len(slow_others) >= s.queue_min_others:
                return True
        return False

    def update(self, now: float, tracks: list[TrackState], scene: Scene) -> list[RuleSignal]:
        s = self.settings
        signals = []
        for track in tracks:
            if track.age < s.min_duration_s:
                continue
            if track.norm_speed(s.speed_window_s) >= s.max_speed:
                continue
            drift = max_drift(track, s.min_duration_s)
            if drift >= s.max_displacement:
                continue
            if scene.stop_allowed_at(track_point(track)) or self._in_queue(track, tracks, scene):
                continue
            stillness = 1.0 - drift / s.max_displacement
            signals.append(
                RuleSignal(
                    event_type=self.name,
                    key=f"track:{track.track_id}",
                    track_ids=(track.track_id,),
                    region=track.box,
                    confidence=round(0.6 + 0.4 * stillness, 3),
                    details={"drift": round(drift, 3)},
                )
            )
        return signals

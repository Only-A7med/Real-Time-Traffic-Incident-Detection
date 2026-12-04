"""Wrong-way driving: sustained movement against a lane zone's direction of travel."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from incident_detection.events.base import EventType, RuleSettings, RuleSignal, track_point
from incident_detection.scene.geometry import Scene
from incident_detection.tracking.store import TrackState


@dataclass(frozen=True)
class WrongWaySettings(RuleSettings):
    debounce_s: float = 0.5
    end_grace_s: float = 2.0
    cooldown_s: float = 60.0
    min_speed: float = 0.3  # heights per second
    max_cosine: float = -0.5
    min_duration_s: float = 2.0
    min_displacement: float = 2.0  # box heights over min_duration_s
    # The heading is checked over these sub-windows across min_duration_s, so a brief
    # reversal (tracker jitter, an identity swap) does not count as sustained.
    checks: int = 3


class WrongWayRule:
    name: ClassVar[EventType] = "wrong_way"

    def __init__(self, settings: WrongWaySettings | None = None) -> None:
        self.settings = settings or WrongWaySettings()

    def _cosines(self, track: TrackState, direction: np.ndarray) -> list[float] | None:
        s = self.settings
        window = s.min_duration_s / s.checks
        cosines = []
        for i in range(s.checks):
            end = track.last_seen - i * window
            heading = track.heading(window, end)
            if heading is None or track.norm_speed(window, end) < s.min_speed:
                return None
            cosines.append(float(heading @ direction))
        return cosines

    def update(self, now: float, tracks: list[TrackState], scene: Scene) -> list[RuleSignal]:
        s = self.settings
        signals = []
        for track in tracks:
            if track.age < s.min_duration_s:
                continue
            lane = scene.lane_at(track_point(track))
            if lane is None or lane.direction is None:
                continue
            cosines = self._cosines(track, lane.direction)
            if cosines is None or max(cosines) >= s.max_cosine:
                continue
            if track.displacement(s.min_duration_s) < s.min_displacement:
                continue
            mean_cosine = float(np.mean(cosines))
            signals.append(
                RuleSignal(
                    event_type=self.name,
                    key=f"track:{track.track_id}",
                    track_ids=(track.track_id,),
                    region=track.box,
                    # -1 (exactly opposite) gives 1.0, the threshold gives 0.5.
                    confidence=round(
                        0.5 + 0.5 * (s.max_cosine - mean_cosine) / (s.max_cosine + 1), 3
                    ),
                    details={"lane": lane.name, "cosine": round(mean_cosine, 3)},
                )
            )
        return signals

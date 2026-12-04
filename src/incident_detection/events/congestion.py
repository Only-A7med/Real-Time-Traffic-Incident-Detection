"""Congestion: many slow vehicles in a congestion region for a sustained time."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from incident_detection.events.base import (
    EventType,
    RuleSettings,
    RuleSignal,
    track_point,
    union_box,
)
from incident_detection.scene.geometry import Region, Scene
from incident_detection.tracking.store import TrackState


@dataclass(frozen=True)
class CongestionSettings(RuleSettings):
    # The sustain and clear times of the rule are the engine's debounce and end grace.
    debounce_s: float = 15.0
    end_grace_s: float = 15.0
    cooldown_s: float = 30.0
    max_mean_speed: float = 0.3  # heights per second
    speed_window_s: float = 1.0


@dataclass(frozen=True)
class RegionStatus:
    count: int
    mean_speed: float
    congested: bool
    tracks: list[TrackState]


def region_status(
    region: Region, tracks: list[TrackState], max_mean_speed: float, window_s: float
) -> RegionStatus:
    inside = [t for t in tracks if region.contains(track_point(t))]
    if not inside:
        return RegionStatus(0, 0.0, False, [])
    mean_speed = float(np.mean([t.norm_speed(window_s) for t in inside]))
    congested = len(inside) >= region.capacity and mean_speed < max_mean_speed
    return RegionStatus(len(inside), mean_speed, congested, inside)


class CongestionRule:
    name: ClassVar[EventType] = "congestion"

    def __init__(self, settings: CongestionSettings | None = None) -> None:
        self.settings = settings or CongestionSettings()

    def update(self, now: float, tracks: list[TrackState], scene: Scene) -> list[RuleSignal]:
        s = self.settings
        signals = []
        for region in scene.congestion:
            status = region_status(region, tracks, s.max_mean_speed, s.speed_window_s)
            if not status.congested:
                continue
            # Confidence grows as the region fills beyond capacity and as traffic slows.
            fill = min(status.count / (2 * region.capacity), 1.0)
            slowness = 1.0 - status.mean_speed / s.max_mean_speed
            signals.append(
                RuleSignal(
                    event_type=self.name,
                    key=f"region:{region.name}",
                    track_ids=tuple(sorted(t.track_id for t in status.tracks)),
                    region=union_box([t.box for t in status.tracks]),
                    confidence=round(0.5 + 0.25 * fill + 0.25 * slowness, 3),
                    details={
                        "region": region.name,
                        "count": status.count,
                        "mean_speed": round(status.mean_speed, 3),
                    },
                )
            )
        return signals

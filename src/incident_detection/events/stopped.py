"""Stopped vehicle: a vehicle standing still on the road where stopping is not expected.

Most stopped vehicles are waiting: in a queue at a red light, at a bus stop, in a jam.
A vehicle that has stopped alone, or that heads a queue which built up behind it, is
different when nothing in front of it explains the stop. So the rule looks at where a
stopped vehicle is in its queue:

- in a queue (at least ``queue_min_others`` other slow vehicles nearby), a vehicle behind
  another stopped vehicle never raises on its own; with fewer neighbours it is judged as
  if alone;
- the front vehicle of a queue raises if it stopped before the vehicles behind it and
  the place ahead of it is neither a learned normal-stopping zone (where other vehicles
  have stopped and driven off before) nor a junction. The queue is attached to its
  alert, because those vehicles are stopped because of it;
- a vehicle stopped alone raises under the same condition about the place ahead.
"""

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
from incident_detection.events.congestion import region_status
from incident_detection.events.kinematics import (
    SlowTimer,
    heading_before_stop,
    max_drift,
    slow_neighbours,
)
from incident_detection.scene.geometry import Scene
from incident_detection.tracking.store import TrackState, box_centre

__all__ = ["StoppedVehicleRule", "StoppedVehicleSettings", "max_drift"]


@dataclass(frozen=True)
class StoppedVehicleSettings(RuleSettings):
    debounce_s: float = 1.0
    end_grace_s: float = 3.0
    cooldown_s: float = 60.0
    max_speed: float = 0.1  # heights per second, over speed_window_s
    speed_window_s: float = 1.0
    min_duration_s: float = 10.0
    max_displacement: float = 0.5  # box heights over min_duration_s
    # Other slow vehicles within queue_radius box heights form a queue with this one.
    queue_min_others: int = 2
    queue_max_speed: float = 0.3
    queue_radius: float = 6.0
    # The front vehicle must have stopped at least this much earlier than its followers.
    head_margin_s: float = 1.0
    # A stopped vehicle is ignored if the place ahead is a learned normal-stopping zone or
    # junction. Off for scenes without enough history to have learned anything.
    use_learned_zones: bool = True
    # Boxes shorter than this fraction of the frame height are not judged: a few pixels of
    # jitter on a distant car hide whether it is standing or crawling in a queue.
    min_box_height: float = 0.0
    # Boxes within this fraction of the frame size of the top, left or right edge are cut
    # off, mostly parked or waiting vehicles at the border; their position is unreliable.
    # The bottom edge is kept, where a vehicle close to the camera is often cut off.
    edge_margin: float = 0.0


def _along(track: TrackState, heading: np.ndarray) -> float:
    centre = np.asarray(box_centre(track.box))
    return float(centre @ heading)


class StoppedVehicleRule:
    name: ClassVar[EventType] = "stopped_vehicle"

    def __init__(self, settings: StoppedVehicleSettings | None = None) -> None:
        self.settings = settings or StoppedVehicleSettings()
        self._stopped = SlowTimer(self.settings.max_speed, self.settings.speed_window_s)
        self._slow = SlowTimer(self.settings.queue_max_speed, self.settings.speed_window_s)

    def _heading(self, track: TrackState, stopped_s: float, scene: Scene) -> np.ndarray | None:
        heading = heading_before_stop(track, stopped_s)
        if heading is not None:
            return heading
        lane = scene.lane_at(track_point(track))
        return None if lane is None else lane.direction

    def _judged(self, track: TrackState, scene: Scene) -> bool:
        s = self.settings
        width, height = scene.frame_size
        x1, y1, x2, _ = track.box
        if track.height() < s.min_box_height * height:
            return False
        if s.edge_margin <= 0:
            return True
        margin_x, margin_y = s.edge_margin * width, s.edge_margin * height
        return not (x1 <= margin_x or y1 <= margin_y or x2 >= width - margin_x)

    def update(self, now: float, tracks: list[TrackState], scene: Scene) -> list[RuleSignal]:
        s = self.settings
        self._stopped.update(tracks)
        self._slow.update(tracks)
        signals = []
        for track in tracks:
            if track.age < s.min_duration_s or not self._judged(track, scene):
                continue
            if track.norm_speed(s.speed_window_s) >= s.max_speed:
                continue
            drift = max_drift(track, s.min_duration_s)
            if drift >= s.max_displacement:
                continue
            point = track_point(track)
            if scene.stop_allowed_at(point):
                continue
            stopped_s = self._stopped.duration(track)
            heading = self._heading(track, stopped_s, scene)
            memory = scene.memory
            learned = s.use_learned_zones and memory is not None
            if learned and memory.stopping_expected(point, heading):  # type: ignore[union-attr]
                continue
            if any(
                region_status(region, tracks, s.queue_max_speed, s.speed_window_s).congested
                for region in scene.congestion_at(point)
            ):
                continue  # a jam is reported as congestion, not vehicle by vehicle
            queue = slow_neighbours(track, tracks, s.queue_radius, s.queue_max_speed)
            members: list[TrackState] = []
            if len(queue) >= s.queue_min_others:
                if heading is None:
                    continue
                own = _along(track, heading)
                margin = 0.3 * track.height()
                if any(_along(q, heading) > own + margin for q in queue):
                    continue  # someone is ahead: this vehicle is waiting behind them
                own_slow = self._slow.duration(track)
                if any(self._slow.duration(q) > own_slow - s.head_margin_s
                       for q in queue):  # fmt: skip
                    continue  # the queue was there first
                members = queue
            stillness = 1.0 - drift / s.max_displacement
            track_ids = (track.track_id, *sorted(q.track_id for q in members))
            signals.append(
                RuleSignal(
                    event_type=self.name,
                    key=f"track:{track.track_id}",
                    track_ids=track_ids,
                    region=union_box([track.box, *(q.box for q in members)]),
                    confidence=round(0.6 + 0.4 * stillness, 3),
                    details={
                        "drift": round(drift, 3),
                        "stopped_s": round(stopped_s, 1),
                        "queue": len(members),
                        "subject_box": [round(v, 1) for v in track.box],
                    },
                )
            )
        return signals

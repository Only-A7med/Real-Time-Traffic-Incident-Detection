"""Track measurements shared by several rules and by the accident classifier."""

from __future__ import annotations

import numpy as np

from incident_detection.tracking.store import TrackState, box_centre

STEP_S = 0.5


def stopped_for(track: TrackState, max_speed: float, cap_s: float = 60.0) -> float:
    """How long the track has been slower than ``max_speed`` (heights per second), up to
    ``cap_s``; 0 if it is moving now."""
    end = track.last_seen
    t = end
    while t - track.first_seen > 1.0 and end - t < cap_s:
        if track.norm_speed(1.0, t) >= max_speed:
            break
        t -= STEP_S
    return end - t


class SlowTimer:
    """When each track last became slower than ``max_speed``, updated once per frame, so
    a rule can ask how long a vehicle has been stopped without rescanning its history."""

    def __init__(self, max_speed: float, window_s: float = 1.0) -> None:
        self.max_speed = max_speed
        self.window_s = window_s
        self._since: dict[int, float] = {}

    def update(self, tracks: list[TrackState]) -> None:
        alive = set()
        for track in tracks:
            alive.add(track.track_id)
            if track.norm_speed(self.window_s) < self.max_speed:
                # The speed is measured over the last window, so the stop began about
                # that long before it was first seen.
                start = max(track.first_seen, track.last_seen - self.window_s)
                self._since.setdefault(track.track_id, start)
            else:
                self._since.pop(track.track_id, None)
        for track_id in [t for t in self._since if t not in alive]:
            del self._since[track_id]

    def duration(self, track: TrackState) -> float:
        since = self._since.get(track.track_id)
        return 0.0 if since is None else track.last_seen - since


def heading_before_stop(track: TrackState, stopped_s: float, window_s: float = 2.0):
    """Direction of travel in the seconds before the track stopped, or None."""
    return track.heading(window_s, track.last_seen - stopped_s)


def max_drift(track: TrackState, window_s: float) -> float:
    """Largest distance of the box centre from where it was at the window's start, in heights."""
    samples = track.window(window_s)
    if len(samples) < 2:
        return 0.0
    centres = np.array([box_centre(b) for _, b in samples])
    distances = np.linalg.norm(centres - centres[0], axis=1)
    return float(distances.max() / max(track.height(window_s), 1e-6))


def centre_distance(a: TrackState, b: TrackState) -> float:
    ca, cb = box_centre(a.box), box_centre(b.box)
    return float(np.hypot(ca[0] - cb[0], ca[1] - cb[1]))


def slow_neighbours(
    track: TrackState, tracks: list[TrackState], radius: float, max_speed: float
) -> list[TrackState]:
    """Other slow tracks within ``radius`` box heights of ``track``."""
    reach = radius * max(track.height(), 1e-6)
    return [
        t
        for t in tracks
        if t.track_id != track.track_id
        and t.norm_speed(1.0) < max_speed
        and centre_distance(track, t) <= reach
    ]

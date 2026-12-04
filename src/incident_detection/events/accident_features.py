"""Window features of a vehicle that has just stopped, for the accident classifier.

A vehicle becomes a *candidate* once it is slow after having moved in the last few
seconds. For each candidate the features describe its own motion (how fast it was going,
how hard it stopped, whether its heading or shape changed), its most overlapping
neighbour (how much their boxes overlapped, how fast they were closing, whether that
vehicle stopped too), the traffic around it (how many neighbours stopped after it did,
whether it heads a queue) and the place (a learned normal-stopping zone or junction
ahead, a lane direction it disagrees with).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from incident_detection.events.kinematics import SlowTimer, centre_distance
from incident_detection.scene.geometry import Scene
from incident_detection.tracking.store import TrackState, bottom_centre, box_centre

Box = tuple[float, float, float, float]

FEATURES = (
    "speed_before",
    "speed_now",
    "drop_ratio",
    "max_decel",
    "stopped_s",
    "heading_change",
    "aspect_change",
    "box_height",
    "partner_iou",
    "partner_closing",
    "partner_stopped_s",
    "partner_drop",
    "neighbours",
    "slow_neighbour_share",
    "stopped_after",
    "queue_head",
    "stop_zone_ahead",
    "lane_cosine",
    "stitched",
    "stitch_gap_s",
)


@dataclass(frozen=True)
class CandidateSettings:
    slow_speed: float = 0.3  # heights per second: the vehicle counts as stopping
    moving_speed: float = 0.5  # it must have been at least this fast...
    lookback_s: float = 6.0  # ...within this many seconds
    step_s: float = 0.5
    min_age_s: float = 2.0
    neighbour_radius: float = 5.0  # box heights
    max_stopped_s: float = 30.0
    # A new track starting within stitch_radius box heights of where a track was lost up
    # to stitch_s earlier continues it: trackers often lose a vehicle during the impact.
    stitch_s: float = 3.0
    stitch_radius: float = 1.5


def continued(parent: TrackState, track: TrackState) -> TrackState:
    """``track`` with ``parent``'s history in front of its own, under ``track``'s id."""
    joined = TrackState(track.track_id, max_samples=parent.history.maxlen or 1500)
    for timestamp, box in (*parent.history, *track.history):
        joined.history.append((timestamp, box))
    joined.classes.update(track.classes)
    return joined


def iou(a: Box, b: Box) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def box_at(track: TrackState, t: float) -> Box | None:
    """The track's last box at or before ``t``."""
    found = None
    for timestamp, box in track.history:
        if timestamp > t:
            break
        found = box
    return found


def _speeds(track: TrackState, now: float, s: CandidateSettings) -> list[float]:
    times = np.arange(now - s.lookback_s, now + 1e-6, s.step_s)
    return [track.norm_speed(1.0, float(t)) for t in times if t - track.first_seen >= 1.0]


def _angle(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None:
        return 0.0
    return float(np.degrees(np.arccos(np.clip(float(a @ b), -1.0, 1.0))))


def is_candidate(track: TrackState, now: float, s: CandidateSettings) -> bool:
    if track.age < s.min_age_s or track.norm_speed(1.0) >= s.slow_speed:
        return False
    speeds = _speeds(track, now, s)
    return bool(speeds) and max(speeds) >= s.moving_speed


def candidate_features(
    track: TrackState,
    tracks: list[TrackState],
    scene: Scene,
    now: float,
    slow: SlowTimer,
    s: CandidateSettings,
    stitch_gap_s: float | None = None,
) -> tuple[dict[str, float], int | None]:
    """The feature row of one candidate and the id of its most overlapping neighbour.
    ``stitch_gap_s`` is the gap to the lost track ``track`` continues, if it does."""
    speeds = _speeds(track, now, s)
    speed_before = max(speeds)
    speed_now = track.norm_speed(1.0)
    decel = [max(0.0, (a - b) / s.step_s) for a, b in zip(speeds, speeds[1:], strict=False)]
    stopped_s = min(slow.duration(track), s.max_stopped_s)
    stop_time = now - stopped_s
    heading_moving = track.heading(1.5, stop_time - 1.0)
    heading_last = track.heading(1.0, stop_time)
    median_aspect = track.median_aspect_ratio()
    aspect_change = abs(track.aspect_ratio(0.5) - median_aspect) / max(median_aspect, 1e-6)
    height = track.height()

    others = [t for t in tracks if t.track_id != track.track_id]
    partner, partner_iou, closing = None, 0.0, 0.0
    times = np.arange(now - s.lookback_s, now + 1e-6, s.step_s)
    for other in others:
        if centre_distance(track, other) > 3 * height:
            continue
        for t in times:
            a, b = box_at(track, float(t)), box_at(other, float(t))
            if a is None or b is None:
                continue
            overlap = iou(a, b)
            if overlap > partner_iou:
                rel = track.velocity(1.0, float(t)) - other.velocity(1.0, float(t))
                partner, partner_iou = other, overlap
                closing = float(np.linalg.norm(rel)) / max(height, 1e-6)
    partner_stopped = min(slow.duration(partner), s.max_stopped_s) if partner else 0.0
    partner_drop = 0.0
    if partner is not None:
        partner_speeds = _speeds(partner, now, s)
        if partner_speeds and max(partner_speeds) > 0:
            partner_drop = 1.0 - partner.norm_speed(1.0) / max(partner_speeds)

    reach = s.neighbour_radius * height
    near = [t for t in others if centre_distance(track, t) <= reach]
    slow_near = [t for t in near if t.norm_speed(1.0) < s.slow_speed]
    stopped_after = sum(1 for t in slow_near if slow.duration(t) < stopped_s - 0.5)
    heading = heading_moving if heading_moving is not None else heading_last
    queue_head = 1.0
    if heading is not None:
        own = float(np.asarray(box_centre(track.box)) @ heading)
        if any(float(np.asarray(box_centre(t.box)) @ heading) > own + 0.3 * height
               for t in slow_near):  # fmt: skip
            queue_head = 0.0
    point = bottom_centre(track.box)
    stop_zone = 0.0
    if scene.memory is not None and scene.memory.stopping_expected(point, heading):
        stop_zone = 1.0
    lane = scene.lane_at(point)
    lane_cosine = 1.0
    if lane is not None and lane.direction is not None and heading is not None:
        lane_cosine = float(heading @ lane.direction)

    row = {
        "speed_before": speed_before,
        "speed_now": speed_now,
        "drop_ratio": 1.0 - speed_now / max(speed_before, 1e-6),
        "max_decel": max(decel) if decel else 0.0,
        "stopped_s": stopped_s,
        "heading_change": _angle(heading_moving, heading_last),
        "aspect_change": aspect_change,
        "box_height": height / scene.frame_size[1],
        "partner_iou": partner_iou,
        "partner_closing": closing,
        "partner_stopped_s": partner_stopped,
        "partner_drop": partner_drop,
        "neighbours": float(len(near)),
        "slow_neighbour_share": len(slow_near) / len(near) if near else 0.0,
        "stopped_after": float(stopped_after),
        "queue_head": queue_head,
        "stop_zone_ahead": stop_zone,
        "lane_cosine": lane_cosine,
        "stitched": float(stitch_gap_s is not None),
        "stitch_gap_s": stitch_gap_s or 0.0,
    }
    return row, (partner.track_id if partner is not None and partner_iou > 0 else None)

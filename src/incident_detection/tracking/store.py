"""Per-track history and the kinematics the event rules work from.

Speeds are normalised by the vehicle's own box height (heights per second). A car near
the camera and one far away then have comparable numbers without camera calibration,
and the same thresholds work at any resolution.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np

from incident_detection.tracking.tracker import TrackedBox

Box = tuple[float, float, float, float]

# Below this speed (heights per second) a heading is mostly tracker jitter.
MIN_HEADING_SPEED = 0.05


def box_centre(box: Box) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def bottom_centre(box: Box) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2, box[3])


@dataclass
class TrackState:
    track_id: int
    max_samples: int = 1500
    history: deque[tuple[float, Box]] = field(init=False)
    classes: Counter[int] = field(default_factory=Counter)
    scores: deque[float] = field(init=False)
    # Several rules ask for the same speeds and heights of a track within one frame; the
    # results are kept until the next sample arrives.
    _cache: dict[tuple, object] = field(init=False, repr=False, default_factory=dict)

    def __post_init__(self) -> None:
        self.history = deque(maxlen=self.max_samples)
        self.scores = deque(maxlen=self.max_samples)

    def add(self, timestamp: float, box: Box, class_id: int, score: float) -> None:
        self.history.append((timestamp, box))
        self.classes[class_id] += 1
        self.scores.append(score)
        self._cache.clear()

    @property
    def class_id(self) -> int:
        """Majority class over the track's life; single-frame class flips are common."""
        return self.classes.most_common(1)[0][0]

    @property
    def first_seen(self) -> float:
        return self.history[0][0]

    @property
    def last_seen(self) -> float:
        return self.history[-1][0]

    @property
    def box(self) -> Box:
        return self.history[-1][1]

    @property
    def age(self) -> float:
        return self.last_seen - self.first_seen

    def window(self, window_s: float, end: float | None = None) -> list[tuple[float, Box]]:
        """Samples in [end - window_s, end]; ``end`` defaults to the last sample."""
        end = self.last_seen if end is None else end
        start = end - window_s
        # Walk back from the newest sample: rules ask for short windows on long histories.
        samples = []
        for t, b in reversed(self.history):
            if t < start - 1e-9:
                break
            if t <= end + 1e-9:
                samples.append((t, b))
        samples.reverse()
        return samples

    def height(self, window_s: float = 1.0, end: float | None = None) -> float:
        key = ("height", window_s, end)
        if key not in self._cache:
            samples = self.window(window_s, end) or [self.history[-1]]
            self._cache[key] = float(np.median([b[3] - b[1] for _, b in samples]))
        return self._cache[key]  # type: ignore[return-value]

    def velocity(self, window_s: float = 1.0, end: float | None = None) -> np.ndarray:
        """Least-squares slope of the box centre over the window, pixels per second.

        A fit over all samples is far less sensitive to one jittery box than the
        difference between the first and last sample.
        """
        key = ("velocity", window_s, end)
        if key not in self._cache:
            self._cache[key] = self._velocity(window_s, end)
        return self._cache[key].copy()  # type: ignore[attr-defined]

    def _velocity(self, window_s: float, end: float | None) -> np.ndarray:
        samples = self.window(window_s, end)
        if len(samples) < 2:
            return np.zeros(2)
        times = np.array([t for t, _ in samples])
        if times[-1] - times[0] <= 0:
            return np.zeros(2)
        centres = np.array([box_centre(b) for _, b in samples])
        times = times - times.mean()
        denominator = float((times**2).sum())
        return (times[:, None] * (centres - centres.mean(axis=0))).sum(axis=0) / denominator

    def norm_speed(self, window_s: float = 1.0, end: float | None = None) -> float:
        """Speed in box heights per second."""
        height = self.height(window_s, end)
        if height <= 0:
            return 0.0
        return float(np.linalg.norm(self.velocity(window_s, end)) / height)

    def heading(self, window_s: float = 1.0, end: float | None = None) -> np.ndarray | None:
        """Unit direction of motion, or None while the track is close to standing still."""
        if self.norm_speed(window_s, end) < MIN_HEADING_SPEED:
            return None
        velocity = self.velocity(window_s, end)
        return velocity / np.linalg.norm(velocity)

    def displacement(self, window_s: float, end: float | None = None) -> float:
        """Straight-line distance travelled over the window, in box heights."""
        samples = self.window(window_s, end)
        if len(samples) < 2:
            return 0.0
        first = np.array(box_centre(samples[0][1]))
        last = np.array(box_centre(samples[-1][1]))
        return float(np.linalg.norm(last - first) / max(self.height(window_s, end), 1e-6))

    def aspect_ratio(self, window_s: float = 0.5, end: float | None = None) -> float:
        samples = self.window(window_s, end) or [self.history[-1]]
        return float(np.median([(b[2] - b[0]) / max(b[3] - b[1], 1e-6) for _, b in samples]))

    def median_aspect_ratio(self) -> float:
        key = ("median_aspect",)
        if key not in self._cache:
            self._cache[key] = float(
                np.median([(b[2] - b[0]) / max(b[3] - b[1], 1e-6) for _, b in self.history])
            )
        return self._cache[key]  # type: ignore[return-value]


class TrackStore:
    """Holds every live track; tracks unseen for ``max_lost_s`` are dropped."""

    def __init__(self, max_lost_s: float = 2.0, max_samples: int = 1500) -> None:
        self.max_lost_s = max_lost_s
        self.max_samples = max_samples
        self.tracks: dict[int, TrackState] = {}

    def update(self, now: float, boxes: list[TrackedBox]) -> list[TrackState]:
        """Add this frame's tracked boxes; return the tracks seen in this frame."""
        current = []
        for item in boxes:
            track = self.tracks.get(item.track_id)
            if track is None:
                track = TrackState(item.track_id, max_samples=self.max_samples)
                self.tracks[item.track_id] = track
            track.add(now, item.box, item.class_id, item.score)
            current.append(track)
        for track_id in [k for k, t in self.tracks.items() if now - t.last_seen > self.max_lost_s]:
            del self.tracks[track_id]
        return current

    def reset(self) -> None:
        self.tracks.clear()

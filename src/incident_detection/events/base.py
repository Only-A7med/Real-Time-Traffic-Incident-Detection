"""Types shared by the event rules and the engine."""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from typing import Any, ClassVar, Literal, Protocol, TypeVar

from incident_detection.scene.geometry import Scene
from incident_detection.tracking.store import TrackState, bottom_centre

Box = tuple[float, float, float, float]
EventType = Literal["stopped_vehicle", "accident", "wrong_way", "congestion"]
EVENT_TYPES: tuple[EventType, ...] = ("stopped_vehicle", "accident", "wrong_way", "congestion")


@dataclass(frozen=True)
class RuleSettings:
    """Lifecycle settings every rule has; each rule adds its own thresholds.

    debounce_s: the signal must persist this long before an event starts.
    end_grace_s: the event ends once the signal has been absent this long.
    cooldown_s: after an event ends, the same key cannot start a new one for this long.
    """

    debounce_s: float = 1.0
    end_grace_s: float = 2.0
    cooldown_s: float = 30.0


S = TypeVar("S", bound=RuleSettings)


def with_overrides(settings: S, overrides: dict[str, float] | None) -> S:
    """Return ``settings`` with the given fields replaced; unknown names are an error."""
    if not overrides:
        return settings
    known = {f.name for f in fields(settings)}
    unknown = set(overrides) - known
    if unknown:
        raise ValueError(f"unknown thresholds for {type(settings).__name__}: {sorted(unknown)}")
    return replace(settings, **overrides)


@dataclass(frozen=True)
class RuleSignal:
    """A rule's finding in one frame. ``key`` identifies what the signal is about (a
    track, a pair of tracks or a region) so the engine can follow it over time."""

    event_type: EventType
    key: str
    track_ids: tuple[int, ...]
    region: Box
    confidence: float
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class Event:
    event_id: str
    event_type: EventType
    camera_id: str
    start_ts: float
    end_ts: float | None
    track_ids: list[int]
    region: Box
    confidence: float
    clip_path: str | None = None
    details: dict[str, Any] = field(default_factory=dict)
    # When the alert was raised: start_ts plus the rule's debounce. start_ts says when the
    # condition began, raised_ts when an operator could first know about it.
    raised_ts: float | None = None
    # Events about the same incident (a crashed car, the queue behind it, a second rule
    # firing on the same vehicles) share one incident and one alert: only the first is
    # alerted, the others are attached to it.
    incident_id: str | None = None
    alerted: bool = True
    # The region when the alert was raised; ``region`` keeps following the event.
    raised_region: Box | None = None


class EventRule(Protocol):
    name: ClassVar[EventType]
    settings: RuleSettings

    def update(self, now: float, tracks: list[TrackState], scene: Scene) -> list[RuleSignal]: ...


def union_box(boxes: list[Box]) -> Box:
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def track_point(track: TrackState) -> tuple[float, float]:
    """Where a vehicle touches the road: the bottom-centre of its box."""
    return bottom_centre(track.box)

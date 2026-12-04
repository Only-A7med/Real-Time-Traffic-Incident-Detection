"""Turns per-frame rule signals into events with a start, updates and an end.

A signal must persist for the rule's debounce time before an event starts, the event
ends once the signal has been absent for the end grace time, and the same key cannot
start the same event type again within the cooldown.

Stopped-vehicle and accident events that are close in space and time are one incident:
a crash usually produces an accident event, stopped-vehicle events for the vehicles
involved and a queue behind them. Only the first event of an incident raises an alert;
later ones are attached to it, and an accident joining a stopped-vehicle incident
upgrades that incident to an accident.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml

from incident_detection.events.accident import AccidentRule, AccidentSettings
from incident_detection.events.base import (
    EVENT_TYPES,
    Event,
    EventRule,
    RuleSignal,
    track_point,
    union_box,
    with_overrides,
)
from incident_detection.events.congestion import CongestionRule, CongestionSettings
from incident_detection.events.stopped import StoppedVehicleRule, StoppedVehicleSettings
from incident_detection.events.wrong_way import WrongWayRule, WrongWaySettings
from incident_detection.scene.geometry import Scene
from incident_detection.scene.memory import SceneMemory
from incident_detection.tracking.store import TrackState

# "upgraded": an alerted incident changed type because a more serious event joined it.
Phase = Literal["started", "updated", "upgraded", "ended"]

# Tracks younger than this are too noisy for any rule (ARCHITECTURE.md).
MIN_TRACK_AGE_S = 1.0

# A pending signal may drop out for this long (a missed detection, a count dipping by
# one) without restarting its debounce clock.
PENDING_GAP_S = 1.0

# Event types grouped into incidents, most severe last.
INCIDENT_TYPES = ("stopped_vehicle", "accident")
# An event joins an incident whose events were active up to this long ago...
INCIDENT_GAP_S = 20.0
# ...and whose area, grown by this fraction of its size on each side, touches its own.
INCIDENT_MARGIN = 0.5


@dataclass(frozen=True)
class EventUpdate:
    phase: Phase
    event: Event


@dataclass
class _Pending:
    first_seen: float
    last_seen: float
    signal: RuleSignal


@dataclass
class _Active:
    event: Event
    last_seen: float


@dataclass
class _Incident:
    primary: Event
    box: tuple[float, float, float, float]
    track_ids: set[int]
    last_active: float


def _grown(box: tuple[float, float, float, float], margin: float):
    w, h = box[2] - box[0], box[3] - box[1]
    return (box[0] - margin * w, box[1] - margin * h, box[2] + margin * w, box[3] + margin * h)


def _touch(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    return a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]


def build_rules(
    overrides: dict[str, dict[str, float]] | None = None,
    enabled: tuple[str, ...] = EVENT_TYPES,
) -> list[EventRule]:
    """The four rules with default thresholds, replaced by ``overrides`` per rule name."""
    overrides = overrides or {}
    unknown = set(overrides) - set(EVENT_TYPES)
    if unknown:
        raise ValueError(f"thresholds for unknown rules: {sorted(unknown)}")
    rules: list[EventRule] = []
    if "stopped_vehicle" in enabled:
        settings = with_overrides(StoppedVehicleSettings(), overrides.get("stopped_vehicle"))
        rules.append(StoppedVehicleRule(settings))
    if "accident" in enabled:
        rules.append(AccidentRule(with_overrides(AccidentSettings(), overrides.get("accident"))))
    if "wrong_way" in enabled:
        rules.append(WrongWayRule(with_overrides(WrongWaySettings(), overrides.get("wrong_way"))))
    if "congestion" in enabled:
        settings = with_overrides(CongestionSettings(), overrides.get("congestion"))
        rules.append(CongestionRule(settings))
    return rules


def load_thresholds(path: Path | None) -> dict[str, dict[str, float]]:
    if path is None or not path.is_file():
        return {}
    with path.open(encoding="utf-8") as handle:
        content = yaml.safe_load(handle) or {}
    return content.get("thresholds", content)


def merge_thresholds(
    base: dict[str, dict[str, float]], scene: dict[str, dict[str, float]]
) -> dict[str, dict[str, float]]:
    """Scene-level thresholds win over the global file, field by field."""
    merged = {rule: dict(values) for rule, values in base.items()}
    for rule, values in scene.items():
        merged.setdefault(rule, {}).update(values)
    return merged


class EventEngine:
    def __init__(self, scene: Scene, rules: list[EventRule], camera_id: str | None = None) -> None:
        self.scene = scene
        self.rules = rules
        self.camera_id = camera_id or scene.camera_id
        if scene.memory is None:
            scene.memory = SceneMemory(scene.frame_size)
        self._pending: dict[tuple[str, str], _Pending] = {}
        self._active: dict[tuple[str, str], _Active] = {}
        self._cooldown_until: dict[tuple[str, str], float] = {}
        self._incidents: list[_Incident] = []
        self.finished: list[Event] = []

    def _join_incident(self, event: Event, now: float) -> EventUpdate | None:
        """Attach ``event`` to an open incident it belongs to, or open a new one. Returns
        the update to emit: the new alert, or the upgraded incident, or None."""
        if event.event_type not in INCIDENT_TYPES:
            return EventUpdate("started", event)
        self._incidents = [i for i in self._incidents if now - i.last_active <= INCIDENT_GAP_S]
        for incident in self._incidents:
            shared = incident.track_ids & set(event.track_ids)
            near = _touch(_grown(incident.box, INCIDENT_MARGIN), event.region)
            if not (shared or near):
                continue
            event.incident_id = incident.primary.event_id
            event.alerted = False
            incident.box = union_box([incident.box, event.region])
            incident.track_ids |= set(event.track_ids)
            incident.last_active = now
            primary = incident.primary
            rank = INCIDENT_TYPES.index
            if rank(event.event_type) > rank(primary.event_type):
                primary.details["upgraded_from"] = primary.event_type
                primary.event_type = event.event_type
                primary.confidence = max(primary.confidence, event.confidence)
                return EventUpdate("upgraded", primary)
            return None
        event.incident_id = event.event_id
        self._incidents.append(_Incident(event, event.region, set(event.track_ids), now))
        return EventUpdate("started", event)

    def _touch_incident(self, event: Event, now: float) -> None:
        for incident in self._incidents:
            if incident.primary.event_id == event.incident_id:
                incident.last_active = now
                incident.box = union_box([incident.box, event.region])
                incident.track_ids |= set(event.track_ids)

    @property
    def active_events(self) -> list[Event]:
        return [a.event for a in self._active.values()]

    def eligible(self, tracks: list[TrackState]) -> list[TrackState]:
        return [
            t for t in tracks if t.age >= MIN_TRACK_AGE_S and self.scene.on_road(track_point(t))
        ]

    def update(self, now: float, tracks: list[TrackState]) -> list[EventUpdate]:
        eligible = self.eligible(tracks)
        if self.scene.memory is not None:
            self.scene.memory.update(now, eligible)
        updates: list[EventUpdate] = []
        seen: set[tuple[str, str]] = set()
        settings = {rule.name: rule.settings for rule in self.rules}

        for rule in self.rules:
            for signal in rule.update(now, eligible, self.scene):
                key = (signal.event_type, signal.key)
                seen.add(key)
                active = self._active.get(key)
                if active is not None:
                    active.last_seen = now
                    event = active.event
                    event.confidence = max(event.confidence, signal.confidence)
                    event.region = signal.region
                    event.track_ids = sorted(set(event.track_ids) | set(signal.track_ids))
                    upgraded = event.details.get("upgraded_from")
                    event.details = dict(signal.details)
                    if upgraded:
                        event.details["upgraded_from"] = upgraded
                    self._touch_incident(event, now)
                    if event.alerted:
                        updates.append(EventUpdate("updated", event))
                    continue
                if now < self._cooldown_until.get(key, float("-inf")):
                    continue
                pending = self._pending.get(key)
                if pending is None:
                    pending = _Pending(now, now, signal)
                    self._pending[key] = pending
                pending.last_seen = now
                pending.signal = signal
                if now - pending.first_seen >= rule.settings.debounce_s:
                    event = Event(
                        event_id=uuid.uuid4().hex[:12],
                        event_type=signal.event_type,
                        camera_id=self.camera_id,
                        start_ts=pending.first_seen,
                        end_ts=None,
                        track_ids=list(signal.track_ids),
                        region=signal.region,
                        confidence=signal.confidence,
                        details=dict(signal.details),
                        raised_ts=now,
                        raised_region=signal.region,
                    )
                    self._active[key] = _Active(event, now)
                    del self._pending[key]
                    update = self._join_incident(event, now)
                    if update is not None:
                        updates.append(update)

        for key in [k for k, p in self._pending.items() if now - p.last_seen > PENDING_GAP_S]:
            del self._pending[key]

        for key, active in list(self._active.items()):
            rule_settings = settings[key[0]]
            if key in seen or now - active.last_seen < rule_settings.end_grace_s:
                continue
            active.event.end_ts = active.last_seen
            self._cooldown_until[key] = now + rule_settings.cooldown_s
            self.finished.append(active.event)
            del self._active[key]
            if active.event.alerted:
                updates.append(EventUpdate("ended", active.event))
        return updates

    def close(self) -> list[EventUpdate]:
        """End every active event, for the end of a video."""
        updates = []
        for key, active in list(self._active.items()):
            active.event.end_ts = active.last_seen
            self.finished.append(active.event)
            del self._active[key]
            if active.event.alerted:
                updates.append(EventUpdate("ended", active.event))
        self._pending.clear()
        return updates

"""Synthetic tracks and scenes for testing the event rules without video."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from incident_detection.events.base import EventRule
from incident_detection.events.engine import EventEngine, EventUpdate
from incident_detection.scene.geometry import Region, Scene
from incident_detection.tracking.store import TrackState, TrackStore
from incident_detection.tracking.tracker import TrackedBox

FPS = 25.0
Path = Callable[[float], tuple[float, float] | None]  # time -> box centre, or None if absent


def box_at(centre: tuple[float, float], height: float = 40.0, aspect: float = 1.5):
    x, y = centre
    width = height * aspect
    return (x - width / 2, y - height / 2, x + width / 2, y + height / 2)


def still(x: float, y: float, start: float = 0.0, end: float = 1e9) -> Path:
    return lambda t: (x, y) if start <= t <= end else None


def moving(x: float, y: float, vx: float, vy: float, start: float = 0.0, end: float = 1e9) -> Path:
    return lambda t: (x + vx * (t - start), y + vy * (t - start)) if start <= t <= end else None


def piecewise(*segments: tuple[float, Path]) -> Path:
    """Use each path from its start time on; segments sorted by start time."""

    def path(t: float):
        chosen = None
        for start, segment in segments:
            if t >= start:
                chosen = segment
        return chosen(t) if chosen else None

    return path


def track_from(path: Path, duration: float, height: float = 40.0, track_id: int = 1) -> TrackState:
    track = TrackState(track_id)
    for i in range(int(duration * FPS) + 1):
        t = i / FPS
        centre = path(t)
        if centre is not None:
            track.add(t, box_at(centre, height), 0, 0.9)
    return track


def rectangle(x1: float, y1: float, x2: float, y2: float) -> np.ndarray:
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=float)


def make_scene(
    lanes: list[Region] | None = None,
    congestion: list[Region] | None = None,
    stop_allowed: list[Region] | None = None,
) -> Scene:
    return Scene(
        camera_id="synthetic",
        frame_size=(1920, 1080),
        road=Region("road", rectangle(0, 0, 1920, 1080)),
        lanes=lanes or [],
        congestion=congestion or [],
        stop_allowed=stop_allowed or [],
    )


def simulate(
    paths: dict[int, Path],
    rules: list[EventRule],
    scene: Scene,
    duration: float,
    heights: dict[int, float] | None = None,
    aspects: dict[int, Callable[[float], float]] | None = None,
) -> list[EventUpdate]:
    """Run the engine frame by frame over synthetic paths; return every lifecycle update."""
    heights = heights or {}
    aspects = aspects or {}
    store = TrackStore()
    engine = EventEngine(scene, rules)
    updates: list[EventUpdate] = []
    for i in range(int(duration * FPS) + 1):
        t = i / FPS
        boxes = []
        for track_id, path in paths.items():
            centre = path(t)
            if centre is None:
                continue
            aspect = aspects[track_id](t) if track_id in aspects else 1.5
            box = box_at(centre, heights.get(track_id, 40.0), aspect)
            boxes.append(TrackedBox(track_id, box, 0.9, 0))
        tracks = store.update(t, boxes)
        updates.extend(engine.update(t, tracks))
    updates.extend(engine.close())
    return updates


def started(updates: list[EventUpdate], event_type: str | None = None) -> list:
    return [
        u.event
        for u in updates
        if u.phase == "started" and (event_type is None or u.event.event_type == event_type)
    ]

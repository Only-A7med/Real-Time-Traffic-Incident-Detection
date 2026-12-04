"""Overlay of boxes, track identities, scene zones and active events on a frame."""

from __future__ import annotations

import cv2
import numpy as np

from incident_detection.events.base import Event
from incident_detection.scene.geometry import Scene
from incident_detection.tracking.store import TrackState

CLASS_COLOURS = {0: (80, 200, 80), 1: (230, 160, 40), 2: (200, 120, 220), 3: (40, 170, 240)}
EVENT_COLOURS = {
    "stopped_vehicle": (0, 200, 255),
    "accident": (0, 0, 255),
    "wrong_way": (255, 0, 255),
    "congestion": (0, 140, 255),
}
LANE_COLOUR = (200, 200, 200)
CONGESTION_COLOUR = (0, 140, 255)
STOP_ALLOWED_COLOUR = (120, 220, 120)


def _polyline(image: np.ndarray, polygon: np.ndarray, colour, thickness: int = 1) -> None:
    points = polygon.astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(image, [points], isClosed=True, color=colour, thickness=thickness)


def draw_scene(image: np.ndarray, scene: Scene) -> None:
    _polyline(image, scene.road.polygon, (255, 255, 255), 1)
    for lane in scene.lanes:
        _polyline(image, lane.polygon, LANE_COLOUR, 1)
        if lane.direction is not None:
            centre = lane.polygon.mean(axis=0)
            tip = centre + lane.direction * 25
            cv2.arrowedLine(
                image,
                tuple(int(v) for v in centre),
                tuple(int(v) for v in tip),
                LANE_COLOUR,
                1,
                tipLength=0.4,
            )
    for region in scene.congestion:
        _polyline(image, region.polygon, CONGESTION_COLOUR, 1)
    for zone in scene.stop_allowed:
        _polyline(image, zone.polygon, STOP_ALLOWED_COLOUR, 1)


def draw_tracks(image: np.ndarray, tracks: list[TrackState], class_names: list[str]) -> None:
    for track in tracks:
        x1, y1, x2, y2 = (int(v) for v in track.box)
        colour = CLASS_COLOURS.get(track.class_id, (255, 255, 255))
        cv2.rectangle(image, (x1, y1), (x2, y2), colour, 1)
        name = class_names[track.class_id] if track.class_id < len(class_names) else "?"
        label = f"{track.track_id} {name}"
        cv2.putText(
            image,
            label,
            (x1, max(y1 - 3, 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            colour,
            1,
            cv2.LINE_AA,
        )


def draw_events(image: np.ndarray, events: list[Event]) -> None:
    for i, event in enumerate(events):
        colour = EVENT_COLOURS.get(event.event_type, (0, 0, 255))
        x1, y1, x2, y2 = (int(v) for v in event.region)
        cv2.rectangle(image, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), colour, 2)
        text = f"{event.event_type.replace('_', ' ')} {event.confidence:.2f}"
        cv2.putText(
            image,
            text,
            (x1, min(y2 + 16, image.shape[0] - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            colour,
            2,
            cv2.LINE_AA,
        )
        banner = f"ALERT: {event.event_type.replace('_', ' ')} (tracks {event.track_ids[:4]})"
        y = 22 + 22 * (i + 1)
        cv2.putText(
            image, banner, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv2.LINE_AA
        )
        cv2.putText(image, banner, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 1, cv2.LINE_AA)


def draw_status(image: np.ndarray, text: str) -> None:
    cv2.putText(image, text, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(
        image, text, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA
    )


def annotate(
    image: np.ndarray,
    scene: Scene,
    tracks: list[TrackState],
    events: list[Event],
    class_names: list[str],
    status: str = "",
) -> np.ndarray:
    out = image.copy()
    draw_scene(out, scene)
    draw_tracks(out, tracks, class_names)
    draw_events(out, events)
    if status:
        draw_status(out, status)
    return out

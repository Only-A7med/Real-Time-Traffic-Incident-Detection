"""Estimate each lane zone's direction of travel from observed tracks.

Directions are taken from the traffic itself so that a new camera needs only polygons,
not hand-measured vectors. For footage without lane zones, the road can be cut into a
grid and every cell with consistent traffic becomes a lane zone of its own.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from incident_detection.scene.geometry import Region, point_in_polygon, polygon_bounds

Point = tuple[float, float]


@dataclass(frozen=True)
class MotionSample:
    point: Point  # bottom-centre of the box
    heading: tuple[float, float]  # unit vector


@dataclass(frozen=True)
class DirectionEstimate:
    direction: tuple[float, float]
    # Length of the mean unit heading: 1 when every vehicle goes the same way, near 0
    # for a zone with traffic in both directions.
    consistency: float
    samples: int


def dominant_direction(headings: np.ndarray) -> DirectionEstimate | None:
    if len(headings) == 0:
        return None
    mean = headings.mean(axis=0)
    length = float(np.linalg.norm(mean))
    if length == 0:
        return None
    unit = mean / length
    return DirectionEstimate((float(unit[0]), float(unit[1])), length, len(headings))


def estimate_zone_directions(
    samples: list[MotionSample], zones: list[Region]
) -> dict[str, DirectionEstimate]:
    """Dominant direction per zone; zones with no moving samples are left out."""
    estimates = {}
    for zone in zones:
        headings = np.array(
            [s.heading for s in samples if zone.contains(s.point)], dtype=float
        ).reshape(-1, 2)
        estimate = dominant_direction(headings)
        if estimate is not None:
            estimates[zone.name] = estimate
    return estimates


def grid_lane_zones(
    road: np.ndarray,
    samples: list[MotionSample],
    rows: int = 6,
    cols: int = 8,
    min_samples: int = 30,
    min_consistency: float = 0.8,
) -> list[tuple[str, list[list[float]], DirectionEstimate]]:
    """Cut the road's bounding box into cells; keep cells with consistent traffic.

    A cell is kept only if its centre is on the road, it saw at least ``min_samples``
    moving samples and those agree on one direction. Cells straddling both directions of
    a two-way road fail the consistency test and are dropped rather than given a wrong
    direction.
    """
    x1, y1, x2, y2 = polygon_bounds(road)
    width, height = (x2 - x1) / cols, (y2 - y1) / rows
    points = np.array([s.point for s in samples], dtype=float).reshape(-1, 2)
    headings = np.array([s.heading for s in samples], dtype=float).reshape(-1, 2)
    zones = []
    for row in range(rows):
        for col in range(cols):
            left, top = x1 + col * width, y1 + row * height
            if not point_in_polygon((left + width / 2, top + height / 2), road):
                continue
            inside = (
                (points[:, 0] >= left)
                & (points[:, 0] < left + width)
                & (points[:, 1] >= top)
                & (points[:, 1] < top + height)
            )
            estimate = dominant_direction(headings[inside])
            if estimate is None or estimate.samples < min_samples:
                continue
            if estimate.consistency < min_consistency:
                continue
            polygon = [
                [round(left, 1), round(top, 1)],
                [round(left + width, 1), round(top, 1)],
                [round(left + width, 1), round(top + height, 1)],
                [round(left, 1), round(top + height, 1)],
            ]
            zones.append((f"cell_r{row}_c{col}", polygon, estimate))
    return zones

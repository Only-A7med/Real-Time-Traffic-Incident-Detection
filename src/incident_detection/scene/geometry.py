"""Scene geometry at run time: polygons, zone membership and lane directions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from incident_detection.config import SceneConfig

if TYPE_CHECKING:
    from incident_detection.scene.memory import SceneMemory

Point = tuple[float, float]


def point_in_polygon(point: Point, polygon: np.ndarray) -> bool:
    """Even-odd ray casting; points on an edge may fall either way."""
    x, y = point
    xs, ys = polygon[:, 0], polygon[:, 1]
    xs_next, ys_next = np.roll(xs, -1), np.roll(ys, -1)
    crosses = (ys > y) != (ys_next > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        x_at_y = xs + (y - ys) * (xs_next - xs) / (ys_next - ys)
    return bool(np.count_nonzero(crosses & (x < x_at_y)) % 2)


def polygon_bounds(polygon: np.ndarray) -> tuple[float, float, float, float]:
    return (
        float(polygon[:, 0].min()),
        float(polygon[:, 1].min()),
        float(polygon[:, 0].max()),
        float(polygon[:, 1].max()),
    )


@dataclass
class Region:
    name: str
    polygon: np.ndarray
    direction: np.ndarray | None = None
    capacity: int = 8
    bounds: tuple[float, float, float, float] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.bounds = polygon_bounds(self.polygon)

    def contains(self, point: Point) -> bool:
        # Learned lanes are a grid of up to a few hundred cells and every track is looked up
        # in them each frame; the bounding box rejects almost all cells without the
        # polygon test.
        x, y = point
        x1, y1, x2, y2 = self.bounds
        if x < x1 or x > x2 or y < y1 or y > y2:
            return False
        return point_in_polygon(point, self.polygon)


@dataclass
class Scene:
    camera_id: str
    frame_size: tuple[int, int]
    road: Region
    lanes: list[Region] = field(default_factory=list)
    congestion: list[Region] = field(default_factory=list)
    stop_allowed: list[Region] = field(default_factory=list)
    thresholds: dict[str, dict[str, float]] = field(default_factory=dict)
    # Normal-stopping zones and junctions learned while the camera runs; the event engine
    # creates and updates it.
    memory: SceneMemory | None = None

    @classmethod
    def from_config(cls, config: SceneConfig) -> Scene:
        def region(zone, **extra) -> Region:  # type: ignore[no-untyped-def]
            return Region(zone.name, np.asarray(zone.polygon, dtype=float), **extra)

        lanes = []
        for zone in config.lane_zones:
            direction = None
            if zone.direction is not None:
                vector = np.asarray(zone.direction, dtype=float)
                direction = vector / np.linalg.norm(vector)
            lanes.append(region(zone, direction=direction))
        return cls(
            camera_id=config.camera_id,
            frame_size=config.frame_size,
            road=Region("road", np.asarray(config.road_polygon, dtype=float)),
            lanes=lanes,
            congestion=[region(z, capacity=z.capacity) for z in config.congestion_regions],
            stop_allowed=[region(z) for z in config.stop_allowed_zones],
            thresholds=config.thresholds,
        )

    @classmethod
    def whole_frame(cls, camera_id: str, frame_size: tuple[int, int]) -> Scene:
        """A scene with the whole frame as road and no zones, for footage without a scene file."""
        width, height = frame_size
        polygon = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=float)
        return cls(camera_id, frame_size, Region("road", polygon))

    def on_road(self, point: Point) -> bool:
        return self.road.contains(point)

    def lane_at(self, point: Point) -> Region | None:
        for lane in self.lanes:
            if lane.contains(point):
                return lane
        return None

    def congestion_at(self, point: Point) -> list[Region]:
        return [r for r in self.congestion if r.contains(point)]

    def stop_allowed_at(self, point: Point) -> bool:
        return any(zone.contains(point) for zone in self.stop_allowed)

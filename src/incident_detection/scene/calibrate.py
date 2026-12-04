"""Fill in lane directions of a scene file from the first minutes of traffic.

With lane zones in the file, each zone gets the dominant direction of the tracks inside
it. Without lane zones, the road is cut into a grid and every cell with consistent
traffic becomes a lane zone.

Example:
    python -m incident_detection.scene.calibrate --scene configs/scenes/detrac/mvi_40712.yaml \
        --seconds 30
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import yaml

from incident_detection.config import SceneConfig, load_model_config, load_scene, read_yaml
from incident_detection.scene.calibration import (
    MotionSample,
    estimate_zone_directions,
    grid_lane_zones,
)
from incident_detection.scene.geometry import Region, Scene
from incident_detection.tracking.store import TrackStore, bottom_centre
from incident_detection.tracking.tracker import TrackedBox

REPO_ROOT = Path(__file__).resolve().parents[3]
MIN_SPEED = 0.3  # heights per second; slower tracks give unreliable headings
SAMPLE_EVERY = 5  # frames


def collect_samples(frames: Iterable[tuple[float, list[TrackedBox]]]) -> list[MotionSample]:
    """Moving-track headings from a stream of (timestamp, tracked boxes)."""
    store = TrackStore()
    samples = []
    for i, (timestamp, boxes) in enumerate(frames):
        tracks = store.update(timestamp, boxes)
        if i % SAMPLE_EVERY:
            continue
        for track in tracks:
            if track.age < 1.0 or track.norm_speed(1.0) < MIN_SPEED:
                continue
            heading = track.heading(1.0)
            if heading is not None:
                samples.append(
                    MotionSample(bottom_centre(track.box), (float(heading[0]), float(heading[1])))
                )
    return samples


def learn_lanes(scene: Scene, frames: Iterable[tuple[float, list[TrackedBox]]]) -> int:
    """Fill a scene without lane zones with grid zones learned from tracked traffic, as a
    new camera does during its first seconds. Returns the number of zones found."""
    zones = grid_lane_zones(scene.road.polygon, collect_samples(frames))
    scene.lanes = [
        Region(name, np.asarray(polygon, dtype=float), direction=np.asarray(e.direction))
        for name, polygon, e in zones
    ]
    return len(scene.lanes)


def calibrated_scene_dict(
    config: SceneConfig, raw: dict, samples: list[MotionSample], rows: int, cols: int
) -> tuple[dict, list[str]]:
    """The scene file's content with directions filled in, and a report line per zone."""
    scene = Scene.from_config(config)
    report = []
    if config.lane_zones:
        estimates = estimate_zone_directions(samples, scene.lanes)
        for zone in raw.get("lane_zones", []):
            estimate = estimates.get(zone["name"])
            if estimate is None:
                report.append(f"{zone['name']}: no moving traffic, direction left empty")
                continue
            zone["direction"] = [round(v, 4) for v in estimate.direction]
            report.append(
                f"{zone['name']}: {zone['direction']} consistency {estimate.consistency:.2f} "
                f"from {estimate.samples} samples"
            )
    else:
        zones = grid_lane_zones(scene.road.polygon, samples, rows=rows, cols=cols)
        raw["lane_zones"] = [
            {"name": name, "polygon": polygon, "direction": [round(v, 4) for v in e.direction]}
            for name, polygon, e in zones
        ]
        report.append(f"{len(zones)} grid cells kept as lane zones from {len(samples)} samples")
    return raw, report


def track_video(source: str, model_config: Path, seconds: float, device: str | None):
    from incident_detection.detection.factory import create_detector
    from incident_detection.pipeline.reader import FrameReader
    from incident_detection.pipeline.runner import detect_array
    from incident_detection.tracking.tracker import Tracker

    config = load_model_config(model_config)
    if device:
        config = config.model_copy(update={"device": device})
    detector = create_detector(config)
    reader = FrameReader(source, drop_oldest=False, max_seconds=seconds)
    tracker = Tracker("botsort_fixed", frame_rate=reader.fps)
    reader.start()
    try:
        for frame in reader:
            yield frame.timestamp, tracker.update(detect_array(detector, frame.image), frame.image)
    finally:
        reader.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate lane directions for a scene.")
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--source", help="video to calibrate from; default: the scene's source")
    parser.add_argument("--seconds", type=float, default=120.0)
    parser.add_argument("--model-config", type=Path, default=REPO_ROOT / "configs" / "model.yaml")
    parser.add_argument("--device")
    parser.add_argument("--rows", type=int, default=6)
    parser.add_argument("--cols", type=int, default=8)
    args = parser.parse_args()

    config = load_scene(args.scene)
    with args.scene.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    source = args.source or read_yaml(args.scene)["source"]
    samples = collect_samples(track_video(source, args.model_config, args.seconds, args.device))
    raw, report = calibrated_scene_dict(config, raw, samples, args.rows, args.cols)
    with args.scene.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(raw, handle, sort_keys=False, default_flow_style=None)
    print("\n".join(report))


if __name__ == "__main__":
    main()

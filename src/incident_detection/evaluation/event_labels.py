"""Event label candidates from UA-DETRAC's human-annotated tracks.

Congestion is defined by counts and speeds, which the annotated boxes give exactly, so
congestion labels come from running the congestion definition on the annotated tracks
(perfect detection and tracking) inside the scene's congestion regions. Stopped-vehicle
candidates are found the same way but only listed: whether a stop is expected (a bus
stop, a queue) needs a person to look, so they are reviewed by eye before being labelled.

Example:
    python -m incident_detection.evaluation.event_labels --sequences MVI_40855 MVI_40904
"""

from __future__ import annotations

import argparse
from pathlib import Path

from incident_detection.config import data_root, load_scene
from incident_detection.data.detrac import parse_sequence_xml
from incident_detection.events.congestion import CongestionRule
from incident_detection.events.engine import EventEngine
from incident_detection.events.stopped import StoppedVehicleRule
from incident_detection.scene.geometry import Scene
from incident_detection.tracking.store import TrackStore
from incident_detection.tracking.tracker import TrackedBox

REPO_ROOT = Path(__file__).resolve().parents[3]
FPS = 25.0


def annotated_track_events(xml_path: Path, scene: Scene):
    """Congestion and stopped-vehicle events on the annotated tracks of one sequence."""
    annotation = parse_sequence_xml(xml_path)
    engine = EventEngine(scene, [CongestionRule(), StoppedVehicleRule()])
    store = TrackStore()
    for number in sorted(annotation.frames):
        # Video frame 0 is image 1 of the sequence.
        timestamp = (number - 1) / FPS
        boxes = [TrackedBox(t.track_id, t.box, 1.0, 0) for t in annotation.frames[number]]
        engine.update(timestamp, store.update(timestamp, boxes))
    engine.close()
    return engine.finished


def main() -> None:
    root = data_root()
    parser = argparse.ArgumentParser(description="Label candidates from annotated tracks.")
    parser.add_argument("--sequences", nargs="+", required=True)
    parser.add_argument(
        "--xml-dir",
        type=Path,
        default=root / "raw" / "detrac_annos" / "xml" / "DETRAC-Test-Annotations-XML",
    )
    parser.add_argument(
        "--scene-dir", type=Path, default=REPO_ROOT / "configs" / "scenes" / "detrac"
    )
    args = parser.parse_args()
    for sequence in args.sequences:
        scene = Scene.from_config(load_scene(args.scene_dir / f"{sequence.lower()}.yaml"))
        for event in annotated_track_events(args.xml_dir / f"{sequence}.xml", scene):
            print(
                f"{sequence},{event.event_type},{event.start_ts:.1f},{event.end_ts:.1f},"
                f"tracks={event.track_ids[:6]} box={[round(v) for v in event.region]}"
            )


if __name__ == "__main__":
    main()

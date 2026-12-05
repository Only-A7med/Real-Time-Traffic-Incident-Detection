"""Event-level evaluation of the rules on labelled videos.

Detection and tracking run once per video and their output is cached; the rules are then
replayed over the cached tracks, so evaluating or tuning thresholds takes seconds.

Labels follow one definition: an incident is the vehicle or vehicles that cause it plus
the vehicles stopped because of it. A label has a time window, a ``box`` around the
causing vehicles and a ``region`` that also covers the stopped ones. Alerts are grouped
into incidents as the engine does; a label is detected when an incident has an event of
an accepted type raised within [start - 3 s, end + 3 s] about a vehicle overlapping the
grown box. An unmatched stopped-vehicle or accident incident inside a label's region
during its window is absorbed (neither detection nor false alarm); any other unmatched
incident is a false alarm. Further incidents on a detected label are duplicates.

Examples:
    python -m incident_detection.evaluation.events cache
    python -m incident_detection.evaluation.events evaluate --split heldout
"""

from __future__ import annotations

import argparse
import copy
import csv
import functools
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from incident_detection.config import data_root, load_scene
from incident_detection.events.base import EVENT_TYPES, Event
from incident_detection.events.engine import (
    INCIDENT_TYPES,
    EventEngine,
    build_rules,
    load_thresholds,
    merge_thresholds,
)
from incident_detection.scene.calibrate import learn_lanes
from incident_detection.scene.geometry import Scene
from incident_detection.tracking.store import TrackStore
from incident_detection.tracking.tracker import TrackedBox

REPO_ROOT = Path(__file__).resolve().parents[3]
EVENTS_DIR = REPO_ROOT / "data" / "events"
TOLERANCE_S = 3.0
CALIBRATION_S = 30.0


@dataclass(frozen=True)
class VideoEntry:
    video: str
    path: Path
    scene: Path | None
    split: str
    source: str
    synthetic: bool


Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Label:
    """A labelled event. ``box`` surrounds the vehicles that caused it, at rest after the
    event; ``region`` also covers the vehicles stopped because of it. Both are in the
    clip's pixels; without a box (congestion, the synthetic wrong-way videos) a label is
    matched by time only."""

    video: str
    event_type: str
    start_s: float
    end_s: float
    box: Box | None = None
    region: Box | None = None


def _box(text: str | None) -> Box | None:
    if not text:
        return None
    x1, y1, x2, y2 = (float(v) for v in text.split())
    return (x1, y1, x2, y2)


def load_videos(path: Path = EVENTS_DIR / "videos.csv") -> list[VideoEntry]:
    root = data_root()
    with path.open(encoding="utf-8", newline="") as handle:
        return [
            VideoEntry(
                video=row["video"],
                path=root / row["path"],
                scene=REPO_ROOT / row["scene"] if row["scene"] else None,
                split=row["split"],
                source=row["source"],
                synthetic=row["synthetic"] == "1",
            )
            for row in csv.DictReader(handle)
        ]


@functools.cache
def _detrac_sites(path: Path = EVENTS_DIR / "detrac_sites.csv") -> dict[str, str]:
    with path.open(encoding="utf-8", newline="") as handle:
        return {row["sequence"]: row["site"] for row in csv.DictReader(handle)}


def detrac_site(video: str) -> str | None:
    """Camera site of a UA-DETRAC video (``MVI_40851_rev`` -> ``MVI_4085x``), None for
    other sources.

    The sites come from ``data/events/detrac_sites.csv``, checked by matching image
    features between the sequences' background frames and by eye (docs/DATA.md). Mostly
    the sequence number without its last digit, but not always (MVI_39501 and MVI_39511
    share a camera), so a sequence that is not in the list is an error, not a guess.
    """
    if not video.startswith("MVI_"):
        return None
    sequence = video[: len("MVI_") + 5]
    try:
        return _detrac_sites()[sequence]
    except KeyError:
        raise ValueError(f"{sequence} has no camera site in detrac_sites.csv") from None


def load_labels(path: Path = EVENTS_DIR / "annotations.csv") -> list[Label]:
    with path.open(encoding="utf-8", newline="") as handle:
        return [
            Label(
                row["video"],
                row["event_type"],
                float(row["start_s"]),
                float(row["end_s"]),
                _box(row.get("box")),
                _box(row.get("region")),
            )
            for row in csv.DictReader(handle)
        ]


# Caching


def cache_path(cache_dir: Path, video: str) -> Path:
    return cache_dir / f"{video}.npz"


def cache_tracks(
    entries: list[VideoEntry],
    cache_dir: Path,
    weights: Path,
    device: str,
    tracker: str,
    confidence: float,
) -> None:
    from incident_detection.detection.ultralytics_backend import UltralyticsDetector
    from incident_detection.pipeline.reader import FrameReader
    from incident_detection.pipeline.runner import detect_array
    from incident_detection.tracking.tracker import Tracker

    detector = UltralyticsDetector(weights, confidence=confidence, device=device)
    cache_dir.mkdir(parents=True, exist_ok=True)
    for entry in entries:
        target = cache_path(cache_dir, entry.video)
        if target.is_file():
            continue
        reader = FrameReader(entry.path, drop_oldest=False)
        tracker_impl = Tracker(tracker, frame_rate=reader.fps)  # type: ignore[arg-type]
        size = (
            int(reader.capture.get(3)),
            int(reader.capture.get(4)),
        )
        timestamps, lengths, rows = [], [], []
        reader.start()
        for frame in reader:
            boxes = tracker_impl.update(detect_array(detector, frame.image), frame.image)
            timestamps.append(frame.timestamp)
            lengths.append(len(boxes))
            rows.extend([b.track_id, *b.box, b.score, b.class_id] for b in boxes)
        reader.stop()
        np.savez_compressed(
            target,
            timestamps=np.array(timestamps),
            lengths=np.array(lengths),
            rows=np.array(rows, dtype=np.float64).reshape(-1, 7),
            frame_size=np.array(size),
            fps=np.array(reader.fps),
        )
        print(f"{entry.video}: {len(timestamps)} frames", flush=True)


def replay(path: Path) -> Iterator[tuple[float, list[TrackedBox]]]:
    data = np.load(path)
    offsets = np.concatenate([[0], np.cumsum(data["lengths"])])
    rows = data["rows"]
    for i, timestamp in enumerate(data["timestamps"]):
        chunk = rows[offsets[i] : offsets[i + 1]]
        yield (
            float(timestamp),
            [
                TrackedBox(int(r[0]), (r[1], r[2], r[3], r[4]), float(r[5]), int(r[6]))
                for r in chunk
            ],
        )


def frame_size(path: Path) -> tuple[int, int]:
    size = np.load(path)["frame_size"]
    return int(size[0]), int(size[1])


# Running the rules


@functools.cache
def replayed(path: Path) -> tuple[tuple[float, list[TrackedBox]], ...]:
    """The whole replay of one cached video, kept in memory: threshold tuning replays the
    same videos dozens of times."""
    return tuple(replay(path))


def scene_for(entry: VideoEntry, cached: Path) -> tuple[Scene, dict[str, dict[str, float]]]:
    scene, thresholds = _scene_for(entry, cached)
    return copy.deepcopy(scene), thresholds


@functools.cache
def _scene_for(entry: VideoEntry, cached: Path) -> tuple[Scene, dict[str, dict[str, float]]]:
    """The video's scene; lane zones come from the first seconds of its own tracks when the
    scene file has none, as the calibration script would do for a new camera."""
    if entry.scene is None:
        return Scene.whole_frame(entry.video, frame_size(cached)), {}
    config = load_scene(entry.scene)
    scene = Scene.from_config(config)
    if not scene.lanes:
        learn_lanes(scene, ((t, b) for t, b in replayed(cached) if t <= CALIBRATION_S))
    return scene, config.thresholds


def run_rules(
    entry: VideoEntry,
    cached: Path,
    thresholds: dict[str, dict[str, float]],
    enabled: tuple[str, ...] = EVENT_TYPES,
) -> list[Event]:
    scene, scene_thresholds = scene_for(entry, cached)
    rules = build_rules(merge_thresholds(thresholds, scene_thresholds), enabled)
    engine = EventEngine(scene, rules)
    store = TrackStore()
    for timestamp, boxes in replayed(cached):
        engine.update(timestamp, store.update(timestamp, boxes))
    engine.close()
    return engine.finished


# Scoring


@dataclass
class TypeScore:
    labels: int = 0
    detected: int = 0
    predictions: int = 0
    false_alarms: int = 0
    duplicates: int = 0
    delays: list[float] | None = None

    def as_dict(self, hours: float) -> dict[str, float | int | None]:
        precision_den = self.detected + self.false_alarms
        delays = self.delays or []
        return {
            "labels": self.labels,
            "detected": self.detected,
            "missed": self.labels - self.detected,
            "false_alarms": self.false_alarms,
            "duplicates": self.duplicates,
            "precision": round(self.detected / precision_den, 3) if precision_den else None,
            "recall": round(self.detected / self.labels, 3) if self.labels else None,
            "false_alarms_per_hour": round(self.false_alarms / hours, 2) if hours else None,
            "median_delay_s": round(float(np.median(delays)), 2) if delays else None,
        }


def alert_time(event: Event) -> float:
    return event.raised_ts if event.raised_ts is not None else event.start_ts


# Event types whose alert counts for a label of each type: an accident alert on a vehicle
# at rest also reports that the vehicle has stopped.
ACCEPTED = {
    "stopped_vehicle": {"stopped_vehicle", "accident"},
    "accident": {"accident"},
    "wrong_way": {"wrong_way"},
    "congestion": {"congestion"},
}
# A label's box is grown by this fraction of its size on each side before testing overlap:
# boxes drawn at rest and boxes tracked a few seconds earlier differ a little.
BOX_MARGIN = 0.25


def subject_box(event: Event) -> Box:
    """The vehicle(s) an alert is about, when it was raised."""
    box = event.details.get("subject_box")
    if box:
        return (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
    return event.raised_region or event.region


def grow_box(box: Box, margin: float = BOX_MARGIN) -> Box:
    w, h = box[2] - box[0], box[3] - box[1]
    return (box[0] - margin * w, box[1] - margin * h, box[2] + margin * w, box[3] + margin * h)


def boxes_overlap(a: Box, b: Box) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _in_window(label: Label, t: float, tolerance: float = TOLERANCE_S) -> bool:
    return label.start_s - tolerance <= t <= label.end_s + tolerance


def incidents(events: list[Event]) -> dict[str, list[Event]]:
    """Alerts with the events attached to them, keyed by the alert's id. Events from
    before incidents existed, or of ungrouped types, are their own incident."""
    groups: dict[str, list[Event]] = {}
    alerted = {e.event_id for e in events if e.alerted}
    for event in events:
        key = event.incident_id if event.incident_id in alerted else event.event_id
        if event.alerted or key != event.event_id:
            groups.setdefault(key, []).append(event)
    for key, members in groups.items():
        members.sort(key=lambda e: (e.event_id != key, alert_time(e)))
    return groups


def _member_matches(label: Label, member: Event) -> bool:
    if member.event_type not in ACCEPTED[label.event_type]:
        return False
    if not _in_window(label, alert_time(member)):
        return False
    return label.box is None or boxes_overlap(subject_box(member), grow_box(label.box))


def _absorbed(members: list[Event], labels: list[Label]) -> bool:
    """True if a stopped-vehicle or accident incident is about a vehicle inside a labelled
    incident's area while it lasts: the vehicles stopped because of a crash belong to that
    crash. A wrong-way or congestion alert there is still a false alarm."""
    if members[0].event_type not in INCIDENT_TYPES:
        return False
    for label in labels:
        area = label.region or label.box
        if area is None or label.event_type not in INCIDENT_TYPES:
            continue
        for member in members:
            if _in_window(label, alert_time(member)) and boxes_overlap(
                subject_box(member), grow_box(area)
            ):
                return True
    return False


def score(
    entries: list[VideoEntry],
    labels: list[Label],
    predictions: dict[str, list[Event]],
    durations: dict[str, float],
) -> dict[str, object]:
    """Labels are matched to incidents (an alert and the events attached to it). A label
    is detected if an incident has an event of an accepted type, raised within
    [start - 3 s, end + 3 s], about a vehicle overlapping the label's box. An incident that
    matches no label and is not about a vehicle in a labelled incident's area is a false
    alarm of its alert's type."""
    per_type = {t: TypeScore(delays=[]) for t in EVENT_TYPES}
    misses, false_alarms, matches = [], [], []
    absorbed = 0
    for entry in entries:
        video_labels = [lab for lab in labels if lab.video == entry.video]
        groups = incidents(predictions.get(entry.video, []))
        used: set[str] = set()
        for label in video_labels:
            s = per_type[label.event_type]
            s.labels += 1
            hits = sorted(
                [
                    (alert_time(m), key, m)
                    for key, members in groups.items()
                    for m in members
                    if _member_matches(label, m)
                ],
                # Two events of one incident can share a time; Events do not compare.
                key=lambda hit: hit[:2],
            )
            if not hits:
                misses.append(
                    {"video": entry.video, "type": label.event_type, "start_s": label.start_s}
                )
                continue
            t, key, member = hits[0]
            s.detected += 1
            s.duplicates += len({k for _, k, _ in hits}) - 1
            used.update(k for _, k, _ in hits)
            assert s.delays is not None
            s.delays.append(t - label.start_s)
            matches.append(
                {
                    "video": entry.video,
                    "type": label.event_type,
                    "label_start_s": label.start_s,
                    "raised_s": round(t, 2),
                    "alert_type": member.event_type,
                    "tracks": member.track_ids,
                    "subject": [round(v) for v in subject_box(member)],
                }
            )
        for key, members in groups.items():
            primary = members[0]
            per_type[primary.event_type].predictions += 1
            if key in used:
                continue
            if _absorbed(members, video_labels):
                absorbed += 1
                continue
            per_type[primary.event_type].false_alarms += 1
            false_alarms.append(
                {
                    "video": entry.video,
                    "type": primary.event_type,
                    "start_s": round(primary.start_ts, 2),
                    "raised_s": round(alert_time(primary), 2),
                    "tracks": primary.track_ids,
                    "subject": [round(v) for v in subject_box(primary)],
                    "attached": len(members) - 1,
                    "details": primary.details,
                }
            )
    hours = sum(durations[e.video] for e in entries) / 3600
    return {
        "videos": len(entries),
        "hours": round(hours, 3),
        "per_type": {t: s.as_dict(hours) for t, s in per_type.items()},
        "absorbed": absorbed,
        "matches": matches,
        "misses": misses,
        "false_alarms": false_alarms,
    }


def evaluate(
    entries: list[VideoEntry],
    labels: list[Label],
    cache_dir: Path,
    thresholds: dict[str, dict[str, float]],
    enabled: tuple[str, ...] = EVENT_TYPES,
) -> tuple[dict[str, object], dict[str, list[Event]]]:
    predictions, durations = {}, {}
    for entry in entries:
        cached = cache_path(cache_dir, entry.video)
        predictions[entry.video] = run_rules(entry, cached, thresholds, enabled)
        timestamps = np.load(cached)["timestamps"]
        durations[entry.video] = float(timestamps[-1]) if len(timestamps) else 0.0
    return score(entries, labels, predictions, durations), predictions


def main() -> None:
    root = data_root()
    parser = argparse.ArgumentParser(description="Evaluate the event rules.")
    sub = parser.add_subparsers(dest="command", required=True)
    cache = sub.add_parser("cache")
    cache.add_argument("--weights", type=Path, default=root / "models" / "detector.pt")
    cache.add_argument("--device", default="0")
    cache.add_argument("--tracker", default="botsort_fixed")
    cache.add_argument("--confidence", type=float, default=0.1)
    run = sub.add_parser("evaluate")
    run.add_argument("--split", choices=["tuning", "heldout", "all"], default="heldout")
    run.add_argument("--thresholds", type=Path, default=REPO_ROOT / "configs" / "events.yaml")
    run.add_argument("--out", type=Path)
    for p in (cache, run):
        p.add_argument("--cache-dir", type=Path, default=root / "eval" / "events" / "tracks")
    args = parser.parse_args()

    entries = load_videos()
    if args.command == "cache":
        cache_tracks(
            entries, args.cache_dir, args.weights, args.device, args.tracker, args.confidence
        )
        return
    if args.split != "all":
        entries = [e for e in entries if e.split == args.split]
    result, _ = evaluate(entries, load_labels(), args.cache_dir, load_thresholds(args.thresholds))
    text = json.dumps(result, indent=2, default=str)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()

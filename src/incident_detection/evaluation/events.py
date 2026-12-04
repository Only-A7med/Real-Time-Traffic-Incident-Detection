"""Event-level evaluation of the rules on labelled videos.

Detection and tracking run once per video and their output is cached; the rules are then
replayed over the cached tracks, so evaluating or tuning thresholds takes seconds.

A predicted event matches a labelled one of the same type in the same video when it
starts no earlier than ``tolerance`` seconds before the labelled start and no later than
``tolerance`` seconds after the labelled end. Recall counts labelled events with at least
one match; a prediction matching no label is a false alarm. Several predictions on one
labelled event (for example one per vehicle in a jam) count once and are reported as
duplicates.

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


@dataclass(frozen=True)
class Label:
    video: str
    event_type: str
    start_s: float
    end_s: float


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


def load_labels(path: Path = EVENTS_DIR / "annotations.csv") -> list[Label]:
    with path.open(encoding="utf-8", newline="") as handle:
        return [
            Label(row["video"], row["event_type"], float(row["start_s"]), float(row["end_s"]))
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


def match(
    labels: list[Label], events: list[Event], tolerance: float = TOLERANCE_S
) -> tuple[list[tuple[Label, Event | None]], list[Event], int]:
    """Pair labels with their first matching prediction; return misses as None, the
    unmatched predictions and the count of extra matches on already-matched labels.

    A prediction is placed at the time its alert was raised, not at the time its condition
    began: an alert raised after the label's end is of no use, even if the condition it
    reports started in time."""
    pairs = []
    matched_ids: set[str] = set()
    for label in labels:
        hits = [
            e
            for e in events
            if e.event_type == label.event_type
            and label.start_s - tolerance <= alert_time(e) <= label.end_s + tolerance
        ]
        hits.sort(key=alert_time)
        matched_ids.update(e.event_id for e in hits)
        pairs.append((label, hits[0] if hits else None))
    unmatched = [e for e in events if e.event_id not in matched_ids]
    duplicates = len(matched_ids) - sum(1 for _, e in pairs if e is not None)
    return pairs, unmatched, duplicates


def score(
    entries: list[VideoEntry],
    labels: list[Label],
    predictions: dict[str, list[Event]],
    durations: dict[str, float],
) -> dict[str, object]:
    per_type = {t: TypeScore(delays=[]) for t in EVENT_TYPES}
    misses, false_alarms, matches = [], [], []
    for entry in entries:
        for event_type in EVENT_TYPES:
            s = per_type[event_type]
            video_labels = [
                lab for lab in labels if lab.video == entry.video and lab.event_type == event_type
            ]
            events = [e for e in predictions.get(entry.video, []) if e.event_type == event_type]
            pairs, unmatched, duplicates = match(video_labels, events)
            s.predictions += len(events)
            s.duplicates += duplicates
            for label, event in pairs:
                s.labels += 1
                if event is None:
                    misses.append(
                        {"video": entry.video, "type": event_type, "start_s": label.start_s}
                    )
                else:
                    s.detected += 1
                    assert s.delays is not None
                    s.delays.append(alert_time(event) - label.start_s)
                    # Labels have no location, so a match is by time only; the matched
                    # alert's tracks and box are kept to check by eye that it is the
                    # right vehicle (data/events/credit_checks.csv).
                    matches.append(
                        {
                            "video": entry.video,
                            "type": event_type,
                            "label_start_s": label.start_s,
                            "raised_s": round(alert_time(event), 2),
                            "tracks": event.track_ids,
                            "region": [round(v) for v in event.region],
                        }
                    )
            s.false_alarms += len(unmatched)
            false_alarms.extend(
                {
                    "video": entry.video,
                    "type": event_type,
                    "start_s": round(event.start_ts, 2),
                    "raised_s": round(alert_time(event), 2),
                    "tracks": event.track_ids,
                    "details": event.details,
                }
                for event in unmatched
            )
    hours = sum(durations[e.video] for e in entries) / 3600
    return {
        "videos": len(entries),
        "hours": round(hours, 3),
        "per_type": {t: s.as_dict(hours) for t, s in per_type.items()},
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

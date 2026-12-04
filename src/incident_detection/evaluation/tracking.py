"""Multi-object tracking evaluation on the UA-DETRAC test sequences.

The detector runs once per frame and its output is cached, so every tracker sees the
same detections and the comparison measures association only. Frames are the original
unmasked ones, as the live pipeline sees them; ground truth and tracker boxes more than
half inside an ignore region are removed, matching the detection evaluation and the
benchmark's own protocol. All vehicle classes count as one class.

Examples:
    python -m incident_detection.evaluation.tracking cache --weights models/detector.pt
    python -m incident_detection.evaluation.tracking evaluate --trackers bytetrack botsort
"""

from __future__ import annotations

import argparse
import json
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

from incident_detection.config import data_root
from incident_detection.data.build import SPLIT_FILE, index_archive
from incident_detection.data.detrac import (
    MAX_IGNORED_FRACTION,
    ignored_fraction,
    parse_sequence_xml,
)
from incident_detection.evaluation.hota import HotaCounts, box_iou_matrix, hota_counts
from incident_detection.tracking.tracker import TRACKER_NAMES, Tracker, needs_frames

FRAME_SIZE = (960, 540)
FPS = 25.0
MOT_IOU = 0.5


@dataclass
class SequenceTracks:
    frames: list[int]
    ids: list[np.ndarray]
    boxes: list[np.ndarray]


def test_sequences() -> list[str]:
    with SPLIT_FILE.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)["splits"]["test"]


def keep_visible(boxes: np.ndarray, regions: list) -> np.ndarray:
    """Mask of boxes that are not mostly inside an ignore region."""
    return np.array(
        [ignored_fraction(tuple(b), regions, FRAME_SIZE) <= MAX_IGNORED_FRACTION for b in boxes],
        dtype=bool,
    ).reshape(-1)


def ground_truth(xml_path: Path) -> tuple[SequenceTracks, list]:
    annotation = parse_sequence_xml(xml_path)
    frames = sorted(annotation.frames)
    ids, boxes = [], []
    for number in frames:
        targets = annotation.frames[number]
        frame_ids = np.array([t.track_id for t in targets], dtype=int)
        frame_boxes = np.array([t.box for t in targets], dtype=float).reshape(-1, 4)
        keep = keep_visible(frame_boxes, annotation.ignored_regions)
        ids.append(frame_ids[keep])
        boxes.append(frame_boxes[keep])
    return SequenceTracks(frames, ids, boxes), annotation.ignored_regions


def iter_frames(zip_path: Path, members: list[tuple[int, str]]):
    with zipfile.ZipFile(zip_path) as archive:
        for number, member in members:
            data = np.frombuffer(archive.read(member), np.uint8)
            yield number, cv2.imdecode(data, cv2.IMREAD_COLOR)


def cache_detections(
    weights: Path, zip_path: Path, xml_dir: Path, out_dir: Path, device: str, conf: float
) -> None:
    from ultralytics import YOLO

    model = YOLO(str(weights))
    archive = index_archive(zip_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    timings = []
    for i, sequence in enumerate(test_sequences(), start=1):
        target = out_dir / f"{sequence}.npz"
        if target.is_file():
            continue
        annotated = set(parse_sequence_xml(xml_dir / f"{sequence}.xml").frames)
        members = sorted((n, m) for n, m in archive[sequence].items() if n in annotated)
        numbers, detections = [], []
        for number, image in iter_frames(zip_path, members):
            started = time.perf_counter()
            result = model.predict(image, imgsz=640, conf=conf, device=device, verbose=False)[0]
            timings.append(time.perf_counter() - started)
            numbers.append(number)
            detections.append(result.boxes.data.cpu().numpy()[:, :6].astype(np.float32))
        lengths = np.array([len(d) for d in detections])
        np.savez_compressed(
            target,
            frames=np.array(numbers),
            lengths=lengths,
            detections=np.concatenate(detections) if detections else np.zeros((0, 6)),
        )
        print(f"[{i}/40] {sequence}: {len(numbers)} frames", flush=True)
    if timings:
        print(f"detector mean {1000 * np.mean(timings):.1f} ms per frame on {device}")


def load_detections(path: Path) -> tuple[np.ndarray, list[np.ndarray]]:
    data = np.load(path)
    splits = np.cumsum(data["lengths"])[:-1]
    return data["frames"], np.split(data["detections"], splits)


def run_tracker(
    name: str,
    frames: np.ndarray,
    detections: list[np.ndarray],
    images,
    regions: list,
) -> tuple[SequenceTracks, float]:
    tracker = Tracker(name, frame_rate=FPS)  # type: ignore[arg-type]
    ids, boxes = [], []
    seconds = 0.0
    for (number, image), frame_dets in zip(images, detections, strict=True):
        if number != frames[len(ids)]:
            raise RuntimeError("frame order differs between cache and archive")
        started = time.perf_counter()
        tracked = tracker.update(frame_dets, image)
        seconds += time.perf_counter() - started
        frame_ids = np.array([t.track_id for t in tracked], dtype=int)
        frame_boxes = np.array([t.box for t in tracked], dtype=float).reshape(-1, 4)
        keep = keep_visible(frame_boxes, regions)
        ids.append(frame_ids[keep])
        boxes.append(frame_boxes[keep])
    return SequenceTracks(list(frames), ids, boxes), seconds


def align(gt: SequenceTracks, pred: SequenceTracks) -> SequenceTracks:
    """Prediction lists indexed like the ground truth's frames."""
    by_frame = {f: (i, b) for f, i, b in zip(pred.frames, pred.ids, pred.boxes, strict=True)}
    empty = (np.zeros(0, dtype=int), np.zeros((0, 4)))
    ids, boxes = zip(*(by_frame.get(f, empty) for f in gt.frames), strict=True)
    return SequenceTracks(gt.frames, list(ids), list(boxes))


def mot_accumulator(gt: SequenceTracks, pred: SequenceTracks):
    import motmetrics as mm

    accumulator = mm.MOTAccumulator(auto_id=True)
    for g_ids, g_boxes, p_ids, p_boxes in zip(gt.ids, gt.boxes, pred.ids, pred.boxes, strict=True):
        # motmetrics' own iou_matrix uses np.asfarray, which NumPy 2 removed; the
        # distance is 1 - IoU, and NaN marks pairs that may not be matched.
        distances = 1.0 - box_iou_matrix(g_boxes, p_boxes)
        distances[distances > 1 - MOT_IOU] = np.nan
        accumulator.update(list(g_ids), list(p_ids), distances)
    return accumulator


def evaluate(
    trackers: list[str], cache_dir: Path, zip_path: Path, xml_dir: Path, out: Path
) -> dict:
    import motmetrics as mm

    archive = index_archive(zip_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    results = {}
    for name in trackers:
        accumulators, names = [], []
        hota_total = HotaCounts()
        tracker_seconds, frame_count = 0.0, 0
        for sequence in test_sequences():
            gt, regions = ground_truth(xml_dir / f"{sequence}.xml")
            frames, detections = load_detections(cache_dir / f"{sequence}.npz")
            members = [(int(n), archive[sequence][int(n)]) for n in frames]
            # Camera-motion compensation needs the pixels; the other trackers do not.
            images = (
                iter_frames(zip_path, members)
                if needs_frames(name)
                else ((int(n), None) for n in frames)
            )
            pred, seconds = run_tracker(name, frames, detections, images, regions)
            pred = align(gt, pred)
            tracker_seconds += seconds
            frame_count += len(frames)
            accumulators.append(mot_accumulator(gt, pred))
            names.append(sequence)
            hota_total = hota_total + hota_counts(gt.ids, gt.boxes, pred.ids, pred.boxes)
            print(f"{name} {sequence} done", flush=True)
        host = mm.metrics.create()
        summary = host.compute_many(
            accumulators,
            names=names,
            metrics=[
                "mota",
                "motp",
                "idf1",
                "num_switches",
                "num_false_positives",
                "num_misses",
                "mostly_tracked",
                "mostly_lost",
                "num_unique_objects",
            ],
            generate_overall=True,
        )
        overall = summary.loc["OVERALL"]
        results[name] = {
            "MOTA": float(overall["mota"]),
            "IDF1": float(overall["idf1"]),
            **hota_total.scores(),
            "ID switches": int(overall["num_switches"]),
            "false positives": int(overall["num_false_positives"]),
            "misses": int(overall["num_misses"]),
            "mostly tracked": int(overall["mostly_tracked"]),
            "mostly lost": int(overall["mostly_lost"]),
            "ground-truth tracks": int(overall["num_unique_objects"]),
            "MOTP (1 - IoU)": float(overall["motp"]),
            "tracker ms per frame": 1000 * tracker_seconds / max(frame_count, 1),
            "frames": frame_count,
        }
        summary.to_csv(out.parent / f"tracking_{name}_per_sequence.csv")
        print(json.dumps({name: results[name]}, indent=2), flush=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    root = data_root()
    parser = argparse.ArgumentParser(description="Evaluate trackers on UA-DETRAC test.")
    sub = parser.add_subparsers(dest="command", required=True)
    cache = sub.add_parser("cache")
    cache.add_argument("--weights", type=Path, default=root / "models" / "detector.pt")
    cache.add_argument("--device", default="0")
    cache.add_argument("--conf", type=float, default=0.1)
    evaluate_parser = sub.add_parser("evaluate")
    evaluate_parser.add_argument("--trackers", nargs="+", default=list(TRACKER_NAMES))
    for p in (cache, evaluate_parser):
        p.add_argument("--zip", type=Path, default=root / "raw" / "UA-DETRAC.zip")
        p.add_argument(
            "--xml-dir",
            type=Path,
            default=root / "raw" / "detrac_annos" / "xml" / "DETRAC-Test-Annotations-XML",
        )
        p.add_argument("--cache-dir", type=Path, default=root / "eval" / "tracking" / "detections")
    evaluate_parser.add_argument(
        "--out", type=Path, default=root / "eval" / "tracking" / "tracking_results.json"
    )
    args = parser.parse_args()
    if args.command == "cache":
        cache_detections(
            args.weights, args.zip, args.xml_dir, args.cache_dir, args.device, args.conf
        )
    else:
        evaluate(args.trackers, args.cache_dir, args.zip, args.xml_dir, args.out)


if __name__ == "__main__":
    main()

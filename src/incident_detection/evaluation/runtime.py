"""CPU runtime benchmark: accuracy, detector latency and end-to-end throughput for every
exported format at every image size.

For each combination it measures
- test-split mAP50-95, class-agnostic (vehicle) and four-class, with the own evaluator;
- detector latency on single 960x540 test frames (mean and 95th percentile after warm-up);
- end-to-end frames per second of the full pipeline (read, detect, track, rules, draw) on a
  960x540 traffic video processed as fast as possible.

Results are written after every combination, so an interrupted run resumes where it
stopped.

Example:
    python -m incident_detection.evaluation.runtime --sizes 640 480
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from incident_detection.config import data_root, load_scene
from incident_detection.data.detrac import CLASS_NAMES
from incident_detection.detection.ultralytics_backend import UltralyticsDetector
from incident_detection.evaluation.detection import evaluate
from incident_detection.evaluation.latency import cpu_name
from incident_detection.evaluation.run_detection import build_results, predict_split
from incident_detection.events.engine import build_rules, load_thresholds
from incident_detection.pipeline.reader import FrameReader
from incident_detection.pipeline.runner import Pipeline, StageStats
from incident_detection.scene.geometry import Scene

REPO_ROOT = Path(__file__).resolve().parents[3]
TARGET_FPS = 20.0
CALIBRATE_S = 30.0


def accuracy(weights: str, size: int, dataset: Path, metadata: pd.DataFrame) -> dict:
    paths = [dataset / p for p in metadata["image"]]
    predictions = predict_split(weights, paths, size, "cpu", 8, None)
    results = build_results(
        dataset, metadata, dict(zip(metadata["image"], predictions, strict=True))
    )
    names = list(CLASS_NAMES)
    vehicle = evaluate(results, names, class_agnostic=True)
    four = evaluate(results, names)
    return {
        "map50_95_vehicle": vehicle.map50_95,
        "map50_vehicle": vehicle.map50,
        "map50_95": four.map50_95,
        "test_images": len(results),
    }


def detector_latency(
    detector: UltralyticsDetector, frames: list[np.ndarray], runs: int, warmup: int
) -> dict:
    for i in range(warmup):
        detector.predict_array(frames[i % len(frames)])
    times = []
    for i in range(runs):
        start = time.perf_counter()
        detector.predict_array(frames[i % len(frames)])
        times.append((time.perf_counter() - start) * 1000)
    array = np.array(times)
    return {
        "latency_ms_mean": float(array.mean()),
        "latency_ms_p95": float(np.percentile(array, 95)),
    }


def end_to_end(
    detector: UltralyticsDetector,
    video: Path,
    scene_path: Path,
    frames: int,
    thresholds: dict,
    calibrate_s: float = CALIBRATE_S,
) -> dict:
    """Frames per second of the whole pipeline once it is in its steady state.

    The pipeline first learns the lane directions from ``calibrate_s`` seconds of traffic,
    as the service does; wrong-way detection is off until then, so those frames (and the
    one that triggers the learning) are processed but not timed.
    """
    scene = Scene.from_config(load_scene(scene_path))
    reader = FrameReader(str(video), drop_oldest=False, resize_to=scene.frame_size)
    pipeline = Pipeline(
        detector,
        scene,
        build_rules(thresholds),
        frame_rate=reader.fps,
        class_names=list(CLASS_NAMES),
        draw=True,
        calibrate_s=calibrate_s,
    )
    reader.start()
    processed = 0
    started: float | None = None
    try:
        for frame in reader:
            pipeline.process(frame)
            if started is None:
                if frame.timestamp > calibrate_s:
                    pipeline.stats = StageStats()
                    started = time.perf_counter()
                continue
            processed += 1
            if processed >= frames:
                break
    finally:
        reader.stop()
        pipeline.finish()
    if started is None or processed == 0:
        raise ValueError(f"{video} is shorter than the {calibrate_s} s calibration period")
    seconds = time.perf_counter() - started
    stages = pipeline.stats.summary()
    return {
        "e2e_frames": processed,
        "e2e_fps": processed / seconds,
        "e2e_stage_ms": {k: v["mean_ms"] for k, v in stages.items()},
        "e2e_lane_cells": len(pipeline.scene.lanes),
        "frame_size": list(scene.frame_size),
    }


def main() -> None:
    root = data_root()
    parser = argparse.ArgumentParser(description="CPU runtime benchmark.")
    parser.add_argument(
        "--manifest", type=Path, default=root / "models" / "exported" / "manifest.json"
    )
    parser.add_argument("--sizes", type=int, nargs="+", default=[640, 480])
    parser.add_argument("--dataset", type=Path, default=root / "datasets" / "detrac_yolo")
    parser.add_argument("--video", type=Path, default=root / "videos" / "MVI_40701.mp4")
    parser.add_argument(
        "--scene", type=Path, default=REPO_ROOT / "configs" / "scenes" / "detrac" / "mvi_40701.yaml"
    )
    parser.add_argument("--thresholds", type=Path, default=REPO_ROOT / "configs" / "events.yaml")
    parser.add_argument("--e2e-frames", type=int, default=750)
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument("--skip-accuracy", action="store_true")
    parser.add_argument(
        "--gpu-reference", action="store_true", help="add PyTorch on the GPU at 640 for reference"
    )
    parser.add_argument("--out", type=Path, default=root / "eval" / "runtime" / "benchmark.json")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    metadata = pd.read_csv(args.dataset / "metadata.csv")
    test = metadata[metadata["split"] == "test"].reset_index(drop=True)
    sample = test.sample(50, random_state=0)["image"]
    frames = [cv2.imread(str(args.dataset / p)) for p in sample]
    thresholds = load_thresholds(args.thresholds)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    results = json.loads(args.out.read_text(encoding="utf-8")) if args.out.is_file() else {}
    results.setdefault("machine", {"cpu": cpu_name(), "target_fps": TARGET_FPS})
    rows = results.setdefault("rows", {})
    combinations = [(b, w, size, "cpu") for b, w in manifest.items() for size in args.sizes]
    if args.gpu_reference:
        combinations.append(("pytorch_gpu", manifest["pytorch"], 640, "0"))
    for backend, weights, size, device in combinations:
        key = f"{backend}@{size}"
        row = rows.get(key, {"backend": backend, "image_size": size, "weights": weights})
        detector = UltralyticsDetector(weights, image_size=size, confidence=0.1, device=device)
        if "latency_ms_mean" not in row:
            row.update(detector_latency(detector, frames, args.runs, warmup=20))
        if "e2e_fps" not in row:
            row.update(end_to_end(detector, args.video, args.scene, args.e2e_frames, thresholds))
            row["meets_target"] = row["e2e_fps"] >= TARGET_FPS
        # Accuracy does not depend on the device, so the GPU row reuses the CPU one.
        if not args.skip_accuracy and "map50_95_vehicle" not in row and device == "cpu":
            row.update(accuracy(weights, size, args.dataset, test))
        rows[key] = row
        args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(
            key,
            {k: v for k, v in row.items() if k not in ("weights", "e2e_stage_ms")},
            flush=True,
        )


if __name__ == "__main__":
    main()

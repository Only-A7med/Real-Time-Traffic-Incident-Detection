"""Run the full pipeline on a video file or stream.

Example:
    python -m incident_detection.pipeline --source video.mp4 --scene configs/scenes/x.yaml \
        --output out.mp4 --alerts alerts.jsonl
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2

from incident_detection.config import load_model_config, load_scene
from incident_detection.detection.factory import create_detector
from incident_detection.events.engine import build_rules, load_thresholds, merge_thresholds
from incident_detection.pipeline.reader import FrameReader
from incident_detection.pipeline.runner import AlertLog, Pipeline
from incident_detection.scene.geometry import Scene
from incident_detection.tracking.tracker import TRACKER_NAMES

REPO_ROOT = Path(__file__).resolve().parents[3]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect traffic incidents in a video.")
    parser.add_argument("--source", required=True, help="video file, stream URL or camera index")
    parser.add_argument("--scene", type=Path, help="scene YAML; omit to use the whole frame")
    parser.add_argument("--model-config", type=Path, default=REPO_ROOT / "configs" / "model.yaml")
    parser.add_argument("--weights", help="override the weights in the model configuration")
    parser.add_argument("--device", help="override the device in the model configuration")
    parser.add_argument("--thresholds", type=Path, default=REPO_ROOT / "configs" / "events.yaml")
    parser.add_argument("--tracker", choices=TRACKER_NAMES, default="botsort_fixed")
    parser.add_argument("--output", type=Path, help="annotated output video (.mp4)")
    parser.add_argument("--alerts", type=Path, help="JSON lines file for event starts and ends")
    parser.add_argument("--summary", type=Path, help="JSON file with timing and counts")
    parser.add_argument("--max-seconds", type=float)
    parser.add_argument("--live", action="store_true", help="drop frames when falling behind")
    parser.add_argument("--realtime", action="store_true", help="pace a file at its frame rate")
    parser.add_argument("--no-draw", action="store_true")
    parser.add_argument(
        "--calibrate-seconds",
        type=float,
        default=30.0,
        help="learn lane directions from the first seconds when the scene has none",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_config = load_model_config(args.model_config)
    overrides = {}
    if args.weights:
        overrides["weights"] = args.weights
    if args.device:
        overrides["device"] = args.device
    model_config = model_config.model_copy(update=overrides)
    detector = create_detector(model_config)

    source = int(args.source) if args.source.isdigit() else args.source
    reader = FrameReader(
        source, drop_oldest=args.live, realtime=args.realtime, max_seconds=args.max_seconds
    )
    width = int(reader.capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(reader.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if args.scene:
        scene_config = load_scene(args.scene)
        scene = Scene.from_config(scene_config)
        scene_thresholds = scene_config.thresholds
        if tuple(scene_config.frame_size) != (width, height):
            reader.resize_to = tuple(scene_config.frame_size)
    else:
        scene = Scene.whole_frame(Path(str(args.source)).stem, (width, height))
        scene_thresholds = {}
    thresholds = merge_thresholds(load_thresholds(args.thresholds), scene_thresholds)
    pipeline = Pipeline(
        detector,
        scene,
        build_rules(thresholds),
        tracker=args.tracker,
        frame_rate=reader.fps,
        class_names=model_config.class_names,
        draw=not args.no_draw,
        calibrate_s=args.calibrate_seconds,
    )

    writer = None
    if args.output and not args.no_draw:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), reader.fps, scene.frame_size
        )
    alerts = AlertLog(args.alerts) if args.alerts else None

    started = time.perf_counter()
    frames = 0
    fps = 0.0
    reader.start()
    try:
        for frame in reader:
            status = f"{scene.camera_id}  t={frame.timestamp:6.1f}s  {fps:5.1f} fps"
            result = pipeline.process(frame, status)
            frames += 1
            elapsed = time.perf_counter() - started
            fps = frames / elapsed if elapsed > 0 else 0.0
            if writer is not None and result.annotated is not None:
                writer.write(result.annotated)
            if alerts is not None:
                alerts.write(result.updates)
            for update in result.updates:
                if update.phase in ("started", "upgraded", "ended"):
                    event = update.event
                    print(
                        f"[{frame.timestamp:7.2f}s] {update.phase} {event.event_type} "
                        f"tracks={event.track_ids} conf={event.confidence:.2f}",
                        flush=True,
                    )
    finally:
        reader.stop()
        closing = pipeline.finish()
        if alerts is not None:
            alerts.write(closing)
            alerts.close()
        if writer is not None:
            writer.release()

    elapsed = time.perf_counter() - started
    summary = {
        "source": str(args.source),
        "frames": frames,
        "dropped_frames": reader.dropped,
        "seconds": round(elapsed, 2),
        "fps": round(frames / elapsed, 2) if elapsed > 0 else 0.0,
        "stages": pipeline.stats.summary(),
        "events": len(pipeline.engine.finished),
    }
    print(json.dumps(summary, indent=2))
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

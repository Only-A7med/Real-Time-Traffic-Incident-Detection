"""Own generalisation set: frames from footage outside UA-DETRAC, labelled by hand.

``export`` samples frames evenly from a folder of videos into a labelling queue with the
current model's detections as pre-annotations; after the frames are corrected in Label
Studio and imported with ``labelstudio import``, ``evaluate`` scores any model on them.

Examples:
    python -m incident_detection.retraining.generalisation export --videos <dir> --frames 300
    python -m incident_detection.retraining.generalisation evaluate --labels <imported dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from incident_detection.config import data_root
from incident_detection.detection.ultralytics_backend import UltralyticsDetector
from incident_detection.monitoring.queue import LabellingQueue


def sample_times(duration: float, count: int, margin: float = 1.0) -> list[float]:
    if count <= 0 or duration <= 2 * margin:
        return []
    step = (duration - 2 * margin) / count
    return [margin + step * (i + 0.5) for i in range(count)]


def export_frames(
    videos: list[Path], total: int, weights: Path, queue_dir: Path, device: str
) -> int:
    detector = UltralyticsDetector(weights, confidence=0.1, device=device)
    queue = LabellingQueue(queue_dir, max_frames=total + 10, min_interval_s=0.0)
    per_video = max(1, total // max(len(videos), 1))
    written = 0
    for video in videos:
        capture = cv2.VideoCapture(str(video))
        fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
        duration = capture.get(cv2.CAP_PROP_FRAME_COUNT) / fps
        for t in sample_times(duration, per_video):
            if written >= total:
                break
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
            ok, frame = capture.read()
            if not ok:
                continue
            detections = detector.predict_array(frame)
            path = queue.offer(
                video.stem,
                t,
                frame,
                detections,
                detector.model_version,
                reason="generalisation",
                require_uncertain=False,
            )
            if path is not None:
                written += 1
        capture.release()
    return written


def main() -> None:
    root = data_root()
    parser = argparse.ArgumentParser(description="Own generalisation set.")
    sub = parser.add_subparsers(dest="command", required=True)
    exp = sub.add_parser("export")
    exp.add_argument("--videos", type=Path, default=root / "raw" / "cadp" / "videos")
    exp.add_argument("--frames", type=int, default=300)
    exp.add_argument("--max-videos", type=int, default=60)
    exp.add_argument("--weights", type=Path, default=root / "models" / "detector.pt")
    exp.add_argument("--queue", type=Path, default=root / "generalisation" / "queue")
    exp.add_argument("--device", default="cpu")
    ev = sub.add_parser("evaluate")
    ev.add_argument("--labels", type=Path, default=root / "datasets" / "generalisation")
    ev.add_argument("--weights", type=Path, default=root / "models" / "detector.pt")
    ev.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.command == "export":
        videos = sorted(args.videos.glob("*.mp4"))[: args.max_videos]
        n = export_frames(videos, args.frames, args.weights, args.queue, args.device)
        print(f"exported {n} frames to {args.queue}")
        return
    from incident_detection.retraining.retrain import score_images

    images = sorted(args.labels.glob("images/*/*.jpg"))
    if not images:
        raise SystemExit(f"no labelled images under {args.labels}; label and import them first")
    print(json.dumps(score_images(args.weights, images, args.device), indent=2))


if __name__ == "__main__":
    main()

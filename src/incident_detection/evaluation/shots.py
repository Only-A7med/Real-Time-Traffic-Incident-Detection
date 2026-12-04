"""Split edited footage into single-camera shots.

Many public accident videos are news edits: several cameras, replays and slow motion
cut together. The rules assume one fixed camera, so each shot is cut out as its own clip
and labelled on its own.

Example:
    python -m incident_detection.evaluation.shots video.mp4 --out-dir clips/
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np


def frame_signature(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
    grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return cv2.normalize(hist, hist).flatten(), grey


def detect_shots(
    video: Path, threshold: float = 0.5, max_pixel_change: float = 20.0, min_length_s: float = 1.0
) -> list[tuple[float, float]]:
    """Shot boundaries between consecutive frames.

    A cut is either a drop in colour-histogram correlation (a different scene) or a large
    mean change of a tiny greyscale image (the same colours from another angle, which
    the histogram alone misses).
    """
    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    shots = []
    start = 0.0
    previous = None
    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        signature = frame_signature(frame)
        t = index / fps
        if previous is not None:
            similarity = cv2.compareHist(previous[0], signature[0], cv2.HISTCMP_CORREL)
            change = float(np.abs(previous[1] - signature[1]).mean())
            is_cut = similarity < threshold or change > max_pixel_change
            if is_cut and t - start >= min_length_s:
                shots.append((start, t))
                start = t
        previous = signature
        index += 1
    capture.release()
    end = index / fps
    if end - start > 0:
        shots.append((start, end))
    return shots


def cut(video: Path, start: float, end: float, out: Path, max_width: int = 960) -> None:
    """Re-encode one shot to H.264, scaled down to ``max_width`` if wider."""
    out.parent.mkdir(parents=True, exist_ok=True)
    scale = f"scale='min({max_width},iw)':-2"
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-ss", f"{start:.3f}", "-i", str(video),
            "-t", f"{end - start:.3f}", "-vf", scale, "-an", "-c:v", "libx264",
            "-preset", "veryfast", "-crf", "20", str(out),
        ],
        check=True,
    )  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect and cut single-camera shots.")
    parser.add_argument("video", type=Path)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--min-length", type=float, default=6.0, help="shortest shot to cut")
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()
    shots = detect_shots(args.video, args.threshold)
    print(json.dumps([(round(a, 2), round(b, 2)) for a, b in shots]))
    if args.out_dir:
        for i, (start, end) in enumerate(shots):
            if end - start >= args.min_length:
                cut(args.video, start, end, args.out_dir / f"{args.video.stem}_shot{i:02d}.mp4")


if __name__ == "__main__":
    main()

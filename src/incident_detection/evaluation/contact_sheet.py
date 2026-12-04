"""Contact sheets of video frames with timestamps, for labelling event times by eye.

Example:
    python -m incident_detection.evaluation.contact_sheet video.mp4 --step 2 --out sheet.jpg
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def contact_sheet(
    video: Path,
    start: float = 0.0,
    end: float | None = None,
    step: float = 2.0,
    columns: int = 4,
    thumb_width: int = 320,
    max_frames: int = 16,
) -> np.ndarray:
    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    duration = capture.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    end = duration if end is None else min(end, duration)
    thumbs = []
    t = start
    while t < end and len(thumbs) < max_frames:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
        ok, frame = capture.read()
        if not ok:
            break
        scale = thumb_width / frame.shape[1]
        thumb = cv2.resize(frame, (thumb_width, int(frame.shape[0] * scale)))
        label = f"{t:.1f}s"
        cv2.putText(thumb, label, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
        cv2.putText(thumb, label, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
        thumbs.append(thumb)
        t += step
    capture.release()
    if not thumbs:
        raise RuntimeError(f"no frames read from {video}")
    height = thumbs[0].shape[0]
    blank = np.zeros_like(thumbs[0])
    while len(thumbs) % columns:
        thumbs.append(blank)
    rows = [np.hstack(thumbs[i : i + columns]) for i in range(0, len(thumbs), columns)]
    sheet = np.vstack(rows)
    return sheet[: len(rows) * height]


def main() -> None:
    parser = argparse.ArgumentParser(description="Make a timestamped contact sheet.")
    parser.add_argument("video", type=Path)
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--end", type=float)
    parser.add_argument("--step", type=float, default=2.0)
    parser.add_argument("--columns", type=int, default=4)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--max-frames", type=int, default=16)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sheet = contact_sheet(
        args.video, args.start, args.end, args.step, args.columns, args.width, args.max_frames
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main()

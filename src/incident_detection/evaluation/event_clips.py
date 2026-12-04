"""Build the event evaluation videos listed in data/events/videos.csv.

- CADP clips are cut from the downloaded videos at the listed times: one camera shot that
  contains the accident, without the replays news edits add.
- Wrong-way driving is too rare to find in public fixed-camera footage, so wrong-way test
  videos are synthetic: a UA-DETRAC video plays forward, then the last ``reverse_s``
  seconds play backwards. Every vehicle moving during the reversed part drives against
  the direction its lane showed during the forward part. These are marked synthetic and
  reported separately.

Example:
    python -m incident_detection.evaluation.event_clips
"""

from __future__ import annotations

import csv
import subprocess
from pathlib import Path

import cv2

from incident_detection.config import data_root
from incident_detection.evaluation.shots import cut

REPO_ROOT = Path(__file__).resolve().parents[3]
VIDEOS_CSV = REPO_ROOT / "data" / "events" / "videos.csv"


def reversed_tail_video(source: Path, reverse_at: float, reverse_s: float, out: Path) -> None:
    """Frames up to ``reverse_at`` in order, then back from there for ``reverse_s`` seconds."""
    capture = cv2.VideoCapture(str(source))
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    last = int(round(reverse_at * fps))
    frames = []
    for _ in range(last):
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    back = frames[-2 : -int(round(reverse_s * fps)) - 2 : -1]
    height, width = frames[0].shape[:2]
    out.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264",
        "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", str(out),
    ]  # fmt: skip
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    assert process.stdin is not None
    for frame in [*frames, *back]:
        process.stdin.write(frame.tobytes())
    process.stdin.close()
    if process.wait() != 0:
        raise RuntimeError(f"ffmpeg failed for {out}")


def main() -> None:
    root = data_root()
    with VIDEOS_CSV.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        target = root / row["path"]
        if target.is_file() or not row["origin"]:
            continue
        origin = root / row["origin"]
        start, end = float(row["origin_start"]), float(row["origin_end"])
        if row["reverse_s"]:
            reversed_tail_video(origin, end, float(row["reverse_s"]), target)
        else:
            cut(origin, start, end, target)
        print(f"built {target}", flush=True)


if __name__ == "__main__":
    main()

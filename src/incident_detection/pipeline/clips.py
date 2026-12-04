"""Rolling frame buffer per camera and event clips cut from it.

Frames are kept JPEG-encoded: ten seconds of raw 960x540 frames at 25 fps would take
about 390 MB per camera, the encoded ones about 15 MB.
"""

from __future__ import annotations

import shutil
import subprocess
import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


class ClipBuffer:
    def __init__(self, seconds: float = 10.0, quality: int = 80) -> None:
        self.seconds = seconds
        self.quality = quality
        self.frames: deque[tuple[float, bytes]] = deque()
        self._lock = threading.Lock()

    def add(self, timestamp: float, image: np.ndarray) -> bytes:
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        data = encoded.tobytes()
        with self._lock:
            self.frames.append((timestamp, data))
            while self.frames and timestamp - self.frames[0][0] > self.seconds:
                self.frames.popleft()
        return data

    def since(self, start: float) -> list[tuple[float, bytes]]:
        with self._lock:
            return [(t, f) for t, f in self.frames if t >= start]


@dataclass
class PendingClip:
    event_id: str
    event_ts: float
    path: Path
    frames: list[tuple[float, bytes]]
    on_done: Callable[[str, str], None] | None = None
    after_s: float = 5.0
    done: bool = field(default=False)


def write_mp4(frames: list[bytes], fps: float, path: Path) -> None:
    """Encode JPEG frames to H.264 with FFmpeg, falling back to OpenCV's MPEG-4 writer."""
    path.parent.mkdir(parents=True, exist_ok=True)
    images = [cv2.imdecode(np.frombuffer(f, np.uint8), cv2.IMREAD_COLOR) for f in frames]
    height, width = images[0].shape[:2]
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        command = [
            ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}", "-r", f"{fps:.3f}", "-i", "-", "-an",
            "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(path),
        ]  # fmt: skip
        process = subprocess.Popen(command, stdin=subprocess.PIPE)
        assert process.stdin is not None
        for image in images:
            process.stdin.write(image.tobytes())
        process.stdin.close()
        if process.wait() == 0:
            return
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    for image in images:
        writer.write(image)
    writer.release()


class ClipRecorder:
    """Collects the frames after each event and writes the clip in a background thread."""

    def __init__(
        self, buffer: ClipBuffer, clips_dir: Path, before_s: float = 5.0, after_s: float = 5.0
    ) -> None:
        self.buffer = buffer
        self.clips_dir = clips_dir
        self.before_s = before_s
        self.after_s = after_s
        self.pending: list[PendingClip] = []
        self.fps = 25.0

    def start(
        self,
        event_id: str,
        event_ts: float,
        camera_id: str,
        on_done: Callable[[str, str], None] | None = None,
    ) -> None:
        path = self.clips_dir / camera_id / f"{event_id}.mp4"
        frames = self.buffer.since(event_ts - self.before_s)
        self.pending.append(PendingClip(event_id, event_ts, path, frames, on_done, self.after_s))

    def add(self, timestamp: float, jpeg: bytes) -> None:
        """Feed every new frame; clips whose after-window is complete are written."""
        for clip in self.pending:
            clip.frames.append((timestamp, jpeg))
            if timestamp - clip.event_ts >= clip.after_s:
                clip.done = True
                threading.Thread(target=self._write, args=(clip,), daemon=True).start()
        self.pending = [c for c in self.pending if not c.done]

    def flush(self) -> None:
        """Write unfinished clips with what they have, for shutdown or the end of a file."""
        for clip in self.pending:
            self._write(clip)
        self.pending = []

    def _write(self, clip: PendingClip) -> None:
        if not clip.frames:
            return
        write_mp4([f for _, f in clip.frames], self.fps, clip.path)
        if clip.on_done is not None:
            clip.on_done(clip.event_id, str(clip.path))

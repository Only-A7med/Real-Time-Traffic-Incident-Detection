"""Frame reading in its own thread.

For a live source the queue drops its oldest frame when the consumer falls behind, so
the pipeline always works on recent frames instead of building up lag. For offline
evaluation every frame is kept and the reader waits for the consumer.
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Frame:
    index: int
    timestamp: float  # seconds of video time for files, seconds since start for live
    image: np.ndarray


class FrameReader:
    def __init__(
        self,
        source: str | Path | int,
        queue_size: int = 4,
        drop_oldest: bool = True,
        realtime: bool = False,
        loop: bool = False,
        max_seconds: float | None = None,
        resize_to: tuple[int, int] | None = None,
    ) -> None:
        """
        realtime: pace a file source at its own frame rate, to imitate a live camera.
        loop: restart a file at its end (a looped file used as a fake live stream).
        """
        self.source = str(source) if isinstance(source, Path) else source
        self.capture = cv2.VideoCapture(self.source)
        if not self.capture.isOpened():
            raise RuntimeError(f"cannot open video source {source!r}")
        fps = self.capture.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps and fps > 1 else 25.0
        self.queue: queue.Queue[Frame | None] = queue.Queue(maxsize=queue_size)
        self.drop_oldest = drop_oldest
        self.realtime = realtime
        self.loop = loop
        self.max_seconds = max_seconds
        self.resize_to = resize_to
        self.dropped = 0
        self.read_count = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="frame-reader", daemon=True)

    def start(self) -> FrameReader:
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)
        self.capture.release()

    def __iter__(self):
        while True:
            item = self.queue.get()
            if item is None:
                return
            yield item

    def _put(self, item: Frame | None) -> None:
        if self.drop_oldest:
            # The end marker is put the same way, so it always gets through.
            try:
                self.queue.put_nowait(item)
            except queue.Full:
                self._discard_one()
                self.queue.put_nowait(item)
            return
        # Offline every frame and the end marker wait for room, however slow the consumer
        # is; only stop() gives up. Making room for the end marker here once threw away a
        # frame whenever the consumer took more than the put timeout on one frame.
        while not self._stop.is_set():
            try:
                self.queue.put(item, timeout=0.1)
                return
            except queue.Full:
                continue

    def _discard_one(self) -> None:
        try:
            self.queue.get_nowait()
            self.dropped += 1
        except queue.Empty:
            pass

    def _run(self) -> None:
        # The index keeps counting across loops, so timestamps keep increasing.
        index = 0
        started = time.perf_counter()
        while not self._stop.is_set():
            ok, image = self.capture.read()
            if not ok:
                if self.loop and index > 0:
                    self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break
            timestamp = index / self.fps
            if self.max_seconds is not None and timestamp > self.max_seconds:
                break
            if self.realtime:
                delay = started + timestamp - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
            if self.resize_to is not None and (image.shape[1], image.shape[0]) != self.resize_to:
                image = cv2.resize(image, self.resize_to, interpolation=cv2.INTER_AREA)
            self.read_count += 1
            self._put(Frame(index, timestamp, image))
            index += 1
        self._put(None)

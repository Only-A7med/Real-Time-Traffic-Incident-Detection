"""One background thread per camera: read, run the pipeline, store alerts, cut clips."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from incident_detection.detection.base import Detector
from incident_detection.events.base import EventRule
from incident_detection.pipeline.clips import ClipBuffer, ClipRecorder
from incident_detection.pipeline.reader import FrameReader
from incident_detection.pipeline.runner import FrameResult, Pipeline
from incident_detection.scene.geometry import Scene
from incident_detection.service.storage import AlertStore

log = logging.getLogger(__name__)

AlertCallback = Callable[[dict[str, Any]], None]
FrameCallback = Callable[[str, FrameResult, float], None]


class CameraWorker:
    def __init__(
        self,
        camera_id: str,
        source: str,
        scene: Scene,
        detector: Detector,
        rules: list[EventRule],
        store: AlertStore,
        clips_dir: Path,
        tracker: str = "botsort_fixed",
        class_names: list[str] | None = None,
        realtime: bool = True,
        loop: bool = True,
        clip_before_s: float = 5.0,
        clip_after_s: float = 5.0,
        calibrate_s: float = 0.0,
        on_alert: AlertCallback | None = None,
        on_frame: FrameCallback | None = None,
    ) -> None:
        self.camera_id = camera_id
        self.source = source
        self.scene = scene
        self.detector = detector
        self.rules = rules
        self.store = store
        self.tracker = tracker
        self.class_names = class_names
        self.realtime = realtime
        self.loop = loop
        self.on_alert = on_alert
        self.on_frame = on_frame
        self.buffer = ClipBuffer(seconds=clip_before_s + clip_after_s)
        self.recorder = ClipRecorder(self.buffer, clips_dir, clip_before_s, clip_after_s)
        self.calibrate_s = calibrate_s
        self.latest_jpeg: bytes | None = None
        self.frames = 0
        self.fps = 0.0
        self.status = "starting"
        self.error: str | None = None
        self.reader: FrameReader | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"camera-{camera_id}", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self.reader is not None:
            self.reader.stop()
        self._thread.join(timeout=10)

    @property
    def finished(self) -> bool:
        return not self._thread.is_alive()

    def info(self) -> dict[str, Any]:
        return {
            "camera_id": self.camera_id,
            "source": self.source,
            "status": self.status,
            "frames": self.frames,
            "fps": round(self.fps, 1),
            "dropped_frames": self.reader.dropped if self.reader else 0,
            "error": self.error,
        }

    def _run(self) -> None:
        try:
            self._process()
        except Exception as error:  # a broken camera must not take the service down
            log.exception("camera %s failed", self.camera_id)
            self.status = "error"
            self.error = str(error)

    def _process(self) -> None:
        self.reader = FrameReader(
            self.source,
            # A paced or live source must not build up lag; an unpaced file is processed
            # frame by frame (offline runs and tests).
            drop_oldest=self.realtime,
            realtime=self.realtime,
            loop=self.loop,
            resize_to=self.scene.frame_size,
        )
        self.recorder.fps = self.reader.fps
        pipeline = Pipeline(
            self.detector,
            self.scene,
            self.rules,
            tracker=self.tracker,  # type: ignore[arg-type]
            frame_rate=self.reader.fps,
            class_names=self.class_names,
            calibrate_s=self.calibrate_s,
        )
        model_version = getattr(self.detector, "model_version", "unknown")
        self.reader.start()
        self.status = "running"
        window_start, window_frames = time.perf_counter(), 0
        for frame in self.reader:
            if self._stop.is_set():
                break
            status = f"{self.camera_id}  {self.fps:4.1f} fps"
            result = pipeline.process(frame, status)
            jpeg = self.buffer.add(frame.timestamp, result.annotated)  # type: ignore[arg-type]
            self.latest_jpeg = jpeg
            self.recorder.add(frame.timestamp, jpeg)
            self.frames += 1
            window_frames += 1
            elapsed = time.perf_counter() - window_start
            if elapsed >= 2.0:
                self.fps = window_frames / elapsed
                window_start, window_frames = time.perf_counter(), 0
            for update in result.updates:
                if update.phase == "started":
                    self.store.add(update.event, time.time(), model_version)
                    self.recorder.start(
                        update.event.event_id,
                        frame.timestamp,
                        self.camera_id,
                        on_done=self.store.set_clip,
                    )
                elif update.phase == "upgraded":
                    self.store.upgrade(update.event)
                elif update.phase == "ended":
                    self.store.finish(update.event)
                if update.phase in ("started", "upgraded", "ended") and self.on_alert is not None:
                    self.on_alert({"phase": update.phase, **asdict(update.event)})
            if self.on_frame is not None:
                self.on_frame(self.camera_id, result, frame.timestamp)
        for update in pipeline.finish():
            self.store.finish(update.event)
        self.recorder.flush()
        self.status = "stopped"

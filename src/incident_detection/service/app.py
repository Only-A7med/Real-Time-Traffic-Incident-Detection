"""FastAPI service: camera workers, alert history, live alert push, streams and the dashboard.

Run with:
    uvicorn incident_detection.service.app:app --host 127.0.0.1 --port 8000
or:
    python -m incident_detection.service
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from incident_detection.config import (
    AppConfig,
    ModelConfig,
    expand_env,
    load_app_config,
    load_model_config,
    load_scene,
)
from incident_detection.detection.base import Detector
from incident_detection.events.engine import build_rules, load_thresholds, merge_thresholds
from incident_detection.monitoring.drift import DriftMonitor, Reference, frame_features
from incident_detection.monitoring.metrics import ServiceMetrics
from incident_detection.monitoring.queue import LabellingQueue
from incident_detection.pipeline.runner import FrameResult
from incident_detection.scene.geometry import Scene
from incident_detection.service.storage import AlertStore
from incident_detection.service.worker import CameraWorker

log = logging.getLogger(__name__)
REPO_ROOT = Path(__file__).resolve().parents[3]
DASHBOARD_DIR = REPO_ROOT / "dashboard"
DetectorFactory = Callable[[ModelConfig], Detector]


class Broadcaster:
    """Fans alerts out to every connected WebSocket client.

    Camera workers run in threads, so they hand messages to the event loop with
    ``call_soon_threadsafe`` instead of touching the asyncio queues directly.
    """

    def __init__(self) -> None:
        self.loop: asyncio.AbstractEventLoop | None = None
        self.clients: set[asyncio.Queue[dict[str, Any]]] = set()

    def publish(self, message: dict[str, Any]) -> None:
        if self.loop is None:
            return
        for queue in list(self.clients):
            self.loop.call_soon_threadsafe(queue.put_nowait, message)


class ServiceState:
    def __init__(self) -> None:
        self.config: AppConfig | None = None
        self.model_version = "unknown"
        self.workers: dict[str, CameraWorker] = {}
        self.store: AlertStore | None = None
        self.broadcaster = Broadcaster()
        self.clips_dir = Path()
        self.metrics = ServiceMetrics()
        self.drift: dict[str, DriftMonitor] = {}
        self.reference: Reference | None = None
        self.queue: LabellingQueue | None = None
        self.drift_threshold = 0.25
        self.drift_window = 3000
        self.drift_baseline = 9000

    def on_alert(self, message: dict[str, Any]) -> None:
        if message["phase"] == "started":
            self.metrics.observe_alert(message["camera_id"], message["event_type"])
        self.broadcaster.publish(message)

    def on_frame(self, camera_id: str, result: FrameResult, timestamp: float) -> None:
        worker = self.workers.get(camera_id)
        if worker is None:
            return
        dropped = worker.reader.dropped if worker.reader else 0
        self.metrics.observe_frame(camera_id, result, worker.fps, dropped)
        if self.reference is None:
            return
        monitor = self.drift.get(camera_id)
        if monitor is None:
            monitor = DriftMonitor(
                self.reference,
                self.drift_window,
                threshold=self.drift_threshold,
                baseline_frames=self.drift_baseline,
            )
            self.drift[camera_id] = monitor
        height = result.frame.image.shape[0]
        monitor.add(frame_features(result.detections, height))
        # PSI over the whole window is recomputed every 5 seconds of video, not every frame.
        if monitor.frames % 125 == 0:
            for feature, value in monitor.scores().items():
                self.metrics.drift_psi.labels(camera_id, feature).set(value)
            self.metrics.drift_flag.labels(camera_id).set(1 if monitor.drifting else 0)
        if monitor.drifting and self.queue is not None:
            queued = self.queue.offer(
                camera_id, timestamp, result.frame.image, result.detections, self.model_version
            )
            if queued is not None:
                self.metrics.queue_size.set(self.queue.size())


def default_detector(config: ModelConfig) -> Detector:
    from incident_detection.detection.factory import create_detector

    return create_detector(config)


def create_app(
    config_path: Path | None = None,
    detector_factory: DetectorFactory | None = None,
    realtime: bool = True,
    loop_sources: bool = True,
) -> FastAPI:
    config_path = config_path or Path(
        os.environ.get("TID_APP_CONFIG", REPO_ROOT / "configs" / "app.yaml")
    )
    state = ServiceState()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        state.broadcaster.loop = asyncio.get_running_loop()
        config = load_app_config(config_path)
        state.config = config
        model_config = load_model_config(_resolve(config.model_config_path))
        detector = (detector_factory or default_detector)(model_config)
        state.model_version = getattr(detector, "model_version", Path(model_config.weights).stem)
        state.metrics.set_model(state.model_version)
        reference_path = Path(expand_env(config.drift_reference))
        if reference_path.is_file():
            state.reference = Reference.load(reference_path)
        else:
            log.warning("no drift reference at %s; drift monitoring is off", reference_path)
        state.drift_threshold = config.drift_threshold
        state.drift_window = config.drift_window_frames
        state.drift_baseline = config.drift_baseline_frames
        state.queue = LabellingQueue(Path(expand_env(config.labelling_queue)))
        state.store = AlertStore(expand_env(config.database))
        state.clips_dir = Path(expand_env(config.clips_dir))
        thresholds = load_thresholds(_resolve(config.thresholds_path))
        for scene_path in config.scenes:
            scene_config = load_scene(_resolve(scene_path))
            scene = Scene.from_config(scene_config)
            worker = CameraWorker(
                camera_id=scene.camera_id,
                source=scene_config.source,
                scene=scene,
                detector=detector,
                rules=build_rules(merge_thresholds(thresholds, scene_config.thresholds)),
                store=state.store,
                clips_dir=state.clips_dir,
                tracker=config.tracker,
                class_names=model_config.class_names,
                realtime=realtime,
                loop=loop_sources,
                clip_before_s=config.clip_seconds_before,
                clip_after_s=config.clip_seconds_after,
                calibrate_s=config.calibrate_seconds,
                on_alert=state.on_alert,
                on_frame=state.on_frame,
            )
            state.workers[scene.camera_id] = worker
            worker.start()
        yield
        for worker in state.workers.values():
            worker.stop()
        state.store.close()

    app = FastAPI(title="Traffic incident detection", lifespan=lifespan)
    app.state.service = state

    @app.get("/health")
    def health() -> dict[str, Any]:
        cameras = {cid: w.status for cid, w in state.workers.items()}
        healthy = all(s in ("starting", "running") for s in cameras.values())
        return {
            "status": "ok" if healthy else "degraded",
            "model_version": state.model_version,
            "cameras": cameras,
        }

    @app.get("/cameras")
    def cameras() -> list[dict[str, Any]]:
        return [w.info() for w in state.workers.values()]

    @app.get("/cameras/{camera_id}/stream")
    async def stream(camera_id: str) -> StreamingResponse:
        worker = state.workers.get(camera_id)
        if worker is None:
            raise HTTPException(404, f"unknown camera {camera_id}")

        async def frames() -> AsyncIterator[bytes]:
            last = None
            while True:
                jpeg = worker.latest_jpeg
                if jpeg is not None and jpeg is not last:
                    last = jpeg
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                await asyncio.sleep(0.04)

        return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.get("/cameras/{camera_id}/snapshot")
    def snapshot(camera_id: str) -> Response:
        worker = state.workers.get(camera_id)
        if worker is None or worker.latest_jpeg is None:
            raise HTTPException(404, "no frame yet")
        return Response(worker.latest_jpeg, media_type="image/jpeg")

    @app.get("/alerts")
    def alerts(
        camera: str | None = None,
        type: str | None = Query(None, alias="type"),  # noqa: A002
        since: float | None = None,
        limit: int = Query(200, ge=1, le=1000),
    ) -> list[dict[str, Any]]:
        assert state.store is not None
        return state.store.query(camera, type, since, limit)

    @app.get("/alerts/{alert_id}/clip")
    def clip(alert_id: str) -> FileResponse:
        assert state.store is not None
        alert = state.store.get(alert_id)
        if alert is None:
            raise HTTPException(404, "unknown alert")
        if not alert["clip_path"] or not Path(alert["clip_path"]).is_file():
            raise HTTPException(404, "clip not ready")
        return FileResponse(alert["clip_path"], media_type="video/mp4")

    @app.websocket("/ws/alerts")
    async def ws_alerts(socket: WebSocket) -> None:
        await socket.accept()
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        state.broadcaster.clients.add(queue)
        try:
            while True:
                message = await queue.get()
                await socket.send_json(message)
        except WebSocketDisconnect:
            pass
        finally:
            state.broadcaster.clients.discard(queue)

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(state.metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/drift")
    def drift() -> dict[str, Any]:
        return {
            "threshold": state.drift_threshold,
            "reference_loaded": state.reference is not None,
            "cameras": {
                cid: {
                    "psi": m.last,
                    "drifting": m.drifting,
                    "frames": m.frames,
                    "baseline_complete": m.camera_reference is not None,
                }
                for cid, m in state.drift.items()
            },
            "labelling_queue_frames": state.queue.size() if state.queue else 0,
        }

    @app.get("/")
    def dashboard() -> FileResponse:
        return FileResponse(DASHBOARD_DIR / "index.html")

    if DASHBOARD_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=DASHBOARD_DIR), name="static")
    return app


def _resolve(path: str | Path) -> Path:
    path = Path(expand_env(str(path)))
    return path if path.is_absolute() else REPO_ROOT / path


app = create_app()

"""Build the demo: annotated segments of several videos stitched into one MP4, each segment
also saved on its own, and a short GIF for the README.

Every segment is processed from the start of its video so that tracking and lane learning
are warmed up, but only the frames from ``start`` on are written.

Example:
    python -m incident_detection.pipeline.demo --config configs/demo.yaml
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
from pydantic import BaseModel

from incident_detection.config import data_root, load_model_config, load_scene, read_yaml
from incident_detection.detection.factory import create_detector
from incident_detection.events.engine import build_rules, load_thresholds, merge_thresholds
from incident_detection.pipeline.clips import write_mp4
from incident_detection.pipeline.reader import FrameReader
from incident_detection.pipeline.runner import Pipeline
from incident_detection.scene.geometry import Scene

REPO_ROOT = Path(__file__).resolve().parents[3]
OUTPUT_SIZE = (960, 540)


class Segment(BaseModel):
    name: str
    source: str  # relative to the data root
    scene: str | None = None
    start: float = 0.0
    seconds: float = 15.0
    caption: str = ""


class GifSpec(BaseModel):
    segment: str
    start: float = 0.0
    seconds: float = 8.0
    width: int = 640
    fps: int = 10


class DemoConfig(BaseModel):
    segments: list[Segment]
    gif: GifSpec | None = None


def fit(image: np.ndarray, size: tuple[int, int] = OUTPUT_SIZE) -> np.ndarray:
    """Letterbox to the output size so segments of different sizes can be concatenated."""
    width, height = size
    scale = min(width / image.shape[1], height / image.shape[0])
    resized = cv2.resize(image, (round(image.shape[1] * scale), round(image.shape[0] * scale)))
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    y = (height - resized.shape[0]) // 2
    x = (width - resized.shape[1]) // 2
    canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    return canvas


def caption(image: np.ndarray, text: str) -> np.ndarray:
    if not text:
        return image
    cv2.rectangle(image, (0, image.shape[0] - 34), (image.shape[1], image.shape[0]), (0, 0, 0), -1)
    cv2.putText(
        image,
        text,
        (12, image.shape[0] - 11),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return image


def render_segment(segment: Segment, detector, thresholds: dict, root: Path, out: Path) -> Path:
    source = root / segment.source
    reader = FrameReader(
        str(source), drop_oldest=False, max_seconds=segment.start + segment.seconds
    )
    if segment.scene:
        scene_config = load_scene(REPO_ROOT / segment.scene)
        scene = Scene.from_config(scene_config)
        reader.resize_to = tuple(scene_config.frame_size)
        scene_thresholds = scene_config.thresholds
    else:
        width = int(reader.capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(reader.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        scene = Scene.whole_frame(segment.name, (width, height))
        scene_thresholds = {}
    pipeline = Pipeline(
        detector,
        scene,
        build_rules(merge_thresholds(thresholds, scene_thresholds)),
        frame_rate=reader.fps,
        calibrate_s=30.0,
    )
    frames: list[bytes] = []
    reader.start()
    try:
        for frame in reader:
            status = f"{segment.name}  t={frame.timestamp:5.1f}s"
            result = pipeline.process(frame, status)
            for update in result.updates:
                if update.phase in ("started", "upgraded") and frame.timestamp >= segment.start:
                    event = update.event
                    print(f"  {frame.timestamp:5.1f}s {update.phase} {event.event_type} "
                          f"tracks {event.track_ids}", flush=True)  # fmt: skip
            if frame.timestamp >= segment.start and result.annotated is not None:
                image = caption(fit(result.annotated), segment.caption)
                frames.append(
                    cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
                )
    finally:
        reader.stop()
        pipeline.finish()
    path = out / f"{segment.name}.mp4"
    write_mp4(frames, reader.fps, path)
    print(f"{segment.name}: {len(frames)} frames -> {path}", flush=True)
    return path


def concatenate(parts: list[Path], out: Path) -> None:
    """Join the segments into one 25 fps video.

    The segments have different frame rates (UA-DETRAC 25 fps, some CADP clips 30), and
    FFmpeg's concat demuxer then mixes up their timestamps and drops seconds; the concat
    filter resamples each segment to 25 fps first.
    """
    inputs = [arg for part in parts for arg in ("-i", str(part))]
    chains = "".join(f"[{i}:v]fps=25,setpts=PTS-STARTPTS[v{i}];" for i in range(len(parts)))
    joined = "".join(f"[v{i}]" for i in range(len(parts)))
    graph = f"{chains}{joined}concat=n={len(parts)}:v=1:a=0[out]"
    subprocess.run(
        [
            ffmpeg(),
            "-y",
            "-loglevel",
            "error",
            *inputs,
            "-filter_complex",
            graph,
            "-map",
            "[out]",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out),
        ],
        check=True,
    )


def make_gif(video: Path, spec: GifSpec, out: Path) -> None:
    filters = f"fps={spec.fps},scale={spec.width}:-1:flags=lanczos"
    palette = out.with_suffix(".png")
    common = [
        "-y",
        "-loglevel",
        "error",
        "-ss",
        str(spec.start),
        "-t",
        str(spec.seconds),
        "-i",
        str(video),
    ]
    subprocess.run(
        [ffmpeg(), *common, "-vf", f"{filters},palettegen=max_colors=128", str(palette)], check=True
    )
    subprocess.run(
        [
            ffmpeg(),
            *common,
            "-i",
            str(palette),
            "-lavfi",
            f"{filters}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=4",
            str(out),
        ],
        check=True,
    )
    palette.unlink()


def ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if path is None:
        raise SystemExit("FFmpeg is required to build the demo")
    return path


def main() -> None:
    root = data_root()
    parser = argparse.ArgumentParser(description="Build the annotated demo video and GIF.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "demo.yaml")
    parser.add_argument("--model-config", type=Path, default=REPO_ROOT / "configs" / "model.yaml")
    parser.add_argument("--thresholds", type=Path, default=REPO_ROOT / "configs" / "events.yaml")
    parser.add_argument("--device", help="override the model configuration's device")
    parser.add_argument("--out", type=Path, default=root / "demo")
    parser.add_argument("--gif", type=Path, default=REPO_ROOT / "docs" / "figures" / "demo.gif")
    parser.add_argument("--only", nargs="+", help="render only these segments")
    args = parser.parse_args()

    config = DemoConfig.model_validate(read_yaml(args.config))
    model_config = load_model_config(args.model_config)
    if args.device:
        model_config = model_config.model_copy(update={"device": args.device})
    detector = create_detector(model_config)
    thresholds = load_thresholds(args.thresholds)
    args.out.mkdir(parents=True, exist_ok=True)
    parts = []
    for segment in config.segments:
        path = args.out / f"{segment.name}.mp4"
        if args.only is None or segment.name in args.only:
            path = render_segment(segment, detector, thresholds, root, args.out)
        parts.append(path)
    concatenate(parts, args.out / "demo.mp4")
    print(f"demo: {args.out / 'demo.mp4'}")
    if config.gif is not None:
        args.gif.parent.mkdir(parents=True, exist_ok=True)
        make_gif(args.out / f"{config.gif.segment}.mp4", config.gif, args.gif)
        print(f"gif: {args.gif} ({args.gif.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

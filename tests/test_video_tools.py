"""Video tools, the pipeline command line, the demo builder and the runtime benchmark,
on generated videos with a stand-in detector."""

import json
import shutil
import sys

import cv2
import numpy as np
import pytest

from tests.fake_detrac import write_video

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs FFmpeg")


class BrightBoxes:
    """Finds bright rectangles: enough of a detector for drawn test videos."""

    model_version = "stand-in"

    def predict_array(self, frame):
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mask = (grey > 150).astype(np.uint8)
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        rows = [[x, y, x + w, y + h, 0.9, 0] for x, y, w, h, area in stats[1:count] if area > 200]
        return np.array(rows, dtype=np.float32).reshape(-1, 6)


def moving_box_frames(count=75, size=(320, 180), colour=(40, 40, 40)):
    frames = []
    for i in range(count):
        image = np.full((size[1], size[0], 3), colour, dtype=np.uint8)
        x = 10 + 2 * i
        cv2.rectangle(image, (x, 80), (x + 40, 110), (230, 230, 230), -1)
        frames.append(image)
    return frames


def test_shot_detection_finds_a_cut(tmp_path):
    from incident_detection.evaluation.shots import detect_shots

    first = moving_box_frames(50, colour=(40, 40, 40))
    second = [np.full_like(first[0], (20, 120, 200)) for _ in range(50)]
    video = write_video(tmp_path / "cut.mp4", first + second)
    shots = detect_shots(video)
    assert len(shots) == 2
    assert shots[0][1] == pytest.approx(2.0, abs=0.1)


def test_contact_sheet_has_one_tile_per_step(tmp_path):
    from incident_detection.evaluation.contact_sheet import contact_sheet

    video = write_video(tmp_path / "v.mp4", moving_box_frames(100))
    sheet = contact_sheet(video, step=1.0, columns=2, thumb_width=100)
    assert sheet.shape[1] == 200
    assert sheet.shape[0] >= 2 * 50


@needs_ffmpeg
def test_reversed_tail_plays_back_the_last_seconds(tmp_path):
    from incident_detection.evaluation.event_clips import reversed_tail_video

    video = write_video(tmp_path / "v.mp4", moving_box_frames(75))
    out = tmp_path / "rev.mp4"
    reversed_tail_video(video, reverse_at=2.0, reverse_s=1.0, out=out)
    capture = cv2.VideoCapture(str(out))
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 50 + 25
    capture.release()


def test_pipeline_command_line(tmp_path, monkeypatch):
    from incident_detection.pipeline import __main__ as cli

    video = write_video(tmp_path / "v.mp4", moving_box_frames(75))
    monkeypatch.setattr(cli, "create_detector", lambda config: BrightBoxes())
    summary = tmp_path / "summary.json"
    argv = [
        "pipeline",
        "--source",
        str(video),
        "--output",
        str(tmp_path / "out.mp4"),
        "--alerts",
        str(tmp_path / "alerts.jsonl"),
        "--summary",
        str(summary),
        "--thresholds",
        str(tmp_path / "none.yaml"),
        "--calibrate-seconds",
        "1",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    result = json.loads(summary.read_text(encoding="utf-8"))
    assert result["frames"] == 75
    assert set(result["stages"]) == {"detect", "track", "rules", "draw"}
    assert (tmp_path / "out.mp4").stat().st_size > 0
    assert (tmp_path / "alerts.jsonl").is_file()


def test_demo_helpers_and_segment(tmp_path):
    from incident_detection.pipeline.demo import Segment, caption, fit, render_segment

    tall = np.zeros((400, 300, 3), dtype=np.uint8)
    fitted = fit(tall)
    assert fitted.shape == (540, 960, 3)
    assert caption(fitted.copy(), "hello").sum() > 0
    write_video(tmp_path / "v.mp4", moving_box_frames(75))
    segment = Segment(name="clip", source="v.mp4", start=1.0, seconds=1.0, caption="test")
    path = render_segment(segment, BrightBoxes(), {}, tmp_path, tmp_path / "out")
    capture = cv2.VideoCapture(str(path))
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == pytest.approx(25, abs=1)
    assert int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) == 960
    capture.release()


@needs_ffmpeg
def test_demo_concatenation_and_gif(tmp_path):
    from incident_detection.pipeline.demo import GifSpec, concatenate, make_gif

    parts = [write_video(tmp_path / f"p{i}.mp4", moving_box_frames(25)) for i in range(2)]
    concatenate(parts, tmp_path / "demo.mp4")
    capture = cv2.VideoCapture(str(tmp_path / "demo.mp4"))
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 50
    capture.release()
    make_gif(
        tmp_path / "demo.mp4", GifSpec(segment="x", seconds=1.0, width=160), tmp_path / "d.gif"
    )
    assert (tmp_path / "d.gif").stat().st_size > 0


def test_runtime_measurements_with_a_stand_in_detector(tmp_path):
    from incident_detection.evaluation.runtime import detector_latency, end_to_end

    frames = moving_box_frames(5, size=(960, 540))
    latency = detector_latency(BrightBoxes(), frames, runs=10, warmup=2)
    assert latency["latency_ms_p95"] >= latency["latency_ms_mean"] * 0.5
    video = write_video(tmp_path / "v.mp4", moving_box_frames(60, size=(960, 540)))
    scene = tmp_path / "scene.yaml"
    scene.write_text(
        "camera_id: cam\nsource: v.mp4\nframe_size: [960, 540]\n"
        "road_polygon: [[0, 0], [960, 0], [960, 540], [0, 540]]\n",
        encoding="utf-8",
    )
    # The first second learns lanes and is not timed; the rest is.
    result = end_to_end(BrightBoxes(), video, scene, frames=20, thresholds={}, calibrate_s=1.0)
    assert result["e2e_frames"] == 20
    assert result["e2e_fps"] > 0
    assert result["frame_size"] == [960, 540]
    with pytest.raises(ValueError, match="calibration"):
        end_to_end(BrightBoxes(), video, scene, frames=20, thresholds={}, calibrate_s=60.0)

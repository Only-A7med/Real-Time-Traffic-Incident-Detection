"""Event evaluation and threshold tuning on a synthetic track cache."""

import math

import numpy as np
import pytest

from incident_detection.evaluation import events as event_eval
from incident_detection.evaluation.events import Label, VideoEntry
from tests.fake_detrac import write_video
from tests.test_video_tools import BrightBoxes, moving_box_frames

STEP = 0.1  # 10 frames per second keeps the replay fast; rules work in seconds
DURATION = 40.0
STOP_AT = 12.0


def traffic_rows(t):
    """Cars driving right on four rows, plus one car that stops at STOP_AT."""
    rows = []
    for lane, y in enumerate((80, 180, 380, 480)):
        for k in range(12):
            x = -100 + 60 * (t - 2 * k) + 37 * lane
            if 0 <= x <= 900:
                rows.append([100 + 20 * lane + k, x, y, x + 60, y + 40, 0.9, 0])
    x = 100 + 60 * min(t, STOP_AT)
    rows.append([1, x, 280, x + 60, 320, 0.9, 0])
    return rows


def write_cache(path):
    timestamps = np.arange(0, DURATION, STEP)
    per_frame = [traffic_rows(t) for t in timestamps]
    np.savez_compressed(
        path,
        timestamps=timestamps,
        lengths=np.array([len(r) for r in per_frame]),
        rows=np.array([r for frame in per_frame for r in frame], dtype=float).reshape(-1, 7),
        frame_size=np.array([960, 540]),
        fps=np.array(1 / STEP),
    )


@pytest.fixture
def cached(tmp_path):
    scene = tmp_path / "scene.yaml"
    scene.write_text(
        "camera_id: synthetic\nsource: none.mp4\nframe_size: [960, 540]\n"
        "road_polygon: [[0, 0], [960, 0], [960, 540], [0, 540]]\n"
        "congestion_regions:\n  - name: road\n"
        "    polygon: [[0, 0], [960, 0], [960, 540], [0, 540]]\n    capacity: 8\n",
        encoding="utf-8",
    )
    entry = VideoEntry("synthetic", tmp_path / "none.mp4", scene, "tuning", "test", True)
    cache_dir = tmp_path / "tracks"
    cache_dir.mkdir()
    write_cache(event_eval.cache_path(cache_dir, entry.video))
    labels = [Label("synthetic", "stopped_vehicle", STOP_AT, DURATION)]
    return [entry], labels, cache_dir


def test_stopped_vehicle_is_found_and_lanes_are_learned(cached):
    entries, labels, cache_dir = cached
    scene, _ = event_eval.scene_for(entries[0], event_eval.cache_path(cache_dir, "synthetic"))
    assert scene.lanes and all(lane.direction[0] > 0.9 for lane in scene.lanes)
    result, predictions = event_eval.evaluate(entries, labels, cache_dir, {})
    stopped = result["per_type"]["stopped_vehicle"]
    assert stopped["detected"] == 1
    assert stopped["false_alarms"] == 0
    # About 10 s of standing still (drift under half a box height), then the 1 s debounce.
    assert stopped["median_delay_s"] == pytest.approx(11.0, abs=1.0)
    assert result["per_type"]["wrong_way"]["false_alarms"] == 0
    assert result["hours"] == pytest.approx(DURATION / 3600, abs=1e-3)


def test_tuning_prefers_the_starting_values_when_equal(cached):
    from incident_detection.evaluation.tune import GRIDS, tune_rule

    entries, labels, cache_dir = cached
    setting, rows = tune_rule("stopped_vehicle", entries, labels, cache_dir)
    assert len(rows) == math.prod(len(v) for v in GRIDS["stopped_vehicle"].values())
    assert max(r["f1"] for r in rows) == pytest.approx(1.0)
    assert setting == {
        "max_speed": 0.1,
        "min_duration_s": 10.0,
        "min_box_height": 0.0,
        "edge_margin": 0.0,
    }


def test_track_cache_from_a_video(tmp_path, monkeypatch):
    import incident_detection.detection.ultralytics_backend as backend

    monkeypatch.setattr(backend, "UltralyticsDetector", lambda *a, **k: BrightBoxes())
    video = write_video(tmp_path / "clip.mp4", moving_box_frames(50))
    entry = VideoEntry("clip", video, None, "tuning", "test", False)
    event_eval.cache_tracks(
        [entry], tmp_path / "tracks", tmp_path / "w.pt", "cpu", "bytetrack", 0.1
    )
    frames = list(event_eval.replay(event_eval.cache_path(tmp_path / "tracks", "clip")))
    assert len(frames) == 50
    ids = {box.track_id for _, boxes in frames for box in boxes}
    assert len(ids) == 1  # one box, one identity throughout
    assert event_eval.frame_size(event_eval.cache_path(tmp_path / "tracks", "clip")) == (320, 180)


def test_labels_and_videos_files_load():
    videos = event_eval.load_videos()
    labels = event_eval.load_labels()
    assert {v.split for v in videos} == {"tuning", "heldout"}
    names = {v.video for v in videos}
    assert all(label.video in names for label in labels)
    assert all(label.end_s >= label.start_s for label in labels)


def test_system_report_tables(cached):
    from incident_detection.evaluation.system_report import event_table, runtime_table

    entries, labels, cache_dir = cached
    result, _ = event_eval.evaluate(entries, labels, cache_dir, {})
    table = event_table(result)
    assert "| stopped vehicle | 1 | 1 | 0 | 0 | 1.00 | 1.00 |" in table
    benchmark = {
        "rows": {
            "onnx@640": {
                "backend": "onnx",
                "image_size": 640,
                "map50_95_vehicle": 0.6,
                "map50_95": 0.4,
                "latency_ms_mean": 30.0,
                "latency_ms_p95": 35.0,
                "e2e_fps": 21.0,
                "meets_target": True,
            }
        }
    }
    assert "| onnx | 640 | 0.600 | 0.400 | 30.0 | 35.0 | 21.0 | yes |" in runtime_table(benchmark)


def test_matches_are_saved_and_eye_checks_counted(cached, tmp_path):
    from incident_detection.evaluation.system_report import event_table, load_checks

    entries, labels, cache_dir = cached
    result, _ = event_eval.evaluate(entries, labels, cache_dir, {})
    (match,) = result["matches"]
    assert match["video"] == "synthetic" and match["type"] == "stopped_vehicle"
    checks_file = tmp_path / "checks.csv"
    checks_file.write_text(
        "video,event_type,raised_s,verdict,note\n"
        f"synthetic,stopped_vehicle,{match['raised_s']},wrong,another car\n",
        encoding="utf-8",
    )
    table = event_table(result, load_checks(checks_file))
    assert "| stopped vehicle | 1 | 1 | 0 | 0 | 0 |" in table
    assert "| stopped vehicle | 1 | 1 | 0 (?) |" in event_table(result, {})

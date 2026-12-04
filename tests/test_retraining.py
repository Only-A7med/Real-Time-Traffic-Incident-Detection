import json

import cv2
import numpy as np
import pytest

from incident_detection.monitoring.queue import LabellingQueue
from incident_detection.retraining.generalisation import sample_times
from incident_detection.retraining.labelstudio import export_tasks, import_labels, yolo_lines
from incident_detection.retraining.retrain import combined_data_yaml, label_for, should_promote


def queued_frames(root, cameras=("cam_a", "cam_b")):
    queue = LabellingQueue(root / "queue", min_interval_s=0)
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    dets = np.array([[20, 10, 60, 50, 0.4, 0], [100, 40, 180, 90, 0.1, 3]], dtype=float)
    for camera in cameras:
        queue.offer(camera, 1.0, image, dets, "v1")
    return root / "queue"


def test_export_writes_pre_annotations_in_percent(tmp_path):
    queue = queued_frames(tmp_path)
    out = tmp_path / "ls" / "tasks.json"
    assert export_tasks(queue, out, tmp_path) == 2
    tasks = json.loads(out.read_text(encoding="utf-8"))
    result = tasks[0]["predictions"][0]["result"]
    # The 0.1-confidence box is below the pre-annotation threshold.
    assert len(result) == 1
    value = result[0]["value"]
    assert value["x"] == pytest.approx(10.0)
    assert value["width"] == pytest.approx(20.0)
    assert value["rectanglelabels"] == ["car"]
    assert tasks[0]["data"]["image"].startswith("/data/local-files/?d=queue/")
    assert (out.parent / "label_config.xml").is_file()


def test_import_round_trip_splits_by_camera(tmp_path):
    queue = queued_frames(tmp_path)
    tasks_path = tmp_path / "tasks.json"
    export_tasks(queue, tasks_path, tmp_path)
    tasks = json.loads(tasks_path.read_text(encoding="utf-8"))
    for task in tasks:  # a reviewer accepts the pre-annotation
        task["annotations"] = [{"result": task["predictions"][0]["result"]}]
    export = tmp_path / "export.json"
    export.write_text(json.dumps(tasks), encoding="utf-8")
    data_yaml = import_labels(export, tmp_path, tmp_path / "new")
    assert data_yaml.is_file()
    train = list((tmp_path / "new" / "labels" / "train").glob("*.txt"))
    test = list((tmp_path / "new" / "labels" / "test").glob("*.txt"))
    assert len(train) == 1 and len(test) == 1
    line = train[0].read_text(encoding="utf-8").split()
    assert line[0] == "0"
    assert float(line[1]) == pytest.approx(0.2)  # box centre x 40 / width 200


def test_yolo_lines_clip_and_skip_unknown_labels():
    results = [
        {"type": "rectanglelabels",
         "value": {"x": 90, "y": 0, "width": 20, "height": 10, "rectanglelabels": ["truck"]}},
        {"type": "rectanglelabels",
         "value": {"x": 0, "y": 0, "width": 5, "height": 5, "rectanglelabels": ["person"]}},
    ]  # fmt: skip
    lines = yolo_lines(results)
    assert len(lines) == 1
    cls, cx, _, w, _ = lines[0].split()
    assert cls == "3"
    assert float(w) == pytest.approx(0.1)
    assert float(cx) == pytest.approx(0.95)


def test_promotion_needs_improvement_everywhere():
    current = {"test": {"map50_95_vehicle": 0.60}, "new": {"map50_95_vehicle": 0.40}}
    better = {"test": {"map50_95_vehicle": 0.61}, "new": {"map50_95_vehicle": 0.45}}
    forgets = {"test": {"map50_95_vehicle": 0.55}, "new": {"map50_95_vehicle": 0.50}}
    assert should_promote(better, current)
    assert not should_promote(forgets, current)
    assert not should_promote(current, current)


def test_combined_training_list(tmp_path):
    for root, n in ((tmp_path / "base", 3), (tmp_path / "new", 2)):
        (root / "images" / "train").mkdir(parents=True)
        for i in range(n):
            cv2.imwrite(str(root / "images" / "train" / f"{i}.jpg"), np.zeros((4, 4, 3)))
    data_yaml = combined_data_yaml(tmp_path / "base", tmp_path / "new", tmp_path / "out")
    listing = (tmp_path / "out" / "train.txt").read_text(encoding="utf-8").split()
    assert len(listing) == 5
    assert "val: images/val" in data_yaml.read_text(encoding="utf-8")


def test_label_path_for_image(tmp_path):
    image = tmp_path / "ds" / "images" / "test" / "a.jpg"
    assert label_for(image) == tmp_path / "ds" / "labels" / "test" / "a.txt"


def test_sample_times_are_spread_inside_the_video():
    times = sample_times(60.0, 4)
    assert len(times) == 4
    assert times[0] > 1.0 and times[-1] < 59.0
    assert sample_times(1.0, 5) == []


def test_registry_register_promote_and_resolve(tmp_path, monkeypatch):
    monkeypatch.setenv("TID_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "")
    from incident_detection.retraining import registry

    weights = tmp_path / "candidate.pt"
    weights.write_bytes(b"weights")
    assert registry.production("test-detector") is None
    version = registry.register(weights, {"map50_95_vehicle": 0.6}, name="test-detector")
    assert registry.production("test-detector") is None  # registered, not yet promoted
    registry.promote(version, name="test-detector")
    current = registry.production("test-detector")
    assert current is not None
    assert current.version == version
    assert current.weights.read_bytes() == b"weights"
    assert current.metrics == {"map50_95_vehicle": 0.6}


def test_service_uses_the_production_model_in_the_configured_runtime(monkeypatch, tmp_path):
    from incident_detection.config import ModelConfig
    from incident_detection.detection import export, factory
    from incident_detection.retraining import registry

    weights = tmp_path / "v3.pt"
    weights.write_bytes(b"weights")
    version = registry.ModelVersion("detector", "3", weights, {})
    monkeypatch.setattr(registry, "production", lambda name: version)
    exported = []

    def fake_onnx(path, size, target):
        exported.append((path, size))
        return target

    monkeypatch.setattr(export, "ensure_onnx", fake_onnx)
    monkeypatch.setenv("TID_DATA_ROOT", str(tmp_path))
    base = {"weights": str(tmp_path / "fallback.onnx"), "registry_model": "detector"}
    onnx_config = ModelConfig(backend="onnx", image_size=480, **base)
    cached = tmp_path / "models" / "registry_cache" / "detector_v3_480.onnx"
    assert factory.resolve_weights(onnx_config) == (cached, "detector v3")
    assert exported == [(weights, 480)]
    torch_config = ModelConfig(backend="pytorch", **base)
    assert factory.resolve_weights(torch_config) == (weights, "detector v3")
    monkeypatch.setattr(registry, "production", lambda name: None)
    assert factory.resolve_weights(onnx_config) == (tmp_path / "fallback.onnx", "fallback")

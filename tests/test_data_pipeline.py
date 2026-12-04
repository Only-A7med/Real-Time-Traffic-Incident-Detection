"""Dataset building, tracking evaluation and result tables on a tiny fake UA-DETRAC."""

import json

import cv2
import numpy as np
import pandas as pd
import pytest

from incident_detection.data import build as build_module
from incident_detection.data import densify as densify_module
from incident_detection.data.detrac import MASK_VALUE
from tests.fake_detrac import FRAMES, write_dataset, write_split_file


@pytest.fixture
def fake(tmp_path, monkeypatch):
    zip_path, xml_root, sequences = write_dataset(tmp_path)
    split_file = write_split_file(tmp_path / "splits.yaml")
    monkeypatch.setattr(build_module, "SPLIT_FILE", split_file)
    return tmp_path, zip_path, xml_root, sequences


@pytest.fixture
def built(fake):
    root, zip_path, xml_root, sequences = fake
    data_yaml = build_module.build(zip_path, xml_root, root / "dataset", step=10, workers=1)
    return root, zip_path, xml_root, data_yaml.parent


def test_build_writes_images_labels_and_metadata(built):
    _, _, _, dataset = built
    metadata = pd.read_csv(dataset / "metadata.csv")
    # 30 annotated frames, every 10th kept: frames 1, 11 and 21 of each sequence.
    assert len(metadata) == 9
    assert sorted(metadata["split"].unique()) == ["test", "train", "val"]
    assert set(metadata.loc[metadata["split"] == "val", "weather"]) == {"rainy"}
    label = dataset / "labels" / "train" / "MVI_10001__img00001.txt"
    lines = label.read_text(encoding="utf-8").splitlines()
    assert sorted(line.split()[0] for line in lines) == ["0", "3"]  # car and others -> truck
    cls, cx, cy, w, h = (float(v) for v in lines[0].split())
    assert w == pytest.approx(80 / 960, abs=1e-4)
    # The ignore region of the test sequence is painted with the letterbox grey.
    image = cv2.imread(str(dataset / "images" / "test" / "MVI_10003__img00001.jpg"))
    assert abs(int(image[50, 900, 0]) - MASK_VALUE) < 6
    assert (dataset / "version.txt").read_text(encoding="utf-8").strip()


def test_densify_adds_frames_with_the_rare_class(built):
    root, zip_path, xml_root, dataset = built
    out_yaml = densify_module.densify(
        zip_path, xml_root, dataset, root / "dense", "truck", step=3, base_step=10, workers=1
    )
    listing = (root / "dense" / "train_truck3.txt").read_text(encoding="utf-8").split()
    extra = [p for p in listing if "train_truck3" in p]
    # Positions 0, 3, ..., 27 hold a truck; position 0 is already in the base build.
    assert len(extra) == 9
    assert len(listing) == 9 + 3
    assert "train_truck3.txt" in out_yaml.read_text(encoding="utf-8")


def test_dense_frames_skips_base_frames_and_other_classes():
    annotated = {n: (["others"] if n >= 10 else ["car"]) for n in range(1, 31)}
    chosen = densify_module.dense_frames(annotated, {"others"}, base_step=10, step=3)
    assert all(n >= 10 for n in chosen)
    assert 11 not in chosen  # position 10 is a base frame


def test_dataset_statistics_and_sanity_drawing(built, tmp_path):
    from incident_detection.data.sanity import draw_labels
    from incident_detection.data.stats import summarise

    _, _, _, dataset = built
    text = summarise(dataset, tmp_path / "figures")
    assert "car" in text and "truck" in text
    assert any((tmp_path / "figures").iterdir())
    image = np.zeros((540, 960, 3), dtype=np.uint8)
    drawn = draw_labels(image.copy(), "0 0.5 0.5 0.1 0.1\n")
    assert drawn.sum() > 0


def test_pick_sequences_covers_every_weather(fake):
    from incident_detection.data.videos import pick_sequences

    _, _, xml_root, _ = fake
    test_xml = xml_root / "DETRAC-Train-Annotations-XML"
    chosen = pick_sequences(test_xml, ["MVI_10001", "MVI_10002"], count=2)
    assert chosen == ["MVI_10001", "MVI_10002"]


def cache_from_ground_truth(sequence, out_dir):
    """A detection cache with the true boxes, as a perfect detector would produce."""
    out_dir.mkdir(parents=True, exist_ok=True)
    detections = [
        np.array([[*box, 0.9, 0] for _, box, _ in sequence.boxes(f)], dtype=np.float32)
        for f in range(1, FRAMES + 1)
    ]
    np.savez_compressed(
        out_dir / f"{sequence.name}.npz",
        frames=np.arange(1, FRAMES + 1),
        lengths=np.array([len(d) for d in detections]),
        detections=np.concatenate(detections),
    )


def test_tracking_evaluation_with_perfect_detections(fake, monkeypatch):
    from incident_detection.evaluation import tracking

    root, zip_path, xml_root, sequences = fake
    test_sequence = sequences[2]
    cache_from_ground_truth(test_sequence, root / "cache")
    monkeypatch.setattr(tracking, "test_sequences", lambda: [test_sequence.name])
    out = root / "tracking" / "results.json"
    results = tracking.evaluate(
        ["bytetrack"], root / "cache", zip_path, xml_root / "DETRAC-Test-Annotations-XML", out
    )
    scores = results["bytetrack"]
    assert scores["ID switches"] == 0
    assert scores["IDF1"] > 0.9
    assert scores["MOTA"] > 0.9
    assert scores["HOTA"] > 0.8
    assert json.loads(out.read_text(encoding="utf-8"))["bytetrack"]["frames"] == FRAMES


def test_drift_reference_from_the_detection_cache(fake):
    from incident_detection.monitoring.reference import build_reference

    root, _, _, sequences = fake
    for sequence in sequences:
        cache_from_ground_truth(sequence, root / "cache")
    reference = build_reference(root / "cache", min_confidence=0.25, bins=4)
    assert set(reference.edges) == {"confidence", "detections_per_frame", "box_height"}
    assert reference.proportions["box_height"].sum() == pytest.approx(1.0)


def test_scoring_and_report_tables(built, monkeypatch):
    from incident_detection.data.detrac import CLASS_NAMES
    from incident_detection.evaluation import report
    from incident_detection.evaluation.detection import evaluate
    from incident_detection.evaluation.run_detection import (
        build_results,
        metrics_table,
        read_ground_truth,
    )

    root, _, _, dataset = built
    monkeypatch.setenv("TID_DATA_ROOT", str(root))
    metadata = pd.read_csv(dataset / "metadata.csv")
    predictions = {}
    for row in metadata.itertuples(index=False):
        label = dataset / row.image.replace("images/", "labels/", 1)
        boxes, classes = read_ground_truth(label.with_suffix(".txt"), row.width, row.height)
        predictions[row.image] = (boxes, np.full(len(boxes), 0.9), classes)
    results = build_results(dataset, metadata, predictions)
    metrics = {"all": evaluate(results, list(CLASS_NAMES))}
    metrics["all_class_agnostic"] = evaluate(results, list(CLASS_NAMES), class_agnostic=True)
    metrics["car_bus_truck"] = metrics["all"]
    assert metrics["all"].map50_95 == pytest.approx(1.0)

    out = root / "eval" / "perfect"
    out.mkdir(parents=True)
    summary = {"metrics": metrics_table(metrics)}
    (out / "metrics_test.json").write_text(json.dumps(summary), encoding="utf-8")
    assert "| perfect | 1.000 | 1.000 |" in report.overall_table(["perfect"], "test")
    assert "perfect" in report.per_class_table(["perfect"], "test")
    assert "n/a" in report.condition_table(["perfect"], "test")
    assert "perfect" in report.shared_class_table(["perfect"], "test")

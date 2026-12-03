import numpy as np
import pytest

from incident_detection.evaluation.detection import (
    ImageResult,
    average_precision,
    box_iou,
    evaluate,
    ignore_class,
    image_errors,
    match_predictions,
)

NAMES = ["car", "bus", "van", "truck"]


def test_box_iou_known_values() -> None:
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    np.testing.assert_allclose(box_iou(a, b), [[1.0, 50 / 150, 0.0]])


def test_perfect_predictions_score_one() -> None:
    gt = np.array([[0, 0, 50, 50], [100, 100, 160, 140]])
    result = ImageResult(gt, [0, 1], gt, [0.9, 0.8], [0, 1])
    metrics = evaluate([result], NAMES)
    assert metrics.map50 == pytest.approx(1.0)
    assert metrics.map50_95 == pytest.approx(1.0)
    assert set(metrics.per_class) == {"car", "bus"}  # classes without ground truth are skipped
    assert metrics.precision == pytest.approx(1.0)
    assert metrics.recall == pytest.approx(1.0)


def test_wrong_class_is_not_a_match_unless_class_agnostic() -> None:
    gt = np.array([[0, 0, 50, 50]])
    result = ImageResult(gt, [2], gt, [0.9], [0])  # a van predicted as a car
    assert evaluate([result], NAMES).map50 == pytest.approx(0.0)
    assert evaluate([result], NAMES, class_agnostic=True).map50 == pytest.approx(1.0)


def test_each_ground_truth_matched_once() -> None:
    gt = np.array([[0, 0, 50, 50]])
    preds = np.array([[0, 0, 50, 50], [1, 1, 50, 50]])
    tp = match_predictions(ImageResult(gt, [0], preds, [0.9, 0.8], [0, 0]))
    assert tp[:, 0].tolist() == [True, False]


def test_iou_thresholds_lower_ap_for_loose_boxes() -> None:
    gt = np.array([[0, 0, 100, 100]])
    loose = np.array([[0, 0, 100, 140]])  # IoU = 100/140 = 0.714
    metrics = evaluate([ImageResult(gt, [0], loose, [0.9], [0])], NAMES)
    assert metrics.map50 == pytest.approx(1.0)
    # matched at thresholds 0.50 .. 0.70 (5 of 10)
    assert metrics.map50_95 == pytest.approx(0.5)


def test_false_positive_ranked_first_halves_precision() -> None:
    gt = np.array([[0, 0, 50, 50]])
    preds = np.array([[200, 200, 250, 250], [0, 0, 50, 50]])
    metrics = evaluate([ImageResult(gt, [0], preds, [0.9, 0.5], [0, 0])], NAMES)
    # precision 0.5 at recall 1, interpolated from recall 0 onwards
    assert metrics.map50 == pytest.approx(0.5, abs=0.01)


def test_average_precision_matches_ultralytics() -> None:
    metrics = pytest.importorskip("ultralytics.utils.metrics")
    rng = np.random.default_rng(0)
    recall = np.sort(rng.random(50))
    precision = rng.random(50)
    ours = average_precision(recall, precision)
    theirs = metrics.compute_ap(list(recall), list(precision))[0]
    assert ours == pytest.approx(theirs, abs=1e-6)


def test_image_errors_counts_fp_and_fn_at_confidence() -> None:
    gt = np.array([[0, 0, 50, 50], [100, 0, 150, 50]])
    preds = np.array([[0, 0, 50, 50], [300, 300, 350, 350], [100, 0, 150, 50]])
    result = ImageResult(gt, [0, 0], preds, [0.9, 0.8, 0.1], [0, 0, 0], key="x")
    errors = image_errors(result, confidence=0.25)
    assert errors.true_positives.tolist() == [0]
    assert errors.false_positives.tolist() == [1]
    assert errors.false_negatives.tolist() == [1]
    assert errors.count == 2


def test_empty_inputs() -> None:
    empty = ImageResult(np.zeros((0, 4)), [], np.zeros((0, 4)), [], [])
    metrics = evaluate([empty], NAMES)
    assert metrics.map50 == 0.0
    assert metrics.n_images == 1


def test_prediction_cache_round_trip(tmp_path) -> None:
    from incident_detection.evaluation.predictions import load_predictions, save_predictions

    predictions = [
        (np.array([[0, 0, 5, 5]]), np.array([0.9]), np.array([1])),
        (np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int)),  # image without detections
        (np.array([[1, 1, 2, 2], [3, 3, 4, 4]]), np.array([0.5, 0.4]), np.array([0, 3])),
    ]
    path = tmp_path / "p.npz"
    save_predictions(path, ["a", "b", "c"], predictions)
    loaded = load_predictions(path)
    assert list(loaded) == ["a", "b", "c"]
    assert len(loaded["b"][0]) == 0
    np.testing.assert_allclose(loaded["c"][0], predictions[2][0])
    assert loaded["c"][2].tolist() == [0, 3]


def test_ignore_class_removes_van_and_detections_on_it() -> None:
    gt = np.array([[0, 0, 50, 50], [100, 0, 150, 50]])
    preds = np.array([[0, 0, 50, 50], [100, 0, 150, 50], [300, 0, 350, 50]])
    # a car, then a van that the detector calls a car, then a stray van prediction
    result = ImageResult(gt, [0, 2], preds, [0.9, 0.8, 0.7], [0, 0, 2])
    cleaned = ignore_class(result, class_id=2)
    assert cleaned.gt_classes.tolist() == [0]
    assert cleaned.pred_scores.tolist() == [0.9]
    metrics = evaluate([cleaned], NAMES)
    assert set(metrics.per_class) == {"car"}
    assert metrics.map50 == pytest.approx(1.0)


def test_confident_detection_keeps_its_match() -> None:
    # The less confident box overlaps the target more, but COCO matching lets the more
    # confident one claim it first, so the second becomes a false positive.
    gt = np.array([[0, 0, 100, 100]])
    preds = np.array([[0, 0, 100, 120], [0, 0, 100, 101]])
    tp = match_predictions(ImageResult(gt, [0], preds, [0.9, 0.5], [0, 0]))
    assert tp[:, 0].tolist() == [True, False]


def test_matching_agrees_with_ultralytics_on_random_boxes() -> None:
    metrics = pytest.importorskip("ultralytics.utils.metrics")
    rng = np.random.default_rng(1)
    xy = rng.uniform(0, 200, (12, 2))
    gt = np.hstack([xy, xy + rng.uniform(20, 60, (12, 2))])
    jitter = np.repeat(gt, 3, axis=0) + rng.normal(0, 8, (36, 4))
    scores = rng.random(36)
    order = np.argsort(-scores)
    result = ImageResult(gt, np.zeros(12), jitter[order], scores[order], np.zeros(36))
    ours = match_predictions(result)
    iou = box_iou(gt, jitter[order])  # labels x detections, detections ranked
    theirs = metrics._match_iou(iou, np.linspace(0.5, 0.95, 10))
    np.testing.assert_array_equal(ours, theirs)

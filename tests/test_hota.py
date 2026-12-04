import numpy as np
import pytest

from incident_detection.evaluation.hota import box_iou_matrix, hota_counts

BOX = np.array([[0.0, 0.0, 10.0, 10.0]])


def frames(n, ids, box=BOX):
    return [np.array(ids)] * n, [box] * n


def test_perfect_tracking_scores_one():
    gt_ids, gt_boxes = frames(4, [1])
    scores = hota_counts(gt_ids, gt_boxes, gt_ids, gt_boxes).scores()
    assert scores["HOTA"] == pytest.approx(1.0)
    assert scores["DetA"] == pytest.approx(1.0)
    assert scores["AssA"] == pytest.approx(1.0)


def test_identity_switch_halves_association():
    gt_ids, gt_boxes = frames(4, [1])
    tr_ids = [np.array([1]), np.array([1]), np.array([2]), np.array([2])]
    scores = hota_counts(gt_ids, gt_boxes, tr_ids, gt_boxes).scores()
    # Each tracker identity covers half the object: association 2 / (4 + 2 - 2) = 0.5.
    assert scores["DetA"] == pytest.approx(1.0)
    assert scores["AssA"] == pytest.approx(0.5)
    assert scores["HOTA"] == pytest.approx(np.sqrt(0.5))


def test_missing_half_the_detections():
    gt_ids, gt_boxes = frames(4, [1])
    tr_ids = [np.array([1]), np.array([1]), np.zeros(0, int), np.zeros(0, int)]
    tr_boxes = [BOX, BOX, np.zeros((0, 4)), np.zeros((0, 4))]
    scores = hota_counts(gt_ids, gt_boxes, tr_ids, tr_boxes).scores()
    # DetA = 2 / (2 + 2 + 0); AssA = 2 / (4 + 2 - 2).
    assert scores["DetA"] == pytest.approx(0.5)
    assert scores["AssA"] == pytest.approx(0.5)


def test_no_tracker_output_scores_zero():
    gt_ids, gt_boxes = frames(3, [1])
    empty_ids, empty_boxes = [np.zeros(0, int)] * 3, [np.zeros((0, 4))] * 3
    assert hota_counts(gt_ids, gt_boxes, empty_ids, empty_boxes).scores()["HOTA"] == 0


def test_localisation_lowers_hota_over_the_alpha_range():
    gt_ids, gt_boxes = frames(2, [1])
    shifted = np.array([[2.0, 0.0, 12.0, 10.0]])  # IoU 8 / 12 = 0.667
    scores = hota_counts(gt_ids, gt_boxes, gt_ids, [shifted] * 2).scores()
    # Matched for alphas up to 0.65 (13 of 19 thresholds), unmatched above.
    assert scores["DetA"] == pytest.approx(13 / 19)
    assert scores["HOTA50"] == pytest.approx(1.0)


def test_iou_matrix():
    iou = box_iou_matrix(BOX, np.array([[5.0, 0.0, 15.0, 10.0], [20.0, 20.0, 30.0, 30.0]]))
    np.testing.assert_allclose(iou, [[50 / 150, 0.0]])

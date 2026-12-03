"""Detection metrics: per-class AP at IoU 0.50:0.95, precision and recall.

The same code scores the zero-shot COCO model (after its classes are mapped to ours) and
the fine-tuned models, on any subset of images such as one weather condition. It follows
the COCO conventions, which the Ultralytics validator also uses: detections are matched
in order of confidence, each to the unmatched ground-truth box it overlaps most;
101-point interpolated AP; precision and recall reported at the confidence that
maximises the mean F1 over classes.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np

IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)


@dataclass
class ImageResult:
    """Ground truth and predictions for one image. Boxes are x1, y1, x2, y2 in pixels."""

    gt_boxes: np.ndarray
    gt_classes: np.ndarray
    pred_boxes: np.ndarray
    pred_scores: np.ndarray
    pred_classes: np.ndarray
    key: str = ""

    def __post_init__(self) -> None:
        self.gt_boxes = np.asarray(self.gt_boxes, dtype=float).reshape(-1, 4)
        self.gt_classes = np.asarray(self.gt_classes, dtype=int).reshape(-1)
        self.pred_boxes = np.asarray(self.pred_boxes, dtype=float).reshape(-1, 4)
        self.pred_scores = np.asarray(self.pred_scores, dtype=float).reshape(-1)
        self.pred_classes = np.asarray(self.pred_classes, dtype=int).reshape(-1)


@dataclass
class ClassMetrics:
    ap50: float
    ap50_95: float
    precision: float
    recall: float
    n_gt: int


@dataclass
class DetectionMetrics:
    map50: float
    map50_95: float
    precision: float
    recall: float
    confidence: float
    n_images: int
    n_gt: int
    per_class: dict[str, ClassMetrics] = field(default_factory=dict)

    def as_flat_dict(self, prefix: str = "") -> dict[str, float]:
        out = {
            f"{prefix}mAP50": self.map50,
            f"{prefix}mAP50-95": self.map50_95,
            f"{prefix}precision": self.precision,
            f"{prefix}recall": self.recall,
        }
        for name, metrics in self.per_class.items():
            out[f"{prefix}AP50-95_{name}"] = metrics.ap50_95
            out[f"{prefix}AP50_{name}"] = metrics.ap50
        return out


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    top_left = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(bottom_right - top_left, 0, None).prod(axis=2)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def ranked_pairs(iou: np.ndarray, scores: np.ndarray, threshold: float) -> list[tuple[int, int]]:
    """One-to-one (prediction, ground truth) pairs with IoU >= threshold.

    Predictions are taken from the highest score down; each takes the unmatched
    ground-truth box it overlaps most. A box that was matched by a more confident
    detection is not available to a less confident one, as in the COCO protocol.
    """
    used = np.zeros(iou.shape[1], dtype=bool)
    pairs = []
    for p in np.argsort(-np.asarray(scores), kind="stable").tolist():
        available = np.where(used, -1.0, iou[p])
        g = int(available.argmax()) if len(available) else -1
        if g >= 0 and available[g] >= threshold:
            used[g] = True
            pairs.append((p, g))
    return pairs


def _class_aware_iou(result: ImageResult, class_agnostic: bool = False) -> np.ndarray:
    iou = box_iou(result.pred_boxes, result.gt_boxes)
    if class_agnostic:
        return iou
    return iou * (result.pred_classes[:, None] == result.gt_classes[None, :])


def match_predictions(
    result: ImageResult, iou_thresholds: np.ndarray = IOU_THRESHOLDS, class_agnostic: bool = False
) -> np.ndarray:
    """True-positive matrix of shape (predictions, thresholds).

    At each threshold, predictions are matched in order of confidence to boxes of the
    same class, and each prediction and each ground-truth box is used at most once.
    """
    tp = np.zeros((len(result.pred_boxes), len(iou_thresholds)), dtype=bool)
    if len(result.pred_boxes) == 0 or len(result.gt_boxes) == 0:
        return tp
    iou = _class_aware_iou(result, class_agnostic)
    for t, threshold in enumerate(iou_thresholds):
        for p, _ in ranked_pairs(iou, result.pred_scores, threshold):
            tp[p, t] = True
    return tp


def ignore_class(result: ImageResult, class_id: int, iou: float = 0.5) -> ImageResult:
    """Treat one class as "don't care": drop its ground truth, the predictions of that
    class, and any prediction overlapping one of its boxes at ``iou`` or more.

    A COCO model has no van class and calls vans cars or trucks; without this, every
    such call counts as a false positive against the car or truck AP, which measures
    the missing class rather than the detector.
    """
    is_ignored = result.gt_classes == class_id
    keep = result.pred_classes != class_id
    if is_ignored.any() and len(result.pred_boxes):
        overlap = box_iou(result.pred_boxes, result.gt_boxes[is_ignored]).max(axis=1)
        keep &= overlap < iou
    return ImageResult(
        result.gt_boxes[~is_ignored],
        result.gt_classes[~is_ignored],
        result.pred_boxes[keep],
        result.pred_scores[keep],
        result.pred_classes[keep],
        key=result.key,
    )


RECALL_POINTS = np.linspace(0, 1, 101)


def average_precision(recall: np.ndarray, precision: np.ndarray) -> float:
    """COCO 101-point AP.

    For each recall point, the precision envelope at the first detection reaching that
    recall; points beyond the highest recall reached score zero.
    """
    recall = np.asarray(recall, dtype=float)
    mpre = np.concatenate(([1.0], precision, [0.0], [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    return float(mpre[1 + np.searchsorted(recall, RECALL_POINTS)].mean())


def evaluate(
    results: Iterable[ImageResult], class_names: list[str], class_agnostic: bool = False
) -> DetectionMetrics:
    results = list(results)
    tps, scores, pred_classes, gt_classes = [], [], [], []
    for result in results:
        tps.append(match_predictions(result, class_agnostic=class_agnostic))
        scores.append(result.pred_scores)
        pred_classes.append(result.pred_classes)
        gt_classes.append(result.gt_classes)
    tp = np.concatenate(tps) if tps else np.zeros((0, len(IOU_THRESHOLDS)), dtype=bool)
    conf = np.concatenate(scores) if scores else np.zeros(0)
    pred_cls = np.concatenate(pred_classes) if pred_classes else np.zeros(0, dtype=int)
    gt_cls = np.concatenate(gt_classes) if gt_classes else np.zeros(0, dtype=int)
    if class_agnostic:
        pred_cls = np.zeros_like(pred_cls)
        gt_cls = np.zeros_like(gt_cls)
        class_names = ["vehicle"]

    grid = np.linspace(0, 1, 1000)
    per_class: dict[str, ClassMetrics] = {}
    p_curves, r_curves = [], []
    for class_id, name in enumerate(class_names):
        n_gt = int((gt_cls == class_id).sum())
        if n_gt == 0:
            continue  # AP is undefined without ground truth, as in the COCO protocol
        mask = pred_cls == class_id
        order = np.argsort(-conf[mask], kind="stable")
        class_tp = tp[mask][order]
        class_conf = conf[mask][order]
        cum_tp = np.cumsum(class_tp, axis=0)
        cum_fp = np.cumsum(~class_tp, axis=0)
        recall = cum_tp / n_gt
        precision = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)
        aps = [average_precision(recall[:, t], precision[:, t]) for t in range(tp.shape[1])]
        if len(class_conf):
            r_curves.append(np.interp(-grid, -class_conf, recall[:, 0], left=0))
            p_curves.append(np.interp(-grid, -class_conf, precision[:, 0], left=1))
        else:
            r_curves.append(np.zeros_like(grid))
            p_curves.append(np.ones_like(grid))
        per_class[name] = ClassMetrics(aps[0], float(np.mean(aps)), 0.0, 0.0, n_gt)

    if not per_class:
        return DetectionMetrics(0.0, 0.0, 0.0, 0.0, 0.0, len(results), 0)
    p_curve, r_curve = np.array(p_curves), np.array(r_curves)
    f1 = 2 * p_curve * r_curve / np.maximum(p_curve + r_curve, 1e-12)
    best = int(f1.mean(axis=0).argmax())
    for i, metrics in enumerate(per_class.values()):
        metrics.precision = float(p_curve[i, best])
        metrics.recall = float(r_curve[i, best])
    values = list(per_class.values())
    return DetectionMetrics(
        map50=float(np.mean([m.ap50 for m in values])),
        map50_95=float(np.mean([m.ap50_95 for m in values])),
        precision=float(np.mean([m.precision for m in values])),
        recall=float(np.mean([m.recall for m in values])),
        confidence=float(grid[best]),
        n_images=len(results),
        n_gt=int(len(gt_cls)),
        per_class=per_class,
    )


@dataclass
class ImageErrors:
    key: str
    false_positives: np.ndarray  # indices into pred_boxes
    false_negatives: np.ndarray  # indices into gt_boxes
    true_positives: np.ndarray

    @property
    def count(self) -> int:
        return len(self.false_positives) + len(self.false_negatives)


def image_errors(result: ImageResult, confidence: float, iou: float = 0.5) -> ImageErrors:
    """False positives and negatives of one image at an operating confidence."""
    keep = np.nonzero(result.pred_scores >= confidence)[0]
    kept = ImageResult(
        result.gt_boxes,
        result.gt_classes,
        result.pred_boxes[keep],
        result.pred_scores[keep],
        result.pred_classes[keep],
    )
    pairs = []
    if len(kept.pred_boxes) and len(kept.gt_boxes):
        pairs = ranked_pairs(_class_aware_iou(kept), kept.pred_scores, iou)
    matched_pred = {p for p, _ in pairs}
    matched_gt = {g for _, g in pairs}
    return ImageErrors(
        key=result.key,
        false_positives=np.array(
            [keep[p] for p in range(len(keep)) if p not in matched_pred], dtype=int
        ),
        false_negatives=np.array(
            [g for g in range(len(result.gt_boxes)) if g not in matched_gt], dtype=int
        ),
        true_positives=np.array([keep[p] for p in sorted(matched_pred)], dtype=int),
    )

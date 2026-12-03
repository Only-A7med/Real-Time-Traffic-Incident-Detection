"""Error analysis of a detector from cached test predictions.

At the operating confidence chosen by the evaluation (best mean F1), each false positive
is put in one of three groups by its overlap with the ground truth:

- class confusion: IoU >= 0.5 with a box of another class
- localisation: best IoU with any box between 0.1 and 0.5
- background: IoU < 0.1 with every box

High-confidence background detections are where unannotated vehicles show up, since
UA-DETRAC leaves some vehicles unlabelled outside its ignore regions. They are saved
as examples to be checked by eye; the code only counts candidates.

Example:
    python -m incident_detection.evaluation.errors --name ft_yolo26n
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from incident_detection.config import data_root
from incident_detection.data.detrac import CLASS_NAMES
from incident_detection.evaluation.detection import ImageResult, box_iou, image_errors
from incident_detection.evaluation.predictions import load_predictions
from incident_detection.evaluation.run_detection import build_results

SIZE_BINS = [0, 20, 40, 80, 10_000]
SIZE_LABELS = ["<20 px", "20-40 px", "40-80 px", ">=80 px"]
CANDIDATE_CONFIDENCE = 0.5


def classify_false_positive(result: ImageResult, index: int) -> str:
    if len(result.gt_boxes) == 0:
        return "background"
    iou = box_iou(result.pred_boxes[index : index + 1], result.gt_boxes)[0]
    best = int(iou.argmax())
    if iou[best] >= 0.5 and result.gt_classes[best] != result.pred_classes[index]:
        return "class confusion"
    if iou[best] >= 0.1:
        return "localisation"
    return "background"


def draw_errors(image: np.ndarray, result: ImageResult, errors) -> np.ndarray:
    out = image.copy()
    missed = set(errors.false_negatives.tolist())
    for g, box in enumerate(result.gt_boxes.astype(int)):
        colour, width = ((0, 255, 255), 2) if g in missed else ((0, 200, 0), 1)
        cv2.rectangle(out, tuple(box[:2]), tuple(box[2:]), colour, width)
    for p in errors.false_positives:
        box = result.pred_boxes[p].astype(int)
        cv2.rectangle(out, tuple(box[:2]), tuple(box[2:]), (0, 0, 255), 2)
        label = f"{CLASS_NAMES[result.pred_classes[p]]} {result.pred_scores[p]:.2f}"
        cv2.putText(out, label, (box[0], max(12, box[1] - 3)), 0, 0.4, (0, 0, 255), 1)
    caption = (
        f"{Path(result.key).stem}  FN {len(errors.false_negatives)} (yellow)  "
        f"FP {len(errors.false_positives)} (red)  matched GT green"
    )
    cv2.putText(out, caption, (8, 22), 0, 0.6, (0, 0, 0), 4)
    cv2.putText(out, caption, (8, 22), 0, 0.6, (255, 255, 255), 1)
    return out


def crop_montage(crops: list[np.ndarray], columns: int = 6) -> np.ndarray:
    """Tile equally sized crops into one image, so a sample can be judged at a glance."""
    blank = np.zeros_like(crops[0])
    crops = crops + [blank] * (-len(crops) % columns)
    rows = [np.hstack(crops[i : i + columns]) for i in range(0, len(crops), columns)]
    return np.vstack(rows)


def crop_around(image: np.ndarray, box: np.ndarray, size: int = 260) -> np.ndarray:
    height, width = image.shape[:2]
    cx, cy = int((box[0] + box[2]) / 2), int((box[1] + box[3]) / 2)
    y0 = min(max(cy - size // 2, 0), height - size)
    x0 = min(max(cx - size // 2, 0), width - size)
    return image[y0 : y0 + size, x0 : x0 + size].copy()


def main() -> None:
    root = data_root()
    parser = argparse.ArgumentParser(description="Error analysis from cached predictions.")
    parser.add_argument("--name", required=True, help="evaluation folder under eval/")
    parser.add_argument("--dataset", type=Path, default=root / "datasets" / "detrac_yolo")
    parser.add_argument("--split", default="test")
    parser.add_argument("--worst", type=int, default=20)
    parser.add_argument("--examples", type=int, default=24)
    args = parser.parse_args()

    eval_dir = root / "eval" / args.name
    summary = json.loads((eval_dir / f"metrics_{args.split}.json").read_text(encoding="utf-8"))
    confidence = summary["metrics"]["all"]["confidence"]
    metadata = pd.read_csv(args.dataset / "metadata.csv")
    metadata = metadata[metadata["split"] == args.split].reset_index(drop=True)
    weather = dict(zip(metadata["image"], metadata["weather"], strict=True))
    frame_height = dict(zip(metadata["image"], metadata["height"], strict=True))
    results = build_results(
        args.dataset, metadata, load_predictions(eval_dir / f"predictions_{args.split}.npz")
    )

    fn_by_size: Counter[str] = Counter()
    gt_by_size: Counter[str] = Counter()
    fn_by_weather: Counter[str] = Counter()
    gt_by_weather: Counter[str] = Counter()
    fp_kinds: Counter[str] = Counter()
    candidates = []
    per_image = []
    for result in results:
        errors = image_errors(result, confidence)
        per_image.append((errors.count, result, errors))
        heights = result.gt_boxes[:, 3] - result.gt_boxes[:, 1]
        bins = pd.cut(heights, SIZE_BINS, labels=SIZE_LABELS, right=False)
        gt_by_size.update(bins.astype(str))
        fn_by_size.update(np.asarray(bins.astype(str))[errors.false_negatives])
        gt_by_weather[weather[result.key]] += len(result.gt_boxes)
        fn_by_weather[weather[result.key]] += len(errors.false_negatives)
        for p in errors.false_positives:
            kind = classify_false_positive(result, int(p))
            fp_kinds[kind] += 1
            if kind == "background" and result.pred_scores[p] >= CANDIDATE_CONFIDENCE:
                candidates.append((float(result.pred_scores[p]), result, int(p)))

    worst_dir = root / "checks" / "worst" / args.name
    worst_dir.mkdir(parents=True, exist_ok=True)
    per_image.sort(key=lambda item: -item[0])
    for rank, (_, result, errors) in enumerate(per_image[: args.worst], start=1):
        image = cv2.imread(str(args.dataset / result.key))
        cv2.imwrite(
            str(worst_dir / f"{rank:02d}_{Path(result.key).name}"),
            draw_errors(image, result, errors),
        )

    cand_dir = root / "checks" / "unannotated_candidates" / args.name
    cand_dir.mkdir(parents=True, exist_ok=True)
    bottom_edge = sum(
        1
        for _, result, p in candidates
        if result.pred_boxes[p][3] >= 0.9 * frame_height[result.key]
    )
    rng = np.random.default_rng(0)
    picks = rng.choice(len(candidates), size=min(args.examples, len(candidates)), replace=False)
    crops = []
    for i in sorted(picks.tolist()):
        score, result, p = candidates[i]
        image = cv2.imread(str(args.dataset / result.key))
        for box in result.gt_boxes.astype(int):
            cv2.rectangle(image, tuple(box[:2]), tuple(box[2:]), (0, 200, 0), 1)
        box = result.pred_boxes[p].astype(int)
        cv2.rectangle(image, tuple(box[:2]), tuple(box[2:]), (0, 0, 255), 2)
        cv2.putText(image, f"{score:.2f}", (box[0], max(12, box[1] - 3)), 0, 0.5, (0, 0, 255), 1)
        cv2.imwrite(str(cand_dir / f"{i:05d}_{Path(result.key).name}"), image)
        crop = crop_around(image, result.pred_boxes[p])
        cv2.putText(crop, f"{i:05d}", (4, crop.shape[0] - 6), 0, 0.6, (255, 255, 255), 2)
        crops.append(crop)
    if crops:
        cv2.imwrite(str(cand_dir / "montage.jpg"), crop_montage(crops))

    report = {
        "confidence": confidence,
        "false_positives": dict(fp_kinds),
        "false_negatives": int(sum(fn_by_size.values())),
        "miss_rate_by_box_height": {
            k: round(fn_by_size[k] / gt_by_size[k], 4) for k in SIZE_LABELS if gt_by_size[k]
        },
        "gt_by_box_height": {k: gt_by_size[k] for k in SIZE_LABELS},
        "miss_rate_by_weather": {
            k: round(fn_by_weather[k] / gt_by_weather[k], 4) for k in gt_by_weather
        },
        "unannotated_candidates": {
            "background_fp_conf_ge": CANDIDATE_CONFIDENCE,
            "count": len(candidates),
            "touching_bottom_10_percent": bottom_edge,
            "images": len({id(r) for _, r, _ in candidates}),
        },
        "worst_images_dir": str(worst_dir),
        "candidate_examples_dir": str(cand_dir),
    }
    (eval_dir / f"errors_{args.split}.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

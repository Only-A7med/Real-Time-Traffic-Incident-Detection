"""Evaluate a detector on one split of the YOLO dataset, overall and per condition.

Predictions are cached next to the metrics so the error analysis can reuse them
without running the model again. Results are logged to MLflow.

Examples:
    # zero-shot COCO model, its vehicle classes mapped to ours
    python -m incident_detection.evaluation.run_detection --weights yolo26n.pt \\
        --coco-map --name zero_shot_yolo26n
    # fine-tuned model
    python -m incident_detection.evaluation.run_detection --weights best.pt --name ft_n
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from incident_detection.config import data_root
from incident_detection.data.detrac import CLASS_NAMES
from incident_detection.evaluation.detection import (
    DetectionMetrics,
    ImageResult,
    evaluate,
    ignore_class,
)
from incident_detection.evaluation.predictions import load_predictions, save_predictions
from incident_detection.experiments import dataset_version, setup_mlflow

# COCO ids: 2 car, 5 bus, 7 truck. COCO has no van class, so vans can only be found as
# cars or trucks, which counts as a class error; the class-agnostic score shows how
# much of the gap is classification rather than localisation.
COCO_TO_OURS = {2: 0, 5: 1, 7: 3}
CONDITIONS = ["sunny", "cloudy", "rainy", "night"]
VAN = 2


def read_ground_truth(label_path: Path, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    boxes, classes = [], []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        class_id, cx, cy, w, h = (float(v) for v in line.split())
        boxes.append(
            [
                (cx - w / 2) * width,
                (cy - h / 2) * height,
                (cx + w / 2) * width,
                (cy + h / 2) * height,
            ]
        )
        classes.append(int(class_id))
    return np.array(boxes, dtype=float).reshape(-1, 4), np.array(classes, dtype=int)


def predict_split(
    weights: str,
    image_paths: list[Path],
    image_size: int,
    device: str,
    batch: int,
    class_map: dict[int, int] | None,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    from ultralytics import YOLO

    model = YOLO(weights)
    classes = sorted(class_map) if class_map else None
    out = []
    for start in range(0, len(image_paths), batch):
        chunk = [str(p) for p in image_paths[start : start + batch]]
        for result in model.predict(
            chunk,
            imgsz=image_size,
            conf=0.001,
            iou=0.7,
            device=device,
            classes=classes,
            max_det=300,
            verbose=False,
        ):
            boxes = result.boxes.xyxy.cpu().numpy()
            scores = result.boxes.conf.cpu().numpy()
            labels = result.boxes.cls.cpu().numpy().astype(int)
            if class_map:
                labels = np.array([class_map[c] for c in labels], dtype=int)
            out.append((boxes, scores, labels))
        print(f"predicted {min(start + batch, len(image_paths))}/{len(image_paths)}", flush=True)
    return out


def build_results(
    dataset: Path, metadata: pd.DataFrame, predictions: dict[str, tuple]
) -> list[ImageResult]:
    results = []
    for row in metadata.itertuples(index=False):
        label = dataset / row.image.replace("images/", "labels/", 1)
        gt_boxes, gt_classes = read_ground_truth(
            label.with_suffix(".txt"), int(row.width), int(row.height)
        )
        boxes, scores, classes = predictions[row.image]
        results.append(ImageResult(gt_boxes, gt_classes, boxes, scores, classes, key=row.image))
    return results


def metrics_table(metrics: dict[str, DetectionMetrics]) -> dict[str, dict]:
    return {name: asdict(m) for name, m in metrics.items()}


def main() -> None:
    root = data_root()
    parser = argparse.ArgumentParser(description="Evaluate a detector on a dataset split.")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--name", required=True, help="output folder and MLflow run name")
    parser.add_argument("--dataset", type=Path, default=root / "datasets" / "detrac_yolo")
    parser.add_argument("--split", default="test")
    parser.add_argument("--coco-map", action="store_true", help="map COCO vehicle classes")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--reuse", action="store_true", help="reuse cached predictions")
    args = parser.parse_args()

    out_dir = root / "eval" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    metadata = pd.read_csv(args.dataset / "metadata.csv")
    metadata = metadata[metadata["split"] == args.split].reset_index(drop=True)
    cache = out_dir / f"predictions_{args.split}.npz"

    started = time.perf_counter()
    if not (args.reuse and cache.is_file()):
        class_map = COCO_TO_OURS if args.coco_map else None
        paths = [args.dataset / p for p in metadata["image"]]
        preds = predict_split(args.weights, paths, args.imgsz, args.device, args.batch, class_map)
        save_predictions(cache, metadata["image"].tolist(), preds)
    predict_seconds = time.perf_counter() - started

    results = build_results(args.dataset, metadata, load_predictions(cache))
    names = list(CLASS_NAMES)
    metrics = {"all": evaluate(results, names)}
    metrics["all_class_agnostic"] = evaluate(results, names, class_agnostic=True)
    # Car, bus and truck only, vans as don't-care: the one view where a COCO model and
    # the fine-tuned model are asked the same question.
    shared = [ignore_class(r, VAN) for r in results]
    metrics["car_bus_truck"] = evaluate(shared, names)
    by_key = {r.key: r for r in results}
    shared_by_key = {r.key: r for r in shared}
    for condition in CONDITIONS:
        keys = metadata.loc[metadata["weather"] == condition, "image"]
        if len(keys):
            metrics[condition] = evaluate([by_key[k] for k in keys], names)
            metrics[f"{condition}_car_bus_truck"] = evaluate(
                [shared_by_key[k] for k in keys], names
            )

    summary = {
        "weights": str(args.weights),
        "split": args.split,
        "dataset_version": dataset_version(args.dataset),
        "coco_map": args.coco_map,
        "imgsz": args.imgsz,
        "metrics": metrics_table(metrics),
    }
    (out_dir / f"metrics_{args.split}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    import mlflow

    setup_mlflow("detector-evaluation")
    with mlflow.start_run(run_name=f"{args.name}_{args.split}"):
        mlflow.log_params(
            {
                "weights": str(args.weights),
                "split": args.split,
                "dataset_version": summary["dataset_version"],
                "coco_class_map": json.dumps(COCO_TO_OURS) if args.coco_map else "none",
                "imgsz": args.imgsz,
            }
        )
        for name, m in metrics.items():
            prefix = "" if name == "all" else f"{name}/"
            mlflow.log_metrics({k.replace("%", ""): v for k, v in m.as_flat_dict(prefix).items()})
        mlflow.log_metric("predict_seconds", predict_seconds)
        mlflow.log_artifact(str(out_dir / f"metrics_{args.split}.json"))

    for name, m in metrics.items():
        print(
            f"{name:20s} mAP50 {m.map50:.3f}  mAP50-95 {m.map50_95:.3f}  "
            f"P {m.precision:.3f}  R {m.recall:.3f}  images {m.n_images}  boxes {m.n_gt}"
        )
    for cls, cm in metrics["all"].per_class.items():
        print(f"  {cls:6s} AP50 {cm.ap50:.3f}  AP50-95 {cm.ap50_95:.3f}  n {cm.n_gt}")


if __name__ == "__main__":
    main()

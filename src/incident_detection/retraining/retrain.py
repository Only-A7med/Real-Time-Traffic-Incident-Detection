"""Fine-tune the production detector on the original data plus newly labelled frames, and
promote the result only if it is better on both the fixed test split and the new
labelled test frames.

Requiring both guards against two failure modes: a model that learns the new cameras but
forgets the old ones, and one that looks better on the old test split only because the new
labels changed nothing.

Example:
    python -m incident_detection.retraining.retrain --new-data <data root>/datasets/new_labels
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import yaml

from incident_detection.config import data_root, load_model_config
from incident_detection.data.detrac import CLASS_NAMES
from incident_detection.evaluation.detection import ImageResult, evaluate
from incident_detection.evaluation.run_detection import predict_split, read_ground_truth
from incident_detection.retraining import registry

REPO_ROOT = Path(__file__).resolve().parents[3]


def label_for(image: Path) -> Path:
    """<root>/images/<split>/x.jpg -> <root>/labels/<split>/x.txt"""
    return image.parents[2] / "labels" / image.parent.name / f"{image.stem}.txt"


def score_images(weights: Path, images: list[Path], device: str) -> dict[str, float]:
    """Class-agnostic and four-class mAP50-95 on YOLO-labelled images."""
    predictions = predict_split(str(weights), images, 640, device, 16, None)
    results = []
    for image, (boxes, scores, classes) in zip(images, predictions, strict=True):
        height, width = cv2.imread(str(image)).shape[:2]
        gt_boxes, gt_classes = read_ground_truth(label_for(image), width, height)
        results.append(ImageResult(gt_boxes, gt_classes, boxes, scores, classes, key=str(image)))
    names = list(CLASS_NAMES)
    return {
        "map50_95_vehicle": evaluate(results, names, class_agnostic=True).map50_95,
        "map50_95": evaluate(results, names).map50_95,
    }


def combined_data_yaml(base: Path, new: Path, out: Path) -> Path:
    """Training list = base training images + new training images; validation = base val."""
    base_images = sorted((base / "images" / "train").glob("*.jpg"))
    new_images = sorted((new / "images" / "train").glob("*.jpg"))
    out.mkdir(parents=True, exist_ok=True)
    listing = out / "train.txt"
    listing.write_text(
        "\n".join(str(p) for p in [*base_images, *new_images]) + "\n", encoding="utf-8"
    )
    content = {
        "path": base.as_posix(),
        "train": listing.as_posix(),
        "val": "images/val",
        "test": "images/test",
        "names": dict(enumerate(CLASS_NAMES)),
    }
    data_yaml = out / "data.yaml"
    with data_yaml.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(content, handle, sort_keys=False)
    return data_yaml


def should_promote(
    candidate: dict[str, dict[str, float]],
    current: dict[str, dict[str, float]],
    metric: str = "map50_95_vehicle",
) -> bool:
    """Promote only on a strict improvement on every evaluation set."""
    return all(candidate[s][metric] > current[s][metric] for s in current)


def main() -> None:
    root = data_root()
    parser = argparse.ArgumentParser(description="Retrain, evaluate and maybe promote.")
    parser.add_argument("--new-data", type=Path, required=True, help="imported labels folder")
    parser.add_argument("--base-data", type=Path, default=root / "datasets" / "detrac_yolo")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--device", default="0")
    parser.add_argument("--name", default="retrain")
    parser.add_argument("--model-config", type=Path, default=REPO_ROOT / "configs" / "model.yaml")
    args = parser.parse_args()

    current = registry.production()
    current_weights = (
        current.weights if current else Path(load_model_config(args.model_config).weights)
    )
    print(f"current model: {current.label if current else current_weights}")

    from ultralytics import YOLO, settings

    settings.update({"mlflow": False})
    data_yaml = combined_data_yaml(args.base_data, args.new_data, root / "retraining" / args.name)
    model = YOLO(str(current_weights))
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        patience=args.epochs,
        imgsz=640,
        batch=12,
        workers=4,
        device=args.device,
        project=str(root / "runs" / "detect"),
        name=args.name,
        exist_ok=True,
        freeze=10,
        optimizer="SGD",
        lr0=0.002,
        seed=0,
        plots=True,
    )
    candidate_weights = root / "runs" / "detect" / args.name / "weights" / "best.pt"

    test_images = sorted((args.base_data / "images" / "test").glob("*.jpg"))
    new_test_images = sorted((args.new_data / "images" / "test").glob("*.jpg"))
    sets = {"detrac_test": test_images, "new_labels_test": new_test_images}
    scores = {
        who: {s: score_images(w, imgs, args.device) for s, imgs in sets.items() if imgs}
        for who, w in (("candidate", candidate_weights), ("current", current_weights))
    }
    print(json.dumps(scores, indent=2))
    flat = {f"{s}_{k}": v for s, m in scores["candidate"].items() for k, v in m.items()}
    version = registry.register(candidate_weights, flat, {"base": str(current_weights)})
    if should_promote(scores["candidate"], scores["current"]):
        registry.promote(version)
        print(f"promoted {registry.MODEL_NAME} v{version} to production")
    else:
        print(f"registered v{version}; not promoted (not better on every evaluation set)")


if __name__ == "__main__":
    main()

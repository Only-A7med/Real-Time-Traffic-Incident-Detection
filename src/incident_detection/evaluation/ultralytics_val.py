"""Ultralytics' own validator on a split, saved next to the project evaluator's results.

Its numbers use multi-label NMS, so they sit above the single-label ones; RESULTS.md
explains the difference. Stored only so the two can be shown side by side.

Example:
    python -m incident_detection.evaluation.ultralytics_val --weights best.pt --name ft_yolo26s
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from incident_detection.config import data_root


def main() -> None:
    root = data_root()
    parser = argparse.ArgumentParser(description="Run Ultralytics val and save its metrics.")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--name", required=True, help="evaluation folder under eval/")
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--data", type=Path, default=root / "datasets" / "detrac_yolo" / "data.yaml"
    )
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    from ultralytics import YOLO, settings

    settings.update({"mlflow": False})
    metrics = YOLO(args.weights).val(
        data=str(args.data),
        split=args.split,
        imgsz=640,
        batch=16,
        conf=0.001,
        iou=0.7,
        max_det=300,
        device=args.device,
        workers=4,
        plots=False,
        project=str(root / "runs" / "val"),
        name=f"{args.name}_{args.split}",
        exist_ok=True,
    )
    names = metrics.names
    out = {
        "weights": str(args.weights),
        "split": args.split,
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
        "per_class_ap50_95": {
            names[int(i)]: float(metrics.box.maps[int(i)]) for i in metrics.box.ap_class_index
        },
    }
    out_dir = root / "eval" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"ultralytics_val_{args.split}.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

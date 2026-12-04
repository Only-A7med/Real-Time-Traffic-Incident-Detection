"""Fine-tune an Ultralytics detector on the UA-DETRAC YOLO dataset and log it to MLflow.

Ultralytics' own MLflow callback is switched off: this module logs the run itself so
that the dataset version, the training time and the GPU are recorded the same way for
every model.

Example:
    python -m incident_detection.detection.train --model yolo26n.pt --name ft_yolo26n
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import time
from pathlib import Path

from incident_detection.config import data_root
from incident_detection.experiments import dataset_version, setup_mlflow


def log_epoch_metrics(results_csv: Path) -> None:
    import mlflow

    with results_csv.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            row = {k.strip(): v for k, v in row.items()}
            epoch = int(float(row.pop("epoch")))
            metrics = {}
            for key, value in row.items():
                try:
                    metrics[key.replace("(B)", "").replace("/", "_")] = float(value)
                except (TypeError, ValueError):
                    continue
            mlflow.log_metrics(metrics, step=epoch)


def main() -> None:
    root = data_root()
    parser = argparse.ArgumentParser(description="Fine-tune a detector.")
    parser.add_argument("--model", default="yolo26n.pt")
    parser.add_argument("--name", required=True)
    default_data = root / "datasets" / "detrac_yolo" / "data.yaml"
    parser.add_argument("--data", type=Path, default=default_data)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=float, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="0")
    parser.add_argument("--freeze", type=int, default=None, help="freeze the first n layers")
    parser.add_argument("--optimizer", default="auto")
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    import torch
    from ultralytics import YOLO, settings

    settings.update({"mlflow": False})
    project = root / "runs" / "detect"
    run_dir = project / args.name
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    batch = int(args.batch) if args.batch >= 1 else args.batch

    started = time.perf_counter()
    if args.resume:
        model = YOLO(run_dir / "weights" / "last.pt")
        model.train(resume=True)
    else:
        model = YOLO(args.model)
        model.train(
            data=str(args.data),
            epochs=args.epochs,
            patience=args.patience,
            imgsz=args.imgsz,
            batch=batch,
            workers=args.workers,
            device=args.device,
            project=str(project),
            name=args.name,
            exist_ok=True,
            freeze=args.freeze,
            optimizer=args.optimizer,
            lr0=args.lr0,
            seed=0,
            deterministic=False,
            plots=True,
        )
    train_seconds = time.perf_counter() - started

    import mlflow

    setup_mlflow("detector-training")
    with mlflow.start_run(run_name=args.name):
        mlflow.log_params(
            {
                "model": args.model,
                "epochs": args.epochs,
                "patience": args.patience,
                "imgsz": args.imgsz,
                "batch": args.batch,
                "workers": args.workers,
                "freeze": args.freeze,
                "optimizer": args.optimizer,
                "lr0": args.lr0,
                "dataset_version": dataset_version(args.data.parent),
                "gpu": gpu,
                "platform": platform.platform(),
            }
        )
        log_epoch_metrics(run_dir / "results.csv")
        mlflow.log_metric("train_seconds", train_seconds)
        for name in ("best.pt", "last.pt"):
            weights = run_dir / "weights" / name
            if weights.is_file():
                mlflow.log_artifact(str(weights), artifact_path="weights")
        for plot in ("results.png", "confusion_matrix.png", "BoxPR_curve.png"):
            if (run_dir / plot).is_file():
                mlflow.log_artifact(str(run_dir / plot), artifact_path="plots")
    (run_dir / "train_summary.json").write_text(
        json.dumps({"train_seconds": train_seconds, "gpu": gpu, "args": vars(args)}, default=str),
        encoding="utf-8",
    )
    print(f"training took {train_seconds / 3600:.2f} h on {gpu}")


if __name__ == "__main__":
    main()

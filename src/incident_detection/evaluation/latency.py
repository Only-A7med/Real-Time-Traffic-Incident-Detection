"""PyTorch inference latency of a detector at batch size 1.

Reports the wall time of a full ``predict`` call (pre-processing, inference and
post-processing) and the model-only inference time Ultralytics measures, as the mean and
95th percentile over repeated runs on real frames after a warm-up.

Example:
    python -m incident_detection.evaluation.latency --weights best.pt --device cpu
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from incident_detection.config import data_root


def cpu_name() -> str:
    if platform.system() == "Windows":
        import subprocess

        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
            capture_output=True,
            text=True,
            check=False,
        )
        if out.stdout.strip():
            return out.stdout.strip()
    return platform.processor() or "unknown"


def measure(weights: str, images: list[Path], device: str, imgsz: int, runs: int, warmup: int):
    import cv2
    import torch
    from ultralytics import YOLO

    model = YOLO(weights)
    frames = [cv2.imread(str(p)) for p in images]
    for i in range(warmup):
        model.predict(frames[i % len(frames)], imgsz=imgsz, device=device, verbose=False)
    total, inference = [], []
    for i in range(runs):
        if device != "cpu":
            torch.cuda.synchronize()
        start = time.perf_counter()
        result = model.predict(frames[i % len(frames)], imgsz=imgsz, device=device, verbose=False)
        if device != "cpu":
            torch.cuda.synchronize()
        total.append((time.perf_counter() - start) * 1000)
        inference.append(result[0].speed["inference"])
    total_a, inference_a = np.array(total), np.array(inference)
    return {
        "weights": str(weights),
        "device": device if device == "cpu" else torch.cuda.get_device_name(0),
        "cpu": cpu_name(),
        "torch_threads": torch.get_num_threads(),
        "imgsz": imgsz,
        "runs": runs,
        "total_ms_mean": float(total_a.mean()),
        "total_ms_p95": float(np.percentile(total_a, 95)),
        "inference_ms_mean": float(inference_a.mean()),
        "inference_ms_p95": float(np.percentile(inference_a, 95)),
        "fps_total": float(1000 / total_a.mean()),
    }


def main() -> None:
    root = data_root()
    parser = argparse.ArgumentParser(description="Measure PyTorch detector latency.")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--dataset", type=Path, default=root / "datasets" / "detrac_yolo")
    parser.add_argument("--out", type=Path, help="append the result as a JSON line")
    args = parser.parse_args()

    metadata = pd.read_csv(args.dataset / "metadata.csv")
    sample = metadata[metadata["split"] == "test"].sample(50, random_state=0)["image"]
    images = [args.dataset / p for p in sample]
    result = measure(args.weights, images, args.device, args.imgsz, args.runs, args.warmup)
    print(json.dumps(result, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()

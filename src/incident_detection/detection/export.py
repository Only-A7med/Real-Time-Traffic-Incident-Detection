"""Export the detector for CPU inference: ONNX, OpenVINO FP32 and OpenVINO INT8.

INT8 quantisation is post-training (NNCF) and calibrated on about 300 training frames,
never on test frames, so the test score of the quantised model stays an honest estimate.

Exports use dynamic input shapes. A 960x540 frame at image size 640 is letterboxed to
640x384, not padded to a 640x640 square as a static export would require; that is the
same work PyTorch does, and about 40 percent less than the square. One export then serves
both 640 and 480.

Example:
    python -m incident_detection.detection.export --weights models/detector.pt
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from incident_detection.config import data_root

CALIBRATION_IMAGES = 300


def export_all(weights: Path, image_size: int, data_yaml: Path, out_dir: Path) -> dict[str, str]:
    from ultralytics import YOLO

    train_images = len(list((data_yaml.parent / "images" / "train").glob("*.jpg")))
    fraction = min(1.0, CALIBRATION_IMAGES / max(train_images, 1))
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = weights.stem
    exported: dict[str, str] = {}
    jobs = {
        "onnx": {"format": "onnx", "simplify": True, "dynamic": True},
        "openvino_fp32": {"format": "openvino", "dynamic": True},
        "openvino_int8": {
            "format": "openvino",
            "int8": True,
            "dynamic": True,
            "data": str(data_yaml),
            "split": "train",
            "fraction": fraction,
        },
    }
    for name, options in jobs.items():
        # Each export writes next to the weights; copy to a fresh file first so the
        # outputs of different sizes and precisions do not overwrite each other.
        work = out_dir / f"{stem}_{name}.pt"
        shutil.copy2(weights, work)
        path = Path(YOLO(str(work)).export(imgsz=image_size, batch=1, device="cpu", **options))
        target = out_dir / f"{stem}_{name}{path.suffix}"
        if target.exists():
            shutil.rmtree(target) if target.is_dir() else target.unlink()
        path.rename(target)
        work.unlink()
        exported[name] = str(target)
        print(f"{name}: {target}")
    return exported


def main() -> None:
    root = data_root()
    parser = argparse.ArgumentParser(description="Export the detector for CPU inference.")
    parser.add_argument("--weights", type=Path, default=root / "models" / "detector.pt")
    parser.add_argument("--imgsz", type=int, default=640, help="INT8 calibration size")
    parser.add_argument(
        "--data", type=Path, default=root / "datasets" / "detrac_yolo" / "data.yaml"
    )
    parser.add_argument("--out", type=Path, default=root / "models" / "exported")
    args = parser.parse_args()
    manifest = {"pytorch": str(args.weights)}
    manifest.update(export_all(args.weights, args.imgsz, args.data, args.out))
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

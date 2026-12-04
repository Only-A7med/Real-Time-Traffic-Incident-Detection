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
import random
import shutil
from pathlib import Path

import yaml

from incident_detection.config import data_root

CALIBRATION_IMAGES = 300


def calibration_data(data_yaml: Path, out_dir: Path, count: int = CALIBRATION_IMAGES) -> Path:
    """A data file whose training list is a random sample of training frames.

    Ultralytics' ``fraction`` keeps the first files in name order, which here would be
    one or two sequences; a random sample covers every training camera and condition.
    """
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    root = Path(data["path"])
    images = sorted((root / data["train"]).glob("*.jpg"))
    sample = random.Random(0).sample(images, min(count, len(images)))
    listing = out_dir / "calibration.txt"
    listing.write_text("\n".join(str(p) for p in sample) + "\n", encoding="utf-8")
    calibration = {**data, "train": listing.as_posix()}
    path = out_dir / "calibration.yaml"
    path.write_text(yaml.safe_dump(calibration, sort_keys=False), encoding="utf-8")
    return path


ONNX_OPTIONS = {"format": "onnx", "simplify": True, "dynamic": True}


def ensure_onnx(weights: Path, image_size: int, target: Path) -> Path:
    """ONNX copy of PyTorch weights at ``target``, exported once and then reused."""
    if not target.is_file() or target.stat().st_mtime < weights.stat().st_mtime:
        from ultralytics import YOLO

        target.parent.mkdir(parents=True, exist_ok=True)
        # Ultralytics writes the export next to the weights, so export from a copy.
        work = target.with_suffix(".pt")
        shutil.copy2(weights, work)
        exported = YOLO(str(work)).export(imgsz=image_size, batch=1, device="cpu", **ONNX_OPTIONS)
        Path(exported).replace(target)
        work.unlink()
    return target


def export_all(weights: Path, image_size: int, data_yaml: Path, out_dir: Path) -> dict[str, str]:
    from ultralytics import YOLO

    out_dir.mkdir(parents=True, exist_ok=True)
    calibration = calibration_data(data_yaml, out_dir)
    jobs = {
        "onnx": ONNX_OPTIONS,
        "openvino_fp32": {"format": "openvino", "dynamic": True},
        "openvino_int8": {
            "format": "openvino",
            "int8": True,
            "dynamic": True,
            "data": str(calibration),
            "split": "train",
        },
    }
    exported: dict[str, str] = {}
    for name, options in jobs.items():
        # Each export writes next to its weights file and is named after it, so a copy
        # per job keeps the outputs apart. The names keep Ultralytics' suffixes
        # (".onnx", "_openvino_model"), from which its loader infers the format.
        work = out_dir / f"{weights.stem}_{name}.pt"
        shutil.copy2(weights, work)
        path = Path(YOLO(str(work)).export(imgsz=image_size, batch=1, device="cpu", **options))
        work.unlink()
        exported[name] = str(path)
        print(f"{name}: {path}")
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

"""Label Studio round trip: queued frames out as pre-annotated tasks, reviewed labels back
in as a YOLO dataset.

Label Studio serves the images from local storage (``LABEL_STUDIO_LOCAL_FILES_*``
settings), so tasks refer to files by path rather than uploading them.

Examples:
    python -m incident_detection.retraining.labelstudio export --queue <dir> --out tasks.json
    python -m incident_detection.retraining.labelstudio import --export export.json \
        --out <data root>/datasets/new_labels
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path
from urllib.parse import quote, unquote

import yaml

from incident_detection.config import data_root
from incident_detection.data.detrac import CLASS_NAMES

LABEL_CONFIG = """<View>
  <Image name="image" value="$image" zoom="true"/>
  <RectangleLabels name="label" toName="image">
    <Label value="car" background="#4caf50"/>
    <Label value="bus" background="#ff9800"/>
    <Label value="van" background="#9c27b0"/>
    <Label value="truck" background="#2196f3"/>
  </RectangleLabels>
</View>
"""
PRE_ANNOTATION_MIN_SCORE = 0.25


def to_task(image: Path, record: dict, document_root: Path) -> dict:
    """One Label Studio task with the model's boxes as a prediction (percent coordinates)."""
    width, height = record["width"], record["height"]
    results = []
    for i, det in enumerate(record["detections"]):
        if det["score"] < PRE_ANNOTATION_MIN_SCORE:
            continue
        x1, y1, x2, y2 = det["box"]
        results.append(
            {
                "id": f"p{i}",
                "from_name": "label",
                "to_name": "image",
                "type": "rectanglelabels",
                "original_width": width,
                "original_height": height,
                "value": {
                    "x": 100 * x1 / width,
                    "y": 100 * y1 / height,
                    "width": 100 * (x2 - x1) / width,
                    "height": 100 * (y2 - y1) / height,
                    "rotation": 0,
                    "rectanglelabels": [CLASS_NAMES[det["class_id"]]],
                },
                "score": det["score"],
            }
        )
    relative = image.resolve().relative_to(document_root.resolve()).as_posix()
    return {
        "data": {
            "image": f"/data/local-files/?d={quote(relative)}",
            "camera_id": record.get("camera_id", ""),
        },
        "predictions": [{"model_version": record.get("model_version", ""), "result": results}],
    }


def export_tasks(queue: Path, out: Path, document_root: Path) -> int:
    tasks = []
    for image in sorted(queue.glob("*.jpg")):
        record_path = image.with_suffix(".json")
        if not record_path.is_file():
            continue
        record = json.loads(record_path.read_text(encoding="utf-8"))
        tasks.append(to_task(image, record, document_root))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(tasks, indent=1), encoding="utf-8")
    (out.parent / "label_config.xml").write_text(LABEL_CONFIG, encoding="utf-8")
    return len(tasks)


def yolo_lines(annotation_results: list[dict]) -> list[str]:
    lines = []
    for result in annotation_results:
        if result.get("type") != "rectanglelabels":
            continue
        value = result["value"]
        name = value["rectanglelabels"][0]
        if name not in CLASS_NAMES:
            continue
        x, y, w, h = (value[k] / 100 for k in ("x", "y", "width", "height"))
        x, y = max(0.0, x), max(0.0, y)
        w, h = min(w, 1 - x), min(h, 1 - y)
        if w <= 0 or h <= 0:
            continue
        cls = CLASS_NAMES.index(name)
        lines.append(f"{cls} {x + w / 2:.6f} {y + h / 2:.6f} {w:.6f} {h:.6f}")
    return lines


def import_labels(
    export: Path, document_root: Path, out: Path, test_fraction: float = 0.3, seed: int = 0
) -> Path:
    """Write a YOLO dataset from a Label Studio JSON export.

    Frames are split by camera into training and test parts, so a camera's frames never
    sit on both sides, as with the sequence split of the main dataset.
    """
    tasks = json.loads(export.read_text(encoding="utf-8"))
    by_camera: dict[str, list[dict]] = {}
    for task in tasks:
        annotations = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
        if not annotations:
            continue
        by_camera.setdefault(task["data"].get("camera_id", ""), []).append(task)
    cameras = sorted(by_camera)
    random.Random(seed).shuffle(cameras)
    n_test = max(1, round(len(cameras) * test_fraction)) if len(cameras) > 1 else 0
    split_of = {c: ("test" if i < n_test else "train") for i, c in enumerate(cameras)}
    counts = {"train": 0, "test": 0}
    for camera, camera_tasks in by_camera.items():
        split = split_of[camera]
        for task in camera_tasks:
            relative = unquote(task["data"]["image"].split("?d=", 1)[1])
            source = document_root / relative
            (out / "images" / split).mkdir(parents=True, exist_ok=True)
            (out / "labels" / split).mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, out / "images" / split / source.name)
            lines = yolo_lines(task["annotations"][-1]["result"])
            label = out / "labels" / split / f"{source.stem}.txt"
            label.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            counts[split] += 1
    data_yaml = {
        "path": out.as_posix(),
        "train": "images/train",
        "val": "images/test",
        "test": "images/test",
        "names": dict(enumerate(CLASS_NAMES)),
    }
    with (out / "data.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data_yaml, handle, sort_keys=False)
    print(f"imported {counts['train']} training and {counts['test']} test frames into {out}")
    return out / "data.yaml"


def main() -> None:
    root = data_root()
    parser = argparse.ArgumentParser(description="Label Studio export and import.")
    sub = parser.add_subparsers(dest="command", required=True)
    exp = sub.add_parser("export")
    exp.add_argument("--queue", type=Path, default=root / "labelling_queue")
    exp.add_argument("--out", type=Path, default=root / "labelling" / "tasks.json")
    imp = sub.add_parser("import")
    imp.add_argument("--export", type=Path, required=True)
    imp.add_argument("--out", type=Path, default=root / "datasets" / "new_labels")
    for p in (exp, imp):
        p.add_argument("--document-root", type=Path, default=root, help="Label Studio files root")
    args = parser.parse_args()
    if args.command == "export":
        n = export_tasks(args.queue, args.out, args.document_root)
        print(f"wrote {n} tasks to {args.out} and the labelling configuration beside it")
    else:
        import_labels(args.export, args.document_root, args.out)


if __name__ == "__main__":
    main()

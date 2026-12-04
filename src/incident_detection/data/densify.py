"""Add denser frame sampling for training frames that contain a rare class.

The base build keeps every 10th annotated frame. Trucks are rare (a few hundred training
boxes), so this module writes the extra frames that contain a truck at a finer step into
a separate image folder and creates a dataset file whose training list is the base
images plus the extra ones. Validation and test stay exactly as in the base build, so
models trained on either list are scored on the same data.

Example:
    python -m incident_detection.data.densify --class-name truck --step 3
"""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import yaml

from incident_detection.config import data_root
from incident_detection.data.build import (
    SequenceJob,
    convert_sequence,
    index_archive,
    load_or_create_splits,
)
from incident_detection.data.detrac import CLASS_NAMES, DETRAC_TO_CLASS, parse_sequence_xml


def dense_frames(
    annotated: dict[int, list[str]], class_types: set[str], base_step: int, step: int
) -> list[int]:
    """Frames that hold one of ``class_types``, at ``step``, not already in the base build.

    ``annotated`` maps frame number to the vehicle types labelled in that frame.
    """
    ordered = sorted(annotated)
    base = set(ordered[::base_step])
    chosen = []
    for position, frame in enumerate(ordered):
        if position % step or frame in base:
            continue
        if class_types & set(annotated[frame]):
            chosen.append(frame)
    return chosen


def densify(
    zip_path: Path,
    xml_root: Path,
    base_dir: Path,
    out_dir: Path,
    class_name: str,
    step: int,
    base_step: int,
    workers: int,
) -> Path:
    train_xml = xml_root / "DETRAC-Train-Annotations-XML"
    test_xml = xml_root / "DETRAC-Test-Annotations-XML"
    splits = load_or_create_splits(train_xml, test_xml)
    class_id = CLASS_NAMES.index(class_name)
    class_types = {name for name, cid in DETRAC_TO_CLASS.items() if cid == class_id}
    archive = index_archive(zip_path)
    split_name = f"train_{class_name}{step}"
    (out_dir / "images" / split_name).mkdir(parents=True, exist_ok=True)
    (out_dir / "labels" / split_name).mkdir(parents=True, exist_ok=True)

    jobs = []
    for sequence in splits["train"]:
        xml_path = train_xml / f"{sequence}.xml"
        annotation = parse_sequence_xml(xml_path)
        frames = archive[sequence]
        annotated = {
            n: [t.vehicle_type for t in targets]
            for n, targets in annotation.frames.items()
            if n in frames
        }
        chosen = dense_frames(annotated, class_types, base_step, step)
        if chosen:
            members = tuple((n, frames[n]) for n in chosen)
            jobs.append(
                SequenceJob(
                    sequence, split_name, str(xml_path), str(zip_path), members, str(out_dir)
                )
            )

    extra: list[str] = []
    with ProcessPoolExecutor(workers) as pool:
        futures = [pool.submit(convert_sequence, job) for job in jobs]
        for future in as_completed(futures):
            extra.extend(str(out_dir / row["image"]) for row in future.result())

    base_train = sorted(str(p) for p in (base_dir / "images" / "train").glob("*.jpg"))
    train_list = out_dir / f"{split_name}.txt"
    train_list.write_text("\n".join([*base_train, *sorted(extra)]) + "\n", encoding="utf-8")
    data_yaml = {
        "path": base_dir.as_posix(),
        "train": train_list.as_posix(),
        "val": "images/val",
        "test": "images/test",
        "names": dict(enumerate(CLASS_NAMES)),
    }
    out_yaml = out_dir / f"data_{split_name}.yaml"
    with out_yaml.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data_yaml, handle, sort_keys=False)
    stamp = (base_dir / "version.txt").read_text(encoding="utf-8").strip()
    digest = hashlib.sha256(f"{stamp}:{class_name}:{step}".encode()).hexdigest()[:12]
    (out_dir / "version.txt").write_text(digest + "\n", encoding="utf-8")
    print(f"{len(extra)} extra {class_name} frames from {len(jobs)} sequences -> {out_yaml}")
    return out_yaml


def main() -> None:
    root = data_root()
    parser = argparse.ArgumentParser(description="Densify training frames of a rare class.")
    parser.add_argument("--zip", type=Path, default=root / "raw" / "UA-DETRAC.zip")
    parser.add_argument("--xml-root", type=Path, default=root / "raw" / "detrac_annos" / "xml")
    parser.add_argument("--base", type=Path, default=root / "datasets" / "detrac_yolo")
    parser.add_argument("--out", type=Path, default=root / "datasets" / "detrac_yolo_dense")
    parser.add_argument("--class-name", default="truck", choices=CLASS_NAMES)
    parser.add_argument("--step", type=int, default=3)
    parser.add_argument("--base-step", type=int, default=10)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    densify(
        args.zip,
        args.xml_root,
        args.base,
        args.out,
        args.class_name,
        args.step,
        args.base_step,
        args.workers,
    )


if __name__ == "__main__":
    main()

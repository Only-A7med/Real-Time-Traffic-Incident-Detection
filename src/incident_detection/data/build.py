"""Build the YOLO training set from the UA-DETRAC frames archive and the XML annotations.

Frames are read straight out of the zip archive, so the 10 GB bundle never needs to be
extracted. Output layout under ``<data root>/datasets/detrac_yolo``::

    images/{train,val,test}/MVI_xxxxx__img00001.jpg   ignore regions filled with grey
    labels/{train,val,test}/MVI_xxxxx__img00001.txt
    metadata.csv                                     one row per image, with conditions
    data.yaml                                        Ultralytics dataset file
    version.txt                                      hash identifying this build

Example:
    python -m incident_detection.data.build --step 10
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

from incident_detection.config import data_root
from incident_detection.data.detrac import (
    CLASS_NAMES,
    SequenceAnnotation,
    apply_ignore_mask,
    frame_labels,
    parse_sequence_xml,
    split_sequences,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
SPLIT_FILE = REPO_ROOT / "configs" / "splits" / "detrac.yaml"
SPLITS = ("train", "val", "test")
MEMBER_PATTERN = re.compile(r"(MVI_\d+)__img(\d+)\.jpg$")
CONVERTER_VERSION = "1"
VAL_FRACTION = 1 / 6  # 10 of the 60 annotated training sequences
SPLIT_SEED = 0


@dataclass(frozen=True)
class SequenceJob:
    sequence: str
    split: str
    xml_path: str
    zip_path: str
    members: tuple[tuple[int, str], ...]  # (frame number, zip member name)
    out_dir: str


def load_or_create_splits(train_xml: Path, test_xml: Path) -> dict[str, list[str]]:
    """Read the committed split file, or create it on the first run.

    The official 40 test sequences form the test split; the 60 training sequences are
    divided into train and validation by sequence, stratified by weather.
    """
    if SPLIT_FILE.is_file():
        with SPLIT_FILE.open(encoding="utf-8") as handle:
            return yaml.safe_load(handle)["splits"]
    weathers = {p.stem: parse_sequence_xml(p).weather for p in sorted(train_xml.glob("*.xml"))}
    train, val = split_sequences(weathers, VAL_FRACTION, seed=SPLIT_SEED)
    test = sorted(p.stem for p in test_xml.glob("*.xml"))
    splits = {"train": train, "val": val, "test": test}
    SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with SPLIT_FILE.open("w", encoding="utf-8") as handle:
        handle.write(
            "# UA-DETRAC split by sequence. test: the official test sequences. train and val:\n"
            f"# the official training sequences, stratified by weather (seed {SPLIT_SEED}).\n"
        )
        yaml.safe_dump({"splits": splits}, handle, sort_keys=False)
    return splits


def index_archive(zip_path: Path) -> dict[str, dict[int, str]]:
    """Map sequence name to {frame number: member name} for every image in the archive."""
    index: dict[str, dict[int, str]] = {}
    with zipfile.ZipFile(zip_path) as archive:
        for name in archive.namelist():
            match = MEMBER_PATTERN.search(name)
            if match and "/images/" in name:
                index.setdefault(match.group(1), {})[int(match.group(2))] = name
    return index


def convert_sequence(job: SequenceJob) -> list[dict[str, object]]:
    annotation: SequenceAnnotation = parse_sequence_xml(Path(job.xml_path))
    out = Path(job.out_dir)
    image_dir = out / "images" / job.split
    label_dir = out / "labels" / job.split
    rows: list[dict[str, object]] = []
    with zipfile.ZipFile(job.zip_path) as archive:
        for frame_number, member in job.members:
            image = cv2.imdecode(np.frombuffer(archive.read(member), np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"cannot decode {member}")
            height, width = image.shape[:2]
            # Annotations are in the original 960x540 pixel grid.
            scale = (width / 960, height / 540)
            regions = [
                (r[0] * scale[0], r[1] * scale[1], r[2] * scale[0], r[3] * scale[1])
                for r in annotation.ignored_regions
            ]
            lines = frame_labels(
                annotation.frames[frame_number],
                annotation.ignored_regions,
                (width, height),
                scale=scale,
            )
            stem = f"{job.sequence}__img{frame_number:05d}"
            masked = apply_ignore_mask(image, regions)
            if not cv2.imwrite(
                str(image_dir / f"{stem}.jpg"), masked, [cv2.IMWRITE_JPEG_QUALITY, 95]
            ):
                raise RuntimeError(f"cannot write {stem}.jpg")
            label_text = "\n".join(lines) + ("\n" if lines else "")
            (label_dir / f"{stem}.txt").write_text(label_text, encoding="utf-8")
            rows.append(
                {
                    "image": f"images/{job.split}/{stem}.jpg",
                    "split": job.split,
                    "sequence": job.sequence,
                    "frame": frame_number,
                    "weather": annotation.weather,
                    "camera_state": annotation.camera_state,
                    "width": width,
                    "height": height,
                    "boxes": len(lines),
                    "dropped_boxes": len(annotation.frames[frame_number]) - len(lines),
                }
            )
    return rows


def dataset_version(splits: dict[str, list[str]], step: int) -> str:
    payload = json.dumps({"splits": splits, "step": step, "converter": CONVERTER_VERSION})
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def build(zip_path: Path, xml_root: Path, out_dir: Path, step: int, workers: int) -> Path:
    train_xml = xml_root / "DETRAC-Train-Annotations-XML"
    test_xml = xml_root / "DETRAC-Test-Annotations-XML"
    splits = load_or_create_splits(train_xml, test_xml)
    xml_by_sequence = {p.stem: p for p in [*train_xml.glob("*.xml"), *test_xml.glob("*.xml")]}
    archive = index_archive(zip_path)

    for split in SPLITS:
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    jobs = []
    for split, sequences in splits.items():
        for sequence in sequences:
            annotated = set(parse_sequence_xml(xml_by_sequence[sequence]).frames)
            frames = archive[sequence]
            # Only frames present in the XML are used: a missing frame is unannotated,
            # not necessarily empty. Subsampling keeps every step-th annotated frame.
            chosen = sorted(n for n in frames if n in annotated)[::step]
            members = tuple((n, frames[n]) for n in chosen)
            jobs.append(
                SequenceJob(
                    sequence,
                    split,
                    str(xml_by_sequence[sequence]),
                    str(zip_path),
                    members,
                    str(out_dir),
                )
            )

    rows: list[dict[str, object]] = []
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(convert_sequence, job): job.sequence for job in jobs}
        for done, future in enumerate(as_completed(futures), start=1):
            rows.extend(future.result())
            print(f"[{done}/{len(jobs)}] {futures[future]}", flush=True)

    rows.sort(key=lambda r: (str(r["split"]), str(r["sequence"]), int(r["frame"])))  # type: ignore[arg-type]
    with (out_dir / "metadata.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    data_yaml = {
        "path": out_dir.as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": dict(enumerate(CLASS_NAMES)),
    }
    with (out_dir / "data.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data_yaml, handle, sort_keys=False)
    (out_dir / "version.txt").write_text(dataset_version(splits, step) + "\n", encoding="utf-8")
    return out_dir / "data.yaml"


def main() -> None:
    root = data_root()
    parser = argparse.ArgumentParser(description="Build the UA-DETRAC YOLO dataset.")
    parser.add_argument("--zip", type=Path, default=root / "raw" / "UA-DETRAC.zip")
    parser.add_argument("--xml-root", type=Path, default=root / "raw" / "detrac_annos" / "xml")
    parser.add_argument("--out", type=Path, default=root / "datasets" / "detrac_yolo")
    parser.add_argument("--step", type=int, default=10, help="keep every n-th annotated frame")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    data_yaml = build(args.zip, args.xml_root, args.out, args.step, args.workers)
    print(f"wrote {data_yaml}")


if __name__ == "__main__":
    main()

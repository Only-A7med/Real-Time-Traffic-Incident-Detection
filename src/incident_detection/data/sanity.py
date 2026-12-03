"""Draw labels on random dataset images to check the conversion by eye.

Boxes come from the YOLO label files, so this checks what the detector will actually
be trained on. Ignore regions, already filled with grey, are outlined in red.

Example:
    python -m incident_detection.data.sanity --split train --count 24
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from incident_detection.config import data_root
from incident_detection.data.detrac import CLASS_NAMES, parse_sequence_xml

COLOURS = {0: (80, 200, 80), 1: (0, 160, 255), 2: (255, 160, 0), 3: (220, 60, 220)}


def draw_labels(image: np.ndarray, label_text: str) -> np.ndarray:
    height, width = image.shape[:2]
    out = image.copy()
    for line in label_text.splitlines():
        class_id, cx, cy, w, h = line.split()
        cid = int(class_id)
        x1 = int((float(cx) - float(w) / 2) * width)
        y1 = int((float(cy) - float(h) / 2) * height)
        x2 = int((float(cx) + float(w) / 2) * width)
        y2 = int((float(cy) + float(h) / 2) * height)
        cv2.rectangle(out, (x1, y1), (x2, y2), COLOURS[cid], 2)
        cv2.putText(
            out,
            CLASS_NAMES[cid],
            (x1, max(12, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            COLOURS[cid],
            1,
            cv2.LINE_AA,
        )
    return out


def main() -> None:
    root = data_root()
    parser = argparse.ArgumentParser(description="Draw labels on random dataset images.")
    parser.add_argument("--dataset", type=Path, default=root / "datasets" / "detrac_yolo")
    parser.add_argument("--xml-root", type=Path, default=root / "raw" / "detrac_annos" / "xml")
    parser.add_argument("--out", type=Path, default=root / "checks" / "labels")
    parser.add_argument("--split", default="train")
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    metadata = pd.read_csv(args.dataset / "metadata.csv")
    rows = metadata[metadata["split"] == args.split].to_dict("records")
    sample = random.Random(args.seed).sample(rows, min(args.count, len(rows)))
    xml_paths = {p.stem: p for p in args.xml_root.glob("*/*.xml")}
    args.out.mkdir(parents=True, exist_ok=True)

    for row in sample:
        image_path = args.dataset / row["image"]
        label_path = Path(str(image_path).replace("images", "labels", 1)).with_suffix(".txt")
        image = cv2.imread(str(image_path))
        drawn = draw_labels(image, label_path.read_text(encoding="utf-8"))
        scale_x, scale_y = image.shape[1] / 960, image.shape[0] / 540
        for region in parse_sequence_xml(xml_paths[row["sequence"]]).ignored_regions:
            cv2.rectangle(
                drawn,
                (int(region[0] * scale_x), int(region[1] * scale_y)),
                (int(region[2] * scale_x), int(region[3] * scale_y)),
                (0, 0, 255),
                1,
            )
        caption = f"{row['sequence']} frame {row['frame']} {row['weather']} boxes {row['boxes']}"
        cv2.putText(drawn, caption, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imwrite(str(args.out / image_path.name), drawn)
    print(f"wrote {len(sample)} images to {args.out}")


if __name__ == "__main__":
    main()

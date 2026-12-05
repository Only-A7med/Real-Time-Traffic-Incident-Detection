"""Evidence for the UA-DETRAC camera sites in data/events/detrac_sites.csv.

For every sequence in the UA-DETRAC archive, the median of 25 evenly spaced frames gives
a background without most of the traffic. Every pair of backgrounds is matched with ORB
features under a RANSAC homography, and the number of consistent matches is written to
a CSV, together with the backgrounds as JPEG files for checking by eye. The random
generator of the homography fit is seeded, so the counts repeat.

Example:
    python scripts/data/camera_sites.py --zip $TID_DATA_ROOT/raw/UA-DETRAC.zip \
        --out $TID_DATA_ROOT/eval/sites
"""

from __future__ import annotations

import argparse
import csv
import itertools
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

FRAMES = 25
NAME = re.compile(r"(MVI_\d{5})__img(\d+)\.jpg$")


def backgrounds(archive: Path, out: Path) -> dict[str, np.ndarray]:
    with zipfile.ZipFile(archive) as zf:
        frames: dict[str, list[str]] = defaultdict(list)
        for name in zf.namelist():
            match = NAME.search(name)
            if match:
                frames[match.group(1)].append(name)
        result = {}
        for sequence, names in sorted(frames.items()):
            names.sort(key=lambda n: int(NAME.search(n).group(2)))  # type: ignore[union-attr]
            picked = [names[i] for i in np.linspace(0, len(names) - 1, FRAMES).astype(int)]
            images = [
                cv2.imdecode(np.frombuffer(zf.read(n), np.uint8), cv2.IMREAD_COLOR) for n in picked
            ]
            result[sequence] = np.median(np.stack(images), axis=0).astype(np.uint8)
            cv2.imwrite(str(out / f"{sequence}.jpg"), result[sequence])
    return result


def consistent_matches(a, b, matcher) -> int:
    (keys_a, desc_a), (keys_b, desc_b) = a, b
    if desc_a is None or desc_b is None:
        return 0
    pairs = [p for p in matcher.knnMatch(desc_a, desc_b, k=2) if len(p) == 2]
    good = [m for m, n in pairs if m.distance < 0.75 * n.distance]
    if len(good) < 8:
        return 0
    src = np.float32([keys_a[m.queryIdx].pt for m in good])
    dst = np.float32([keys_b[m.trainIdx].pt for m in good])
    _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    return int(mask.sum()) if mask is not None else 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Match UA-DETRAC backgrounds pairwise.")
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    cv2.setRNGSeed(0)
    orb = cv2.ORB_create(3000)
    clahe = cv2.createCLAHE(2.0, (8, 8))
    features = {
        sequence: orb.detectAndCompute(clahe.apply(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)), None)
        for sequence, image in backgrounds(args.zip, args.out).items()
    }
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    path = args.out / "pairs.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["a", "b", "matches"])
        for a, b in itertools.combinations(sorted(features), 2):
            writer.writerow([a, b, consistent_matches(features[a], features[b], matcher)])
    print(f"{len(features)} sequences -> {path}")


if __name__ == "__main__":
    main()

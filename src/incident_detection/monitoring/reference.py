"""Build the drift reference from the detector's output on the UA-DETRAC test split.

The tracking evaluation already caches the detector's output on every test frame (full,
unmasked frames, as the service sees them), so the reference is computed from that cache.

Example:
    python -m incident_detection.monitoring.reference
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from incident_detection.config import data_root
from incident_detection.evaluation.tracking import load_detections
from incident_detection.monitoring.drift import FEATURES, Reference, frame_features

FRAME_HEIGHT = 540


def build_reference(cache_dir: Path, min_confidence: float, bins: int = 10) -> Reference:
    samples: dict[str, list[np.ndarray]] = {f: [] for f in FEATURES}
    for path in sorted(cache_dir.glob("*.npz")):
        _, detections = load_detections(path)
        for frame in detections:
            frame = frame[frame[:, 4] >= min_confidence]
            for feature, values in frame_features(frame, FRAME_HEIGHT).items():
                samples[feature].append(values)
    joined = {f: np.concatenate(v) for f, v in samples.items()}
    return Reference.from_samples(joined, bins)


def main() -> None:
    root = data_root()
    parser = argparse.ArgumentParser(description="Build the drift reference distributions.")
    parser.add_argument("--cache-dir", type=Path, default=root / "eval" / "tracking" / "detections")
    parser.add_argument("--min-confidence", type=float, default=0.1)
    parser.add_argument("--out", type=Path, default=root / "models" / "drift_reference.json")
    args = parser.parse_args()
    reference = build_reference(args.cache_dir, args.min_confidence)
    reference.save(args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

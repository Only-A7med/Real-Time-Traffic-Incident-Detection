"""Input drift detection with the Population Stability Index (PSI).

Live accuracy cannot be measured without labels. What can be measured is whether the
detector's outputs still look like they did on the test split: the confidence of its
detections, how many it finds per frame and how large the boxes are. A shift in these
is a proxy, not proof, of degraded accuracy (night falling, rain, a moved camera), and is
used to decide which frames are worth labelling.

PSI = sum over bins of (current - reference) * ln(current / reference). Common reading:
below 0.1 stable, 0.1 to 0.25 moderate shift, above 0.25 large shift.
"""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FEATURES = ("confidence", "detections_per_frame", "box_height")
EPS = 1e-4


def frame_features(detections: np.ndarray, frame_height: int) -> dict[str, np.ndarray]:
    """Per-frame values of each monitored feature; box height as a fraction of the frame."""
    if len(detections) == 0:
        return {
            "confidence": np.zeros(0),
            "detections_per_frame": np.array([0.0]),
            "box_height": np.zeros(0),
        }
    return {
        "confidence": detections[:, 4].astype(float),
        "detections_per_frame": np.array([float(len(detections))]),
        "box_height": ((detections[:, 3] - detections[:, 1]) / frame_height).astype(float),
    }


@dataclass
class Reference:
    """Bin edges and reference proportions per feature."""

    edges: dict[str, np.ndarray]
    proportions: dict[str, np.ndarray]

    @classmethod
    def from_samples(cls, samples: dict[str, np.ndarray], bins: int = 10) -> Reference:
        edges, proportions = {}, {}
        for feature, values in samples.items():
            # Quantile edges give every reference bin about the same weight, which keeps
            # PSI sensitive across the whole range rather than only where data is dense.
            inner = np.unique(np.quantile(values, np.linspace(0, 1, bins + 1)[1:-1]))
            edges[feature] = inner
            proportions[feature] = histogram(values, inner)
        return cls(edges, proportions)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        content = {
            f: {"edges": self.edges[f].tolist(), "proportions": self.proportions[f].tolist()}
            for f in self.edges
        }
        path.write_text(json.dumps(content, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Reference:
        content = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            {f: np.array(v["edges"]) for f, v in content.items()},
            {f: np.array(v["proportions"]) for f, v in content.items()},
        )


def histogram(values: np.ndarray, inner_edges: np.ndarray) -> np.ndarray:
    counts = np.bincount(np.searchsorted(inner_edges, values, side="right"),
                         minlength=len(inner_edges) + 1).astype(float)  # fmt: skip
    total = counts.sum()
    return counts / total if total else counts


def psi(reference: np.ndarray, current: np.ndarray) -> float:
    ref = np.clip(reference, EPS, None)
    cur = np.clip(current, EPS, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


class DriftMonitor:
    """Rolling window of recent feature values compared with the reference."""

    def __init__(
        self,
        reference: Reference,
        window_frames: int = 1500,
        min_frames: int = 250,
        threshold: float = 0.25,
    ) -> None:
        self.reference = reference
        self.window: dict[str, deque[np.ndarray]] = {
            f: deque(maxlen=window_frames) for f in reference.edges
        }
        self.min_frames = min_frames
        self.threshold = threshold
        self.frames = 0
        self.last: dict[str, float] = {}

    def add(self, features: dict[str, np.ndarray]) -> None:
        self.frames += 1
        for feature, values in features.items():
            if feature in self.window:
                self.window[feature].append(values)

    def scores(self) -> dict[str, float]:
        if self.frames < self.min_frames:
            return {}
        out = {}
        for feature, chunks in self.window.items():
            values = np.concatenate(list(chunks)) if chunks else np.zeros(0)
            if len(values) == 0:
                continue
            current = histogram(values, self.reference.edges[feature])
            out[feature] = psi(self.reference.proportions[feature], current)
        self.last = out
        return out

    @property
    def drifting(self) -> bool:
        return any(value > self.threshold for value in self.last.values())

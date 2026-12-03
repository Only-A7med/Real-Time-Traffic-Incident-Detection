"""Compact on-disk cache of detector predictions, one row per box, grouped by image."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def save_predictions(path: Path, keys: list[str], predictions: list) -> None:
    index = np.concatenate([np.full(len(p[1]), i) for i, p in enumerate(predictions)])
    np.savez_compressed(
        path,
        keys=np.array(keys),
        image_index=index.astype(np.int32),
        boxes=np.concatenate([p[0] for p in predictions]).astype(np.float32),
        scores=np.concatenate([p[1] for p in predictions]).astype(np.float32),
        classes=np.concatenate([p[2] for p in predictions]).astype(np.int16),
    )


def load_predictions(path: Path) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    data = np.load(path)
    keys = data["keys"].tolist()
    # Rows are stored grouped by image in key order, so one split gives every image.
    bounds = np.searchsorted(data["image_index"], np.arange(1, len(keys)))
    boxes = np.split(data["boxes"], bounds)
    scores = np.split(data["scores"], bounds)
    classes = np.split(data["classes"], bounds)
    return {key: (boxes[i], scores[i], classes[i]) for i, key in enumerate(keys)}

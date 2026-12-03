"""UA-DETRAC annotation parsing and conversion to YOLO format.

The frames come from a third-party bundle that already holds YOLO labels, but those
labels lost the ignore regions and the weather attributes. The original XML files are
therefore the source of truth here, and the bundle is used only for the pixels.
"""

from __future__ import annotations

import random
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

Box = tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels

CLASS_NAMES: tuple[str, ...] = ("car", "bus", "van", "truck")

# UA-DETRAC labels lorries, pick-ups and other large vehicles as "others"; nearly all of
# them are trucks, so they are folded into that class rather than dropped.
DETRAC_TO_CLASS: dict[str, int] = {"car": 0, "bus": 1, "van": 2, "others": 3}

# Letterbox grey used by Ultralytics, so masked areas look like padding to the model.
MASK_VALUE = 114

# A labelled box this much inside an ignore region is hidden by the mask, so keeping its
# label would ask the model to find a vehicle it cannot see.
MAX_IGNORED_FRACTION = 0.5


@dataclass(frozen=True)
class Target:
    track_id: int
    box: Box
    vehicle_type: str


@dataclass
class SequenceAnnotation:
    name: str
    weather: str
    camera_state: str
    ignored_regions: list[Box] = field(default_factory=list)
    frames: dict[int, list[Target]] = field(default_factory=dict)


def _box_from_element(element: ET.Element) -> Box:
    left = float(element.attrib["left"])
    top = float(element.attrib["top"])
    width = float(element.attrib["width"])
    height = float(element.attrib["height"])
    return (left, top, left + width, top + height)


def parse_sequence_xml(path: Path) -> SequenceAnnotation:
    root = ET.parse(path).getroot()
    attributes = root.find("sequence_attribute")
    # "sence_weather" is the dataset's own spelling.
    weather = attributes.attrib.get("sence_weather", "unknown") if attributes is not None else ""
    camera = attributes.attrib.get("camera_state", "unknown") if attributes is not None else ""
    sequence = SequenceAnnotation(name=root.attrib["name"], weather=weather, camera_state=camera)

    ignored = root.find("ignored_region")
    if ignored is not None:
        sequence.ignored_regions = [_box_from_element(b) for b in ignored.findall("box")]

    for frame in root.findall("frame"):
        targets = []
        for target in frame.iter("target"):
            attribute = target.find("attribute")
            vehicle_type = attribute.attrib["vehicle_type"] if attribute is not None else "car"
            targets.append(
                Target(
                    track_id=int(target.attrib["id"]),
                    box=_box_from_element(target.find("box")),
                    vehicle_type=vehicle_type,
                )
            )
        sequence.frames[int(frame.attrib["num"])] = targets
    return sequence


def box_area(box: Box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def intersection_area(a: Box, b: Box) -> float:
    return box_area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def ignored_fraction(box: Box, regions: list[Box], frame_size: tuple[int, int]) -> float:
    """Fraction of ``box`` covered by the union of ``regions`` (exact, by rasterising)."""
    area = box_area(box)
    if area == 0 or not regions:
        return 0.0
    overlapping = [r for r in regions if intersection_area(box, r) > 0]
    if not overlapping:
        return 0.0
    x1, y1, x2, y2 = clip_box(box, frame_size)
    left, top = int(np.floor(x1)), int(np.floor(y1))
    window_size = (int(np.ceil(x2)) - left, int(np.ceil(y2)) - top)
    if window_size[0] <= 0 or window_size[1] <= 0:
        return 0.0
    # Rasterise only the box window, shifted to its own origin.
    shifted = [(r[0] - left, r[1] - top, r[2] - left, r[3] - top) for r in overlapping]
    return float(ignore_mask(shifted, window_size).mean())


def clip_box(box: Box, frame_size: tuple[int, int]) -> Box:
    width, height = frame_size
    return (
        min(max(box[0], 0.0), width),
        min(max(box[1], 0.0), height),
        min(max(box[2], 0.0), width),
        min(max(box[3], 0.0), height),
    )


def ignore_mask(regions: list[Box], frame_size: tuple[int, int]) -> np.ndarray:
    """Boolean mask, True inside any ignore region. Edges are rounded outwards."""
    width, height = frame_size
    mask = np.zeros((height, width), dtype=bool)
    for region in regions:
        x1, y1, x2, y2 = clip_box(region, frame_size)
        mask[int(np.floor(y1)) : int(np.ceil(y2)), int(np.floor(x1)) : int(np.ceil(x2))] = True
    return mask


def apply_ignore_mask(image: np.ndarray, regions: list[Box]) -> np.ndarray:
    """Return a copy of ``image`` with the ignore regions filled with grey."""
    if not regions:
        return image
    height, width = image.shape[:2]
    out = image.copy()
    out[ignore_mask(regions, (width, height))] = MASK_VALUE
    return out


def to_yolo(box: Box, class_id: int, frame_size: tuple[int, int]) -> str | None:
    """Format one box as a YOLO label line, or None if nothing is left after clipping."""
    width, height = frame_size
    x1, y1, x2, y2 = clip_box(box, frame_size)
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None
    cx = (x1 + x2) / 2 / width
    cy = (y1 + y2) / 2 / height
    w = (x2 - x1) / width
    h = (y2 - y1) / height
    return f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def frame_labels(
    targets: list[Target],
    regions: list[Box],
    frame_size: tuple[int, int],
    scale: tuple[float, float] = (1.0, 1.0),
) -> list[str]:
    """YOLO label lines for one frame.

    ``scale`` maps annotation pixels to image pixels in case the frames were resized.
    Boxes mostly hidden by the ignore mask are dropped.
    """
    sx, sy = scale
    scaled_regions = [(r[0] * sx, r[1] * sy, r[2] * sx, r[3] * sy) for r in regions]
    lines = []
    for target in targets:
        class_id = DETRAC_TO_CLASS.get(target.vehicle_type)
        if class_id is None:
            raise ValueError(f"unknown vehicle type {target.vehicle_type!r}")
        box = target.box
        box = (box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy)
        if ignored_fraction(box, scaled_regions, frame_size) > MAX_IGNORED_FRACTION:
            continue
        line = to_yolo(box, class_id, frame_size)
        if line is not None:
            lines.append(line)
    return lines


def split_sequences(
    weather_by_sequence: dict[str, str], val_fraction: float, seed: int = 0
) -> tuple[list[str], list[str]]:
    """Split sequences into train and validation, stratified by weather.

    Every weather condition with at least two sequences gets at least one validation
    sequence and keeps at least one training sequence.
    """
    by_weather: dict[str, list[str]] = defaultdict(list)
    for name, weather in sorted(weather_by_sequence.items()):
        by_weather[weather].append(name)
    rng = random.Random(seed)
    train: list[str] = []
    val: list[str] = []
    for weather in sorted(by_weather):
        names = by_weather[weather]
        rng.shuffle(names)
        n_val = round(len(names) * val_fraction)
        n_val = min(max(n_val, 1), len(names) - 1) if len(names) >= 2 else 0
        val.extend(names[:n_val])
        train.extend(names[n_val:])
    return sorted(train), sorted(val)

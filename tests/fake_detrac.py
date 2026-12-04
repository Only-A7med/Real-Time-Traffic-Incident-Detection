"""A tiny UA-DETRAC look-alike: annotation XML files and a zip archive of frames.

Each sequence has 30 frames of 960x540 with vehicles that drive right at 8 px per frame,
drawn as bright rectangles so a stand-in detector or the tracker can follow them.
"""

from __future__ import annotations

import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

FRAMES = 30
SIZE = (960, 540)


@dataclass
class FakeVehicle:
    track_id: int
    x: float
    y: float
    vehicle_type: str = "car"
    width: float = 80.0
    height: float = 50.0
    speed: float = 8.0

    def box(self, frame: int) -> tuple[float, float, float, float]:
        left = self.x + self.speed * (frame - 1)
        return (left, self.y, left + self.width, self.y + self.height)


@dataclass
class FakeSequence:
    name: str
    weather: str = "sunny"
    vehicles: list[FakeVehicle] = field(default_factory=list)
    ignored: list[tuple[float, float, float, float]] = field(default_factory=list)

    def boxes(self, frame: int) -> list[tuple[int, tuple[float, float, float, float], str]]:
        return [(v.track_id, v.box(frame), v.vehicle_type) for v in self.vehicles]


def default_sequences() -> list[FakeSequence]:
    return [
        FakeSequence(
            "MVI_10001",
            "sunny",
            [FakeVehicle(1, 50, 300), FakeVehicle(2, 100, 400, "others", 120, 70)],
        ),
        FakeSequence("MVI_10002", "rainy", [FakeVehicle(1, 60, 200, "bus", 140, 90)]),
        FakeSequence(
            "MVI_10003",
            "night",
            [FakeVehicle(1, 40, 250), FakeVehicle(2, 80, 380, "van")],
            ignored=[(700.0, 0.0, 960.0, 120.0)],
        ),
    ]


def xml_text(sequence: FakeSequence) -> str:
    lines = [
        f'<sequence name="{sequence.name}">',
        f'  <sequence_attribute camera_state="unstable" sence_weather="{sequence.weather}"/>',
        "  <ignored_region>",
        *(
            f'    <box left="{a}" top="{b}" width="{c - a}" height="{d - b}"/>'
            for a, b, c, d in sequence.ignored
        ),
        "  </ignored_region>",
    ]
    for frame in range(1, FRAMES + 1):
        lines.append(f'  <frame density="2" num="{frame}"><target_list>')
        for track_id, (x1, y1, x2, y2), vehicle_type in sequence.boxes(frame):
            lines.append(
                f'    <target id="{track_id}"><box left="{x1}" top="{y1}" '
                f'width="{x2 - x1}" height="{y2 - y1}"/>'
                f'<attribute orientation="0" speed="1" trajectory_length="5" '
                f'truncation_ratio="0" vehicle_type="{vehicle_type}"/></target>'
            )
        lines.append("  </target_list></frame>")
    lines.append("</sequence>")
    return "\n".join(lines)


def frame_image(sequence: FakeSequence, frame: int) -> np.ndarray:
    image = np.full((SIZE[1], SIZE[0], 3), 40, dtype=np.uint8)
    for _, (x1, y1, x2, y2), _ in sequence.boxes(frame):
        cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), (230, 230, 230), -1)
    return image


def write_dataset(root: Path, splits: dict[str, list[str]] | None = None):
    """Write XML folders and the image archive; returns (zip path, XML root, sequences)."""
    sequences = default_sequences()
    splits = splits or {"train": ["MVI_10001"], "val": ["MVI_10002"], "test": ["MVI_10003"]}
    xml_root = root / "xml"
    for folder in ("DETRAC-Train-Annotations-XML", "DETRAC-Test-Annotations-XML"):
        (xml_root / folder).mkdir(parents=True, exist_ok=True)
    zip_path = root / "images.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        for sequence in sequences:
            folder = (
                "DETRAC-Test-Annotations-XML"
                if sequence.name in splits["test"]
                else "DETRAC-Train-Annotations-XML"
            )
            (xml_root / folder / f"{sequence.name}.xml").write_text(
                xml_text(sequence), encoding="utf-8"
            )
            for frame in range(1, FRAMES + 1):
                ok, data = cv2.imencode(".jpg", frame_image(sequence, frame))
                assert ok
                archive.writestr(
                    f"DETRAC/images/{sequence.name}__img{frame:05d}.jpg", data.tobytes()
                )
    return zip_path, xml_root, sequences


def write_split_file(path: Path, splits: dict[str, list[str]] | None = None) -> Path:
    import yaml

    splits = splits or {"train": ["MVI_10001"], "val": ["MVI_10002"], "test": ["MVI_10003"]}
    path.write_text(yaml.safe_dump({"splits": splits}), encoding="utf-8")
    return path


def write_video(path: Path, frames: list[np.ndarray], fps: float = 25.0) -> Path:
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    for frame in frames:
        writer.write(frame)
    writer.release()
    return path

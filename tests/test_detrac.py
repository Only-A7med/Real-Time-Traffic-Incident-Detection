from pathlib import Path

import numpy as np
import pytest

from incident_detection.data.detrac import (
    CLASS_NAMES,
    DETRAC_TO_CLASS,
    MASK_VALUE,
    Target,
    apply_ignore_mask,
    frame_labels,
    ignored_fraction,
    parse_sequence_xml,
    split_sequences,
    to_yolo,
)

SAMPLE_XML = """<?xml version="1.0" encoding="utf-8"?>
<sequence name="MVI_99999">
   <sequence_attribute camera_state="unstable" sence_weather="rainy"/>
   <ignored_region>
      <box left="0" top="0" width="100" height="50"/>
   </ignored_region>
   <frame density="2" num="1">
      <target_list>
         <target id="1">
            <box left="200" top="100" width="50" height="40"/>
            <attribute orientation="0" speed="1" trajectory_length="5"
                       truncation_ratio="0" vehicle_type="car"/>
         </target>
         <target id="2">
            <box left="10" top="10" width="20" height="20"/>
            <attribute orientation="0" speed="1" trajectory_length="5"
                       truncation_ratio="0" vehicle_type="others"/>
            <occlusion>
               <region_overlap left="10" top="10" width="5" height="5"
                               occlusion_id="1" occlusion_status="1"/>
            </occlusion>
         </target>
      </target_list>
   </frame>
   <frame density="0" num="3">
      <target_list/>
   </frame>
</sequence>
"""

FRAME = (960, 540)


@pytest.fixture
def sample(tmp_path: Path) -> Path:
    path = tmp_path / "MVI_99999.xml"
    path.write_text(SAMPLE_XML, encoding="utf-8")
    return path


def test_parse_reads_attributes_regions_and_frames(sample: Path) -> None:
    seq = parse_sequence_xml(sample)
    assert seq.name == "MVI_99999"
    assert seq.weather == "rainy"
    assert seq.camera_state == "unstable"
    assert seq.ignored_regions == [(0.0, 0.0, 100.0, 50.0)]
    assert sorted(seq.frames) == [1, 3]
    assert seq.frames[3] == []
    first = seq.frames[1][0]
    assert first == Target(track_id=1, box=(200.0, 100.0, 250.0, 140.0), vehicle_type="car")
    # Occlusion boxes must not be mistaken for targets.
    assert len(seq.frames[1]) == 2


def test_class_mapping_folds_others_into_truck() -> None:
    assert CLASS_NAMES[DETRAC_TO_CLASS["others"]] == "truck"
    assert [CLASS_NAMES[DETRAC_TO_CLASS[n]] for n in ("car", "bus", "van")] == [
        "car",
        "bus",
        "van",
    ]


def test_to_yolo_normalises_centre_and_size() -> None:
    line = to_yolo((200, 100, 250, 140), 2, FRAME)
    assert line is not None
    class_id, cx, cy, w, h = line.split()
    assert class_id == "2"
    assert float(cx) == pytest.approx(225 / 960, abs=1e-6)
    assert float(cy) == pytest.approx(120 / 540, abs=1e-6)
    assert float(w) == pytest.approx(50 / 960, abs=1e-6)
    assert float(h) == pytest.approx(40 / 540, abs=1e-6)


def test_to_yolo_clips_to_image_and_drops_empty_boxes() -> None:
    line = to_yolo((-20, 500, 40, 600), 0, FRAME)
    assert line is not None
    _, cx, cy, w, h = map(float, line.split())
    assert (cx - w / 2) == pytest.approx(0.0, abs=1e-6)
    assert (cy + h / 2) == pytest.approx(1.0, abs=1e-6)
    assert to_yolo((970, 10, 990, 20), 0, FRAME) is None


def test_frame_labels_drop_boxes_hidden_by_ignore_mask(sample: Path) -> None:
    seq = parse_sequence_xml(sample)
    lines = frame_labels(seq.frames[1], seq.ignored_regions, FRAME)
    assert len(lines) == 1
    assert lines[0].startswith("0 ")


def test_frame_labels_keep_boxes_only_partly_ignored() -> None:
    target = Target(1, (80, 0, 180, 50), "bus")  # 20 percent inside the region
    lines = frame_labels([target], [(0, 0, 100, 50)], FRAME)
    assert len(lines) == 1
    assert lines[0].startswith("1 ")


def test_frame_labels_apply_scale_for_resized_frames() -> None:
    target = Target(1, (200, 100, 250, 140), "car")
    full = frame_labels([target], [], FRAME)
    half = frame_labels([target], [], (480, 270), scale=(0.5, 0.5))
    assert full == half


def test_frame_labels_reject_unknown_type() -> None:
    with pytest.raises(ValueError, match="unknown vehicle type"):
        frame_labels([Target(1, (0, 0, 10, 10), "tank")], [], FRAME)


def test_ignored_fraction_uses_union_of_regions() -> None:
    box = (0, 0, 100, 100)
    regions = [(0, 0, 50, 100), (25, 0, 75, 100)]  # overlapping, union covers 75 percent
    assert ignored_fraction(box, regions, FRAME) == pytest.approx(0.75, abs=1e-6)
    assert ignored_fraction(box, [], FRAME) == 0.0
    assert ignored_fraction(box, [(500, 500, 600, 540)], FRAME) == 0.0


def test_apply_ignore_mask_fills_regions_with_grey_and_copies() -> None:
    image = np.zeros((540, 960, 3), dtype=np.uint8)
    out = apply_ignore_mask(image, [(10.5, 20.2, 30, 40)])
    assert out is not image
    assert image.max() == 0
    assert (out[20:40, 10:30] == MASK_VALUE).all()
    assert out[45, 45].max() == 0
    assert out[:, 31:].max() == 0


def test_split_is_stratified_disjoint_and_deterministic() -> None:
    weathers = {
        f"MVI_{i:05d}": w for i, w in enumerate(["sunny"] * 10 + ["night"] * 5 + ["rainy"] * 2)
    }
    weathers["MVI_99999"] = "cloudy"  # a single sequence stays in training
    train, val = split_sequences(weathers, val_fraction=0.2, seed=1)
    assert set(train).isdisjoint(val)
    assert set(train) | set(val) == set(weathers)
    val_weathers = {weathers[n] for n in val}
    assert val_weathers == {"sunny", "night", "rainy"}
    assert "MVI_99999" in train
    assert (train, val) == split_sequences(weathers, val_fraction=0.2, seed=1)

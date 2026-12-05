import pytest

from incident_detection.evaluation.accident_model import (
    assign_folds,
    choose_threshold,
    group_of,
    negative_entries,
    row_label,
    write_threshold,
)
from incident_detection.evaluation.events import Label, detrac_site, load_videos

CRASH = (100.0, 100.0, 200.0, 160.0)
QUEUE = (50.0, 80.0, 500.0, 220.0)


def test_both_shots_of_a_source_video_share_a_group():
    assert group_of("cadp_abc") == group_of("cadp_abc_b") == "cadp_abc"
    assert group_of("MVI_40712_rev") == "MVI_40712"
    folds = assign_folds(["cadp_abc", "cadp_abc", "cadp_x", "cadp_y", "MVI_1"], folds=2)
    assert set(folds) == {"cadp_abc", "cadp_x", "cadp_y", "MVI_1"}
    assert set(folds.values()) <= {0, 1}


def test_crashed_vehicle_is_positive_and_queue_behind_it_is_left_out():
    labels = [Label("v", "accident", 10.0, 30.0, CRASH, QUEUE)]
    assert row_label(labels, 12.0, (110.0, 105.0, 190.0, 150.0)) == 1
    assert row_label(labels, 12.0, (400.0, 150.0, 480.0, 210.0)) is None
    assert row_label(labels, 12.0, (800.0, 400.0, 900.0, 460.0)) == 0
    # Outside the label's window the same place is ordinary traffic.
    assert row_label(labels, 60.0, (110.0, 105.0, 190.0, 150.0)) == 0


def test_vehicle_already_at_rest_in_a_stopped_vehicle_label_is_left_out():
    labels = [Label("v", "stopped_vehicle", 0.0, 30.0, CRASH, None)]
    assert row_label(labels, 5.0, (110.0, 105.0, 190.0, 150.0)) is None


def pooled(threshold, recall, rate):
    return {"threshold": threshold, "recall": recall, "false_alarms_per_hour": rate}


def test_threshold_with_best_recall_under_the_false_alarm_limit_is_chosen():
    rows = [pooled(0.3, 0.8, 40.0), pooled(0.5, 0.6, 12.0), pooled(0.7, 0.6, 5.0)]
    # Equal recall: the setting with fewer false alarms.
    assert choose_threshold(rows, 15.0)["threshold"] == 0.7


def test_without_any_threshold_under_the_limit_the_quietest_is_chosen():
    rows = [pooled(0.3, 0.8, 40.0), pooled(0.5, 0.6, 30.0), pooled(0.7, 0.4, 25.0)]
    assert choose_threshold(rows, 15.0)["threshold"] == 0.7


def test_writing_the_threshold_keeps_the_other_settings(tmp_path):
    from incident_detection.events.engine import load_thresholds

    path = tmp_path / "events.yaml"
    path.write_text(
        "thresholds:\n  accident:\n    min_box_height: 0.05\n    confirm_steps: 2\n"
        "  stopped_vehicle:\n    max_speed: 0.05\n",
        encoding="utf-8",
    )
    write_threshold(path, 0.8)
    assert load_thresholds(path) == {
        "accident": {"min_box_height": 0.05, "threshold": 0.8},
        "stopped_vehicle": {"max_speed": 0.05},
    }


def test_camera_sites_come_from_the_checked_list():
    assert detrac_site("MVI_40851_rev") == detrac_site("MVI_40853") == "MVI_4085x"
    # One camera, although the numbers differ in the fourth digit.
    assert detrac_site("MVI_39501") == detrac_site("MVI_39511")
    assert detrac_site("cadp_abc") is None
    with pytest.raises(ValueError):
        detrac_site("MVI_99999")


def test_every_detrac_video_in_the_event_set_has_a_site():
    assert all(detrac_site(e.video) for e in load_videos() if e.source == "detrac")


def test_no_negative_sequence_comes_from_a_held_out_site(tmp_path):
    heldout = {detrac_site(e.video) for e in load_videos() if e.split == "heldout"}
    negatives = negative_entries(tmp_path)
    assert negatives
    assert not {detrac_site(e.video) for e in negatives} & heldout
    # A negative at a held-out camera is refused, not silently used.
    leaky = tmp_path / "negatives.csv"
    leaky.write_text("sequence,notes\nMVI_40852,same bridge as MVI_40851\n", encoding="utf-8")
    with pytest.raises(ValueError, match="MVI_40852"):
        negative_entries(tmp_path, leaky)

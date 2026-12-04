from pathlib import Path

from incident_detection.evaluation.events import Label, VideoEntry, incidents, score
from incident_detection.events.base import Event

ENTRY = VideoEntry("v", Path("v.mp4"), None, "heldout", "cadp", False)
CRASH = (100.0, 100.0, 200.0, 160.0)


def alert(event_id, event_type, raised, box, incident=None, alerted=True):
    return Event(
        event_id,
        event_type,
        "cam",
        raised - 1.0,
        raised + 5.0,
        [1],
        box,
        0.9,
        details={"subject_box": list(box)},
        raised_ts=raised,
        incident_id=incident or event_id,
        alerted=alerted,
    )


def run(labels, events):
    return score([ENTRY], labels, {"v": events}, {"v": 3600.0})


def test_alert_on_the_crashed_vehicle_detects_the_label():
    label = Label("v", "accident", 10.0, 30.0, CRASH, (50.0, 80.0, 400.0, 200.0))
    result = run([label], [alert("a", "accident", 12.0, (110, 105, 190, 150))])
    assert result["per_type"]["accident"]["detected"] == 1
    assert result["per_type"]["accident"]["false_alarms"] == 0


def test_alert_in_time_but_elsewhere_in_the_frame_is_a_miss_and_a_false_alarm():
    label = Label("v", "accident", 10.0, 30.0, CRASH, None)
    result = run([label], [alert("a", "accident", 12.0, (800, 500, 900, 560))])
    accident = result["per_type"]["accident"]
    assert accident["detected"] == 0
    assert accident["false_alarms"] == 1


def test_stopped_vehicle_alert_does_not_count_for_an_accident_label():
    label = Label("v", "accident", 10.0, 30.0, CRASH, None)
    result = run([label], [alert("a", "stopped_vehicle", 12.0, (110, 105, 190, 150))])
    assert result["per_type"]["accident"]["detected"] == 0


def test_accident_alert_counts_for_a_stopped_vehicle_label():
    label = Label("v", "stopped_vehicle", 10.0, 30.0, CRASH, None)
    result = run([label], [alert("a", "accident", 12.0, (110, 105, 190, 150))])
    assert result["per_type"]["stopped_vehicle"]["detected"] == 1


def test_vehicles_stopped_behind_a_crash_are_neither_detection_nor_false_alarm():
    label = Label("v", "accident", 10.0, 30.0, CRASH, (50.0, 80.0, 600.0, 220.0))
    behind = alert("q", "stopped_vehicle", 20.0, (450, 150, 550, 210))
    result = run([label], [behind])
    assert result["per_type"]["accident"]["detected"] == 0
    assert result["per_type"]["stopped_vehicle"]["false_alarms"] == 0
    assert result["absorbed"] == 1


def test_wrong_way_alert_inside_a_crash_region_is_still_a_false_alarm():
    label = Label("v", "accident", 10.0, 30.0, CRASH, (50.0, 80.0, 600.0, 220.0))
    result = run([label], [alert("w", "wrong_way", 20.0, (450, 150, 550, 210))])
    assert result["per_type"]["wrong_way"]["false_alarms"] == 1
    assert result["absorbed"] == 0


def test_attached_event_can_match_through_its_incident():
    label = Label("v", "accident", 10.0, 30.0, CRASH, None)
    primary = alert("p", "stopped_vehicle", 12.0, (700, 500, 800, 560))
    member = alert("m", "accident", 13.0, (110, 105, 190, 150), incident="p", alerted=False)
    result = run([label], [primary, member])
    assert result["per_type"]["accident"]["detected"] == 1
    assert result["per_type"]["stopped_vehicle"]["false_alarms"] == 0
    assert list(incidents([primary, member])) == ["p"]


def test_label_without_a_box_matches_by_time_only():
    label = Label("v", "congestion", 10.0, 30.0)
    result = run([label], [alert("a", "congestion", 25.0, (800, 500, 900, 560))])
    assert result["per_type"]["congestion"]["detected"] == 1


def test_detection_long_before_the_label_does_not_count():
    label = Label("v", "accident", 10.0, 20.0, CRASH, None)
    result = run([label], [alert("a", "accident", 5.0, (110, 105, 190, 150))])
    assert result["per_type"]["accident"]["detected"] == 0
    assert result["per_type"]["accident"]["false_alarms"] == 1


def test_second_alert_on_the_same_label_is_a_duplicate():
    label = Label("v", "accident", 10.0, 30.0, CRASH, None)
    events = [
        alert("a", "accident", 12.0, (110, 105, 190, 150)),
        alert("b", "accident", 20.0, (120, 105, 200, 150)),
    ]
    result = run([label], events)
    assert result["per_type"]["accident"]["detected"] == 1
    assert result["per_type"]["accident"]["duplicates"] == 1
    assert result["per_type"]["accident"]["false_alarms"] == 0

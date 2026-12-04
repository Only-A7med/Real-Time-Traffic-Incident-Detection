from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pytest

from incident_detection.events.accident import AccidentRule, AccidentSettings
from incident_detection.events.base import RuleSettings, RuleSignal
from incident_detection.events.congestion import CongestionRule
from incident_detection.events.engine import EventEngine, build_rules, merge_thresholds
from incident_detection.events.stopped import StoppedVehicleRule
from incident_detection.events.wrong_way import WrongWayRule
from incident_detection.scene.geometry import Region
from incident_detection.tracking.store import TrackStore
from tests.synthetic import (
    make_scene,
    moving,
    piecewise,
    rectangle,
    simulate,
    started,
    still,
)

EAST = np.array([1.0, 0.0])
H = 40.0  # default synthetic box height, so 80 px/s is 2 heights per second


def lane_east() -> Region:
    return Region("east", rectangle(0, 0, 1920, 1080), direction=EAST)


# Stopped vehicle


def test_vehicle_standing_still_raises_stopped_vehicle():
    updates = simulate({1: still(500, 500)}, [StoppedVehicleRule()], make_scene(), 15)
    events = started(updates, "stopped_vehicle")
    assert len(events) == 1
    assert events[0].track_ids == [1]
    assert events[0].start_ts == pytest.approx(10.0, abs=0.1)


def test_vehicle_that_stops_after_driving_is_raised_ten_seconds_later():
    path = piecewise((0, moving(100, 500, 80, 0)), (5, still(500, 500)))
    events = started(simulate({1: path}, [StoppedVehicleRule()], make_scene(), 25))
    assert len(events) == 1
    assert 14.5 < events[0].start_ts < 16.5


def test_moving_vehicle_is_not_stopped():
    updates = simulate({1: moving(100, 500, 80, 0)}, [StoppedVehicleRule()], make_scene(), 15)
    assert started(updates) == []


def test_short_stop_is_not_raised():
    path = piecewise(
        (0, moving(100, 500, 80, 0)), (3, still(340, 500)), (9, moving(340, 500, 80, 0, 9))
    )
    assert started(simulate({1: path}, [StoppedVehicleRule()], make_scene(), 20)) == []


def test_slow_creep_over_the_displacement_limit_is_not_stopped():
    # 0.08 heights per second is under the speed limit, but over 10 s it covers
    # 0.8 heights, more than the 0.5-height displacement limit.
    updates = simulate({1: moving(500, 500, 0.08 * H, 0)}, [StoppedVehicleRule()], make_scene(), 20)
    assert started(updates) == []


def test_stop_allowed_zone_suppresses_stopped_vehicle():
    scene = make_scene(stop_allowed=[Region("shoulder", rectangle(400, 400, 600, 600))])
    assert started(simulate({1: still(500, 500)}, [StoppedVehicleRule()], scene, 15)) == []


def test_vehicle_waiting_in_a_red_light_queue_is_not_stopped():
    region = Region("junction", rectangle(0, 300, 1920, 700), capacity=8)
    paths = {i: still(200 + 100 * i, 500) for i in range(1, 4)}
    updates = simulate(paths, [StoppedVehicleRule()], make_scene(congestion=[region]), 20)
    assert started(updates) == []


def test_lone_stopped_vehicle_in_a_congestion_region_is_raised():
    region = Region("junction", rectangle(0, 300, 1920, 700), capacity=8)
    paths = {1: still(500, 500), 2: moving(0, 400, 80, 0), 3: moving(0, 600, 80, 0)}
    updates = simulate(paths, [StoppedVehicleRule()], make_scene(congestion=[region]), 15)
    assert [e.track_ids for e in started(updates)] == [[1]]


# Wrong way


def test_vehicle_driving_against_the_lane_raises_wrong_way():
    scene = make_scene(lanes=[lane_east()])
    updates = simulate({1: moving(1800, 500, -80, 0)}, [WrongWayRule()], scene, 6)
    events = started(updates, "wrong_way")
    assert len(events) == 1
    assert events[0].confidence == pytest.approx(1.0)


def test_vehicle_driving_with_the_lane_is_not_wrong_way():
    scene = make_scene(lanes=[lane_east()])
    assert started(simulate({1: moving(100, 500, 80, 0)}, [WrongWayRule()], scene, 6)) == []


def test_turning_vehicle_is_not_wrong_way():
    scene = make_scene(lanes=[lane_east()])
    turn = piecewise(
        (0, moving(100, 300, 80, 0)),
        (2, moving(260, 300, 56, 56, 2)),
        (4, moving(372, 412, 0, 80, 4)),
    )
    assert started(simulate({1: turn}, [WrongWayRule()], scene, 8)) == []


def test_brief_reversal_is_not_sustained_wrong_way():
    scene = make_scene(lanes=[lane_east()])
    jitter = piecewise(
        (0, moving(100, 500, 80, 0)),
        (3, moving(340, 500, -80, 0, 3)),
        (3.6, moving(292, 500, 80, 0, 3.6)),
    )
    assert started(simulate({1: jitter}, [WrongWayRule()], scene, 8)) == []


def test_slow_reverse_creep_is_not_wrong_way():
    scene = make_scene(lanes=[lane_east()])
    path = moving(1000, 500, -0.2 * H, 0)
    assert started(simulate({1: path}, [WrongWayRule()], scene, 8)) == []


def test_lane_without_a_direction_never_raises_wrong_way():
    scene = make_scene(lanes=[Region("unknown", rectangle(0, 0, 1920, 1080))])
    assert started(simulate({1: moving(1800, 500, -80, 0)}, [WrongWayRule()], scene, 6)) == []


# Congestion


def congestion_scene():
    return make_scene(congestion=[Region("main", rectangle(0, 0, 1920, 1080), capacity=8)])


def queue(count: int, end: float = 1e9):
    return {i: still(100 + 150 * i, 500, end=end) for i in range(1, count + 1)}


def test_full_slow_region_raises_congestion_after_fifteen_seconds():
    updates = simulate(queue(10), [CongestionRule()], congestion_scene(), 30)
    events = started(updates, "congestion")
    assert len(events) == 1
    assert events[0].start_ts == pytest.approx(1.0, abs=0.1)
    assert events[0].details["count"] == 10


def test_full_but_moving_region_is_not_congested():
    paths = {i: moving(0, 50 + 90 * i, 80, 0) for i in range(1, 11)}
    assert started(simulate(paths, [CongestionRule()], congestion_scene(), 20)) == []


def test_too_few_vehicles_is_not_congestion():
    assert started(simulate(queue(5), [CongestionRule()], congestion_scene(), 30)) == []


def test_short_jam_is_not_congestion():
    assert started(simulate(queue(10, end=10), [CongestionRule()], congestion_scene(), 30)) == []


def test_congestion_ends_after_the_clear_time():
    updates = simulate(queue(10, end=25), [CongestionRule()], congestion_scene(), 60)
    ended = [u.event for u in updates if u.phase == "ended"]
    assert len(ended) == 1
    assert ended[0].end_ts == pytest.approx(25.0, abs=0.1)


def test_stopped_vehicles_in_a_jam_raise_congestion_only():
    updates = simulate(queue(10), build_rules(), congestion_scene(), 30)
    assert {e.event_type for e in started(updates)} == {"congestion"}


# Accident


def test_collision_with_a_stopped_vehicle_raises_accident():
    # Track 1 drives at 3 heights per second into track 2 and both stay where they are.
    contact = 570.0
    path = piecewise((0, moving(100, 500, 120, 0)), ((contact - 100) / 120, still(contact, 500)))
    updates = simulate({1: path, 2: still(600, 500)}, [AccidentRule()], make_scene(), 12)
    events = started(updates, "accident")
    assert len(events) == 1
    assert 1 in events[0].track_ids
    assert "collision" in events[0].details["triggers"]


def test_rollover_raises_accident_with_shape_trigger():
    path = piecewise((0, moving(100, 500, 80, 0)), (4, still(420, 500)))
    aspects = {1: lambda t: 1.5 if t < 4 else 0.5}
    updates = simulate({1: path}, [AccidentRule()], make_scene(), 10, aspects=aspects)
    events = started(updates, "accident")
    assert len(events) == 1
    assert "abnormal_shape" in events[0].details["triggers"]


def test_hard_braking_that_drives_on_is_not_an_accident():
    path = piecewise(
        (0, moving(100, 500, 120, 0)), (3, still(460, 500)), (4.5, moving(460, 500, 120, 0, 4.5))
    )
    assert started(simulate({1: path}, [AccidentRule()], make_scene(), 12)) == []


def test_hard_braking_into_a_queue_is_not_an_accident():
    # Track 1 brakes hard behind two vehicles already waiting at a red light.
    path = piecewise((0, moving(100, 500, 120, 0)), (3, still(460, 500)))
    queue = {2: still(540, 500), 3: still(620, 500)}
    updates = simulate({1: path, **queue}, [AccidentRule()], make_scene(), 12)
    assert started(updates, "accident") == []


def test_braking_hard_and_stopping_alone_is_an_accident():
    path = piecewise((0, moving(100, 500, 120, 0)), (3, still(460, 500)))
    passing = {2: moving(100, 300, 120, 0), 3: moving(900, 400, -120, 0)}
    updates = simulate({1: path, **passing}, [AccidentRule()], make_scene(), 12)
    assert len(started(updates, "accident")) == 1


def test_small_distant_vehicles_are_ignored_by_the_accident_rule():
    path = piecewise((0, moving(100, 500, 120, 0)), (3, still(460, 500)))
    # 108 px in the 1080 px test frame, taller than the 40 px boxes.
    rule = AccidentRule(AccidentSettings(min_box_height=0.1))
    assert started(simulate({1: path}, [rule], make_scene(), 12), "accident") == []


def test_gradual_stop_in_traffic_is_not_an_accident():
    def slowing(t: float):
        if t < 5:
            return (100 + 120 * (t - t * t / 10), 500)
        return (100 + 120 * 2.5, 500)

    assert started(simulate({1: slowing}, [AccidentRule()], make_scene(), 15)) == []


def test_vehicles_passing_side_by_side_do_not_collide():
    paths = {1: moving(100, 500, 80, 0), 2: moving(100, 520, 80, 0)}
    assert started(simulate(paths, [AccidentRule()], make_scene(), 10)) == []


# Engine lifecycle


@dataclass(frozen=True)
class FakeSettings(RuleSettings):
    debounce_s: float = 1.0
    end_grace_s: float = 1.0
    cooldown_s: float = 30.0


class FakeRule:
    """Emits one signal during the given time intervals."""

    name: ClassVar = "stopped_vehicle"

    def __init__(self, intervals, settings=None):
        self.intervals = intervals
        self.settings = settings or FakeSettings()

    def update(self, now, tracks, scene):
        if any(a <= now <= b for a, b in self.intervals):
            return [RuleSignal("stopped_vehicle", "track:1", (1,), (0, 0, 1, 1), 0.7)]
        return []


def run_engine(rule, duration=20.0):
    engine = EventEngine(make_scene(), [rule])
    updates = []
    for i in range(int(duration * 25) + 1):
        updates.extend(engine.update(i / 25, []))
    return updates


def test_signal_shorter_than_debounce_starts_no_event():
    assert started(run_engine(FakeRule([(2, 2.8)]))) == []


def test_event_lifecycle_start_update_end():
    updates = run_engine(FakeRule([(2, 6)]))
    phases = [u.phase for u in updates]
    assert phases[0] == "started"
    assert phases[-1] == "ended"
    event = updates[-1].event
    assert event.start_ts == pytest.approx(2.0)
    assert event.end_ts == pytest.approx(6.0)
    # The alert goes out once the 1 s debounce has passed, not when the signal began.
    assert event.raised_ts == pytest.approx(3.0)


def test_cooldown_blocks_a_repeat_of_the_same_key():
    assert len(started(run_engine(FakeRule([(2, 5), (8, 12)])))) == 1


def test_without_cooldown_the_repeat_is_a_new_event():
    rule = FakeRule([(2, 5), (8, 12)], FakeSettings(cooldown_s=0.0))
    assert len(started(run_engine(rule))) == 2


def test_a_short_gap_does_not_restart_the_debounce():
    # 0.5 s on, a 0.4 s dropout, then on again: the debounce keeps counting.
    events = started(run_engine(FakeRule([(2, 2.5), (2.9, 4)])))
    assert len(events) == 1
    assert events[0].start_ts == pytest.approx(2.0)


def test_unknown_threshold_names_are_rejected():
    with pytest.raises(ValueError, match="unknown thresholds"):
        build_rules({"wrong_way": {"min_sped": 1.0}})
    with pytest.raises(ValueError, match="unknown rules"):
        build_rules({"speeding": {}})


def test_scene_thresholds_override_the_global_file():
    merged = merge_thresholds(
        {"wrong_way": {"min_speed": 0.3, "max_cosine": -0.5}}, {"wrong_way": {"min_speed": 0.4}}
    )
    assert merged == {"wrong_way": {"min_speed": 0.4, "max_cosine": -0.5}}


def test_tracks_younger_than_one_second_are_ignored():
    engine = EventEngine(make_scene(), [])
    store = TrackStore()
    from incident_detection.tracking.tracker import TrackedBox

    tracks = store.update(0.0, [TrackedBox(1, (0, 0, 10, 10), 0.9, 0)])
    assert engine.eligible(tracks) == []
    tracks = store.update(1.0, [TrackedBox(1, (0, 0, 10, 10), 0.9, 0)])
    assert len(engine.eligible(tracks)) == 1

from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pytest

from incident_detection.events.accident import AccidentRule, AccidentSettings, load_scorer
from incident_detection.events.accident_features import FEATURES
from incident_detection.events.base import RuleSettings, RuleSignal
from incident_detection.events.congestion import CongestionRule
from incident_detection.events.engine import EventEngine, build_rules, merge_thresholds
from incident_detection.events.stopped import StoppedVehicleRule, StoppedVehicleSettings
from incident_detection.events.wrong_way import WrongWayRule, WrongWaySettings
from incident_detection.scene.geometry import Region
from incident_detection.tracking.store import TrackStore
from incident_detection.tracking.tracker import TrackedBox
from tests.synthetic import (
    FPS,
    box_at,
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


def test_small_distant_stopped_vehicle_is_not_judged():
    # 40 px boxes are 3.7% of the 1080 px test frame.
    rule = StoppedVehicleRule(StoppedVehicleSettings(min_box_height=0.05))
    assert started(simulate({1: still(500, 500)}, [rule], make_scene(), 15)) == []


@pytest.mark.parametrize("centre", [(25, 500), (1900, 500), (500, 15)])
def test_stopped_vehicle_cut_off_at_a_side_or_top_edge_is_not_judged(centre):
    rule = StoppedVehicleRule(StoppedVehicleSettings(edge_margin=0.01))
    assert started(simulate({1: still(*centre)}, [rule], make_scene(), 15)) == []


def test_stopped_vehicle_at_the_bottom_edge_is_still_judged():
    rule = StoppedVehicleRule(StoppedVehicleSettings(edge_margin=0.01))
    assert len(started(simulate({1: still(500, 1055)}, [rule], make_scene(), 15))) == 1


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


def recording_rule(scorer=None, **settings):
    """An accident rule with an injected scorer that keeps every candidate row it scores."""
    rows: list[tuple[float, int, dict, int | None]] = []
    rule = AccidentRule(
        AccidentSettings(**settings),
        scorer=scorer or (lambda m: np.zeros(len(m))),
        recorder=lambda now, track, row, partner: rows.append((now, track.track_id, row, partner)),
    )
    return rule, rows


def crash_paths():
    # Track 1 drives at 3 heights per second into track 2 and both stay where they are.
    contact = 570.0
    path = piecewise((0, moving(100, 500, 120, 0)), ((contact - 100) / 120, still(contact, 500)))
    return {1: path, 2: still(600, 500)}


def test_vehicle_that_stops_after_a_collision_is_scored_with_its_partner():
    rule, rows = recording_rule()
    simulate(crash_paths(), [rule], make_scene(), 12)
    first = [r for r in rows if r[1] == 1]
    assert first, "the stopping vehicle must become a candidate"
    _, _, row, partner = first[0]
    assert partner == 2
    assert row["partner_iou"] > 0.1
    assert row["speed_before"] > 2.0
    assert row["drop_ratio"] > 0.8
    assert all(r[1] != 2 for r in rows)  # track 2 never moved, so it is never a candidate


def test_accident_is_raised_when_the_classifier_score_reaches_the_threshold():
    def scorer(matrix):
        return np.where(matrix[:, FEATURES.index("partner_iou")] > 0.1, 0.9, 0.1)

    rule, _ = recording_rule(scorer, threshold=0.5)
    events = started(simulate(crash_paths(), [rule], make_scene(), 12), "accident")
    assert len(events) == 1
    assert events[0].track_ids == [1, 2]
    assert events[0].details["partner"] == 2
    assert events[0].confidence == pytest.approx(0.9)


def test_score_under_the_threshold_raises_nothing():
    rule, rows = recording_rule(lambda m: np.full(len(m), 0.4), threshold=0.5)
    assert started(simulate(crash_paths(), [rule], make_scene(), 12)) == []
    assert rows


def test_one_high_score_is_not_enough_when_two_steps_are_required():
    calls = iter([0.9, 0.1, 0.9, 0.1, 0.9, 0.1] + [0.1] * 100)

    def alternating(matrix):
        return np.array([next(calls) for _ in range(len(matrix))])

    rule, _ = recording_rule(alternating, threshold=0.5, confirm_steps=2)
    assert started(simulate(crash_paths(), [rule], make_scene(), 12)) == []
    rule, _ = recording_rule(lambda m: np.full(len(m), 0.9), threshold=0.5, confirm_steps=2)
    assert len(started(simulate(crash_paths(), [rule], make_scene(), 12), "accident")) == 1


def test_accident_ends_when_the_vehicle_drives_on():
    path = piecewise(
        (0, moving(100, 500, 120, 0)), (3, still(460, 500)), (6, moving(460, 500, 120, 0, 6))
    )
    rule, _ = recording_rule(lambda m: np.ones(len(m)))
    engine_updates = simulate({1: path}, [rule], make_scene(), 20)
    events = started(engine_updates, "accident")
    assert len(events) == 1
    ended = [u.event for u in engine_updates if u.phase == "ended"]
    assert ended and ended[0].end_ts < 8.0


def test_moving_and_never_moving_vehicles_are_not_candidates():
    paths = {1: moving(100, 500, 80, 0), 2: moving(100, 600, 80, 0), 3: still(900, 300)}
    rule, rows = recording_rule()
    simulate(paths, [rule], make_scene(), 10)
    assert rows == []


def test_braking_into_a_queue_is_described_as_not_heading_it():
    path = piecewise((0, moving(100, 500, 120, 0)), (3, still(460, 500)))
    queue = {2: still(540, 500), 3: still(620, 500)}
    rule, rows = recording_rule()
    simulate({1: path, **queue}, [rule], make_scene(), 8)
    row = next(r[2] for r in rows if r[1] == 1)
    assert row["queue_head"] == 0.0
    assert row["slow_neighbour_share"] == 1.0


def test_vehicle_stopping_alone_heads_no_queue():
    path = piecewise((0, moving(100, 500, 120, 0)), (3, still(460, 500)))
    rule, rows = recording_rule()
    simulate({1: path}, [rule], make_scene(), 8)
    row = next(r[2] for r in rows if r[1] == 1)
    assert row["queue_head"] == 1.0
    assert row["neighbours"] == 0.0
    assert row["partner_iou"] == 0.0


def test_small_distant_vehicles_are_not_scored():
    path = piecewise((0, moving(100, 500, 120, 0)), (3, still(460, 500)))
    # 108 px in the 1080 px test frame, taller than the 40 px boxes.
    rule, rows = recording_rule(min_box_height=0.1)
    simulate({1: path}, [rule], make_scene(), 8)
    assert rows == []


def test_without_a_model_file_the_rule_raises_nothing(tmp_path):
    rule = AccidentRule(AccidentSettings(model_path=str(tmp_path / "missing.joblib")))
    assert rule.scorer is None
    assert started(simulate(crash_paths(), [rule], make_scene(), 12)) == []


def test_saved_model_is_loaded_and_checked(tmp_path):
    import joblib
    from sklearn.ensemble import HistGradientBoostingClassifier

    rng = np.random.default_rng(0)
    x = rng.random((200, len(FEATURES)))
    y = (x[:, 0] > 0.5).astype(int)
    model = HistGradientBoostingClassifier(max_iter=10, random_state=0).fit(x, y)
    path = tmp_path / "model.joblib"
    joblib.dump({"model": model, "features": FEATURES}, path)
    scorer = load_scorer(path)
    assert scorer is not None
    assert scorer(x[:5]).shape == (5,)
    joblib.dump({"model": model, "features": FEATURES[:-1]}, path)
    with pytest.raises(ValueError):
        load_scorer(path)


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
    engine = EventEngine(make_scene(), [rule])
    for i in range(20 * 25 + 1):
        engine.update(i / 25, [])
    engine.close()
    # Two events; the repeat is about the same subject a few seconds later, so it is
    # attached to the first one's incident rather than alerted again.
    assert len(engine.finished) == 2
    assert [e.alerted for e in engine.finished] == [True, False]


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


# Queue head, learned stopping zones and incident grouping


def arrive_and_stop(x_stop: float, t_stop: float, y: float = 500.0, speed: float = 80.0):
    """Drive east and stop at ``x_stop`` at ``t_stop``."""
    return piecewise((0, moving(x_stop - speed * t_stop, y, speed, 0)), (t_stop, still(x_stop, y)))


def test_front_vehicle_of_a_queue_that_built_up_behind_it_is_raised_with_its_queue():
    paths = {1: arrive_and_stop(800, 2), 2: arrive_and_stop(700, 6), 3: arrive_and_stop(600, 8)}
    events = started(simulate(paths, [StoppedVehicleRule()], make_scene(), 25))
    assert len(events) == 1
    assert events[0].track_ids == [1, 2, 3]
    assert events[0].details["queue"] == 2


def test_queue_that_stopped_together_raises_nothing():
    paths = {
        1: arrive_and_stop(800, 2.0),
        2: arrive_and_stop(700, 2.3),
        3: arrive_and_stop(600, 2.6),
    }
    assert started(simulate(paths, [StoppedVehicleRule()], make_scene(), 25)) == []


def stop_and_go(x: float, arrive: float, leave: float, y: float = 500.0):
    return piecewise(
        (0, moving(x - 80 * arrive, y, 80, 0)),
        (arrive, still(x, y)),
        (leave, moving(x, y, 80, 0, leave)),
    )


def test_place_where_vehicles_stop_and_leave_is_learned_as_normal_stopping():
    paths = {
        1: stop_and_go(800, 4, 9),
        2: stop_and_go(800, 14, 19),
        3: piecewise(
            (22, arrive_and_stop(800, 26)),
        ),
    }
    updates = simulate(paths, [StoppedVehicleRule()], make_scene(), 45)
    assert started(updates) == []


def test_same_stop_without_history_is_raised():
    paths = {
        3: piecewise(
            (22, arrive_and_stop(800, 26)),
        )
    }
    assert len(started(simulate(paths, [StoppedVehicleRule()], make_scene(), 45))) == 1


def test_two_vehicles_stopped_together_are_one_incident_with_one_alert():
    rule = StoppedVehicleRule()
    scene = make_scene()
    store = TrackStore()
    engine = EventEngine(scene, [rule])
    updates = []
    for i in range(int(20 * FPS) + 1):
        t = i / FPS
        boxes = [
            TrackedBox(1, box_at((800, 500)), 0.9, 0),
            TrackedBox(2, box_at((800, 560)), 0.9, 0),
        ]
        updates.extend(engine.update(t, store.update(t, boxes)))
    updates.extend(engine.close())
    assert len(started(updates)) == 1
    assert len(engine.finished) == 2
    assert len({e.incident_id for e in engine.finished}) == 1


# Wrong-way filters


def u_turn(rate_deg: float = 45.0, speed: float = 80.0, centre=(900.0, 500.0)):
    """Drive round a circle, heading north at t = 0 and turning at ``rate_deg`` per second."""
    omega = np.radians(rate_deg)
    radius = speed / omega

    def path(t):
        phi = omega * t
        return (centre[0] + radius * np.cos(phi), centre[1] + radius * np.sin(phi))

    return path


def test_steady_turn_through_the_lane_is_raised_without_the_turn_filter():
    scene = make_scene(lanes=[lane_east()])
    assert len(started(simulate({1: u_turn()}, [WrongWayRule()], scene, 4))) == 1


def test_steady_turn_through_the_lane_is_not_wrong_way_with_the_turn_filter():
    scene = make_scene(lanes=[lane_east()])
    rule = WrongWayRule(WrongWaySettings(turn_deg=30.0))
    assert started(simulate({1: u_turn()}, [rule], scene, 4)) == []


def test_turn_filter_keeps_a_straight_wrong_way_driver():
    scene = make_scene(lanes=[lane_east()])
    rule = WrongWayRule(WrongWaySettings(turn_deg=30.0))
    assert len(started(simulate({1: moving(1500, 500, -80, 0)}, [rule], scene, 5))) == 1


def test_small_boxes_are_ignored_by_wrong_way():
    scene = make_scene(lanes=[lane_east()])
    rule = WrongWayRule(WrongWaySettings(min_box_height=0.02))
    path = {1: moving(1500, 500, -20, 0)}
    assert started(simulate(path, [rule], scene, 5, heights={1: 10.0})) == []


def test_wrong_way_waits_for_enough_lane_cells():
    scene = make_scene(lanes=[lane_east()])
    rule = WrongWayRule(WrongWaySettings(min_lane_cells=2))
    assert started(simulate({1: moving(1500, 500, -80, 0)}, [rule], scene, 5)) == []

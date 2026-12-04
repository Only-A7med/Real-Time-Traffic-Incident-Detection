import numpy as np
import pytest

from incident_detection.tracking.store import TrackStore
from incident_detection.tracking.tracker import TrackedBox
from tests.synthetic import box_at, moving, still, track_from


def test_constant_velocity_gives_speed_in_heights_per_second():
    track = track_from(moving(100, 500, vx=80, vy=0), duration=3, height=40)
    assert track.norm_speed(1.0) == pytest.approx(2.0, rel=1e-6)
    np.testing.assert_allclose(track.velocity(1.0), [80, 0], atol=1e-6)
    np.testing.assert_allclose(track.heading(1.0), [1, 0], atol=1e-9)


def test_speed_does_not_depend_on_distance_from_camera():
    near = track_from(moving(100, 900, vx=160, vy=0), duration=2, height=80)
    far = track_from(moving(100, 100, vx=20, vy=0), duration=2, height=10)
    assert near.norm_speed() == pytest.approx(far.norm_speed())


def test_standing_track_has_no_heading_and_no_displacement():
    track = track_from(still(300, 300), duration=5)
    assert track.norm_speed() == 0
    assert track.heading() is None
    assert track.displacement(5) == 0


def test_velocity_fit_tolerates_one_jittery_box():
    track = track_from(still(300, 300), duration=2)
    t, box = track.history[-1]
    track.history[-1] = (t, (box[0] + 20, box[1], box[2] + 20, box[3]))
    # One 20 px jump among 26 samples moves the fitted slope far less than the
    # first-to-last difference would (20 px per second).
    assert np.linalg.norm(track.velocity(1.0)) < 6


def test_window_with_explicit_end_looks_back_in_time():
    path = lambda t: (100 + 100 * t, 500) if t < 2 else (300, 500)  # noqa: E731
    track = track_from(path, duration=4)
    assert track.norm_speed(1.0, end=1.5) == pytest.approx(100 / 40, rel=1e-6)
    assert track.norm_speed(1.0) == pytest.approx(0, abs=1e-9)


def test_store_drops_tracks_lost_for_too_long():
    store = TrackStore(max_lost_s=1.0)
    store.update(0.0, [TrackedBox(1, box_at((10, 10)), 0.9, 0)])
    store.update(0.5, [TrackedBox(2, box_at((50, 50)), 0.9, 0)])
    assert set(store.tracks) == {1, 2}
    store.update(1.6, [TrackedBox(2, box_at((50, 50)), 0.9, 0)])
    assert set(store.tracks) == {2}


def test_class_is_the_majority_over_the_track():
    store = TrackStore()
    for i, cls in enumerate([0, 0, 3, 0, 3]):
        store.update(i / 25, [TrackedBox(1, box_at((10, 10)), 0.9, cls)])
    assert store.tracks[1].class_id == 0

import numpy as np
import pytest

from incident_detection.monitoring.drift import DriftMonitor, Reference, frame_features, psi
from incident_detection.monitoring.queue import LabellingQueue


def reference(rng):
    return Reference.from_samples(
        {
            "confidence": rng.beta(5, 2, 5000),
            "detections_per_frame": rng.poisson(12, 2000).astype(float),
            "box_height": rng.uniform(0.02, 0.3, 5000),
        }
    )


def test_psi_is_zero_for_identical_distributions():
    p = np.array([0.2, 0.3, 0.5])
    assert psi(p, p) == pytest.approx(0.0)
    assert psi(p, np.array([0.5, 0.3, 0.2])) > 0.25


def test_reference_round_trip(tmp_path):
    ref = reference(np.random.default_rng(0))
    ref.save(tmp_path / "ref.json")
    loaded = Reference.load(tmp_path / "ref.json")
    for feature in ref.edges:
        np.testing.assert_allclose(loaded.edges[feature], ref.edges[feature])
        assert loaded.proportions[feature].sum() == pytest.approx(1.0)


def test_monitor_flags_a_shift_but_not_the_same_distribution():
    rng = np.random.default_rng(1)
    ref = reference(rng)

    def frames(confidence_a, count):
        for _ in range(400):
            n = rng.poisson(count)
            dets = np.zeros((n, 6))
            dets[:, 4] = rng.beta(confidence_a, 2, n)
            heights = rng.uniform(0.02, 0.3, n) * 540
            dets[:, 3] = heights
            yield frame_features(dets, 540)

    same = DriftMonitor(ref, window_frames=400, min_frames=100)
    for features in frames(5, 12):
        same.add(features)
    assert max(same.scores().values()) < 0.1
    assert not same.drifting

    # Night or rain: fewer, less confident detections.
    shifted = DriftMonitor(ref, window_frames=400, min_frames=100)
    for features in frames(2, 4):
        shifted.add(features)
    scores = shifted.scores()
    assert scores["confidence"] > 0.25
    assert shifted.drifting


def test_a_busy_camera_is_compared_with_its_own_baseline():
    rng = np.random.default_rng(3)
    ref = reference(rng)  # pooled reference: about 12 vehicles per frame

    def busy(frames, count):
        for _ in range(frames):
            n = rng.poisson(count)
            dets = np.zeros((n, 6))
            dets[:, 4] = rng.beta(5, 2, n)
            dets[:, 3] = rng.uniform(0.02, 0.3, n) * 540
            yield frame_features(dets, 540)

    # A road that always carries about 30 vehicles drifts against the pooled reference...
    pooled = DriftMonitor(ref, window_frames=300, min_frames=100)
    for features in busy(300, 30):
        pooled.add(features)
    pooled.scores()
    assert pooled.drifting
    # ...but not against its own first frames.
    own = DriftMonitor(ref, window_frames=300, min_frames=100, baseline_frames=300)
    for features in busy(600, 30):
        own.add(features)
    scores = own.scores()
    assert set(scores) == {"confidence", "detections_per_frame", "box_height"}
    assert not own.drifting
    # Half the vehicles disappearing (a blocked or moved camera) is a shift.
    for features in busy(300, 15):
        own.add(features)
    assert own.scores()["detections_per_frame"] > 0.25
    assert own.drifting


def test_monitor_waits_for_enough_frames():
    monitor = DriftMonitor(reference(np.random.default_rng(2)), min_frames=50)
    monitor.add(frame_features(np.zeros((0, 6)), 540))
    assert monitor.scores() == {}


def test_queue_keeps_uncertain_frames_and_respects_the_rate(tmp_path):
    queue = LabellingQueue(tmp_path, max_frames=10, min_interval_s=60)
    image = np.zeros((20, 30, 3), dtype=np.uint8)
    confident = np.array([[1, 1, 5, 5, 0.9, 0]], dtype=float)
    uncertain = np.array([[1, 1, 5, 5, 0.4, 3]], dtype=float)
    assert queue.offer("cam", 1.0, image, confident, "v1") is None
    path = queue.offer("cam", 2.0, image, uncertain, "v1")
    assert path is not None and path.is_file()
    assert path.with_suffix(".json").is_file()
    assert queue.offer("cam", 3.0, image, uncertain, "v1") is None  # too soon
    assert queue.offer("other", 3.0, image, uncertain, "v1") is not None
    assert queue.size() == 2

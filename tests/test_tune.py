import pytest

from incident_detection.evaluation.tune import DEFAULTS, GRIDS, changes, f1


def test_every_grid_parameter_exists_and_includes_its_default():
    for rule, grid in GRIDS.items():
        for name, values in grid.items():
            assert name in DEFAULTS[rule]
            assert DEFAULTS[rule][name] in values


def test_f1_and_changes():
    assert f1({"precision": 0.5, "recall": 1.0}) == pytest.approx(2 / 3)
    assert f1({"precision": None, "recall": 0.5}) == 0.0
    assert changes("congestion", {"max_mean_speed": 0.3, "debounce_s": 15.0}) == 0
    assert changes("congestion", {"max_mean_speed": 0.4, "debounce_s": 15.0}) == 1

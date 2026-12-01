from incident_detection import __version__


def test_version_is_a_three_part_string() -> None:
    parts = __version__.split(".")
    assert len(parts) == 3
    assert all(part.isdigit() for part in parts)

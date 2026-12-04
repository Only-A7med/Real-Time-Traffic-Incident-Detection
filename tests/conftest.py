import pytest


@pytest.fixture(autouse=True)
def empty_data_root(tmp_path_factory, monkeypatch):
    """Tests never read the real data root: a trained accident model there would change
    what the rules raise. Tests that need files under it set their own."""
    monkeypatch.setenv("TID_DATA_ROOT", str(tmp_path_factory.mktemp("data_root")))

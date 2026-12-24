"""Not part of the copy: lets a subprocess of the copied tests find the package, which is not installed here."""
import pytest

from fake_robot import PYTHON_DIR


@pytest.fixture(autouse=True)
def package_path(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(PYTHON_DIR))

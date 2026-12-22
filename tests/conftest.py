import pytest

from fake_robot import Session


@pytest.fixture
def session(monkeypatch):
    sessions = []

    def start(**options):
        sessions.append(Session(monkeypatch, **options))
        return sessions[-1]

    yield start
    for running in sessions:
        running.close()

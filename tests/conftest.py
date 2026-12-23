import hashlib
import os
import urllib.request
from pathlib import Path

import pytest

from fake_robot import Session

# Meta's WebXR emulator, MIT licence. Pinned: it runs with the test's rights.
IWER_URL = "https://unpkg.com/iwer@2.9.2/build/iwer.min.js"
IWER_SHA256 = "954dbf377dd0dd192392cc891e6431b481c637c00cc0f12b7620ad07bfb6e844"
SWIFTSHADER = ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"]


@pytest.fixture
def session(monkeypatch):
    sessions = []

    def start(**options):
        sessions.append(Session(monkeypatch, **options))
        return sessions[-1]

    yield start
    for running in sessions:
        running.close()


@pytest.fixture(scope="session")
def iwer(tmp_path_factory):
    if "IWER_JS" in os.environ:
        script = Path(os.environ["IWER_JS"])
    else:
        script = tmp_path_factory.mktemp("iwer") / "iwer.min.js"
        try:
            with urllib.request.urlopen(IWER_URL, timeout=30) as response:
                script.write_bytes(response.read())
        except OSError as error:
            if "CI" in os.environ:
                raise
            pytest.skip(f"no WebXR emulator: {error}")
    assert hashlib.sha256(script.read_bytes()).hexdigest() == IWER_SHA256
    return script


@pytest.fixture(scope="session")
def chromium():
    """One for all tests. Its event loop stays open, so files using it sort after those with asyncio.run()."""
    playwright = pytest.importorskip("playwright.sync_api")
    with playwright.sync_playwright() as driver:
        browser = driver.chromium.launch(args=SWIFTSHADER)
        yield browser
        browser.close()

"""The whole WebXR path: an emulated Quest 3 in Chromium, the page, the bridge, main.py, a fake robot.

Needs `pip install playwright && playwright install chromium`; skipped without it.
"""
import hashlib
import os
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from fake_robot import LEFT_ARM, RIGHT_ARM, FakeRobot
from webxr_client import BridgeProcess, free_port

playwright = pytest.importorskip("playwright.sync_api")

# Meta's WebXR emulator, MIT licence. Pinned: it runs with the test's rights.
IWER_URL = "https://unpkg.com/iwer@2.9.2/build/iwer.min.js"
IWER_SHA256 = "954dbf377dd0dd192392cc891e6431b481c637c00cc0f12b7620ad07bfb6e844"
SWIFTSHADER = ["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"]


def level_ray(yaw):
    """Pointing ray for which main.py's controller frame is level. The emulator places
    devices by their ray, with the grip 45 deg above it and 7 deg to the side."""
    grip = Rotation.from_euler("x", 60, degrees=True)
    return (grip * Rotation.from_euler("xyz", [45, yaw, 0], degrees=True).inv()).as_quat().tolist()


QUEST_3 = """
  window.device = new IWER.XRDevice(IWER.metaQuest3);
  device.installRuntime({ forceInstall: true });  // Chromium's own navigator.xr has no device
  // The emulator marks every controller pose as emulated; let the tests decide.
  window.trackingLost = false;
  Object.defineProperty(IWER.XRPose.prototype, "emulatedPosition", { get: () => window.trackingLost });
  device.position.set(0, 1.6, 0);
  for (const [side, x, rotation] of [["left", -0.2, %s], ["right", 0.2, %s]]) {
    device.controllers[side].position.set(x, 1.0, -0.3);
    device.controllers[side].quaternion.set(...rotation);
  }
""" % tuple(level_ray(yaw) for yaw in (7, -7))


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
    with playwright.sync_playwright() as driver:
        browser = driver.chromium.launch(args=SWIFTSHADER)
        yield browser
        browser.close()


class Headset:
    """The browser and the emulated device in it."""

    def __init__(self, chromium, iwer, url):
        self.context = chromium.new_context(ignore_https_errors=True)
        self.page = self.context.new_page()
        self.requests, self.errors = [], []
        self.page.on("request", lambda request: self.requests.append(request.url))
        self.page.on("pageerror", lambda error: self.errors.append(str(error)))
        self.page.on("console", lambda m: self.errors.append(m.text) if m.type == "error" else None)
        self.page.add_init_script(path=iwer)
        self.page.add_init_script(QUEST_3)
        self.page.goto(url)

    def start_vr(self):
        self.page.click("#start:enabled", timeout=5000)

    def run(self, script, wait=0.4):
        self.page.evaluate("() => {" + script + "}")
        self.page.wait_for_timeout(wait * 1000)

    def press(self, side, button, value=1, wait=0.4):
        self.run(f"device.controllers.{side}.updateButtonValue('{button}', {value})", wait)

    def slide(self, side, x=0.0, y=0.0, z=0.0, frames=20):
        self.page.evaluate("""async ([side, step, frames]) => {
          const position = device.controllers[side].position;
          for (let i = 0; i < frames; i++) {
            position.set(position.x + step[0], position.y + step[1], position.z + step[2]);
            await new Promise((done) => setTimeout(done, 20));
          }
        }""", [side, [x / frames, y / frames, z / frames], frames])
        self.page.wait_for_timeout(300)

    @property
    def panel(self):
        return self.page.inner_text("#message")


@pytest.fixture
def teleoperation(session, chromium, iwer, tmp_path, monkeypatch):
    """main.py --webxr with the operator in VR. The bridge keeps its certificate in tmp_path."""
    monkeypatch.setenv("HOME", str(tmp_path))
    port, robot = free_port(), FakeRobot()
    running = session(robot=robot, webxr=True, webxr_port=port, no_pin=True, base_speed=0.3)
    running.wait(1.0)
    headset = Headset(chromium, iwer, f"https://127.0.0.1:{port}/")
    yield running, headset
    headset.context.close()


def begin(running, headset):
    headset.start_vr()
    headset.page.locator("#message", has_text="Ready").wait_for(timeout=5000)
    headset.press("right", "a-button")
    headset.press("right", "a-button", 0, wait=1.0)
    assert running.robot.sent, (running.failures, headset.errors)


def test_operator_drives_the_robot(teleoperation):
    running, headset = teleoperation
    assert not running.robot.events("connect"), "the robot must not be powered before the operator is there"
    begin(running, headset)
    assert "TELEOPERATION" in headset.panel

    headset.press("right", "squeeze")
    before = running.last
    assert "right arm" in headset.panel
    headset.slide("right", z=-0.1)
    np.testing.assert_allclose(running.moved(RIGHT_ARM, before), [0.1, 0, 0], atol=3e-3)
    np.testing.assert_allclose(running.moved(LEFT_ARM, before), 0, atol=1e-6)
    headset.press("right", "squeeze", 0)

    headset.run("device.controllers.right.updateAxes('thumbstick', 0, -1)", wait=2.0)
    assert running.last.base_linear[0] == pytest.approx(0.3, abs=0.02)
    headset.run("device.controllers.right.updateAxes('thumbstick', 0, 0)", wait=1.5)
    assert abs(running.last.base_linear[0]) < 0.02

    headset.press("right", "b-button", wait=0.3)
    sent = len(running.robot.sent)
    running.wait(0.3)
    assert len(running.robot.sent) == sent and running.robot.events("stream.cancel")
    assert "Ready" in headset.panel
    assert not headset.errors and not running.failures
    assert all(url.startswith(headset.page.url.replace("https", scheme)) for url in headset.requests
               for scheme in ["wss" if url.startswith("wss") else "https"] if not url.startswith("data:"))


@pytest.mark.parametrize("cause", ["headset menu", "browser closed", "tracking lost"])
def test_robot_stops_following(teleoperation, cause):
    running, headset = teleoperation
    begin(running, headset)
    headset.press("right", "squeeze")
    headset.run("device.controllers.right.updateAxes('thumbstick', 0, -1)", wait=1.0)
    assert running.last.base_linear[0] > 0.1
    if cause == "headset menu":
        headset.run("device.updateVisibilityState('hidden')", wait=0.6)
    elif cause == "browser closed":
        headset.context.close()
        running.wait(0.8)
    else:
        headset.run("trackingLost = true", wait=0.6)
        before = running.last
        headset.slide("right", z=-0.1)
        np.testing.assert_allclose(running.moved(RIGHT_ARM, before), 0, atol=1e-6)
        return  # the stick does not need tracking
    np.testing.assert_allclose(running.last.base_linear, 0, atol=1e-6)
    if cause == "headset menu":  # everything still held: nothing may start on its own
        before = running.last
        headset.run("device.updateVisibilityState('visible')")
        headset.slide("right", z=-0.1)
        np.testing.assert_allclose(running.moved(RIGHT_ARM, before), 0, atol=1e-6)
        np.testing.assert_allclose(running.last.base_linear, 0, atol=1e-6)


def test_motor_power_needs_a_long_press(teleoperation):
    running, headset = teleoperation
    begin(running, headset)
    headset.press("left", "x-button", wait=0.6)
    assert "KEEP HOLDING X" in headset.panel
    headset.press("left", "x-button", 0)
    assert not running.robot.events("power_off")
    headset.press("left", "x-button", wait=1.4)
    assert len(running.robot.events("power_off 48v")) == 1


def test_check_mode_accepts_the_emulated_quest_3(chromium, iwer, tmp_path):
    server = BridgeProcess(tmp_path, "--check")
    headset = Headset(chromium, iwer, server.url)
    headset.page.fill("#pin", server.pin)
    headset.page.click("text=Connect")
    headset.start_vr()
    headset.press("right", "squeeze")
    headset.slide("right", z=-0.3)
    headset.press("right", "squeeze", 0, wait=5.5)
    assert "right: arm would move [+30" in headset.panel
    headset.context.close()
    server.stop()
    output = server.process.stdout.read()
    assert "left pose OK" in output and "right pose OK" in output and not headset.errors, output

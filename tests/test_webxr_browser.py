"""The whole WebXR path: an emulated Quest 3 in Chromium, the page, the bridge, main.py, a fake robot.

Needs `pip install playwright && playwright install chromium`; skipped without it.
"""
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from fake_robot import LEFT_ARM, RIGHT_ARM, FakeRobot
from webxr_client import BridgeProcess, RobotSide, free_port
from webxr_packet import BODY_JOINTS

pytest.importorskip("playwright.sync_api")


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


# The emulator has no body tracking. "listed" is false like in Quest browsers that give a body
# without naming it among the session's features.
BODY = """
  window.fakeBody = { tracked: true, requested: [] };
  const joints = %s.map((name, i) => {
    const space = new IWER.XRSpace(device.globalSpace, new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0.123456, 1 + 0.1 * i, -0.2, 1]));
    return [name, Object.assign(space, { jointName: name })];
  });
  const granted = %s, body = new Map(joints);
  const request = navigator.xr.requestSession.bind(navigator.xr);
  navigator.xr.requestSession = (mode, init) => { fakeBody.requested.push([mode, init]); return request(mode, init); };
  Object.defineProperty(IWER.XRFrame.prototype, "body", {
    get: () => granted && fakeBody.requested.at(-1)[1].optionalFeatures?.includes("body-tracking") ? body : null });
  const getPose = IWER.XRFrame.prototype.getPose;
  IWER.XRFrame.prototype.getPose = function (space, base) {
    return space.jointName && !fakeBody.tracked ? null : getPose.call(this, space, base);
  };
"""


class Headset:
    """The browser and the emulated device in it."""

    def __init__(self, chromium, iwer, url, body_granted=True):
        self.context = chromium.new_context(ignore_https_errors=True)
        self.page = self.context.new_page()
        self.requests, self.errors = [], []
        self.page.on("request", lambda request: self.requests.append(request.url))
        self.page.on("pageerror", lambda error: self.errors.append(str(error)))
        self.page.on("console", lambda m: self.errors.append(m.text) if m.type == "error" else None)
        self.page.add_init_script(path=iwer)
        self.page.add_init_script(QUEST_3 + BODY % (json.dumps(BODY_JOINTS), json.dumps(body_granted)))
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
    def requested(self):
        """[mode, options] of every session the page asked for."""
        return self.page.evaluate("fakeBody.requested")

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
    assert headset.requested == [["immersive-ar", {"requiredFeatures": ["local-floor"]}]]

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


STALL = "const end = performance.now() + 600; while (performance.now() < end);"


@pytest.mark.parametrize("interruption, recovery", [
    ("device.updateVisibilityState('hidden')",
     # The emulator lets go of every button here; a real hand does not.
     "device.updateVisibilityState('visible'); device.controllers.right.updateButtonValue('squeeze', 1)"),
    ("trackingLost = true", "trackingLost = false"),
    (STALL, ""),
], ids=["headset menu", "tracking lost", "network stall"])
def test_nothing_moves_again_without_a_new_squeeze(teleoperation, interruption, recovery):
    running, headset = teleoperation
    begin(running, headset)
    headset.press("right", "squeeze")
    assert "right arm" in headset.panel
    headset.run(interruption, wait=0.6)
    headset.run(recovery)
    before = running.last
    headset.slide("right", z=-0.1)
    np.testing.assert_allclose(running.moved(RIGHT_ARM, before), 0, atol=1e-6)
    assert "right arm" not in headset.panel

    headset.press("right", "squeeze", 0)
    headset.press("right", "squeeze")
    headset.slide("right", z=0.1)
    np.testing.assert_allclose(running.moved(RIGHT_ARM, before), [-0.1, 0, 0], atol=3e-3)


@pytest.mark.parametrize("cause", ["headset menu", "browser closed"])
def test_base_stops_when_the_operator_is_gone(teleoperation, cause):
    running, headset = teleoperation
    begin(running, headset)
    headset.run("device.controllers.right.updateAxes('thumbstick', 0, -1)", wait=1.0)
    assert running.last.base_linear[0] > 0.1
    if cause == "headset menu":
        headset.run("device.updateVisibilityState('hidden')", wait=0.6)
    else:
        headset.context.close()
        running.wait(0.8)
    np.testing.assert_allclose(running.last.base_linear, 0, atol=1e-6)


def test_stop_pressed_during_an_outage_survives_the_reconnection(teleoperation):
    running, headset = teleoperation
    network = {"up": True, "sockets": []}

    def relay(page_side):
        server_side = page_side.connect_to_server()
        network["sockets"].append((page_side, server_side))
        page_side.on_message(lambda message: network["up"] and server_side.send(message))
        server_side.on_message(lambda message: network["up"] and page_side.send(message))

    headset.page.route_web_socket("**/ws", relay)
    headset.page.reload()
    begin(running, headset)
    network["up"] = False
    headset.run("", wait=1.2)
    assert "Connecting" in headset.panel or "NO CONNECTION" in headset.panel
    headset.press("right", "b-button")
    headset.press("right", "b-button", 0)
    assert not running.robot.events("stream.cancel")
    for side in network["sockets"][-1]:
        side.close()
    network["up"] = True
    headset.page.locator("#message", has_text="Ready").wait_for(timeout=8000)
    assert running.robot.events("stream.cancel")


def test_motor_power_needs_a_long_press(teleoperation):
    running, headset = teleoperation
    begin(running, headset)
    headset.press("left", "x-button", wait=0.6)
    assert "KEEP HOLDING X" in headset.panel
    headset.press("left", "x-button", 0)
    assert not running.robot.events("power_off")

    # An interrupted hold does not count, and the operator must not believe that it did.
    headset.press("left", "x-button", wait=0.3)
    headset.run(STALL, wait=1.5)
    assert "NOT CUT" in headset.panel and not running.robot.events("power_off")
    headset.press("left", "x-button", 0)

    headset.press("left", "x-button", wait=1.4)
    assert len(running.robot.events("power_off 48v")) == 1 and "REQUESTED" in headset.panel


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


def test_the_operator_reads_why_the_robot_did_not_start(teleoperation, monkeypatch):
    running, headset = teleoperation
    note = "Stretch both arms forward, then press A"

    def refuse(self, *_):
        self.note = note
        return False

    monkeypatch.setattr("main.GripControl.start", refuse)
    headset.start_vr()
    headset.page.locator("#message", has_text="Ready").wait_for(timeout=5000)
    assert note not in headset.panel
    headset.press("right", "a-button")
    assert "Ready" in headset.panel and note in headset.panel
    assert not running.robot.events("ready.start") and not headset.errors


@pytest.fixture
def body_bridge(chromium, iwer, tmp_path):
    """webxr_bridge.py with --body and the operator in VR."""
    running = []

    def start(*options, body_granted=True):
        server = BridgeProcess(tmp_path, "--no_pin", "--body", *options)
        headset = Headset(chromium, iwer, server.url, body_granted)
        running.append((server, headset))
        headset.start_vr()
        headset.page.wait_for_timeout(500)
        return server, headset

    yield start
    for server, headset in running:
        headset.context.close()
        server.stop()


def test_body_is_sent_and_its_loss_is_shown(body_bridge):
    server, headset = body_bridge()
    assert headset.page.locator("#body-controls").is_visible() and headset.page.locator("#grip-controls").is_hidden()
    robot = RobotSide(server.handshake_port)

    def packets():
        """The connection is alive only while the program announces itself."""
        robot.announce(state="teleoperation")
        headset.page.wait_for_timeout(400)  # the page runs only while Playwright does
        robot.socket.setblocking(False)
        received = []
        while True:
            try:
                received.append(json.loads(robot.socket.recv(8192)))
            except BlockingIOError:
                return received

    mode, options = headset.requested[0]
    assert mode == "immersive-ar" and options == {"requiredFeatures": ["local-floor"], "optionalFeatures": ["body-tracking"]}
    body = packets()[-1]["body"]
    assert list(body) == list(BODY_JOINTS)
    np.testing.assert_allclose(body["neck"], [0.1235, 1.2, 0.2, 0, 0, 0, 1], atol=1e-6)
    assert "Body" not in headset.panel

    headset.run("fakeBody.tracked = false", wait=0.5)
    packets()
    assert "body" not in packets()[-1] and "TELEOPERATION" in headset.panel and "Body lost" in headset.panel
    headset.run("fakeBody.tracked = true")
    assert "body" in packets()[-1] and "Body" not in headset.panel
    assert not headset.errors


def test_a_refused_body_does_not_prevent_teleoperation(body_bridge):
    server, headset = body_bridge(body_granted=False)
    robot = RobotSide(server.handshake_port)
    headset.run("", wait=2.0)
    robot.announce(state="teleoperation")
    headset.run("", wait=0.3)
    assert "TELEOPERATION" in headset.panel and "Body not available" in headset.panel
    robot.announce(state="press_a")
    headset.run("", wait=0.3)
    assert headset.panel.splitlines()[0] == "Ready" and headset.panel.count("Body not available") == 1
    assert not headset.errors


def test_the_pc_chooses_the_session_type(body_bridge):
    _, headset = body_bridge("--session", "vr")
    assert headset.requested[0][0] == "immersive-vr"


def test_guided_measurement_in_the_headset(body_bridge, tmp_path):
    log = tmp_path / "log.jsonl"
    _, headset = body_bridge("--check", "--log", str(log))
    assert "1/11 Upright" in headset.panel and "Stand upright" in headset.panel
    headset.press("right", "a-button")
    headset.press("right", "a-button", 0, wait=0.8)
    assert "Go on for" in headset.panel
    headset.run("device.updateVisibilityState('hidden')", wait=0.6)
    headset.run("device.updateVisibilityState('visible')")
    assert "again, interrupted" in headset.panel
    assert not headset.errors

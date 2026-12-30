"""The whole WebXR path: an emulated Quest 3 in Chromium, the page, the bridge, main.py, a fake robot.

Needs `pip install playwright && playwright install chromium`; skipped without it.
"""
import json
from functools import partial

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
  window.trackingLost = false; window.headLost = false;
  Object.defineProperty(IWER.XRPose.prototype, "emulatedPosition", {
    get() { return this instanceof IWER.XRViewerPose ? headLost : trackingLost; } });
  window.pulses = [];  // of the right controller: [strength, ms]
  const actuator = device.controllers.right.inputSource.gamepad.hapticActuators[0];
  actuator.pulse = (strength, milliseconds) => { pulses.push([strength, milliseconds]); return Promise.resolve(true); };
  window.tones = [];  // Hz
  const play = OscillatorNode.prototype.start;
  OscillatorNode.prototype.start = function (at) { tones.push(this.frequency.value); play.call(this, at); };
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
  navigator.xr.requestSession = (mode, init) => { fakeBody.requested.push([mode, init]); return request(mode, init).then((session) => window.vr = session); };
  Object.defineProperty(IWER.XRFrame.prototype, "body", {
    get: () => granted && fakeBody.requested.at(-1)[1].optionalFeatures?.includes("body-tracking") ? body : null });
  const getPose = IWER.XRFrame.prototype.getPose;
  IWER.XRFrame.prototype.getPose = function (space, base) {
    return space.jointName && !fakeBody.tracked ? null : getPose.call(this, space, base);
  };
"""


# Strength and length (ms) of the vibrations in docs/webxr.md, "Headset around the neck".
SIGNALS = {"started": [(0.6, 100), (0.6, 350)], "stopped": [(0.8, 300), (0.8, 400)], "note": [(0.6, 80)] * 3,
           "lost": [(1, 350)] * 3, "back": [(0.4, 80)],
           "baseLost": [(0.8, 350), (0.8, 120), *[(0.6, 80)] * 3],  # begins like the next one, so it comes first
           "baseOff": [(0.8, 350), (0.8, 120)], "baseOn": [(0.8, 120)] * 2}


class Headset:
    """The browser and the emulated device in it."""

    def __init__(self, chromium, iwer, url, body_granted=True, script="", before_opening=lambda page: None):
        self.context = chromium.new_context(ignore_https_errors=True)
        self.page = self.context.new_page()
        before_opening(self.page)
        self.requests, self.errors = [], []
        self.page.on("request", lambda request: self.requests.append(request.url))
        self.page.on("pageerror", lambda error: self.errors.append(str(error)))
        self.page.on("console", lambda m: self.errors.append(m.text) if m.type == "error" else None)
        self.page.add_init_script(path=iwer)
        self.page.add_init_script(QUEST_3 + BODY % (json.dumps(BODY_JOINTS), json.dumps(body_granted)) + script)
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
    def signals(self):
        """What the right controller's vibrations said since the last call."""
        pulses = [tuple(pulse) for pulse in self.page.evaluate("pulses.splice(0)")]
        names = []
        while pulses:
            name = next((n for n, rhythm in SIGNALS.items() if pulses[:len(rhythm)] == rhythm), None)
            assert name, (names, pulses)
            names.append(name)
            del pulses[:len(SIGNALS[name])]
        return names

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
def any_bridge(chromium, iwer, tmp_path):
    """webxr_bridge.py and the operator in VR."""
    running = []

    def start(*options, body_granted=True, neck=False, **page):
        server = BridgeProcess(tmp_path, "--no_pin", *options)
        headset = Headset(chromium, iwer, server.url, body_granted, **page)
        running.append((server, headset))
        if neck:
            headset.page.click("text=Around the neck")
        headset.start_vr()
        headset.page.wait_for_timeout(500)
        return server, headset

    yield start
    for server, headset in running:
        headset.context.close()
        server.stop()


@pytest.fixture
def body_bridge(any_bridge):
    return partial(any_bridge, "--body")


class RobotProgram:
    """Stands in for main.py: the page shows what it announces."""

    def __init__(self, server, headset):
        self.side, self.headset = RobotSide(server.handshake_port), headset

    def run(self, seconds=0.4, **status):
        """Returns the packets of this time. The link is alive only while the program announces itself."""
        received = []
        for _ in range(round(seconds / 0.2)):
            self.side.announce(**{"state": "teleoperation", **status})
            self.headset.page.wait_for_timeout(200)  # the page runs only while Playwright does
            self.side.socket.setblocking(False)
            try:
                while True:
                    received.append(json.loads(self.side.socket.recv(8192)))
            except BlockingIOError:
                pass
        return received


def test_body_is_sent_and_its_loss_is_shown(body_bridge):
    server, headset = body_bridge()
    assert headset.page.locator("#body-controls").is_visible() and headset.page.locator("#grip-controls").is_hidden()
    packets = RobotProgram(server, headset).run

    mode, options = headset.requested[0]
    assert mode == "immersive-ar" and options == {"requiredFeatures": ["local-floor"], "optionalFeatures": ["body-tracking"]}
    packet = packets()[-1]
    body = packet["body"]
    assert "wear" not in packet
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


# The headset around the neck ------------------------------------------------------


def test_the_operator_chooses_how_to_wear_the_headset(body_bridge):
    _, headset = body_bridge()
    page = headset.page
    assert page.is_disabled("#around-neck") and headset.requested[0][1]["optionalFeatures"] == ["body-tracking"]
    assert page.is_hidden("#neck-notes") and page.locator("text=the base follows your steps").is_visible()

    page.reload()
    page.click("text=Around the neck")
    assert page.is_visible("#neck-notes") and page.is_visible("text=the base follows your steps")
    assert page.is_hidden("text=with your chest too") and page.is_visible("text=torso with the headset too")
    headset.start_vr()
    page.wait_for_timeout(300)
    assert headset.requested == [["immersive-ar", {"requiredFeatures": ["local-floor"]}]]
    assert page.is_disabled("#around-neck") and page.is_checked("#around-neck")

    headset.run("vr.end()")
    assert page.is_enabled("#around-neck") and page.is_checked("#on-face"), "it is a new decision every time"
    assert page.is_hidden("#neck-notes") and page.is_visible("text=with your chest too")

    page.click("text=Around the neck")
    page.reload()
    page.locator("#wear").wait_for()
    assert page.is_checked("#on-face"), "every page load begins with the usual way"
    assert not headset.errors


# The Quest browser opens a page in 1280x670 and lets the operator make it smaller.
@pytest.mark.parametrize("width, height", [(1280, 670), (1024, 600), (980, 560)])
def test_start_vr_and_what_must_be_known_before_it_fit_into_a_small_window(body_bridge, width, height):
    _, headset = body_bridge()
    page = headset.page
    page.set_viewport_size({"width": width, "height": height})
    page.reload()
    page.click("text=Around the neck")
    page.locator("#start:enabled").wait_for()
    warning, start = page.locator("#neck-warning").bounding_box(), page.locator("#start").bounding_box()
    assert page.evaluate("scrollY") == 0 and start["y"] + start["height"] <= height
    text = page.inner_text("#neck-warning")
    assert "tape" in text and "press right B before you touch it" in text and "First read the steps below" in text
    assert "no robot" not in text
    assert warning["y"] + warning["height"] <= start["y"] < page.locator("#neck-notes").bounding_box()["y"]


def test_the_panel_says_that_the_headset_moves_the_torso(body_bridge):
    line = "Headset around the neck: it moves the torso"
    server, headset = body_bridge(neck=True)
    robot = RobotProgram(server, headset).run
    for state in ("press_a", "ready_pose", "teleoperation"):
        robot(state=state, note="Stretch both arms")
        assert line in headset.panel and "Stretch both arms" in headset.panel
    headset.run("vr.end()")
    headset.start_vr()
    robot()
    assert "TELEOPERATION" in headset.panel and line not in headset.panel and not headset.errors


def test_a_program_without_the_choice_ends_the_session_around_the_neck(body_bridge, tmp_path):
    server, headset = body_bridge(neck=True)
    server.stop()
    restarted = BridgeProcess(tmp_path, "--no_pin", "--port", str(server.port))  # the last --port counts
    try:
        headset.page.locator("#message", has_text="cannot be used").wait_for(timeout=10000)
        assert headset.page.is_enabled("#start") and headset.page.is_hidden("#wear")
        headset.start_vr()
        robot = RobotProgram(restarted, headset).run
        assert "wear" not in robot()[-1] and "TELEOPERATION" in headset.panel
    finally:
        headset.context.close()
        restarted.stop()


def test_a_program_that_withdraws_the_choice_while_the_browser_asks_ends_the_session(any_bridge, tmp_path):
    asks = """
      const ask = navigator.xr.requestSession.bind(navigator.xr);
      const answer = new Promise((allow) => { window.allow = allow; });
      navigator.xr.requestSession = (...options) => answer.then(() => ask(...options));"""
    server, headset = any_bridge("--body", neck=True, script=asks)
    server.stop()
    restarted = BridgeProcess(tmp_path, "--no_pin", "--port", str(server.port))  # the last --port counts
    try:
        headset.page.locator("#wear").wait_for(state="hidden", timeout=10000)
        headset.run("allow()")
        headset.page.locator("#message", has_text="cannot be used").wait_for(timeout=3000)
        assert headset.page.is_enabled("#start") and not headset.errors[1:], "only the lost connection"
    finally:
        headset.context.close()
        restarted.stop()


def test_without_body_tracking_there_is_no_choice(teleoperation):
    _, headset = teleoperation
    headset.start_vr()
    headset.page.wait_for_timeout(300)
    assert headset.page.is_hidden("#wear") and headset.page.is_hidden("#neck-notes")
    assert headset.page.is_visible("#grip-controls")


def test_around_the_neck_no_body_and_no_guessed_head_is_sent(body_bridge):
    server, headset = body_bridge(neck=True)
    packets = RobotProgram(server, headset).run
    packet = packets()[-1]
    assert packet["wear"] == "neck" and "body" not in packet
    assert packet["head"]["position"] == pytest.approx([0, 1.6, 0])
    assert "Body" not in headset.panel
    headset.run("headLost = true")
    packets()
    assert "head" not in packets()[-1]
    assert not headset.errors


def test_another_origin_of_the_poses_has_another_number(body_bridge):
    server, headset = body_bridge(neck=True)
    packets = RobotProgram(server, headset).run

    def origin():
        packets()  # what is still on its way
        [number] = {packet["origin"] for packet in packets() if "paused" not in packet}
        return number

    first = origin()
    assert first == origin()
    headset.run("device.recenter()")
    second = origin()
    headset.run("vr.end()")
    headset.page.click("text=Around the neck")
    headset.start_vr()
    assert len({first, second, origin()}) == 3
    headset.run("vr.end()")
    headset.start_vr()
    packets()
    assert "origin" not in packets()[-1] and not headset.errors


@pytest.fixture
def around_the_neck(body_bridge):
    """The operator in VR and a robot program that waits for right A."""

    def start(**options):
        server, headset = body_bridge(neck=True, **options)
        robot = RobotProgram(server, headset).run
        robot(2.6, state="press_a")
        assert headset.signals == ["lost", "back"], "there was no robot program when VR started"
        return server, headset, robot

    return start


class ScriptedPC:
    """Stands in for the bridge and main.py, and turns the page's clock itself: on a busy machine the
    page would see a status late or not at all, and tell the operator something else."""

    STATUS_EVERY_MS = 100

    def __init__(self):
        self.page = self.socket = None

    def replace(self, page):
        self.page = page
        page.route_web_socket("**/ws", self._connect)
        page.clock.install(time=0)
        page.clock.pause_at(10_000)

    def _connect(self, socket):
        self.socket = socket
        socket.on_message(self._answer)

    def _answer(self, message):
        if "type" not in json.loads(message):  # the PIN or the token
            self._send(type="welcome", token="", body=True, neck=True)

    def _send(self, **message):
        self.socket.send(json.dumps(message))

    def run(self, seconds, **status):
        for _ in range(round(1000 * seconds / self.STATUS_EVERY_MS)):
            self._send(type="tick", id=0, heard=0, robot={"state": "teleoperation", **status})
            self.page.clock.run_for(self.STATUS_EVERY_MS)


# When a machine lets a browser play sound is its own business.
SOUND_AT_ONCE = 'Object.defineProperty(BaseAudioContext.prototype, "state", { get: () => "running" });'


def test_sound_and_vibration_replace_the_panel_around_the_neck(body_bridge):
    pc = ScriptedPC()
    _, headset = body_bridge(neck=True, script=SOUND_AT_ONCE, before_opening=pc.replace)
    robot = pc.run
    headset.page.clock.run_for(2000)
    robot(0.6, state="press_a")
    assert headset.signals == ["lost", "back"], "there was no robot program when VR started"

    robot(1.6, state="press_a", note="Stretch both arms")
    assert headset.signals == ["note"], "how to begin"
    robot(0.4, state="press_a", note="Keep both arms stretched")
    robot(1.0, state="ready_pose")
    assert headset.signals == [], "a note that the operator already acts on"
    headset.page.evaluate("tones.length = 0")
    robot(1.0)
    assert headset.signals == ["started"] and headset.page.evaluate("tones") == [523, 784]

    headset.press("right", "squeeze", wait=0)
    robot(1.0, right=True)
    headset.press("right", "squeeze", 0, wait=0)
    robot(1.8, note="A squeeze moves the arm")
    assert headset.signals == ["note"]
    headset.press("right", "squeeze", wait=0)
    robot(1.0, right=True)
    headset.press("right", "squeeze", 0, wait=0)
    robot(1.8, note="A squeeze moves the arm")
    assert headset.signals == [], "a reminder is heard once"

    headset.press("right", "squeeze", wait=0)
    robot(1.0, right=True)
    robot(1.4)
    assert headset.signals == ["note"], "the arm has let go although the grip is held"
    for _ in range(2):  # every refused squeeze, also with the same note
        headset.press("right", "squeeze", 0, wait=0)
        robot(0.6)
        headset.press("right", "squeeze", wait=0)
        robot(1.6, note="Not following")
        assert headset.signals == ["note"]
    headset.press("left", "squeeze", wait=0)
    robot(1.2)
    assert headset.signals == [], "a part that is switched off gives no answer"

    robot(2.0, state="press_a", note="Stretch both arms")
    assert headset.signals == ["stopped"], "the note only explains the stop"
    robot(1.6, state="press_a", note="Arm length not measured")
    assert headset.signals == ["note"], "a refused start"
    assert not headset.errors


@pytest.mark.parametrize("loss, recovery", [
    ("headLost = true", "headLost = false"), ("trackingLost = true", "trackingLost = false"),
    ("device.controllers.right.connected = false", "device.controllers.right.connected = true"),
    ("device.updateVisibilityState('visible-blurred')", "device.updateVisibilityState('visible')")])
def test_a_loss_and_its_end_are_signalled_around_the_neck(around_the_neck, loss, recovery):
    _, headset, robot = around_the_neck()
    robot(1.0)
    headset.press("right", "squeeze", wait=0)
    robot(1.0, right=True)
    headset.page.evaluate("tones.length = 0")
    headset.run(loss, wait=0)
    robot(2.0)
    # Only the sound is certain: without its controller nothing vibrates.
    assert headset.page.evaluate("tones.splice(0)") == [330] * 3
    headset.run(recovery, wait=0)
    robot(1.4)
    assert headset.page.evaluate("tones") == [784] and not headset.errors


def test_a_robot_program_that_stands_still_is_a_loss(around_the_neck):
    _, headset, robot = around_the_neck()
    robot(1.0)
    assert headset.signals == ["started"]
    robot(1.6, state="stalled", note="Press B to end the control")
    assert headset.panel.startswith("NO ANSWER") and "Press B" in headset.panel and headset.signals == ["lost"]
    robot(1.0)
    assert headset.signals == ["back"]


def test_a_robot_that_has_stopped_is_not_called_ready(around_the_neck):
    _, headset, robot = around_the_neck()
    robot(1.0)
    assert headset.signals == ["started"]
    robot(1.6, state="press_a", stopped=True, note="Look at the robot")
    assert headset.panel.startswith("Stopped") and "Look at the robot" in headset.panel
    assert "Ready" not in headset.panel and headset.signals == ["stopped"]


def test_a_controller_that_is_not_used_may_lie_on_the_table(around_the_neck):
    _, headset, robot = around_the_neck()
    robot(1.0)
    headset.run("trackingLost = true", wait=0)
    robot(1.0)
    assert headset.signals == ["started"]


def test_the_end_of_the_connection_is_signalled(around_the_neck):
    server, headset, robot = around_the_neck()
    robot(1.0, state="press_a")
    server.process.kill()
    headset.run("", wait=3.0)
    assert headset.signals == ["lost"]


def test_the_terminal_says_what_only_the_page_notices(around_the_neck):
    server, headset, robot = around_the_neck()
    headset.run("headLost = true", wait=0)
    robot(1.0, state="press_a")
    headset.run("headLost = false", wait=0)
    robot(1.0, state="press_a")
    signals = ["lost", "back", *headset.signals]  # around_the_neck() has read the first two
    server.stop()
    said = [line.split("Robot: ")[1].strip() for line in server.process.stdout if "Robot: " in line]
    words = {"lost": "connection or tracking lost", "back": "it is back. Release the grips, then squeeze again"}
    assert set(signals) == set(words)
    # The other lines are the robot's state.
    assert [line for line in said if line in words.values()] == [words[signal] for signal in signals]


def test_every_change_of_the_base_is_heard(around_the_neck):
    server, headset, robot = around_the_neck()
    robot(1.0, base=False, base_losses=2)
    assert headset.signals == ["started"], "losses before this session are no news"
    for _ in range(2):  # not only the first time, and without a second signal for the note
        robot(1.8, base=True, base_losses=2, note="The base follows your steps")
        assert headset.signals == ["baseOn"]
        robot(1.8, base=False, base_losses=2)
        assert headset.signals == ["baseOff"]
    for losses in (3, 4):  # refused, without having followed
        robot(2.6, base=False, base_losses=losses, note="The base has stopped following you")
        assert headset.signals == ["baseLost"]
    robot(1.4, base=True, base_losses=4)
    assert headset.signals == ["baseOn"]
    headset.run("headLost = true", wait=0)
    robot(1.0, base=True, base_losses=4)
    robot(1.4, base=False, base_losses=5)
    assert headset.signals == ["lost"]
    headset.run("headLost = false", wait=0)
    robot(3.0, base=False, base_losses=5)
    assert headset.signals == ["back", "baseLost"]
    assert not headset.errors


def test_a_session_does_not_begin_with_the_signals_of_the_last_one(around_the_neck):
    _, headset, robot = around_the_neck()
    robot(1.2)
    headset.run("vr.end()", wait=1.0)
    headset.page.evaluate("pulses.length = 0")
    headset.start_vr()  # now on the face, where these signals have no meaning
    robot(1.2)
    assert headset.page.evaluate("pulses") == [] and not headset.errors


def test_signals_need_no_sound(around_the_neck):
    _, headset, robot = around_the_neck(script="delete window.AudioContext;")
    robot(1.2)
    assert headset.signals == ["started"] and headset.page.evaluate("tones") == [] and not headset.errors


def test_on_the_face_the_panel_is_enough(body_bridge):
    server, headset = body_bridge()
    robot = RobotProgram(server, headset).run
    robot(1.2, state="press_a", note="Stretch both arms")
    robot(1.0)
    assert headset.page.evaluate("tones") == []
    assert set(headset.signals) <= {"back"}, "only the connection makes itself felt, as without the choice"


def test_check_mode_measures_a_headset_around_the_neck(any_bridge):
    server, headset = any_bridge("--check", neck=True)
    assert headset.page.is_hidden("#grip-controls") and headset.page.is_hidden("#body-controls")
    assert headset.page.is_hidden("#neck-notes") and headset.page.is_hidden("text=the robot also moves")
    assert "tape" in headset.page.inner_text("#neck-warning") and headset.page.is_visible("text=There is no robot")
    headset.press("right", "squeeze", wait=1.0)
    assert "HEADSET CHECK" in headset.panel and "Hold both grips" in headset.panel
    headset.run("device.updateVisibilityState('hidden')", wait=0.5)
    server.stop()
    output = server.process.stdout.read()
    paused, _, result = output.partition("input paused: headset menu or taken off")
    assert result.startswith("\naround the neck: visible for 1 s") or "visible for 2 s" in result, output
    assert "right hand tracked 100.0 %" in result and "left grip not held" in result, output
    assert not headset.errors

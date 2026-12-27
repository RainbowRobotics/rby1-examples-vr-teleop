"""webxr_bridge.py as a process: login, link supervision and shutdown."""
import asyncio
import json
import re
import socket
import stat
import subprocess
import sys

import aiohttp
import pytest

from fake_robot import PYTHON_DIR
from test_webxr_packet import GRIP, PRIMARY, SECONDARY, body_rows, hand
from webxr_bridge import parse_args
from webxr_certificate import ensure_pin
from webxr_client import BridgeProcess, RobotSide, ScriptedPage


@pytest.fixture
def bridge(tmp_path):
    running = []

    def start(*options):
        running.append(BridgeProcess(tmp_path, *options))
        return running[-1]

    yield start
    for process in running:
        process.stop()


def with_http(scenario):
    async def run():
        async with aiohttp.ClientSession() as http:
            return await scenario(http)

    return asyncio.run(run())


async def stream(page, hands, seconds=0.4, age=0.0, **extra):
    for _ in range(int(seconds * 50)):
        await page.frame(hands, age, **extra)
        await asyncio.sleep(0.02)


def test_page_is_self_contained_and_not_cached(bridge):
    server = bridge()

    async def scenario(http):
        async with http.get(server.url, ssl=False) as response:
            assert response.status == 200 and response.headers["Cache-Control"] == "no-store"
            assert "default-src 'none'" in response.headers["Content-Security-Policy"]
            return await response.text()

    page = with_http(scenario)
    assert "http://" not in page and "https://" not in page


def test_login(bridge):
    server = bridge()
    wrong = "000000" if server.pin != "000000" else "111111"

    async def scenario(http):
        assert (await ScriptedPage(http, server.url).connect())["reason"] == "pin"
        assert (await ScriptedPage(http, server.url).connect(token="made up"))["reason"] == "pin"
        page = ScriptedPage(http, server.url)
        welcome = await page.connect(pin=server.pin)
        assert welcome["type"] == "welcome"
        assert (await ScriptedPage(http, server.url).connect(pin=server.pin))["reason"] == "busy"
        # The same page after a Wi-Fi drop, before the old connection has timed out.
        assert (await ScriptedPage(http, server.url).connect(token=welcome["token"]))["type"] == "welcome"
        for _ in range(5):
            assert (await ScriptedPage(http, server.url).connect(pin=wrong))["reason"] == "pin"
        assert (await ScriptedPage(http, server.url).connect(pin=server.pin))["reason"] == "locked"
        with pytest.raises(aiohttp.WSServerHandshakeError):
            await ScriptedPage(http, server.url).connect(origin="https://example.com", pin=server.pin)

    with_http(scenario)


def test_operator_input_reaches_the_robot_and_its_state_the_page(bridge):
    server = bridge("--no_pin")
    robot = RobotSide(server.handshake_port)

    async def scenario(http):
        page = ScriptedPage(http, server.url)
        await page.connect()
        robot.announce(state="press_a")
        await stream(page, {"right": hand(pressed=(PRIMARY,))})
        assert page.robot == {"state": "press_a"}
        task = asyncio.create_task(stream(page, {"right": hand(pressed=(GRIP,))}))
        received = await asyncio.to_thread(robot.packets, 0.3)
        await task
        live = [p for p in received if not p.get("paused")]
        assert len(live) > 5 and live[-1]["hands"]["right"]["buttons"]["grip"] == 1

    with_http(scenario)


@pytest.mark.parametrize("failure", ["silent", "closed", "paused", "late frames"])
def test_robot_is_told_when_the_operator_is_gone(bridge, failure):
    server = bridge("--no_pin")
    robot = RobotSide(server.handshake_port)

    async def scenario(http):
        page = ScriptedPage(http, server.url)
        await page.connect()
        robot.announce(state="teleoperation")
        await stream(page, {"right": hand(pressed=(GRIP,))})
        task = None
        if failure == "closed":
            await page.socket.close()
        elif failure == "paused":
            await page.socket.send_json({"type": "paused", "reason": "headset off"})
        elif failure == "late frames":
            task = asyncio.create_task(stream(page, {"right": hand(pressed=(GRIP, SECONDARY))}, 0.8, age=0.5))
        await asyncio.sleep(0.3)
        received = await asyncio.to_thread(robot.packets, 0.3)
        if task:
            await task
        return received

    received = with_http(scenario)
    assert len(received) >= 3 and all(p["paused"] for p in received)
    if failure == "late frames":  # an old pose must not move the robot, an old stop must stop it
        assert any(p["hands"].get("right", {}).get("buttons", {}).get("secondaryButton") for p in received)


@pytest.mark.parametrize("junk", ["", "[]", "null", '{"type": "frame"}', '{"type": "frame", "time": 1, "tick": [0], "hands": []}',
                                  '{"type": "frame", "time": "x", "tick": null, "hands": {}}', "[" * 5000])
def test_malformed_messages_are_ignored(bridge, junk):
    server = bridge("--no_pin")
    robot = RobotSide(server.handshake_port)

    async def scenario(http):
        page = ScriptedPage(http, server.url)
        await page.connect()
        robot.announce()
        await page.socket.send_str(junk)
        await stream(page, {"right": hand()})
        assert page.tick is not None and not page.socket.closed

    with_http(scenario)


@pytest.mark.parametrize("options", [(), ("--body",)])
def test_a_malformed_pose_does_not_hold_back_the_buttons(bridge, options):
    server = bridge("--no_pin", *options)
    robot = RobotSide(server.handshake_port)

    async def scenario(http):
        page = ScriptedPage(http, server.url)
        await page.connect()
        robot.announce(state="teleoperation")
        await stream(page, {"right": hand()})
        task = asyncio.create_task(stream(page, {"right": {**hand(pressed=(SECONDARY,)), "grip": [None] * 7}}))
        received = await asyncio.to_thread(robot.packets, 0.3)
        await task
        return received[-1]

    packet = with_http(scenario)
    right = packet["hands"]["right"]
    assert not packet.get("paused") and right["buttons"]["secondaryButton"] and right["position"] is None


@pytest.mark.parametrize("options", [(), ("--body",)])
def test_a_right_b_in_a_frame_that_cannot_be_read_counts_with_body_tracking(bridge, options):
    server = bridge("--no_pin", *options)
    robot = RobotSide(server.handshake_port)

    async def scenario(http):
        page = ScriptedPage(http, server.url)
        await page.connect()
        robot.announce(state="teleoperation")
        await stream(page, {"right": hand()})
        received = asyncio.create_task(asyncio.to_thread(robot.packets, 1.5))
        await asyncio.sleep(0.2)
        await page.frame({"right": {**hand(pressed=(SECONDARY,)), "axes": []}})
        return await received

    stops = [packet for packet in with_http(scenario)
             if packet["hands"].get("right", {}).get("buttons", {}).get("secondaryButton")]
    assert [packet["paused"] for packet in stops] == [True] * bool(options), "the grip mode gets what it always got"


def test_the_bridge_tells_of_a_stop_until_the_program_hears_it_also_after_the_page_has_gone(bridge):
    server = bridge("--no_pin")
    robot = RobotSide(server.handshake_port)

    async def scenario(http):
        page = ScriptedPage(http, server.url)
        await page.connect()
        robot.announce(state="teleoperation")
        await stream(page, {"right": hand()})
        before = await asyncio.to_thread(robot.packets, 0.3)
        await stream(page, {"right": hand(pressed=(SECONDARY,))})
        await page.socket.close()
        await page.connect()
        await stream(page, {"right": hand()})
        return before, await asyncio.to_thread(robot.packets, 0.3)

    before, after = with_http(scenario)
    assert before and not any("stops" in packet for packet in before)
    assert after and all(packet["stops"] == 1 for packet in after)


def test_the_check_of_the_headset_survives_a_malformed_pose(bridge):
    server = bridge("--no_pin", "--check")

    async def scenario(http):
        page = ScriptedPage(http, server.url)
        await page.connect()
        for malformed in ({"grip": [None] * 7}, {"grip": "x"}, {"ray": [0.0]}, {"buttons": []}):
            await stream(page, {"right": {**hand(), **malformed}}, 0.1)
        await stream(page, {"right": hand()})
        assert page.robot["state"] == "check", "still connected"

    with_http(scenario)


def test_certificate_is_private_and_reused(bridge, tmp_path):
    bridge().stop()
    key, certificate = tmp_path / ".rby1_webxr/key.pem", tmp_path / ".rby1_webxr/cert.pem"
    assert stat.S_IMODE(key.stat().st_mode) == 0o600
    before = certificate.read_bytes()
    bridge()
    assert certificate.read_bytes() == before


def test_a_kept_pin_is_private_and_the_same_every_time(tmp_path):
    pin = ensure_pin(tmp_path)
    assert re.fullmatch("[0-9]{6}", pin) and ensure_pin(tmp_path) == pin
    assert (tmp_path / "pin").stat().st_mode & 0o777 == 0o600
    (tmp_path / "pin").write_text("12")
    with pytest.raises(SystemExit):
        ensure_pin(tmp_path)


def test_exits_with_its_parent(bridge):
    server = bridge()
    server.process.stdin.close()
    assert server.process.wait(4) == 0


def test_taken_port_is_reported(tmp_path):
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        result = subprocess.run(
            [sys.executable, str(PYTHON_DIR / "webxr_bridge.py"), "--host", "127.0.0.1", "--handshake_port", "0",
             "--port", str(taken.getsockname()[1])], capture_output=True, text=True, timeout=15, env={"HOME": str(tmp_path), "PATH": ""})
    assert result.returncode == 1 and "could not start" in result.stderr and "Traceback" not in result.stderr


def test_check_mode_never_sends_to_a_robot_program(bridge):
    server = bridge("--no_pin", "--check")
    robot = RobotSide(server.handshake_port)

    async def scenario(http):
        page = ScriptedPage(http, server.url)
        await page.connect()
        robot.announce(state="press_a")
        task = asyncio.create_task(stream(page, {"right": hand(pressed=(PRIMARY,))}, 0.8))
        received = await asyncio.to_thread(robot.packets, 0.6)
        await task
        assert page.robot["state"] == "check"
        return received

    assert with_http(scenario) == []


@pytest.mark.parametrize("options, expected", [
    ((), {}), (("--body",), {"body": True, "neck": True}), (("--session", "vr"), {"session": "vr"}),
    (("--check",), {"neck": True, "check": True}), (("--check", "--body", "--log", "/dev/null"), {"body": True})])
def test_the_page_is_told_only_what_was_asked_for(bridge, options, expected):
    server = bridge("--no_pin", *options)

    async def scenario(http):
        welcome = await ScriptedPage(http, server.url).connect()
        assert {k: v for k, v in welcome.items() if k not in ("type", "token")} == expected

    with_http(scenario)


def test_body_reaches_the_robot_program(bridge):
    server = bridge("--no_pin", "--body")
    robot = RobotSide(server.handshake_port)

    async def scenario(http):
        page = ScriptedPage(http, server.url)
        await page.connect()
        robot.announce(state="press_a")
        await stream(page, {"right": hand()})
        task = asyncio.create_task(stream(page, {"right": hand()}, body=body_rows()))
        received = await asyncio.to_thread(robot.packets, 0.3)
        await task
        assert received[-1]["body"]["neck"][:3] == [0.1, 1.2, 0.3]

    with_http(scenario)


def test_a_headset_around_the_neck_has_its_messages_in_the_terminal(bridge):
    server = bridge("--no_pin", "--body")
    robot = RobotSide(server.handshake_port)

    async def scenario(http):
        page = ScriptedPage(http, server.url)
        await page.connect()
        robot.announce(state="press_a", note="not shown")
        await stream(page, {"right": hand()}, wear="head")
        robot.announce(state="press_a", note="Stretch both arms")
        await stream(page, {"right": hand()}, wear="neck")
        robot.announce(state="teleoperation", right=True)
        task = asyncio.create_task(stream(page, {"right": hand()}, 1.2, wear="neck"))
        received = await asyncio.to_thread(robot.packets, 0.3)
        await task
        robot.announce(state="stalled", note="Press B")
        await stream(page, {"right": hand()}, 1.2, wear="neck")
        robot.announce(state="press_a", stopped=True, note="Look at the robot")
        await stream(page, {"right": hand()}, 1.2, wear="neck")
        assert received[-1]["wear"] == "neck"
        for event in ("lost", "started", ["lost"], None):  # only what the state above does not say
            await page.socket.send_json({"type": "signal", "event": event})

    with_http(scenario)
    server.stop()
    lines = [line.split(" - ")[-1].strip() for line in server.process.stdout if "Robot: " in line or "headset" in line]
    assert lines == ["The headset is now around the neck", "Robot: ready, right A starts. Stretch both arms",
                     "Robot: teleoperation", "Robot: no answer from its program. Press B",
                     "Robot: stopped. Look at the robot", "Robot: connection or tracking lost"]


def test_a_neck_session_that_outlived_the_choice_steers_nothing_but_right_b_works(bridge):
    """main.py was started again without --body_tracking, where the head means something else."""
    server = bridge("--no_pin")
    robot = RobotSide(server.handshake_port)

    async def scenario(http):
        page = ScriptedPage(http, server.url)
        await page.connect()
        robot.announce(state="press_a")
        await stream(page, {"right": hand()}, wear="neck")
        task = asyncio.create_task(stream(page, {"right": hand(pressed=(PRIMARY, GRIP))}, wear="neck"))
        steered = await asyncio.to_thread(robot.packets, 0.3)
        await task
        task = asyncio.create_task(stream(page, {"right": hand(pressed=(SECONDARY,))}, wear="neck"))
        stopped = await asyncio.to_thread(robot.packets, 0.3)
        await task
        robot.announce(state="press_a")
        task = asyncio.create_task(stream(page, {"right": hand()}))
        on_the_face = await asyncio.to_thread(robot.packets, 0.3)
        await task
        return steered, stopped, on_the_face

    steered, stopped, on_the_face = with_http(scenario)
    assert steered and all(packet == {"hands": {}, "paused": True} for packet in steered)
    pressed = [packet["hands"]["right"]["buttons"]["secondaryButton"] for packet in stopped if packet["hands"]]
    assert all(packet["paused"] for packet in stopped) and pressed and all(pressed)
    assert "paused" not in on_the_face[-1]


def test_a_headset_around_the_neck_that_falls_silent_gets_its_result(bridge):
    server = bridge("--no_pin", "--check")

    async def scenario(http):
        page = ScriptedPage(http, server.url)
        await page.connect()
        await stream(page, {"right": hand()}, wear="neck")
        await stream(page, {"right": hand()}, wear="neck")
        await asyncio.sleep(0.6)  # asleep: the page runs no more, but its connection stays

    with_http(scenario)
    server.stop()
    lines = server.process.stdout.read().split("\n")
    assert lines[lines.index("input paused: no input") + 1].startswith("around the neck: visible for 1 s"), lines


def test_the_measurement_labels_the_log(bridge, tmp_path):
    log = tmp_path / "log.jsonl"
    server = bridge("--no_pin", "--check", "--body", "--high_fidelity_flag", "off", "--log", str(log))

    async def scenario(http):
        page = ScriptedPage(http, server.url)
        await page.connect()
        await stream(page, {"right": hand()}, body=body_rows())
        assert page.robot["state"] == "check" and "Stand upright" in page.robot["message"]
        await stream(page, {"right": hand(pressed=(PRIMARY,))}, body=body_rows())
        await page.frame({"right": hand()}, body=[1])  # malformed: only the body is missing

    with_http(scenario)
    server.stop()
    header, *frames, aborted = map(json.loads, log.read_text().splitlines())
    assert header["high_fidelity_flag"] == "off" and "aiohttp" in header["user_agent"]
    assert "check" not in frames[0]
    assert frames[-1]["check"] == {"run": 1, "test": "calibration", "repeat": 1, "phase": "run"}
    assert aborted == {"type": "aborted", "check": frames[-1]["check"]}, "the page left during the exercise"


@pytest.mark.parametrize("options", [["--high_fidelity_flag", "on"], ["--check", "--high_fidelity_flag", "on"], ["--session", "xr"]])
def test_options_that_do_not_fit_are_refused(options):
    with pytest.raises(SystemExit):
        parse_args(options)


def test_a_measurement_is_always_recorded():
    assert parse_args(["--check", "--body"]).log.startswith("body_check_")
    assert parse_args(["--check"]).log is None and parse_args(["--body"]).log is None


def test_an_http_address_leads_to_https(bridge):
    server = bridge()

    async def scenario(http):
        async with http.get(server.url.replace("https", "http"), ssl=False) as response:
            assert response.url.scheme == "https" and "RB-Y1" in await response.text()

    with_http(scenario)


def test_idle_and_broken_connections_do_not_block_others(bridge):
    server = bridge()
    idle = [socket.create_connection(("127.0.0.1", server.port)) for _ in range(50)]
    for connection, data in zip(idle, (b"\x16\x03\x01garbage", b"\r\n\r\n", b"GET / HTTP/1.1\r\nHost: a\"b\r\n\r\n")):
        connection.sendall(data)

    async def scenario(http):
        async with http.get(server.url, ssl=False, timeout=aiohttp.ClientTimeout(total=3)) as response:
            assert response.status == 200

    with_http(scenario)
    for connection in idle:
        connection.close()
    with_http(scenario)

"""The browser's axes, signs and timing against what vr_input.py and main.py expect."""
import json
import math
import socket
import time

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from fake_robot import teleop
from vr_input import VRInput
from webxr_check import HeadsetCheck, arm_motion
from webxr_packet import (BODY_JOINTS, GRIP, PRIMARY, SECONDARY, STICK_X, STICK_Y, TRIGGER, FrameClock, PacketConverter,
                          controller_pose, parse_pose)
from webxr_client import free_port

LEVEL = Rotation.from_euler("x", 60, degrees=True)  # grip pose of a controller pointing straight ahead


def grip_pose(position=(0.0, 1.0, -0.3), rotation=LEVEL):
    return [*map(float, position), *map(float, rotation.as_quat())]


def hand(grip=None, tracked=True, pressed=(), values=None, stick=(0.0, 0.0)):
    values = {**{index: 1.0 for index in pressed}, **(values or {})}
    axes = [0.0] * 4
    axes[STICK_X], axes[STICK_Y] = stick
    return {"grip": grip or grip_pose(), "ray": None, "tracked": tracked, "axes": axes,
            "buttons": [[i in pressed, values.get(i, 0.0)] for i in range(7)]}


def frame(time=0.0, head=None, **hands):
    return {"type": "frame", "time": time * 1000, "tick": None, "head": head, "hands": hands}


def robot_pose(packet_pose):
    """The conversion main.py applies to every pose it receives."""
    return teleop.T_conv.T @ teleop.pose_to_se3(packet_pose["position"], packet_pose["rotation"]) @ teleop.T_conv


def test_controller_pose_inverts_the_vendor_grip_offset():
    # Meta's plugins: grip = Unity pose * (60 deg about x, [0, -0.03, 0.04] m).
    position, rotation = controller_pose((np.zeros(3), Rotation.identity()))
    np.testing.assert_allclose(position + rotation.apply([0, -0.03, 0.04]), 0, atol=1e-4)
    np.testing.assert_allclose((rotation * Rotation.from_euler("x", 60, degrees=True)).as_matrix(), np.eye(3), atol=1e-9)


def test_head_arrives_in_robot_axes():
    head = [0.1, 1.6, -0.2, *Rotation.from_euler("y", 30, degrees=True).as_quat()]  # turned left
    pose = robot_pose(PacketConverter().convert(frame(head=head), 0.0)["head"])
    np.testing.assert_allclose(pose[:3, 3], [0.2, -0.1, 1.6], atol=1e-9)
    np.testing.assert_allclose(pose[:3, :3] @ [1, 0, 0], [math.cos(math.pi / 6), 0.5, 0], atol=1e-9)


@pytest.mark.parametrize("webxr, robot", [((0, 0, -0.1), (0.1, 0, 0)), ((-0.1, 0, 0), (0, 0.1, 0)), ((0, 0.1, 0), (0, 0, 0.1))])
def test_level_controller_moves_the_arm_the_same_way(webxr, robot):
    start, end = grip_pose(), grip_pose(np.array([0.0, 1.0, -0.3]) + webxr)
    converter = PacketConverter()
    first, last = (robot_pose(converter.convert(frame(right=hand(p)), 0.0)["hands"]["right"]) for p in (start, end))
    np.testing.assert_allclose((np.linalg.inv(first) @ last)[:3, 3], robot, atol=1e-9)
    # The headset check has its own shorter formula: it must agree with main.py's.
    np.testing.assert_allclose(arm_motion(controller_pose(parse_pose(start)), controller_pose(parse_pose(end))),
                               robot, atol=1e-9)


def test_buttons_and_stick():
    right = hand(pressed=(PRIMARY,), values={TRIGGER: 0.6}, stick=(0.55, -1.0))
    buttons = PacketConverter().convert(frame(right=right), 0.0)["hands"]["right"]["buttons"]
    assert buttons["primaryButton"] and not buttons["secondaryButton"] and buttons["trigger"] == 0.6
    np.testing.assert_allclose(buttons["thumbstickAxis"], [0.5, 1.0])  # pushed forward is positive
    drift = PacketConverter().convert(frame(right=hand(stick=(0.09, -0.09))), 0.0)
    np.testing.assert_allclose(drift["hands"]["right"]["buttons"]["thumbstickAxis"], [0, 0])


def test_tracking_counts_once_it_has_settled():
    converter = PacketConverter()

    def convert(now, tracked):
        return converter.convert(frame(right=hand(pressed=(GRIP,), tracked=tracked)), now)["hands"]["right"]

    states = [convert(now, tracked) for now, tracked in ((0.0, True), (0.2, True), (0.3, False), (0.4, True), (0.6, True))]
    assert [state["tracked"] for state in states] == [False, True, False, False, True]
    assert all(state["buttons"]["grip"] == 1 for state in states), "a faked release would open the release gate"


def test_stop_button_works_without_tracking():
    lost = {**hand(pressed=(SECONDARY,)), "grip": None, "tracked": False}
    packet = PacketConverter().convert(frame(right=lost), 0.0)
    vr = VRInput()
    vr.feed(json.dumps(packet))
    assert vr.read().stop_pressed


def test_power_off_needs_one_uninterrupted_second():
    converter = PacketConverter()

    def power_off(now, pressed=True):
        left = hand(pressed=(PRIMARY,) if pressed else ())
        return converter.convert(frame(left=left), now)["hands"]["left"]["buttons"]["primaryButton"]

    assert not power_off(0.0) and not power_off(5.0), "held since before the connection"
    assert converter.power_off_progress == 0
    power_off(5.1, pressed=False)
    assert not power_off(5.2) and not power_off(6.1)
    assert converter.power_off_progress == pytest.approx(0.9)
    converter.pause()
    assert not power_off(6.3) and not power_off(9.0), "interrupted"
    power_off(9.1, pressed=False)
    assert not power_off(9.2) and power_off(10.3)


@pytest.mark.parametrize("change", [
    {"grip": [0.0, 1.0]}, {"grip": [math.nan] * 7}, {"grip": [0, 0, 0, 0, 0, 0, 0]}, {"buttons": []}, {"axes": [0]},
    {"grip": [None] * 7}])
def test_malformed_hand_is_an_error(change):
    with pytest.raises((ValueError, TypeError, KeyError, IndexError)):
        PacketConverter().convert(frame(right={**hand(), **change}), 0.0)


def test_frame_age_needs_no_common_clock():
    clock, offset, delay = FrameClock(), 1234.5, 0.01
    assert clock.age(frame(time=0), 0.0) == math.inf
    for step in range(20):
        now = step * 0.05
        tick = clock.tick(now)
        arrived = now + delay + (0.08 if step % 3 else 0)  # most ticks are slow
        sent = arrived + 0.002
        age = clock.age({**frame(time=sent - offset), "tick": [tick, (arrived - offset) * 1000]}, sent + delay)
    assert delay <= age <= 3 * delay
    stalled = {**frame(time=sent - offset), "tick": None}
    assert clock.age(stalled, sent + 0.5) > 0.4


def body_rows(position=(0.1, 1.2, -0.3), rotation=LEVEL):
    return {joint: grip_pose(position, rotation) for joint in BODY_JOINTS}


def test_body_arrives_in_robot_axes_and_apart_from_the_published_state():
    turned = Rotation.from_euler("xyz", [20, 30, -10], degrees=True)
    head = grip_pose((0.1, 1.2, -0.3), turned)
    packet = PacketConverter().convert({**frame(head=head), "body": body_rows(rotation=turned)}, 0.0)
    vr = VRInput()
    vr.feed(json.dumps(packet))
    operator = vr.read()
    assert set(operator.body) == set(BODY_JOINTS) and "body" not in operator.state
    for pose in operator.body.values():
        np.testing.assert_allclose(robot_pose(pose), robot_pose(packet["head"]), atol=1e-4)


def test_without_a_body_the_packet_is_as_before():
    plain = PacketConverter().convert(frame(right=hand()), 0.0)
    assert set(plain) == {"timestamp", "hands"}
    assert PacketConverter().convert({**frame(right=hand()), "body": None, "session": "immersive-ar"}, 0.0) == plain


@pytest.mark.parametrize("body", [
    [], "body", 1, {}, {"hips": [0] * 7}, {**body_rows(), "neck": None}, {**body_rows(), "neck": [0.0] * 6},
    {**body_rows(), "neck": [0.0] * 7}, {**body_rows(), "neck": [math.nan] * 7}, {**body_rows(), "neck": ["x"] * 7},
    {**body_rows(), "neck": [10**400] * 7}, {**body_rows(), "neck": {}}])
def test_a_malformed_body_costs_neither_the_frame_nor_its_stop_press(body):
    vr = VRInput()
    packet = PacketConverter().convert({**frame(right=hand(pressed=(SECONDARY,))), "body": body}, 0.0)
    assert "body" not in packet
    # The same from another sender, straight to the robot program.
    vr.feed(json.dumps({**packet, "body": body}))
    operator = vr.read()
    assert operator.stop_pressed and operator.body is None and "right" in operator.state["hands"]


def test_body_and_tracked_hands_end_with_an_interruption():
    vr, converter = VRInput(), PacketConverter()
    assert vr.read().body is None and vr.read().tracked == frozenset()
    lost = {**hand(), "tracked": False}
    for now in (0.0, 0.2):
        packet = converter.convert({**frame(now, right=hand(), left=lost), "body": body_rows()}, now)
        vr.feed(json.dumps(packet))
    operator = vr.read()
    assert operator.tracked == {"right"} and operator.body is not None
    vr.feed(json.dumps({k: v for k, v in packet.items() if k != "body"}))
    assert vr.read().body is None, "a lost body must not live on"
    vr.feed(json.dumps(packet))
    vr.feed(json.dumps({**packet, "paused": True}))
    operator = vr.read()
    assert operator.body is None and operator.tracked == frozenset()


@pytest.mark.parametrize("fault", ["paused", "not tracked"])
def test_a_click_of_the_stick_held_through_a_fault_does_not_count(fault):
    vr = VRInput()

    def clicked(click, **packet):
        buttons = {"thumbstickButton": click}
        hand_packet = {"position": [0, 0, 0], "rotation": [0, 0, 0, 1], "buttons": buttons,
                       "tracked": packet.pop("tracked", True)}
        vr.feed(json.dumps({"hands": {"left": hand_packet}, **packet}))
        return vr.read().state["hands"].get("left", {}).get("buttons", {}).get("thumbstickButton", False)

    assert not clicked(True), "held since before the start"
    assert not clicked(False) and clicked(True)
    assert not clicked(True, **({"paused": True} if fault == "paused" else {"tracked": False}))
    assert not clicked(True)
    assert not clicked(False) and clicked(True)


def test_the_largest_packet_arrives():
    receiver, port = VRInput(), free_port(socket.SOCK_DGRAM)
    receiver.open("127.0.0.1", port, "127.0.0.1", free_port(socket.SOCK_DGRAM))
    head = [-1.23456789012345] * 3 + LEVEL.as_quat().tolist()
    packet = PacketConverter().convert({**frame(head=head, right=hand(pressed=(SECONDARY,)), left=hand()),
                                        "body": body_rows((-1.2345, -1.2345, -1.2345))}, 0.0)
    assert len(json.dumps(packet)) < 4096
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
        sender.sendto(json.dumps({**packet, "padding": "x" * 8000}).encode(), ("127.0.0.1", port))
    deadline = time.monotonic() + 2
    while not receiver.must_stop() or not receiver.is_connected():
        assert time.monotonic() < deadline
        time.sleep(0.005)
    assert receiver.read().stop_pressed
    receiver.close()


def test_check_mode_counts_a_stalled_network_as_a_gap():
    lines = []
    check = HeadsetCheck(lines.append)
    for now in (0.0, 0.1, 1.1, 5.2):
        if now == 1.1:
            check.event("no input")
        check.add(frame(time=now), now, 0.01)
    assert "max 4100" in lines[-1] and "p50 1000" in lines[-1]


def test_check_mode_reports_the_slide_direction():
    lines = []
    check = HeadsetCheck(lines.append)
    for step in range(31):
        grip = grip_pose((0.0, 1.0, -0.3 - step / 100))
        check.add(frame(time=step / 72, right=hand(grip, pressed=(GRIP,))), step / 72, 0.01)
    check.add(frame(time=0.5, right=hand(grip)), 0.5, 0.01)
    assert lines == ["right: arm would move [+30, +0, +0] cm (forward, left, up), 0 deg off straight ahead"]

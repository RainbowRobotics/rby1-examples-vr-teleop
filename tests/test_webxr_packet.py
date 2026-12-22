"""The browser's axes, signs and timing against what vr_input.py and main.py expect."""
import json
import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from fake_robot import teleop
from vr_input import VRInput
from webxr_check import HeadsetCheck, arm_motion
from webxr_packet import (GRIP, PRIMARY, SECONDARY, STICK_X, STICK_Y, TRIGGER, FrameClock, PacketConverter,
                          controller_pose, parse_pose)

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

"""Each test is one way teleoperation can go wrong."""
import copy
import json
import random

import numpy as np
import pytest

from fake_robot import RIGHT_ARM, hand, pose, use_fake_gripper

def test_link_loss_stops_the_base_within_0_3_s(session):
    s = session()
    s.begin()
    s.headset.show(hand(stick=(0, 1)), hand())
    s.wait(1.5)
    s.headset.streaming = False
    s.wait(0.35)
    count = len(s.robot.sent)
    s.wait(0.5)
    assert s.robot.sent[count:]
    for command in s.robot.sent[count:]:
        assert not command.base_linear.any() and command.base_angular == 0


def test_after_link_loss_held_controls_do_nothing_until_released(session):
    s = session()
    s.begin()
    held = hand(grip=1.0, stick=(0, 1), primary=True)
    s.headset.show(hand(grip=1.0, stick=(0, 1)), hand())
    s.wait(0.5)
    s.headset.streaming = False
    s.wait(0.5)
    before = s.last
    held.update(pose(0, 0, 0.2))
    s.headset.show(held, hand())
    s.headset.streaming = True
    s.wait(0.6)
    assert not s.last.base_linear.any()
    np.testing.assert_allclose(s.moved(RIGHT_ARM, before), 0, atol=1e-9)
    assert len(s.robot.events("ready.start")) == 1
    s.headset.show(hand(pose(0, 0, 0.2)), hand())
    s.wait(0.2)
    s.headset.show(hand(pose(0, 0, 0.2), grip=1.0, stick=(0, 1)), hand())
    s.wait(0.5)
    assert s.last.base_linear[0] > 0.1
    np.testing.assert_allclose(s.moved(RIGHT_ARM, before), 0, atol=1e-6)


@pytest.mark.parametrize("data", [b"\xff\xfe", b"{}", b"[]", b"null", b'{"hands": 3}', b'{"hands": {"right": {}}}'])
def test_a_malformed_packet_is_survived(session, data):
    s = session()
    s.begin()
    s.headset.streaming = False
    s.wait(0.05)
    s.headset.send_raw(data)
    s.wait(0.05)
    s.headset.streaming = True
    s.wait(0.2)
    s.headset.show(hand(secondary=True), hand())
    s.wait(0.3)
    assert not s.failures and s.robot.events("stream.cancel")


def test_random_corruption_never_stops_the_receiver(session):
    s = session()
    s.begin()
    rng = random.Random(0)
    good = json.dumps({"timestamp": 1.0, "hands": {"right": hand(), "left": hand()}, "head": pose()})
    junk = [None, "x", [], {}, float("nan"), 1e400, -1, True]

    def corrupt(node):
        key = rng.choice(list(node) if isinstance(node, dict) else range(len(node)))
        if isinstance(node[key], (dict, list)) and node[key] and rng.random() < 0.7:
            corrupt(node[key])
        elif isinstance(node, dict) and rng.random() < 0.4:
            del node[key]
        else:
            node[key] = copy.deepcopy(rng.choice(junk))

    for _ in range(3000):
        packet = json.loads(good)
        corrupt(packet)
        s.headset.send_raw(json.dumps(packet).encode())
    s.wait(0.5)
    assert not s.failures
    for command in s.robot.sent:
        assert all(np.isfinite(T).all() for T in command.targets.values()) and np.isfinite(command.base_linear).all()
    s.headset.show(hand(secondary=True), hand())
    s.wait(0.3)
    assert s.robot.events("stream.cancel")


def test_a_hand_without_a_pose_keeps_its_stop_button(session):
    s = session()
    s.begin()
    blind = hand(secondary=True)
    del blind["position"], blind["rotation"]
    s.headset.show(blind, hand())
    s.wait(0.3)
    assert not s.failures and s.robot.events("stream.cancel")


def test_a_quaternion_sign_flip_does_not_turn_the_hand(session):
    s = session()
    s.begin()
    q = np.array([0.0, 0.6, 0.0, 0.8])
    s.headset.show(hand(pose(rotation=q)), hand())
    s.wait(0.2)
    s.headset.show(hand(pose(rotation=q), grip=1.0), hand())
    s.wait(0.3)
    count = len(s.robot.sent)
    for _ in range(10):
        q = -q
        s.headset.show(hand(pose(rotation=q), grip=1.0), hand())
        s.wait(0.05)
    for command in s.robot.sent[count:]:
        np.testing.assert_allclose(command.targets[RIGHT_ARM], s.robot.sent[count - 1].targets[RIGHT_ARM], atol=1e-6)


def test_holding_a_runs_the_ready_pose_once(session):
    s = session()
    s.headset.show(hand(primary=True), hand())
    s.wait(2.0)
    assert len(s.robot.events("ready.start")) == 1


def test_holding_x_requests_power_off_once_and_survives_an_error(session):
    s = session()
    s.robot.power_off_error = True
    s.headset.show(hand(), hand(primary=True))
    s.wait(0.6)
    s.headset.show(hand(primary=True), hand())
    s.wait(0.8)
    assert len(s.robot.events("power_off")) == 1 and not s.failures
    assert s.robot.events("ready.start")


@pytest.mark.parametrize("gap", [0.02, 0.05])
def test_a_short_release_never_makes_the_arm_jump(session, gap):
    s = session()
    s.begin()
    for _ in range(8):
        s.headset.show(hand(), hand())
        s.wait(0.2)
        s.headset.show(hand(grip=1.0), hand())
        s.wait(0.3 + random.random() * 0.1)
        before = s.last
        s.headset.show(hand(), hand())
        s.wait(gap)
        s.headset.show(hand(pose(0, 0, 0.05), grip=1.0), hand())
        s.wait(0.3)
        np.testing.assert_allclose(s.moved(RIGHT_ARM, before), 0, atol=1e-6)


def test_a_tracking_jump_releases_the_arm(session):
    s = session()
    s.begin()
    s.headset.show(hand(grip=1.0), hand())
    s.wait(0.3)
    before = s.last
    s.headset.show(hand(pose(0, 0, 0.5), grip=1.0), hand())
    s.wait(0.4)
    np.testing.assert_allclose(s.moved(RIGHT_ARM, before), 0, atol=1e-6)


def test_fast_hand_motion_is_followed(session):
    s = session()
    s.begin()
    s.headset.show(hand(grip=1.0), hand())
    s.wait(0.3)
    before = s.last
    for step in range(1, 21):
        s.headset.show(hand(pose(0, 0, 0.025 * step), grip=1.0), hand())
        s.wait(1 / 72)
    s.wait(0.4)
    np.testing.assert_allclose(s.moved(RIGHT_ARM, before), (0.5, 0, 0), atol=1e-3)


def test_losing_one_controller_does_not_open_a_gripper(session, monkeypatch):
    gripper = use_fake_gripper(monkeypatch)
    s = session(no_gripper=False)
    s.headset.show(hand(trigger=1.0), hand(trigger=1.0))
    s.wait(0.4)
    s.headset.show(hand(trigger=1.0), None)
    for _ in range(10):
        s.wait(0.05)
        np.testing.assert_allclose(gripper.closed_fraction(), (1.0, 1.0), atol=1e-6)

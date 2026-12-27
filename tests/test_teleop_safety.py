"""Each test is one way teleoperation can go wrong."""
import copy
import json
import random

import numpy as np
import pytest

from fake_robot import RIGHT_ARM, TORSO, hand, pose, translation, use_fake_gripper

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


def test_the_stop_button_counts_in_a_packet_with_a_malformed_pose(session):
    s = session()
    s.begin()
    s.headset.show(hand(secondary=True), {**hand(), "position": [None] * 3})
    s.wait(0.1)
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


def test_b_cancels_the_ready_pose(session):
    s = session()
    s.robot.ready_s = 1.5
    s.headset.show(hand(primary=True), hand())
    s.wait(0.3)
    s.headset.show(hand(secondary=True), hand())
    s.wait(0.2)
    assert s.robot.events("ready.cancel")
    s.headset.show(hand(), hand())
    s.wait(1.8)
    assert not s.robot.sent


def test_link_loss_cancels_the_ready_pose(session):
    s = session()
    s.robot.ready_s = 1.5
    s.headset.show(hand(primary=True), hand())
    s.wait(0.3)
    s.headset.streaming = False
    s.wait(0.4)
    assert s.robot.events("ready.cancel")
    s.headset.show(hand(), hand())
    s.headset.streaming = True
    s.wait(1.8)
    assert not s.robot.sent


def test_the_torso_starts_from_its_measured_pose_after_a_restart(session):
    s = session()
    head = pose(0, 1.6, 0)
    s.begin(head)
    s.headset.show(hand(grip=1.0), hand(grip=1.0), head)
    s.wait(0.3)
    s.headset.show(hand(grip=1.0), hand(grip=1.0), pose(0, 1.35, 0))
    s.wait(0.4)
    s.headset.show(hand(grip=1.0, secondary=True), hand(grip=1.0), pose(0, 1.35, 0))
    s.wait(0.3)
    count = len(s.robot.sent)
    s.headset.show(hand(primary=True), hand(), pose(0, 1.35, 0))
    s.wait(0.2)
    s.headset.show(hand(grip=1.0), hand(grip=1.0), pose(0, 1.35, 0))
    s.wait(1.0)
    np.testing.assert_allclose(s.robot.sent[count].targets[TORSO], translation(0, 0, 1.1), atol=1e-3)


def test_losing_one_controller_does_not_open_a_gripper(session, monkeypatch):
    gripper = use_fake_gripper(monkeypatch)
    s = session(no_gripper=False)
    s.headset.show(hand(trigger=1.0), hand(trigger=1.0))
    s.wait(0.4)
    s.headset.show(hand(trigger=1.0), None)
    for _ in range(10):
        s.wait(0.05)
        np.testing.assert_allclose(gripper.closed_fraction(), (1.0, 1.0), atol=1e-6)


def test_the_base_command_expires_before_the_arms(session):
    s = session()
    s.begin()
    assert (s.last.base_hold, s.last.body_hold) == (0.5, 1.0)


def test_a_late_control_loop_restarts_the_stream(session):
    s = session()
    s.begin()
    s.robot.send_delay_s = 0.7
    s.wait(0.8)
    s.robot.send_delay_s = 0.0
    s.wait(0.8)
    assert len(s.robot.events("stream.create")) >= 2 and not s.failures


@pytest.mark.parametrize("regrip", [False, True])
def test_hand_motion_during_the_ready_pose_is_not_caught_up(session, regrip):
    s = session()
    s.robot.ready_s = 1.0
    s.begin()
    s.headset.show(hand(grip=1.0, stick=(0, 1), primary=True), hand())
    s.wait(0.25)
    s.headset.show(hand(grip=0.0 if regrip else 1.0), hand())
    s.wait(0.2)
    s.headset.move(hand(pose(0, 0, 0.4), grip=1.0), hand(), seconds=0.3)
    count = len(s.robot.sent)
    s.wait(1.0)
    assert len(s.robot.events("ready.done")) == 2
    for command in s.robot.sent[count:]:
        np.testing.assert_allclose(command.targets[RIGHT_ARM][:3, 3], [0.4, -0.2, 0.9], atol=1e-6)
        assert not command.base_linear.any()


def test_a_does_nothing_while_b_is_held(session):
    s = session()
    s.begin()
    s.headset.show(hand(secondary=True), hand())
    s.wait(0.25)
    s.headset.show(hand(secondary=True, primary=True), hand())
    s.wait(0.4)
    assert len(s.robot.events("ready.start")) == 1 and s.robot.events("stream.cancel")


def test_an_untracked_controller_needs_a_new_squeeze(session):
    s = session()
    s.begin()
    s.headset.show(hand(grip=1.0), hand())
    s.wait(0.3)
    s.headset.show(None, hand())
    s.wait(0.3)
    before = s.last
    s.headset.show(hand(grip=1.0), hand())
    s.wait(0.2)
    s.headset.move(hand(pose(0, 0, 0.1), grip=1.0), hand())
    s.wait(0.3)
    np.testing.assert_allclose(s.moved(RIGHT_ARM, before), 0, atol=1e-9)


def test_the_state_stream_is_closed_when_the_program_ends(session):
    """Otherwise its thread calls Python while the interpreter ends: 'FATAL: exception not rethrown', exit code -6."""
    s = session()
    s.close()
    assert not s.thread.is_alive() and s.robot.state_stopped

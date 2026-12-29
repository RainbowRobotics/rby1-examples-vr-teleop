"""What an operator can rely on. Holds for the Unity app and the WebXR page alike."""
import pickle

import numpy as np
import pytest
import zmq
from scipy.spatial.transform import Rotation

from fake_robot import LEFT_ARM, READY_POSES, RIGHT_ARM, TORSO, hand, pose, translation, use_fake_gripper


def pitched(degrees):
    return Rotation.from_euler("x", degrees, degrees=True).as_quat()


def test_nothing_moves_before_right_a(session):
    s = session()
    s.headset.show(hand(grip=1.0, stick=(0, 1)), hand(grip=1.0))
    s.wait(0.5)
    assert not s.robot.sent and not s.robot.events("ready")


def test_right_a_runs_the_ready_pose_then_streams(session):
    s = session()
    s.begin()
    assert len(s.robot.events("ready.start")) == 1
    assert s.robot.events("stream.create")[0] >= s.robot.events("ready.done")[0]
    for link in (TORSO, RIGHT_ARM, LEFT_ARM):
        np.testing.assert_allclose(s.last.targets[link], READY_POSES[link], atol=1e-9)


@pytest.mark.parametrize("move, expected", [
    ((0, 0, 0.1), (0.1, 0, 0)), ((0.1, 0, 0), (0, -0.1, 0)), ((0, 0.1, 0), (0, 0, 0.1))])
def test_grip_moves_that_arm_only(session, move, expected):
    s = session()
    s.begin()
    before = s.last
    s.headset.show(hand(grip=1.0), hand())
    s.wait(0.3)
    s.headset.move(hand(pose(*move), grip=1.0), hand())
    s.wait(0.5)
    np.testing.assert_allclose(s.moved(RIGHT_ARM, before), expected, atol=1e-4)
    np.testing.assert_allclose(s.moved(LEFT_ARM, before), 0, atol=1e-9)


def test_displacement_is_measured_in_the_controller_frame(session):
    s = session()
    s.begin()
    before = s.last
    tilted = pitched(30)
    s.headset.show(hand(pose(rotation=tilted)), hand())
    s.wait(0.2)
    s.headset.show(hand(pose(rotation=tilted), grip=1.0), hand())
    s.wait(0.3)
    s.headset.move(hand(pose(0, 0, 0.1, tilted), grip=1.0), hand())
    s.wait(0.5)
    np.testing.assert_allclose(s.moved(RIGHT_ARM, before), (0.0866, 0, 0.05), atol=1e-3)


def test_releasing_the_grip_holds_the_last_target(session):
    s = session()
    s.begin()
    before = s.last
    s.headset.show(hand(), hand(grip=1.0))
    s.wait(0.3)
    s.headset.move(hand(), hand(pose(0, 0, 0.1), grip=1.0))
    s.wait(0.4)
    s.headset.show(hand(), hand(pose(0, 0, 0.1)))
    s.wait(0.2)
    s.headset.move(hand(), hand(pose(0, 0.3, 0.3)))
    s.wait(0.4)
    np.testing.assert_allclose(s.moved(LEFT_ARM, before), (0.1, 0, 0), atol=1e-4)


def test_both_grips_let_the_torso_follow_head_height_only_on_request(session):
    s = session(torso_all_directions=False)
    head = lambda *xyz: pose(*xyz)
    s.begin(head(0, 1.6, 0))
    before = s.last
    s.headset.show(hand(grip=1.0), hand(grip=1.0), head(0, 1.6, 0))
    s.wait(0.3)
    s.headset.show(hand(grip=1.0), hand(grip=1.0), head(0.2, 1.5, 0.2))
    s.wait(0.5)
    np.testing.assert_allclose(s.moved(TORSO, before), (0, 0, -0.1), atol=1e-4)


def on_chest(link):
    return np.linalg.inv(READY_POSES[TORSO]) @ READY_POSES[link]


def test_y_moves_the_torso_and_keeps_the_hands_on_the_chest(session):
    s = session()
    s.begin(pose(0, 1.6, 0))
    before = s.last
    s.headset.show(hand(), hand(secondary=True), pose(0, 1.6, 0))
    s.wait(0.3)
    s.headset.move(hand(pose(0, 0, 0.1)), hand(pose(0, 0, 0.1), secondary=True), pose(0, 1.5, 0))
    s.wait(0.5)
    np.testing.assert_allclose(s.moved(TORSO, before), (0, 0, -0.1), atol=1e-4)
    for link in (RIGHT_ARM, LEFT_ARM):
        assert s.last.references[link] == TORSO
        np.testing.assert_allclose(s.last.targets[link], on_chest(link), atol=1e-9)
    s.headset.show(hand(), hand(), pose(0, 1.5, 0))
    s.wait(0.2)
    s.headset.show(hand(), hand(), pose(0, 1.2, 0))
    s.wait(0.5)
    np.testing.assert_allclose(s.moved(TORSO, before), (0, 0, -0.1), atol=1e-4)
    # Back to a base target here, the hands would stop before a torso that is still catching up.
    for link in (RIGHT_ARM, LEFT_ARM):
        assert s.last.references[link] == TORSO
        np.testing.assert_allclose(s.last.targets[link], on_chest(link), atol=1e-9)


def test_a_grip_takes_the_hand_off_the_chest_from_where_it_is(session):
    s = session()
    s.begin(pose(0, 1.6, 0))
    s.headset.show(hand(), hand(secondary=True), pose(0, 1.6, 0))
    s.wait(0.3)
    s.robot.poses = {**READY_POSES, **{
        link: translation(0, 0, -0.1) @ READY_POSES[link] for link in (TORSO, RIGHT_ARM, LEFT_ARM)}}
    s.headset.show(hand(grip=1.0), hand(), pose(0, 1.6, 0))
    s.wait(0.3)
    assert s.last.references[RIGHT_ARM] == "base"
    np.testing.assert_allclose(s.last.targets[RIGHT_ARM], s.robot.poses[RIGHT_ARM], atol=1e-9)
    assert s.last.references[LEFT_ARM] == TORSO


def test_both_grips_keep_the_hands_with_the_controllers(session):
    s = session()
    s.begin(pose(0, 1.6, 0))
    s.headset.show(hand(grip=1.0), hand(grip=1.0), pose(0, 1.6, 0))
    s.wait(0.3)
    s.headset.move(hand(grip=1.0), hand(grip=1.0), pose(0, 1.5, 0))
    s.wait(0.4)
    for link in (RIGHT_ARM, LEFT_ARM):
        assert s.last.references[link] == "base"
        np.testing.assert_allclose(s.last.targets[link], READY_POSES[link], atol=1e-4)


def test_a_new_start_forgets_the_hands_on_the_chest(session):
    s = session()
    s.begin(pose(0, 1.6, 0))
    s.headset.show(hand(), hand(secondary=True), pose(0, 1.6, 0))
    s.wait(0.3)
    s.headset.show(hand(secondary=True), hand(), pose(0, 1.6, 0))
    s.wait(0.3)
    s.begin(pose(0, 1.6, 0))
    assert set(s.last.references.values()) == {"base"}


def test_an_arm_moves_while_y_moves_the_torso(session):
    s = session()
    s.begin(pose(0, 1.6, 0))
    before = s.last
    s.headset.show(hand(grip=1.0), hand(secondary=True), pose(0, 1.6, 0))
    s.wait(0.3)
    s.headset.move(hand(pose(0, 0, 0.1), grip=1.0), hand(secondary=True), pose(0, 1.5, 0))
    s.wait(0.5)
    np.testing.assert_allclose(s.moved(TORSO, before), (0, 0, -0.1), atol=1e-4)
    np.testing.assert_allclose(s.moved(RIGHT_ARM, before), (0.1, 0, 0), atol=1e-3)
    assert s.last.references[RIGHT_ARM] == "base"
    assert s.last.references[LEFT_ARM] == TORSO
    np.testing.assert_allclose(s.last.targets[LEFT_ARM], on_chest(LEFT_ARM), atol=1e-9)


def test_y_held_through_a_link_loss_needs_a_new_press(session):
    s = session()
    s.begin(pose(0, 1.6, 0))
    s.headset.show(hand(), hand(secondary=True), pose(0, 1.6, 0))
    s.wait(0.3)
    s.headset.streaming = False
    s.wait(0.5)
    s.headset.streaming = True
    before = s.last
    s.headset.show(hand(), hand(secondary=True), pose(0, 1.4, 0))
    s.wait(0.5)
    np.testing.assert_allclose(s.moved(TORSO, before), 0, atol=1e-9)
    s.headset.show(hand(), hand(), pose(0, 1.4, 0))
    s.wait(0.2)
    s.headset.show(hand(), hand(secondary=True), pose(0, 1.4, 0))
    s.wait(0.3)
    s.headset.show(hand(), hand(secondary=True), pose(0, 1.35, 0))
    s.wait(0.5)
    np.testing.assert_allclose(s.moved(TORSO, before), (0, 0, -0.05), atol=1e-4)


def test_a_new_grip_resets_the_reference_once(session):
    s = session()
    s.begin()
    count = len(s.robot.sent)
    s.headset.show(hand(grip=1.0), hand())
    s.wait(0.6)
    assert [c.resets[RIGHT_ARM] for c in s.robot.sent[count:]].count(True) == 1
    assert not any(c.resets[LEFT_ARM] for c in s.robot.sent[count:])


def test_sticks_drive_the_base_at_0_7(session):
    s = session()
    s.begin()
    s.headset.show(hand(stick=(1, 1)), hand(stick=(1, 0)))
    s.wait(2.5)
    np.testing.assert_allclose(s.last.base_linear, (0.7, -0.7), atol=0.01)
    assert s.last.base_angular == pytest.approx(-0.7, abs=0.01)


def test_b_stops_and_a_is_needed_to_resume(session):
    s = session()
    s.begin()
    s.headset.show(hand(secondary=True), hand())
    s.wait(0.25)
    s.headset.show(hand(grip=1.0), hand())
    s.wait(0.2)
    count = len(s.robot.sent)
    s.wait(0.4)
    assert s.robot.events("stream.cancel") and len(s.robot.sent) == count


def test_x_does_nothing(session):
    """It has cut the motor power once."""
    s = session()
    s.begin()
    before = s.last
    s.headset.show(hand(), hand())
    s.wait(0.2)
    s.headset.show(hand(), hand(primary=True))
    s.wait(1.5)
    assert not s.robot.events("power_off") and not s.robot.events("stream.cancel") and not s.last.base_linear.any()
    np.testing.assert_allclose(s.moved(RIGHT_ARM, before), 0, atol=1e-9)


def test_whole_body_option_sends_one_controller_with_three_targets(session):
    s = session(whole_body=True)
    s.begin()
    assert set(s.last.targets) == {TORSO, RIGHT_ARM, LEFT_ARM}


def test_the_state_is_still_published_as_a_pickled_vr_control_state(session):
    s = session()
    s.begin()
    socket = zmq.Context.instance().socket(zmq.SUB)
    socket.setsockopt(zmq.SUBSCRIBE, b"")
    socket.setsockopt(zmq.RCVTIMEO, 2000)
    socket.connect(f"tcp://127.0.0.1:{s.zmq_port}")
    state = pickle.loads(socket.recv())
    socket.close()
    assert type(state).__name__ == "VRControlState" and state.is_initialized
    assert set(state.controller_state["hands"]) == {"left", "right"}


def test_triggers_close_their_own_gripper(session, monkeypatch):
    gripper = use_fake_gripper(monkeypatch)
    s = session(no_gripper=False)
    s.headset.show(hand(trigger=1.0), hand(trigger=0.25))
    s.wait(0.4)
    np.testing.assert_allclose(gripper.closed_fraction(), (1.0, 0.25), atol=1e-6)

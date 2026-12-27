"""What --body_tracking relies on in python/rby1_xr_teleop, beyond the core's own tests.

A failure after a refresh of the copy means that the program, not only this file, has to be looked at.
"""
from dataclasses import replace

import numpy as np
import pytest

from fake_robot import translation
from rby1_xr_teleop.core import XrTeleopCore
from rby1_xr_teleop.scripted import HAND_OUT, HAND_REST
from rby1_xr_teleop.settings import XrTeleopSettings
from rby1_xr_teleop.state import RobotInfo
from xr_core_session import DT, GRIPS, NO_GRIPS, CoreSession, ready_state

BOTH = ("right", "left")
HAND_FORWARD = (0.35, 0.0, -0.25)


def position(pose):
    return pose[:3, 3].copy()


def reaches(core):
    return [core.arm_calibration()[side]["operator_reach_m"] for side in BOTH]


def test_a_grip_of_0_6_engages_with_the_default_threshold():
    # vr_input.py counts 0.6 as released, so raw values would move an arm the rest of the program believes is held.
    s = CoreSession()
    s.start()
    s.tick(right_squeeze=0.5, left_squeeze=0.0)
    assert not s.core.arm_engaged("right")
    s.tick(right_squeeze=0.6)
    assert s.core.arm_engaged("right") and not s.core.arm_engaged("left")


def test_arms_and_torso_engage_again_after_body_loss_without_a_new_squeeze():
    s = CoreSession()
    s.start()
    s.hold(2.5, **GRIPS)
    s.tick(body_tracked=False)
    assert not s.core.arm_engaged("torso") and all(map(s.core.arm_engaged, BOTH))
    s.hold(0.9)
    assert all(map(s.core.arm_engaged, BOTH))
    s.hold(0.2)
    assert not any(map(s.core.arm_engaged, BOTH))
    s.tick(body_tracked=True)
    assert all(map(s.core.arm_engaged, (*BOTH, "torso")))


def test_an_arm_engages_again_after_controller_loss_without_a_new_squeeze():
    s = CoreSession()
    s.start()
    s.hold(2.5, **GRIPS)
    s.tick(right_tracked=False)
    assert not s.core.arm_engaged("right")
    s.tick(right_tracked=True)
    assert s.core.arm_engaged("right")


def test_torso_source_switches_the_torso_in_every_tick():
    s = CoreSession(torso_engage="always", torso_source="none")
    s.start()
    start = position(s.robot.state.torso)

    np.testing.assert_allclose(position(s.move(0.5, lean=(0.05, 0.0)).torso), start, atol=1e-12)
    assert not s.core.arm_engaged("torso")

    # It follows from where the chest is now: what happened while it was off is not made up for.
    s.core.settings.torso_source = "body"
    np.testing.assert_allclose(position(s.tick().torso), start, atol=1e-9)
    assert s.core.arm_engaged("torso") and not any(map(s.core.arm_engaged, BOTH))
    command = s.move(0.5, lean=(0.10, 0.02))
    np.testing.assert_allclose(position(command.torso), start + [0.05, 0.02, 0], atol=1e-9)

    s.core.settings.torso_source = "none"
    s.tick(lean=(0.12, 0.02))
    assert not s.core.arm_engaged("torso")
    np.testing.assert_allclose(position(s.move(0.5, lean=(0.0, 0.0)).torso), position(command.torso), atol=1e-12)


def test_arm_engaged_also_reports_the_torso():
    s = CoreSession()
    s.start()
    s.tick(right_squeeze=1.0)
    assert not s.core.arm_engaged("torso")  # "both_arms" is the default
    s.tick(left_squeeze=1.0)
    assert s.core.arm_engaged("torso")
    s.tick(right_squeeze=0.0)
    assert not s.core.arm_engaged("torso")


def test_reset_keeps_the_reach_but_not_the_start():
    s = CoreSession()
    s.start()
    assert reaches(s.core) == pytest.approx([0.6, 0.6], abs=1e-6)
    s.reset_at(ready_state())
    assert not s.core.started and reaches(s.core) == pytest.approx([0.6, 0.6], abs=1e-6)
    s.hold(0.6)  # the arms are not stretched any more
    s.press_a()
    assert s.core.started and reaches(s.core) == pytest.approx([0.6, 0.6], abs=1e-6)


def test_right_a_held_through_a_reset_is_not_a_new_press():
    s = CoreSession()
    s.hold(0.6, right_hand=HAND_OUT, left_hand=HAND_OUT)
    s.tick(right_a=True)
    assert s.core.started
    s.reset_at(ready_state())
    s.hold(0.2)
    assert not s.core.started
    s.press_a()
    assert s.core.started


def test_right_a_with_bent_arms_does_not_start():
    s = CoreSession()
    s.hold(0.6)  # hands at rest, 0.43 m from the shoulders
    s.press_a()
    assert not s.core.started
    with pytest.raises(TypeError):  # there is no "not calibrated yet": ask only after the start
        s.core.arm_calibration()
    start = s.robot.state
    s.hold(0.1, **GRIPS)
    command = s.move(0.5, right_hand=HAND_FORWARD, left_hand=HAND_FORWARD, lean=(0.05, 0.0))
    assert not any(map(s.core.arm_engaged, (*BOTH, "torso")))
    for target, expected in ((command.right_ee, start.right_ee), (command.left_ee, start.left_ee),
                             (command.torso, start.torso)):
        np.testing.assert_allclose(target, expected, atol=1e-12)


def test_the_first_squeeze_after_reset_and_right_a_does_not_move_the_robot():
    # The way right A works here: calibrate, let the program move the robot to its ready pose, start over from there.
    s = CoreSession(state=ready_state(right_ee=translation(0.3, -0.3, 0.7), torso=translation(0.02, 0.0, 1.0)))
    s.start()
    ready = ready_state()
    s.reset_at(ready)
    s.press_a()
    assert s.core.started
    s.move(0.5, right_hand=HAND_FORWARD)  # it is the squeeze that counts, not where the hand was at right A
    for _ in range(3):
        s.tick(**GRIPS)
        assert all(map(s.core.arm_engaged, (*BOTH, "torso")))
        command = s.hold(2.5)  # longer than engage_ramp_s
        for target, expected in ((command.right_ee, ready.right_ee), (command.left_ee, ready.left_ee),
                                 (command.torso, ready.torso)):
            np.testing.assert_allclose(target, expected, atol=1e-9)
        s.hold(0.1, **NO_GRIPS)
    # Otherwise the core would have asked for its own motion to the ready pose, which right B cannot cancel here.
    assert all(command.reset_seconds is None for command in s.commands)


def test_a_later_squeeze_takes_the_arm_to_the_hand():
    s = CoreSession()
    s.start()
    s.hold(2.5, **GRIPS)
    s.hold(0.1, **NO_GRIPS)
    before = position(s.move(0.5, right_hand=HAND_FORWARD).right_ee)
    np.testing.assert_allclose(position(s.tick(**GRIPS).right_ee), before, atol=1e-9)
    scale = s.core.arm_calibration()["right"]["scale"]
    expected = before + scale * (np.array(HAND_FORWARD) - HAND_REST)
    np.testing.assert_allclose(position(s.hold(2.5).right_ee), expected, atol=1e-6)


@pytest.mark.parametrize("threshold, sinks", [(None, True), (float("inf"), False)])
def test_a_released_sagging_arm_sinks_unless_the_resync_is_off(threshold, sinks):
    settings = {} if threshold is None else {
        "resync_position_threshold_m": threshold, "resync_rotation_threshold_deg": threshold}
    s = CoreSession(**settings)
    s.start()
    start = position(s.robot.state.right_ee)
    for _ in range(round(1.0 / DT)):
        target = s.tick().right_ee
        # A load pulls the arm 4 cm below its target, further than the core's default threshold.
        s.robot.state = replace(s.robot.state, right_ee=translation(0, 0, -0.04) @ target)
    assert (start - position(target))[2] == pytest.approx(0.04 * 59 if sinks else 0.0, abs=0.05)


def test_a_body_drive_speed_of_zero_is_refused():
    with pytest.raises(ValueError, match="body_drive_max_linear"):
        XrTeleopSettings(body_drive_max_linear=0.0)


def test_an_unknown_robot_version_silently_becomes_1_3():
    reach = {}
    for version in ("1.0", "1.1", "1.2", "1.3", "2.0"):
        s = CoreSession(info=RobotInfo(version=version))
        s.start()
        reach[version] = s.core.arm_calibration()["right"]["robot_reach_m"]
    assert reach["1.2"] == pytest.approx(0.532, abs=1e-3)
    assert reach["1.0"] == reach["1.1"] == reach["2.0"] == reach["1.3"] == pytest.approx(0.5855, abs=1e-3)


def test_a_tilted_stick_moves_the_base_when_the_body_drive_cannot_start():
    # The body drive is on left.primary, here the click of the left stick, which is easily tilted by the click.
    s = CoreSession(state=ready_state(odometry=None))
    s.start()
    s.tick(left_x=True, **GRIPS)
    vx, vy, _ = s.tick(left_stick=(0.0, 1.0), right_stick=(0.0, 1.0)).base
    assert np.hypot(vx, vy) > 0.2
    assert s.tick(left_stick=(0.0, 0.0), right_stick=(0.0, 0.0)).base == (0.0, 0.0, 0.0)


def test_the_body_drive_ignores_the_sticks_until_it_is_lost():
    s = CoreSession()
    s.start()
    tilted = {"left_stick": (0.0, 1.0), "right_stick": (0.0, 1.0)}
    s.tick(**GRIPS)
    assert s.hold(0.5, left_x=True, **tilted).base == (0.0, 0.0, 0.0)
    assert s.tick(head_tracked=False).base != (0.0, 0.0, 0.0)  # still pressed
    assert s.tick(head_tracked=True).base != (0.0, 0.0, 0.0)
    assert s.tick(left_stick=(0.0, 0.0), right_stick=(0.0, 0.0)).base == (0.0, 0.0, 0.0)


# The headset around the neck ----------------------------------------------------------

NECK = {"wear_mode": "neck", "shoulder_source": "headset", "arm_length_source": "config"}


def test_torso_source_does_not_hold_the_torso_in_the_neck_mode():
    # Therefore trunk.HeldTorsoCore. If this ever changes, that class can go.
    s = CoreSession(**NECK, torso_engage="always", torso_source="none")
    s.start()
    assert np.linalg.norm(position(s.move(0.5, lean=(0.1, 0.0)).torso) - position(s.commands[-31].torso)) > 0.05


def test_the_torso_of_the_neck_mode_can_be_held_and_forgets_the_pause():
    from trunk import HeldTorsoCore
    s = CoreSession(**NECK)
    s.core = HeldTorsoCore(XrTeleopSettings(**NECK), RobotInfo(), turn_of=lambda head: 0.0)
    s.core.reset(s.robot.state)
    s.step = s.core.step
    s.start()
    start = position(s.robot.state.torso)
    s.hold(0.5, **GRIPS)
    np.testing.assert_allclose(position(s.move(0.5, lean=(0.2, 0.0)).torso), start, atol=1e-12)
    s.core.torso_may_follow = True
    np.testing.assert_allclose(position(s.hold(0.5).torso), start, atol=1e-9)
    s.move(0.5, lean=(0.3, 0.0))
    np.testing.assert_allclose(position(s.hold(0.5).torso), start + [0.1, 0, 0], atol=1e-3)
    s.core.torso_may_follow = False
    held = position(s.hold(0.5).torso)
    s.move(0.5, xy=(1.0, 0.0))
    s.core.torso_may_follow = True
    np.testing.assert_allclose(position(s.hold(1.0).torso), held, atol=1e-9)


def test_the_place_of_the_headset_only_gives_the_arms_their_shoulders():
    # HeldTorsoCore moves it to turn the shoulders.
    class MovedHeadset(XrTeleopCore):
        def _update_arm_absolute(self, side, frame, *rest):
            head = replace(frame.head, position=frame.head.position + [0.1, 0.0, 0.05])
            super()._update_arm_absolute(side, replace(frame, head=head), *rest)

    commands = []
    for core, offset in ((MovedHeadset, [-0.05, 0.2, -0.15]), (XrTeleopCore, [0.05, 0.2, -0.10])):
        s = CoreSession(**NECK, neck_shoulder_offset=offset)
        s.core = core(XrTeleopSettings(**NECK, neck_shoulder_offset=offset), RobotInfo())
        s.core.reset(s.robot.state)
        s.step = s.core.step
        s.start()
        s.hold(0.5, **GRIPS)
        s.move(0.5, lean=(0.2, 0.1), right_hand=(0.3, 0.1, -0.1))
        commands.append(s.hold(2.0))
    np.testing.assert_allclose(commands[0].right_ee, commands[1].right_ee, atol=1e-9)
    np.testing.assert_allclose(commands[0].left_ee, commands[1].left_ee, atol=1e-9)


def test_hanging_hands_turn_the_front_of_the_neck_mode_around_but_a_line_of_shoulders_goes_first():
    from body_input import body_facing
    s = CoreSession(**NECK)
    s.operator.body_tracked = False
    s.hold(0.1, right_hand=(-0.1, 0.0, -0.5), left_hand=(-0.1, 0.0, -0.5))
    s.press_a()
    forward = s.core.last_frame.right.position - s.core.last_frame.head.position
    assert forward[0] > 0.05  # behind the operator has become in front
    frame = replace(s.operator.xr_frame(), body=body_facing(0.0))
    frame = replace(frame, right=replace(frame.right, primary=True))
    s.core.step(s.operator.xr_frame(), s.robot.state, s.now + DT)
    s.core.step(frame, s.robot.state, s.now + 2 * DT)
    np.testing.assert_allclose(s.core.last_frame.right.position, s.operator.hand("right"), atol=1e-9)
    assert s.core._shoulder_fed["right"] == "headset"

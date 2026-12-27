"""--body_tracking from the headset's frames to the joints of a robot model, with the real limits and elbows.

test_body_control.py covers the rules of the adapter. Here its parts have to work together: whatever the operator
does, assert_safe() holds for every command of the session.
"""
import logging
import os

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from body_command import (HAND_SPEED, HAND_TURN_SPEED, HEAD_SPEED, NEAR_COLLISION_M, TORSO_ACCELERATION, TORSO_SPEED,
                          TORSO_TURN_SPEED, TORSO_X_MAX_BASE_MOVING, TORSO_X_RANGE, TORSO_Y_RANGE, TORSO_Z_RANGE,
                          SelfDistance, arm_side, lean_and_yaw)
from body_session import GRIPS, LINKS, NO_GRIPS, SIDES, BodySession, JointedRobot, body_control
from elbow_hint import SWIVEL_SPEED, ArmGeometry, ElbowHint
from fake_robot import RIGHT_ARM, TORSO
from robot_models import RobotModel
from rby1_xr_teleop.scripted import HAND_REST
from settings import Settings

PERIOD_S = 1 / 30
VERSIONS = {"a": "1.2", "m": "1.3"}
HAND_FORWARD = (0.35, 0.0, -0.25)
ALL = {"right", "left", "torso"}


@pytest.fixture(scope="module", params=["a", "m"])
def model(request):
    return RobotModel(request.param)


@pytest.fixture(scope="module")
def model_m():
    return RobotModel("m")


@pytest.fixture
def run(monkeypatch):
    def start(model, script, **options):
        s = BodySession(monkeypatch, script, VERSIONS[model.name], model, **options)
        if s.sent:
            assert_safe(s, model)
        return s

    return start


def distance(a, b):
    """In m and deg."""
    return (np.linalg.norm(a[:3, 3] - b[:3, 3]),
            np.rad2deg(Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude()))


def assert_close(a, b, metres, degrees):
    shift, turn = distance(a, b)
    assert shift < metres and turn < degrees, (shift, turn)


def changes(sent, value):
    """(seconds, difference) between the commands that follow each other within one stream."""
    pairs = [(b.time - a.time, value(b) - value(a)) for a, b in zip(sent, sent[1:]) if b.time - a.time < 0.2]
    return np.array([seconds for seconds, _ in pairs]), np.array([difference for _, difference in pairs])


def assert_safe(s, model):
    """What no operator, no fault of the tracking and no late loop may break."""
    for sent in s.sent:
        targets = sent.targets
        for values in (targets.torso, targets.right_hand, targets.left_hand, targets.base_velocity, targets.head,
                       targets.right_elbow, targets.left_elbow):
            assert values is None or np.isfinite(np.asarray(values, dtype=float)).all()
        assert np.linalg.norm(targets.base_velocity[:2]) <= Settings.webxr_base_speed + 1e-6

    # The ready pose is inside the range, so the torso never has a reason to be outside.
    poses = [sent.targets.torso for sent in s.sent]
    ranges = np.array([TORSO_X_RANGE[model.name], TORSO_Y_RANGE[model.name], TORSO_Z_RANGE])
    for pose in poses:
        assert (pose[:3, 3] >= ranges[:, 0] - 1e-6).all() and (pose[:3, 3] <= ranges[:, 1] + 1e-6).all()
        assert body_control.pitch_deg(pose) <= 25 + 1e-3
    seconds, shifts = changes(s.sent, lambda sent: sent.targets.torso[:3, 3])
    speeds = np.linalg.norm(shifts, axis=1) / seconds
    assert speeds.max() <= TORSO_SPEED * 1.01
    _, turns = changes(s.sent, lambda sent: lean_and_yaw(sent.targets.torso[:3, :3]))
    assert (np.linalg.norm(turns, axis=1) / seconds).max() <= TORSO_TURN_SPEED * 1.01
    if s.sent[0].targets.head is not None:
        _, turns = changes(s.sent, lambda sent: sent.targets.head)
        assert (np.linalg.norm(turns, axis=1) / seconds).max() <= HEAD_SPEED * 1.01

    assert s.robot.fault is None and not s.robot.ended, "the robot has stopped itself or given an arm up"
    if not s.robot.stuck_deg:
        assert max(max(numbers.values()) for _, numbers in s.robot.arm_reports) < 0.8 * s.robot.SINGULAR
    names, reach = model.joint_names, s.mode.arm_limits["right"].stretched_reach
    assert all(np.linalg.norm(sent.pose(side)[:3, 3] - sent.measured[f"link_{side}_arm_0"][:3, 3]) <= reach + 0.03
               for sent in s.sent for side in SIDES)
    for side in SIDES:
        for a, b in zip(s.sent, s.sent[1:]):
            # With a reset the robot goes on from where it is. A hand on the chest moves as fast as the torso.
            if side in a.following & b.following - b.targets.reset_reference and b.time - a.time < 0.2:
                shift, turn = distance(a.pose(side), b.pose(side))
                assert shift <= HAND_SPEED * (b.time - a.time) * 1.05 + 1e-3, side
                assert np.deg2rad(turn) <= HAND_TURN_SPEED * (b.time - a.time) * 1.05 + 1e-3, side
        columns = [names.index(f"{side}_arm_{i}") for i in range(7)]
        for sent in s.sent:
            elbow = getattr(sent.targets, f"{side}_elbow")
            if elbow is not None:
                assert (elbow >= s.robot.lower[columns]).all() and (elbow <= s.robot.upper[columns]).all()
                limits = s.mode.arm_limits[side]
                assert s.robot.stuck_deg or (elbow >= limits.lower - 1e-9).all() and (elbow <= limits.upper + 1e-9).all()


def joint_motion(s, first, last=None):
    """The largest change of each joint since a mark (deg)."""
    start, end = s.marks[first], s.marks[last] if last else np.inf
    before = [q for t, q in s.robot.joint_history if t <= start][-1]
    after = [q for t, q in s.robot.joint_history if start < t <= end]
    return dict(zip(s.model.joint_names, np.rad2deg(np.abs(np.array(after) - before).max(axis=0))))


# Start and squeeze ----------------------------------------------------------------------------


def test_the_first_squeeze_moves_neither_the_hands_nor_the_elbows(run, model):
    def script(s):
        yield from s.start()
        yield from s.move(0.3, right_hand=HAND_FORWARD, elbow_lift_deg=35.0)  # not the posture of the robot
        yield 1.0
        s.mark("squeeze")
        yield from s.hold(3.0, **GRIPS)

    s = run(model, script)
    ready = model.ready()
    assert s.followed("squeeze") == ALL
    for part, link in LINKS.items():
        assert_close(s.between("squeeze")[0].pose(part), model.pose(ready, link), 2e-3, 0.2)
        metres, degrees = s.moved(part, "squeeze")
        assert metres < 2e-3 and degrees < 0.2, part
    assert all(getattr(s.sent[-1].targets, f"{side}_elbow") is not None for side in SIDES)
    motion = joint_motion(s, "squeeze")
    assert max(motion.values()) < 1.0, motion


def test_a_later_squeeze_takes_the_arm_to_the_hand_within_the_speed_limit(run, model):
    def script(s):
        yield from s.start()
        yield from s.hold(2.5, **GRIPS)
        yield from s.hold(0.2, **NO_GRIPS)
        yield from s.move(0.3, right_hand=(0.45, -0.05, -0.05), elbow_lift_deg=30.0)
        s.mark("squeeze")
        yield from s.hold(4.0, right_squeeze=1.0)

    s = run(model, script)
    seconds, shifts = changes(s.between("squeeze"), lambda sent: sent.pose("right")[:3, 3])
    speeds = np.linalg.norm(shifts, axis=1) / seconds
    assert s.moved("right", "squeeze")[0] > 0.25 and speeds.max() < HAND_SPEED
    assert speeds[:3].max() < 0.1  # it starts slowly
    assert_close(s.sent[-1].pose("right"), s.robot.poses[RIGHT_ARM], 5e-3, 1.0)
    assert s.moved("left", "squeeze")[0] < 2e-3


@pytest.mark.parametrize("held_s", [1.5, 2.5], ids=["in the ramp", "later"])
def test_fast_hands_stay_within_the_speed_limit(run, model, held_s):
    """The core has a ramp of 2 s after a squeeze and no speed limit in it."""
    def script(s):
        yield from s.start()
        yield from s.hold(2.5, **GRIPS)
        yield from s.hold(0.2, **NO_GRIPS)
        yield from s.hold(held_s, **GRIPS)
        s.mark("fast")
        for _ in range(3):
            yield from s.move(0.15, right_hand=(0.55, 0.0, 0.0), left_hand=(0.2, 0.1, -0.4))
            yield from s.move(0.15, right_hand=(0.2, -0.1, -0.4), left_hand=(0.55, 0.0, 0.0))

    s = run(model, script, disable={"torso"})
    for side in SIDES:
        seconds, shifts = changes(s.between("fast"), lambda sent: sent.pose(side)[:3, 3])
        assert (np.linalg.norm(shifts, axis=1) / seconds).max() <= HAND_SPEED * 1.1


@pytest.mark.parametrize("lift, side_sign", [(30.0, 1), (-10.0, -1)])
def test_the_elbows_follow_and_the_hands_stay(run, model, lift, side_sign):
    def script(s):
        yield from s.start()
        yield from s.hold(2.0, **GRIPS)
        s.mark("lift")
        yield from s.move(0.5, elbow_lift_deg=lift)
        yield 2.0

    s = run(model, script)
    for side in SIDES:
        arm = ArmGeometry(model.dynamics, model.joint_names, side, s.mode.arm_limits[side])
        angles = [arm.swivel(q[arm.indices]) for t, q in s.robot.joint_history if t > s.marks["lift"]]
        outwards = np.rad2deg(np.abs(angles[0]) - np.abs(angles[-1])) * side_sign  # 0 deg is outwards
        assert outwards > 0.7 * abs(lift), side
        rates = np.abs(np.diff(angles)) * s.robot.state_rate
        assert rates.max() < 1.5 * SWIVEL_SPEED
        assert s.moved(side, "lift")[0] < 2e-3
        assert_close(s.robot.poses[LINKS[side]], s.sent[-1].pose(side), 2e-3, 0.3)


# Torso, head, base ------------------------------------------------------------------------------


@pytest.mark.parametrize("options", [{}, {"disable": {"elbow"}}], ids=["elbows follow", "fixed posture"])
def test_a_hand_that_turns_too_far_is_not_asked_for_and_comes_back(run, model, options):
    """This robot keeps the hand in its place. A real controller may keep the rotation and give up the place."""
    def script(s):
        yield from s.start()
        yield from s.hold(2.5, **GRIPS)
        s.mark("turn")
        yield from s.move(1.0, hands_down_deg={"a": 100.0, "m": 50.0}[model.name])
        yield 2.0
        s.mark("back")
        yield from s.move(1.0, hands_down_deg=0.0)
        yield 2.0

    s = run(model, script, **options)
    turned = [sent for sent in s.sent if sent.time <= s.marks["back"]][-1]
    joints = {name: [q for t, q in s.robot.joint_history if t <= time][-1] for name, time in s.marks.items()}
    for side in SIDES:
        arm, now = s.mode.target_posture.arms[side], joints["back"]
        needed = arm.joints(np.linalg.inv(turned.measured[TORSO]) @ turned.pose(side), arm.swivel(now[arm.indices]),
                            now[arm.indices])
        assert (needed >= arm.lower - 1e-3).all() and (needed <= arm.upper + 1e-3).all(), np.rad2deg(needed)
        start = model.pose(joints["turn"], LINKS[side])
        shift, turn = distance(model.pose(now, LINKS[side]), start)
        assert shift < 5e-3 and turn > 20
        assert_close(model.pose(s.robot.joint_history[-1][1], LINKS[side]), start, 5e-3, 1.0)


def test_the_torso_follows_the_chest_and_stops_at_its_range(run, model):
    def script(s):
        yield from s.start()
        yield from s.hold(0.5, **GRIPS)
        s.mark("lean")
        # The hands go along, or the robot's would be drawn to its chest once its torso cannot go on.
        yield from s.move(1.0, lean=(0.6, -0.5), chest_pitch_deg=60.0)
        yield 3.0
        s.mark("end")
        yield from s.move(1.0, lean=(0.0, 0.0), chest_pitch_deg=0.0)
        yield 3.0

    s = run(model, script)
    far = s.between("lean", "end")[-1].targets.torso
    assert far[0, 3] == pytest.approx(TORSO_X_RANGE[model.name][1], abs=1e-3)
    assert far[1, 3] == pytest.approx(TORSO_Y_RANGE[model.name][0], abs=1e-3)
    assert body_control.pitch_deg(far) == pytest.approx(25, abs=0.5)
    # There is no windup: the way back leads to where it began.
    assert_close(s.sent[-1].targets.torso, model.pose(model.ready()), 3e-3, 0.3)
    seconds, shifts = changes(s.between("lean", "end"), lambda sent: sent.targets.torso[:3, 3])
    velocities = shifts / seconds[:, None]
    accelerations = np.linalg.norm(np.diff(velocities, axis=0), axis=1) / PERIOD_S
    assert accelerations.max() < 1.15 * TORSO_ACCELERATION


def test_left_y_takes_the_hands_along_and_both_grips_put_them_back_on_the_operator(run, model):
    def script(s):
        yield from s.start()
        yield from s.hold(1.0, **GRIPS)
        yield from s.hold(0.3, **NO_GRIPS)
        s.mark("y")
        yield from s.hold(0.1, left_y=True)
        yield from s.move(0.5, lean=(0.03, 0.0), chest_pitch_deg=10.0)
        yield 1.5
        s.mark("grips")
        yield from s.hold(3.0, left_y=False, **GRIPS)

    s = run(model, script)
    assert s.followed("y", "grips") == {"torso"} and s.followed("grips") == ALL
    end = s.between("y", "grips")[-1]
    assert end.targets.right_reference == end.targets.left_reference == TORSO
    ready = model.ready()
    for link in (LINKS["right"], LINKS["left"]):
        moved = [t for t, _ in s.robot.joint_history if t <= s.marks["grips"]][-1]
        q = dict(s.robot.joint_history)[moved]
        assert_close(model.pose(q, link, TORSO), model.pose(ready, link, TORSO), 3e-3, 0.5)
    assert s.sent[-1].targets.right_reference == "base"


def test_the_head_follows_within_its_limits(run, model):
    def script(s):
        yield from s.start()
        yield from s.hold(0.3, right_squeeze=1.0)
        yield from s.move(0.3, neck_deg=20.0, neck_pitch_deg=-10.0)
        yield 1.0
        s.mark("far")
        yield from s.move(0.3, neck_deg=170.0, neck_pitch_deg=-80.0)
        yield 3.0

    s = run(model, script)
    near = [sent for sent in s.sent if sent.time <= s.marks["far"]][-1].targets.head
    assert np.sign(near).tolist() == [1, 1] and np.rad2deg(near) == pytest.approx([20, 10], abs=2)
    head = [model.joint_names.index(f"head_{i}") for i in range(2)]
    for sent in s.sent:
        assert (sent.targets.head > s.robot.lower[head]).all() and (sent.targets.head < s.robot.upper[head]).all()


def test_the_torso_draws_back_when_the_base_moves(run, model):
    def script(s):
        yield from s.start()
        yield from s.hold(0.5, **GRIPS)
        yield from s.move(0.5, lean=(0.5, 0.0))
        yield 2.0
        s.mark("drive")
        yield from s.hold(2.0, right_stick=(0.0, 1.0))
        s.mark("stop")
        yield from s.hold(2.0, right_stick=(0.0, 0.0))

    s = run(model, script)
    limit = TORSO_X_MAX_BASE_MOVING[model.name]
    assert s.between("drive", "stop")[-1].targets.torso[0, 3] == pytest.approx(limit, abs=2e-3)
    assert s.between("drive")[0].targets.torso[0, 3] > limit + 0.04
    assert s.sent[-1].targets.torso[0, 3] > limit + 0.04
    assert s.robot.odometry[0, 2] > 0.4


def test_a_held_hand_stays_within_reach_when_the_torso_draws_back(run, model):
    def script(s):
        yield from s.start()
        yield from s.hold(2.5, **GRIPS)
        yield from s.move(1.0, lean=(0.35, 0.0), left_hand=(0.6, 0.0, -0.05), right_hand=(0.3, 0.0, -0.2))
        yield 2.0
        yield from s.hold(0.3, left_squeeze=0.0)
        s.mark("drive")
        yield from s.hold(2.0, right_stick=(0.0, 1.0))
        yield from s.hold(0.7, right_stick=(0.0, 0.0), **NO_GRIPS)
        s.mark("y")
        yield from s.hold(1.0, left_y=True)  # now on the chest, from the place that it has been drawn to

    s = run(model, script)
    assert s.moved("left", "drive", "y")[0] > 0.02 and s.moved("left", "y")[0] < 2e-3
    elbow = s.robot.q[model.joint_names.index("left_arm_3")]
    assert elbow < s.mode.arm_limits["left"].upper[3] - 0.08


def test_the_base_follows_the_steps_while_the_arms_work(run, model_m):
    def script(s):
        yield from s.start()
        yield from s.hold(2.5, **GRIPS)
        s.mark("walk")
        yield from s.hold(0.2, left_click=True)
        yield from s.move(2.0, xy=(0.4, 0.1), body_deg=30.0)
        yield 2.0

    s = run(model_m, script)
    odometry = s.robot.odometry
    assert odometry[:2, 2] == pytest.approx((0.4, 0.1), abs=0.03)
    assert np.rad2deg(np.arctan2(odometry[1, 0], odometry[0, 0])) == pytest.approx(30, abs=2)
    for side in SIDES:  # the hands stay where they are in front of the operator
        assert s.moved(side, "walk")[0] < 0.03


# Faults -----------------------------------------------------------------------------------------


def lose_body(s):
    yield from s.hold(0.5, body_tracked=False)
    s.set(body_tracked=True)


def jump(s):
    yield from s.hold(1.5, chest_shift=(0.3, 0.0, 0.0), shoulder_shift=(0.3, 0.0, 0.0))


def not_a_number(s):
    s.set(spoil={"spine-upper": [float("nan")] * 7, "right-arm-lower": [float("inf")] * 7})
    yield 0.5
    s.set(spoil={})


@pytest.mark.parametrize("fault", [lose_body, jump, not_a_number])
def test_a_loss_during_motion_brings_everything_to_rest(run, model, fault):
    def script(s):
        yield from s.start()
        yield from s.hold(2.5, **GRIPS)
        yield from s.move(0.3, lean=(0.10, 0.0), chest_pitch_deg=15.0)
        s.mark("fault")
        yield from fault(s)
        yield 1.0
        s.mark("over")
        yield from s.move(0.5, right_hand=HAND_FORWARD, left_hand=HAND_FORWARD, lean=(0.2, 0.0), elbow_lift_deg=30.0)
        yield 1.0
        s.mark("open")
        yield from s.hold(0.1, **NO_GRIPS)
        yield from s.hold(2.0, **GRIPS)

    s = run(model, script)
    assert not s.followed("over", "open") and s.followed("open") == ALL
    # It may still brake from 0.3 m/s, after a gap that is noticed 0.2 s late.
    assert s.moved("torso", "fault", "over")[0] < 0.3 * 0.25 + 0.04
    for part in ALL:
        assert s.moved(part, "over", "open") == pytest.approx((0, 0), abs=2e-3)
    motion = joint_motion(s, "over", "open")
    assert max(motion.values()) < 0.5, motion


def close_hands(s, inwards=0.14):
    """Both hands to the chest until an arm is close to something."""
    yield from s.move(1.5, right_hand=(0.25, inwards, -0.30), left_hand=(0.25, -inwards, -0.30))
    for _ in range(400):
        if s.mode.limiter.near_links():
            break
        yield from s.move(1 / 72, right_hand=np.add(s.op.right_hand, (-0.001, 0.0005, 0.0)),
                          left_hand=np.add(s.op.left_hand, (-0.001, -0.0005, 0.0)))
    else:
        raise AssertionError("no arm came close")


@pytest.mark.parametrize("fault", [NO_GRIPS, {"body_tracked": False}], ids=["released", "body lost"])
def test_nothing_moves_without_a_grip_or_a_body_also_when_an_arm_is_close(run, model, fault):
    def script(s):
        yield from s.start()
        yield from s.hold(2.5, **GRIPS)
        yield from close_hands(s)
        yield from s.hold(2.0, **fault)  # an arm goes on for a second without a body
        s.mark("rest")
        yield 5.0

    s = run(model, script)
    # A hand that went too near its own chest has been taken back to the limit.
    assert not s.followed("rest") and s.mode.limiter.nearest[0].distance < NEAR_COLLISION_M + 0.001
    motion = joint_motion(s, "rest")
    assert max(motion.values()) < 0.5, motion


def test_a_robot_that_reports_nothing_holds_everything_until_a_new_squeeze(run, model):
    def script(s):
        yield from s.start()
        yield from s.hold(2.5, right_stick=(0.0, 0.5), **GRIPS)
        s.robot.publishes = False
        yield 0.25
        s.mark("old")
        yield 0.5
        s.mark("braked")
        yield from s.move(0.5, right_hand=(0.45, 0.0, 0.0), left_hand=(0.45, 0.0, 0.0), lean=(0.2, 0.0))
        s.mark("back")
        s.robot.publishes = True
        yield 1.0
        s.mark("open")
        yield from s.hold(0.1, right_stick=(0.0, 0.0), **NO_GRIPS)
        yield from s.hold(1.0, **GRIPS)
        s.mark("stick")
        yield from s.hold(0.5, right_stick=(0.0, 0.5))

    for options in ({}, {"base_speed": 0.0}):
        s = run(model, script, **options)
        assert not s.followed("old", "open") and s.followed("open") == ALL
        assert not np.any([sent.targets.base_velocity for sent in s.between("old", "stick")])
        assert np.any([sent.targets.base_velocity for sent in s.between("stick")]) == (not options)
        for part in ALL:
            assert s.moved(part, "braked", "open")[0] < 1e-3, part
        assert s.note_at("back") == body_control.STATE_IS_OLD and s.note_at("open") == body_control.SQUEEZE_AGAIN


def test_b_during_the_ready_pose_leaves_nothing_moving(run, model):
    def script(s):
        s.robot.ready_s = 1.0
        yield from s.move(0.4, right_hand=(0.6, 0, 0), left_hand=(0.6, 0, 0))
        yield from s.press_a()
        yield 0.7
        yield from s.hold(0.1, right_b=True)
        yield from s.hold(1.0, right_b=False, **GRIPS)

    s = run(model, script)
    assert len(s.robot.events("ready.cancel")) == 1 and not s.sent and s.robot.following is None


def test_a_part_that_the_robot_gave_up_goes_on(run, model):
    """The real limits begin again from the measured pose, and so do the elbows."""
    def script(s):
        yield from s.start()
        yield from s.hold(1.0, **GRIPS)
        yield from s.move(0.4, right_hand=HAND_FORWARD)
        s.mark("ended")
        s.robot.end_part("right_arm")
        yield 0.3
        s.mark("back")
        yield 1.0

    s = run(model, script)
    assert len(s.robot.events("stream.create")) == 2 and s.followed("back") == ALL
    assert_close(s.robot.poses[RIGHT_ARM], s.sent[-1].pose("right"), 0.01, 2)
    assert max(joint_motion(s, "ended", "back").values()) < 15, "the arm swung"


# Limits of the arms ------------------------------------------------------------------------------


def arm_deg(s, model, side, joint, first=None, last=None):
    start, end = s.marks[first] if first else 0.0, s.marks[last] if last else np.inf
    index = model.joint_names.index(f"{side}_arm_{joint}")
    return np.rad2deg([q[index] for t, q in s.robot.joint_history if start < t <= end])


@pytest.mark.parametrize("disable", [set(), {"elbow"}], ids=["elbows", "no elbows"])
def test_the_elbows_stay_below_the_shoulders_when_the_hands_go_above_them(run, model, disable):
    """Beyond that the arm loses a direction, and the robot stops itself."""
    def script(s):
        yield from s.start()
        yield from s.hold(1.0, **GRIPS)
        yield from s.move(2.0, right_hand=(0.1, -0.45, 0.25), left_hand=(0.1, 0.45, 0.25))
        yield 2.0
        s.mark("above")
        yield from s.move(2.0, right_hand=HAND_REST, left_hand=HAND_REST)
        yield 1.0

    s = run(model, script, disable={"torso", *disable})
    for side, sign in (("right", 1), ("left", -1)):
        assert (sign * arm_deg(s, model, side, 1)).min() == pytest.approx(-80, abs=0.5)
        above = [sent for sent in s.sent if sent.time <= s.marks["above"]][-1]
        assert above.pose(side)[2, 3] > s.robot.poses[f"link_{side}_arm_0"][2, 3] + 0.1
        for sent in (above, s.sent[-1]):
            assert_close(sent.measured[LINKS[side]], sent.pose(side), 0.02, 3)


def test_an_arm_that_starts_outside_its_limits_is_not_given_up(run, model):
    """The robot would end its command without a message. The limit closes behind the arm when it comes in."""
    def script(s):
        s.robot.stuck_deg = {"right_arm_1": -88.0, "right_arm_3": -60.0}
        yield from s.start()
        yield 5.0
        s.mark("a")
        yield from s.start()  # the first right A says that an arm stays away
        yield 1.0
        s.mark("squeeze")
        yield from s.hold(1.0, right_squeeze=1.0)
        yield from s.move(1.0, elbow_lift_deg=-40.0)  # the robot's elbow is above the operator's and stays so
        yield 2.0

    s = run(model, script, disable={"torso"})
    assert s.note_at("a") == body_control.ARMS_NOT_READY
    assert arm_deg(s, model, "right", 1, "a", "squeeze").max() < -81 and arm_deg(s, model, "right", 1)[-1] > -70
    assert len(s.robot.events("stream.create")) == 1
    assert s.robot.command_limits[0][model.joint_names.index("right_arm_1")] == pytest.approx(np.deg2rad(-80))


@pytest.mark.parametrize("side", ["right", "left"])
@pytest.mark.parametrize("angle", [-20.0, -5.0])
def test_an_arm_that_is_held_straight_never_starts(run, model, side, angle):
    """It gave a fault at once, and again after each right A."""
    def script(s):
        s.robot.stuck_deg = {f"{side}_arm_3": angle}
        for attempt in ("first", "second"):
            yield from s.start()
            yield from s.hold(5.0, **GRIPS)
            s.mark(attempt)
            yield from s.hold(0.2, **NO_GRIPS)
        s.robot.stuck_deg = {}
        yield from s.start()
        yield from s.hold(0.5, **GRIPS)

    s = run(model, script)
    assert s.note_at("first") == s.note_at("second") == body_control.ARM_IS_STRAIGHT
    assert not s.robot.events("reset_fault") and not s.robot.fault
    assert min(sent.time for sent in s.sent) > s.marks["second"] and s.followed("second") == ALL


def test_a_wrist_that_starts_in_line_is_not_given_up_either(run):
    def script(s):
        s.robot.stuck_deg = {"right_arm_5": 3.0}
        yield from s.start()
        yield from s.hold(1.0, right_squeeze=1.0)
        yield from s.move(1.0, right_hand=HAND_FORWARD)
        yield 1.0

    s = run(RobotModel("a"), script, disable={"torso"})
    assert len(s.robot.events("stream.create")) == 1 and "right" in s.sent[-1].following


def turn_fast(s):
    yield from s.move(0.5, body_deg=40.0)


def turn_far(s):
    yield from s.move(2.0, body_deg=90.0)


def lean_over_the_hands(s):  # which stay where they are
    yield from s.move(1.5, lean=(0.22, 0.0), right_hand=np.add(s.op.right_hand, (-0.22, 0.0, 0.0)),
                      left_hand=np.add(s.op.left_hand, (-0.22, 0.0, 0.0)))


def arm_to_torso(s, model, first):
    """The smallest distance since a mark (m)."""
    distances = SelfDistance(model.dynamics, model.joint_names)
    return min(pair.distance for t, q in s.robot.joint_history[::3] if t > s.marks[first]
               for pair in distances.nearest(q) if None in map(arm_side, pair.links))


@pytest.mark.parametrize("motion", [turn_fast, turn_far, lean_over_the_hands])
def test_the_arms_stay_away_from_the_torso(run, model, motion):
    """The hands are measured from the shoulders, so they come closer whenever the torso cannot keep up."""
    def script(s):
        yield from s.start()
        yield from s.hold(2.5, **GRIPS)
        yield from s.move(1.0, right_hand=np.add(s.op.right_hand, (-0.02, 0.06, 0.0)))
        yield 1.0
        s.mark("motion")
        yield from motion(s)
        yield 2.5
        s.mark("end")

    s = run(model, script)
    assert 0.035 < arm_to_torso(s, model, "motion") < 0.06
    yaw = np.rad2deg(lean_and_yaw(s.sent[-1].targets.torso[:3, :3])[2])
    assert yaw == pytest.approx({turn_fast: 40, turn_far: 45, lean_over_the_hands: 0}[motion], abs=1)
    assert body_control.ARM_IS_CLOSE in [status.get("note") for _, status in s.statuses]
    # Folded this far, the arms of Model A are also close to a posture that the robot does not allow.
    assert (s.note_at("end") in (body_control.ARM_IS_CLOSE, body_control.NEAR_SINGULAR)) == (motion is not turn_fast)


def reach_for_the_chest(s):
    yield from s.move(1.0, right_hand=(0.02, 0.15, -0.25))


def snatch_to_the_chest(s):
    yield from s.move(0.25, right_hand=(0.02, 0.15, -0.25), left_hand=(0.02, -0.15, -0.25))


def elbows_out_over_the_lap(s):
    yield from s.move(2.0, right_hand=np.add(HAND_REST, (-0.05, 0, -0.15)),
                      left_hand=np.add(HAND_REST, (-0.05, 0, -0.15)))
    yield 1.5
    yield from s.move(1.0, lean=(0.2, 0.0), right_hand=np.add(s.op.right_hand, (-0.2, 0, 0)),
                      left_hand=np.add(s.op.left_hand, (-0.2, 0, 0)), elbow_lift_deg=80)


@pytest.mark.parametrize("motion", [reach_for_the_chest, snatch_to_the_chest, turn_fast, lean_over_the_hands,
                                    elbows_out_over_the_lap])
def test_the_arms_stay_away_from_the_torso_of_a_robot_that_is_late(run, model, monkeypatch, motion):
    """An impedance-controlled robot is so far behind that its measured distances come too late for a brake."""
    monkeypatch.setattr(JointedRobot, "arm_delay_s", 0.5)
    monkeypatch.setattr(JointedRobot, "torso_delay_s", 0.25)

    def script(s):
        yield from s.start()
        yield from s.hold(2.5, **GRIPS)
        s.mark("motion")
        yield from motion(s)
        yield 3.0

    s = run(model, script)
    assert 0.03 < arm_to_torso(s, model, "motion") < 0.12


def lean_back_with_the_hands(s):
    yield from s.move(1.5, lean=(0.2, 0.0), right_hand=(0.16, 0.10, -0.30), left_hand=(0.16, -0.10, -0.30))
    yield 1.5
    s.mark("motion")
    yield from s.move(0.7, lean=(-0.1, 0.0))


def test_the_hands_wait_for_a_torso_that_is_later_than_the_arms(run, model, monkeypatch):
    """Next to where the torso will be there is room, but it is still in the way."""
    monkeypatch.setattr(JointedRobot, "arm_delay_s", 0.1)
    monkeypatch.setattr(JointedRobot, "torso_delay_s", 0.5)

    def script(s):
        yield from s.start()
        yield from s.hold(2.5, **GRIPS)
        yield from lean_back_with_the_hands(s)
        yield 3.0

    s = run(model, script)
    assert 0.03 < arm_to_torso(s, model, "motion") < 0.06
    torso = [sent.targets.torso[0, 3] for sent in s.between("motion")]
    assert torso[0] - torso[-1] > {"a": 0.09, "m": 0.2}[model.name]


def test_only_the_arm_that_is_close_turns_its_elbow(run, model):
    def script(s):
        yield from s.start()
        yield from s.hold(2.5, **GRIPS)
        s.mark("still")
        yield from s.move(2.5, right_hand=np.add(s.op.right_hand, (-0.12, 0.18, 0.0)))
        yield 4.0

    s = run(model, script, disable={"torso"})
    assert "right" in s.mode.limiter.near_arms()
    motion = joint_motion(s, "still")
    left = {name: degrees for name, degrees in motion.items() if name.startswith("left")}
    # With the wrist of version 1.3 the right hand may reach the left arm, which then gives way a little.
    assert max(left.values()) < (0.5 if model.name == "a" else 6.0), left


def test_a_retreat_never_takes_the_arms_closer_to_each_other(run, model_m, monkeypatch):
    def script(s):
        yield from s.start()
        yield from s.hold(2.5, **GRIPS)
        yield from s.move(1.5, right_hand=(0.35, 0.10, -0.25), left_hand=(0.35, -0.10, -0.25))
        yield 4.0

    def distances(s):
        measure = SelfDistance(model_m.dynamics, model_m.joint_names)
        return np.array([measure.of_arm("right", q) for _, q in s.robot.joint_history[::10]])

    retreating = distances(run(model_m, script, disable={"torso"}))
    monkeypatch.setattr(ElbowHint, "retreat", lambda self, *_: (self.angle, 0.0))
    holding = distances(run(model_m, script, disable={"torso"}))
    assert holding.min() < 0.05, "the arms never came close"
    assert (retreating >= holding - 2e-3).all()


@pytest.mark.parametrize("lift", [-30.0, 45.0])
def test_the_elbows_never_bring_the_arms_closer_than_the_fixed_posture(run, model, lift):
    """Two hands come together from far apart, in steps, as for one object."""
    def script(s):
        yield from s.start()
        yield from s.hold(2.5, **GRIPS)
        for inwards in (0.05, 0.10, 0.15, 0.20):
            yield from s.move(1.0, right_hand=(0.35, inwards, -0.2), left_hand=(0.35, -inwards, -0.2),
                              elbow_lift_deg=lift)
            yield 3.0
            s.mark(inwards)

    def at_marks(s):
        measure = SelfDistance(model.dynamics, model.joint_names)
        joints = [[q for t, q in s.robot.joint_history if t <= time][-1] for time in s.marks.values()]
        return np.array([min(pair.distance for pair in measure.nearest(q)
                             if set(map(arm_side, pair.links)) == {"right", "left"}) for q in joints])

    hint = at_marks(run(model, script, disable={"torso"}))
    fixed = at_marks(run(model, script, disable={"torso", "elbow"}))
    near = np.minimum(hint, fixed) < 0.05
    assert near.any(), "the arms never came close"
    assert (hint >= fixed - 0.01)[near].all(), (hint, fixed)


def test_a_wild_operator_never_breaks_a_limit(run, model):
    """Random motions, buttons and faults. assert_safe() checks every command."""
    rng = np.random.default_rng(3)

    def script(s):
        yield from s.start()
        for _ in range(40):
            s.set(**{name: bool(rng.random() < 0.15) for name in ("left_y", "left_click")},
                  **{name: float(rng.random() < 0.8) for name in ("right_squeeze", "left_squeeze")},
                  **{name: bool(rng.random() < 0.9) for name in ("right_tracked", "left_tracked", "body_tracked",
                                                                 "head_tracked")},
                  right_stick=tuple(rng.uniform(-1, 1, 2) * (rng.random() < 0.3)))
            s.link = rng.random() < 0.95
            yield from s.move(
                rng.uniform(0.1, 0.6), right_hand=rng.uniform((-0.1, -0.4, -0.5), (0.5, 0.2, 0.4)),
                left_hand=rng.uniform((-0.1, -0.2, -0.5), (0.5, 0.4, 0.4)), lean=rng.uniform(-0.3, 0.3, 2),
                chest_pitch_deg=rng.uniform(-30, 70), neck_deg=rng.uniform(-90, 90),
                body_deg=rng.uniform(-60, 60) * (rng.random() < 0.3),
                elbow_lift_deg=rng.uniform(-30, 90), xy=rng.uniform(-0.3, 0.3, 2))

    s = run(model, script)
    assert set().union(*(sent.following for sent in s.sent)) == ALL
    assert np.any([sent.targets.base_velocity for sent in s.sent])


# Rate, time, dry run -------------------------------------------------------------------------------


def test_commands_go_out_at_30_hz_and_a_tick_leaves_time_to_spare(run, model):
    def script(s):
        yield from s.start()
        yield from s.hold(1.0, **GRIPS)
        s.mark("a")
        yield from s.move(2.0, right_hand=HAND_FORWARD, lean=(0.05, 0.0), elbow_lift_deg=60.0, neck_deg=20.0)

    s = run(model, script)
    assert len(s.between("a")) == pytest.approx(60, abs=2)
    ticks = np.array(s.tick_seconds) * 1000
    print(f"\n{model.name}: ms per tick: median {np.median(ticks):.2f}, 95 % {np.percentile(ticks, 95):.2f}, "
          f"max {ticks.max():.2f}")
    # Every second tick builds a command, so two of them belong together. This is computing time, which also grows on a
    # busy machine, but not as much as the time on the clock.
    pairs = ticks[:len(ticks) // 2 * 2].reshape(-1, 2).sum(axis=1)
    assert (np.median(pairs) < 1000 / 60 and np.percentile(ticks, 90) < 1000 / 60) or "CI" in os.environ


def test_a_dry_run_prints_targets_from_any_posture(run, model, caplog):
    """The robot is not moved to the ready pose, so everything begins where it is: here with all joints at 0."""
    def script(s):
        yield from s.start()
        yield from s.hold(2.5, **GRIPS)
        yield from s.move(0.5, right_hand=HAND_FORWARD, chest_pitch_deg=60.0)
        yield 2.0

    with caplog.at_level(logging.INFO):
        s = run(model, script, dry_run=True)
    lines = [record.message for record in caplog.records if "following: left, right, torso" in record.message]
    assert not s.sent and not s.robot.events("ready.start") and len(lines) >= 4
    print("", *lines[::2], sep="\n")
    for word in ("torso x", "right hand", "head", "base"):
        assert word in lines[-1]

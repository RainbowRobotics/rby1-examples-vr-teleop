"""The operator's elbow as a posture of the robot arm, checked with the SDK's own kinematics."""
import time

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

import arm_model
from arm_model import SIGN
from arm_limits import ArmLimits
from body_command import NearPair
from elbow_hint import (ARMS_FADED, ARMS_FOLLOWED, LIMIT_MARGIN, RETREAT_SPEED, SHORT_GAP_S, SWIVEL_SPEED, ArmGeometry,
                        ElbowHint, swivel_angle, swivel_axes, unit, wrapped)
from grip_control import T_conv, pose_to_se3
from webxr_packet import to_unity_axes

DT = 1 / 60
CASES = [(wrist, side) for wrist in ("1.2", "1.3") for side in ("right", "left")]
every_arm = pytest.mark.parametrize("wrist, side", CASES)


class Rig:
    """One robot arm in its ready pose and an operator whose hand and elbow can be moved."""

    def __init__(self, wrist="1.3", side="right"):
        self.dyn_robot, self.names = arm_model.load(wrist)
        self.sign = SIGN[side]
        self.limits = ArmLimits(self.dyn_robot, self.names, side)
        self.arm = ArmGeometry(self.dyn_robot, self.names, side, self.limits)
        self.hint = ElbowHint(self.dyn_robot, self.names, side, self.limits)
        self.state = self.dyn_robot.make_state(["base", "link_torso_5", f"link_{side}_arm_3", f"link_{side}_arm_6"],
                                               self.names)
        self.measured = np.radians([0, 15 * self.sign, 0, -120, 0, 30, 0])
        self.hand = self.hand_pose(self.measured)
        self.shoulder, self.outward = np.array([0, 0.2 * self.sign, 1.3]), np.array([0, self.sign, 0.0])
        self.wrist = self.shoulder + [0.35, 0, -0.2]
        self.bend = 0.2  # m, of the elbow from the line shoulder-wrist
        self.lift = 0.0  # rad, of the elbow outwards from its start below the arm
        self.engaged, self.near, self.visible = True, False, True
        self.nearest = []
        # Nothing in this model can collide, so a test says how the distance depends on the elbow.
        self.near_what, self.hint.distances = lambda lifted: lifted, self

    def of_arm(self, side, joint_positions):
        assert side == self.hint.side
        return self.near_what(self.lifted(joint_positions[self.arm.indices]))

    def let_arm_5_through(self):
        """Its limit is open for an arm that has started from outside."""
        self.limits.start(np.radians([0, 0, 0, -90, 0, -85, 0]))

    def place(self, joints):
        positions = np.zeros(len(self.names))
        positions[self.arm.indices] = joints
        self.state.set_q(positions)
        self.dyn_robot.compute_forward_kinematics(self.state)
        return positions

    def hand_pose(self, joints):
        """base -> link_*_arm_6 by the SDK."""
        self.place(joints)
        return self.dyn_robot.compute_transformation(self.state, 0, 3)

    def elbow_position(self, joints):
        self.place(joints)
        return self.dyn_robot.compute_transformation(self.state, 1, 2)[:3, 3]

    @property
    def torso(self):
        self.place(np.zeros(7))
        return self.dyn_robot.compute_transformation(self.state, 0, 1)

    def operator(self):
        axis = unit(self.wrist - self.shoulder)
        angle = (self.lift - np.pi / 2) * self.sign
        zero, quarter = swivel_axes(axis, self.outward)
        elbow = ((self.shoulder + self.wrist) / 2 + self.bend * (np.cos(angle) * zero + np.sin(angle) * quarter))
        return self.shoulder, elbow, self.wrist, self.outward

    def tick(self, dt=DT):
        body = self.operator() if self.visible else (None,) * 4
        return self.hint.update(*body, self.hand, self.torso, self.place(self.measured), self.engaged, self.near,
                                self.nearest, dt)

    def hold(self, seconds):
        for _ in range(round(seconds / DT)):
            joints = self.tick()
        return joints

    def lifted(self, joints):
        """How far the robot's elbow has turned outwards from the ready pose."""
        ready = np.radians([0, 15 * self.sign, 0, -120, 0, 30, 0])
        return self.sign * wrapped(self.arm.swivel(joints) - self.arm.swivel(ready))


def random_joints(arm, rng):
    joints = rng.uniform(arm.lower, arm.upper)
    joints[3] = rng.uniform(-2.6, -0.5)
    return joints


@every_arm
def test_joints_put_the_hand_and_the_elbow_where_asked(wrist, side):
    rig, rng = Rig(wrist, side), np.random.default_rng(0)
    for _ in range(300):
        start, angle = random_joints(rig.arm, rng), rng.uniform(-3, 3)
        in_torso = np.linalg.inv(rig.torso) @ rig.hand_pose(start)
        np.testing.assert_allclose(rig.arm.joints(in_torso, rig.arm.swivel(start), start), start, atol=1e-4)
        turned = rig.arm.joints(in_torso, angle, start)
        np.testing.assert_allclose(np.linalg.inv(rig.torso) @ rig.hand_pose(turned), in_torso, atol=1e-6)
        elbow = rig.elbow_position(turned)
        assert abs(wrapped(swivel_angle(rig.arm.shoulder, elbow, in_torso[:3, 3], rig.arm.outward) - angle)) < 1e-6


@every_arm
def test_hand_that_the_arm_cannot_reach_has_no_joints(wrist, side):
    rig = Rig(wrist, side)
    joints = rig.hold(0.1)
    for distance in (0.0, 2.0):
        rig.hand[:3, 3] = (rig.torso @ np.r_[rig.arm.shoulder + [distance, 0, 0], 1])[:3]
        np.testing.assert_array_equal(rig.tick(), joints)


@every_arm
def test_first_squeeze_after_right_a_does_not_turn_the_elbow(wrist, side):
    rig = Rig(wrist, side)
    rig.lift = np.radians(50)  # unlike the robot's
    np.testing.assert_allclose(rig.hold(1.0), rig.measured, atol=1e-5)


@every_arm
@pytest.mark.parametrize("degrees", [10, 25, -10])
def test_elbow_follows_and_the_hand_stays(wrist, side, degrees):
    rig = Rig(wrist, side)
    rig.hold(0.2)
    rig.lift = np.radians(degrees)
    joints = rig.hold(1.0)
    assert np.degrees(rig.lifted(joints)) == pytest.approx(degrees, abs=0.2)
    np.testing.assert_allclose(rig.hand_pose(joints), rig.hand, atol=1e-6)


def test_elbow_follows_while_the_hand_moves():
    rig = Rig("1.3")
    rig.hold(0.2)
    rig.lift, start = np.radians(25), rig.hand.copy()
    for i in range(120):
        rig.hand[:3, 3] = start[:3, 3] + np.array([0.07, 0.03, 0.05]) * np.sin(2.5 * i * DT)
        joints = rig.tick()
        np.testing.assert_allclose(rig.hand_pose(joints), rig.hand, atol=1e-6)
    assert np.degrees(rig.lifted(joints)) == pytest.approx(25, abs=0.5)


@every_arm
def test_browser_elbow_that_goes_out_takes_the_robot_elbow_out(wrist, side):
    """From the axes of the browser, through the packet's, to the joints."""
    rig = Rig(wrist, side)

    def through_the_packet(point):  # browser: x right, y up, z back
        pose = to_unity_axes(([-point[1], point[2], -point[0]], R.identity()))
        return (T_conv.T @ pose_to_se3(pose["position"], pose["rotation"]))[:3, 3]

    robot_axes = rig.operator
    rig.operator = lambda: tuple(through_the_packet(point) for point in robot_axes())
    before = rig.hold(0.2)
    rig.lift = np.radians(20)
    after = rig.hold(1.0)
    assert rig.sign * (rig.elbow_position(after) - rig.elbow_position(before))[1] > 0.03
    assert rig.sign * (after - before)[1] > np.radians(5)  # right_arm_1 goes down, left_arm_1 up


@every_arm
def test_inward_request_stops_at_the_joint_limit_and_does_not_wind_up(wrist, side):
    rig = Rig(wrist, side)
    rig.hold(0.2)
    rig.lift = np.radians(-60)
    joints = rig.hold(3.0)
    assert np.degrees(rig.lifted(joints)) == pytest.approx(-12.5, abs=1)
    assert rig.arm.limit_violation(joints) == 0
    assert abs(joints[1]) == pytest.approx(LIMIT_MARGIN - np.radians(1), abs=np.radians(0.1))
    np.testing.assert_allclose(rig.hand_pose(joints), rig.hand, atol=1e-6)
    rig.lift = 0.0
    rig.hold(1 / 60)
    assert np.degrees(rig.lifted(rig.hold(0.1))) > -10


def test_hand_that_takes_a_joint_to_its_limit_turns_the_elbow_out():
    rig = Rig()
    rig.hold(0.2)
    rig.engaged = False
    for _ in range(60):
        rig.hand[1, 3] += 0.2 * DT  # across the chest
        joints = rig.tick()
    assert rig.lifted(joints) > np.radians(5)
    assert rig.arm.limit_violation(joints) < np.radians(0.5)


def test_elbow_speed_is_limited():
    rig = Rig()
    last = rig.hold(0.2)
    rig.lift = np.radians(90)
    for _ in range(60):
        joints = rig.tick()
        assert abs(rig.lifted(joints) - rig.lifted(last)) <= SWIVEL_SPEED * DT + 1e-6
        last = joints


@every_arm
def test_measured_joints_do_not_pull_the_target_along(wrist, side):
    rig = Rig(wrist, side)
    joints = rig.hold(0.2)
    rig.measured = rig.measured + np.radians([4, 5, -4, 3, 5, -4, 6])
    np.testing.assert_allclose(rig.hold(30), joints, atol=1e-6)


def test_releasing_the_grip_keeps_the_angle_and_the_next_squeeze_the_offset():
    rig = Rig()
    rig.hold(0.2)
    rig.lift = np.radians(25)
    joints = rig.hold(1.0)
    rig.engaged, rig.lift = False, np.radians(5)
    np.testing.assert_allclose(rig.hold(1.0), joints, atol=1e-5)
    rig.engaged = True
    assert abs(rig.lifted(rig.tick()) - rig.lifted(joints)) <= SWIVEL_SPEED * DT + 1e-6
    assert np.degrees(rig.lifted(rig.hold(1.5))) == pytest.approx(5, abs=0.2)


def test_right_a_pairs_the_elbows_again():
    rig = Rig()
    rig.hold(0.2)
    rig.lift = np.radians(25)
    rig.hold(1.0)
    rig.hint.reset()
    rig.engaged = False
    assert rig.tick() is None
    rig.engaged = True
    np.testing.assert_allclose(rig.hold(1.0), rig.measured, atol=1e-5)


def test_lost_body_keeps_the_angle_until_a_new_squeeze():
    rig = Rig("1.2")
    rig.hold(0.2)
    rig.lift = np.radians(25)
    rig.hold(1.0)
    rig.hint.hold()
    rig.visible, rig.lift = False, 0.0
    for _ in range(60):
        rig.hand[0, 3] += 0.1 * DT
        joints = rig.tick()
    np.testing.assert_allclose(rig.hand_pose(joints), rig.hand, atol=1e-6)  # recomputed for the moving hand
    assert np.degrees(rig.lifted(joints)) == pytest.approx(25, abs=0.2)
    rig.visible = True
    assert np.degrees(rig.lifted(rig.hold(1.0))) == pytest.approx(25, abs=0.2)
    rig.engaged = False
    rig.tick()
    rig.engaged = True
    assert np.degrees(rig.lifted(rig.hold(1.5))) == pytest.approx(0, abs=0.2)


@pytest.mark.parametrize("gap, follows", [(DT, True), (SHORT_GAP_S - DT, True), (0.5, False), (2.0, False)])
def test_only_a_short_gap_is_bridged_without_a_new_squeeze(gap, follows):
    rig = Rig()
    rig.hold(0.2)
    rig.visible = False
    rig.hold(gap)
    rig.visible, rig.lift = True, np.radians(25)
    assert np.degrees(rig.lifted(rig.hold(1.5))) == pytest.approx(25 if follows else 0, abs=0.2)


def test_without_a_body_the_fixed_posture_stays_for_the_whole_squeeze():
    rig = Rig()
    rig.visible = False
    assert rig.hold(0.5) is None
    rig.visible = True
    assert rig.hold(0.5) is None
    rig.engaged = False
    assert rig.tick() is None
    rig.engaged = True
    assert rig.tick() is not None


def test_a_value_that_is_not_finite_counts_as_missing():
    rig = Rig()
    joints = rig.hold(0.2)
    rig.wrist = rig.wrist * np.nan
    assert np.all(np.isfinite(rig.tick()))
    np.testing.assert_allclose(rig.hold(1.0), joints, atol=1e-6)


@pytest.mark.parametrize("bend, share", [(0.04, 0.0), (0.075, 0.5), (0.12, 1.0)])
def test_straighter_arm_leads_the_elbow_more_slowly(bend, share):
    rig = Rig()
    rig.hold(0.2)
    rig.bend, rig.lift = bend, np.radians(90)
    start = rig.lifted(rig.hint.joints)
    assert rig.lifted(rig.hold(0.5)) - start == pytest.approx(share * SWIVEL_SPEED * 0.5, abs=0.01)


def test_squeeze_with_a_straight_arm_pairs_the_elbows_once_it_bends():
    rig = Rig()
    rig.bend, rig.lift = 0.02, np.radians(70)
    joints = rig.hold(0.5)
    rig.bend = 0.2
    np.testing.assert_allclose(rig.hold(0.5), joints, atol=1e-6)
    rig.lift += np.radians(10)
    assert np.degrees(rig.lifted(rig.hold(1.0))) == pytest.approx(10, abs=0.2)


def test_operator_arm_that_points_sideways_does_not_lead():
    rig = Rig()
    joints = rig.hold(0.2)
    rig.wrist = rig.shoulder + 0.4 * unit(np.array([0.05, rig.sign, 0.05]))
    np.testing.assert_allclose(rig.hold(1.0), joints, atol=1e-6)


@every_arm
def test_robot_hand_that_passes_the_sideways_direction_does_not_spin_the_elbow(wrist, side):
    rig = Rig(wrist, side)
    reach = 0.42
    direction = lambda angle: unit(np.array([np.sin(angle), rig.sign * np.cos(angle), -0.03]))
    # A forearm-aligned hand, which the wrist can reach all along the way.
    rig.measured = np.radians([0, 60 * rig.sign, 0, -80, 0, 20, 0])
    rotation = rig.hand_pose(rig.measured)[:3, :3]
    rig.hand[:3, :3] = rotation
    last = None
    for angle in np.radians(np.linspace(35, -10, 240)):
        rig.hand[:3, 3] = (rig.torso @ np.r_[rig.arm.shoulder + reach * direction(angle), 1])[:3]
        joints = rig.tick()
        elbow = rig.arm.elbow_and_wrist(joints)[0]
        if last is not None:
            # An elbow that flips jumps by more than 0.3 m. On the way the hint gives way to a wrist of version 1.2 that
            # winds up: the elbow goes to the fixed posture and back as fast as the joints can, 19 mm in a tick.
            assert np.linalg.norm(elbow - last) < 0.02
        last = elbow


def test_wrist_in_line_fades_the_hint_and_never_jumps():
    """At right_arm_5 = 0 a wrist of version 1.2 turns right_arm_4 and right_arm_6 at any motion of the elbow."""
    rig = Rig("1.2")
    rig.let_arm_5_through()
    rig.measured = np.radians([0, -15, 0, -100, 0, 25, 0])
    rig.hand = rig.hand_pose(rig.measured)
    last = rig.hold(0.2)
    rig.lift = np.radians(20)
    turn = R.from_euler("y", -50 * DT, degrees=True).as_matrix()
    fading = []
    for _ in range(60):  # through arm_5 = 0 to the other side
        rig.hand[:3, :3] = rig.hand[:3, :3] @ turn
        joints = rig.tick()
        assert np.all(np.abs(joints - last) <= rig.arm.speed * DT + 1e-9)
        rig.measured = last = joints
        fading.append(rig.hint.fading)
    assert fading[0] == 0 and max(fading) == 1
    joints = rig.hold(2.0)  # the hand stops and the hint is back
    assert rig.hint.fading == 0
    np.testing.assert_allclose(rig.hand_pose(joints), rig.hand, atol=1e-6)
    aligned = np.radians([0, -15, 0, -100, 0, 0, 0])
    assert rig.arm.wrist_freedom(aligned) == pytest.approx(0, abs=1e-6)
    assert rig.arm.wrist_freedom(aligned + np.radians([0, 0, 0, 0, 0, 7.5, 0])) == pytest.approx(0.5)
    assert Rig("1.3").arm.wrist_freedom(aligned) == 1


@every_arm
def test_near_collision_turns_the_elbow_out_slowly_and_does_not_swing_back(wrist, side):
    rig = Rig(wrist, side)
    rig.hold(0.2)
    rig.near = True
    start = rig.lifted(rig.tick())
    joints = rig.hold(0.5)
    retreat = rig.lifted(joints) - start
    assert retreat == pytest.approx(RETREAT_SPEED * 0.5, rel=0.1)
    rig.near = False
    assert rig.lifted(joints) - rig.lifted(rig.hold(0.2)) < np.radians(1.5)
    assert np.degrees(rig.lifted(rig.hold(5))) == pytest.approx(0, abs=0.2)  # the operator leads again


@every_arm
def test_near_collision_turns_the_elbow_only_where_that_helps(wrist, side):
    for near_what, degrees in ((lambda lifted: -lifted, -5), (lambda lifted: 0.0, 0)):
        rig = Rig(wrist, side)
        rig.hold(0.2)
        rig.near, rig.near_what = True, near_what
        joints = rig.hold(0.25)
        assert np.degrees(rig.lifted(joints)) == pytest.approx(degrees, abs=0.5)
        rig.near, rig.lift = False, np.radians(20)
        if degrees:  # the side it has left opens slowly, also for an operator who wants to go there
            assert np.degrees(rig.lifted(rig.hold(0.5))) == pytest.approx(degrees + 2.5, abs=1)
        assert np.degrees(rig.lifted(rig.hold(6))) == pytest.approx(20, abs=0.2)


def between_arms(distance, link=4):
    return [NearPair(tuple(f"link_{side}_arm_{link}" for side in ("right", "left")), (np.zeros(3),) * 2, distance)]


@every_arm
def test_arms_that_are_close_get_the_fixed_posture_and_later_the_operator_back(wrist, side):
    rig = Rig(wrist, side)
    rig.nearest = between_arms(ARMS_FOLLOWED)
    rig.hold(0.2)
    rig.lift = np.radians(30)
    joints = rig.hold(1.5)
    assert np.degrees(rig.lifted(joints)) == pytest.approx(30, abs=0.2)
    for distance, seconds, expected in ((ARMS_FADED, 3.0, rig.arm.fixed_posture), (ARMS_FOLLOWED, 4.0, joints)):
        rig.nearest, last = between_arms(distance), rig.hint.joints
        for _ in range(round(seconds / DT)):
            now = rig.tick()
            assert np.abs(now - last).max() <= SWIVEL_SPEED * DT + 1e-9
            last = now
        np.testing.assert_allclose(last, expected, atol=1e-3)


@every_arm
def test_halfway_between_near_and_apart_half_of_the_hint_is_left(wrist, side):
    rig = Rig(wrist, side)
    rig.hold(0.2)
    rig.nearest = between_arms((ARMS_FADED + ARMS_FOLLOWED) / 2)
    np.testing.assert_allclose(rig.hold(3.0), (rig.measured + rig.arm.fixed_posture) / 2, atol=1e-3)


def test_arms_that_close_in_fast_give_way_before_they_are_near():
    rig, still = Rig(), Rig()
    for each in (rig, still):
        each.hold(0.2)
        each.nearest = between_arms(0.4)
        each.tick()
    for distance in np.arange(0.4, 0.25, -0.5 * DT):
        rig.nearest = between_arms(distance)
        rig.tick()
    still.nearest = between_arms(0.25)
    still.tick()
    assert rig.hint.arms_fading > 0.2 and still.hint.arms_fading < 0.1


@pytest.mark.parametrize("wrist, fades", [("1.2", False), ("1.3", True)])
def test_the_front_of_two_hands_counts_only_where_the_elbow_moves_it(wrist, fades):
    rig = Rig(wrist)
    rig.nearest = between_arms(0.0, link=5)
    rig.hold(3.0)
    assert rig.hint.arms_fading == pytest.approx(float(fades))


@pytest.mark.parametrize("stop", [{"engaged": False}, {"visible": False}], ids=["released", "no body"])
@pytest.mark.parametrize("start", [ARMS_FOLLOWED, (ARMS_FADED + ARMS_FOLLOWED) / 2], ids=["apart", "half faded"])
def test_the_other_arm_moves_no_elbow_without_a_grip_and_a_body(stop, start):
    rig = Rig()
    rig.nearest = between_arms(start)
    joints = rig.hold(3.0)
    vars(rig).update(stop)
    for distance in (0.0, 0.5):
        rig.nearest = between_arms(distance)
        np.testing.assert_allclose(rig.hold(2.0), joints, atol=1e-6)


@pytest.mark.parametrize("stop", [{"engaged": False}, {"visible": False}], ids=["released", "no body"])
def test_near_collision_moves_no_elbow_without_a_grip_and_a_body(stop):
    rig = Rig()
    joints = rig.hold(0.2)
    rig.near = True
    vars(rig).update(stop)
    np.testing.assert_allclose(rig.hold(3.0), joints, atol=1e-6)


@every_arm
def test_the_range_behind_a_retreat_is_not_entered_across_180_degrees(wrist, side):
    rig = Rig(wrist, side)
    rig.hold(0.2)
    hint, sign = rig.hint, np.sign(rig.hint.angle)
    hint.angle, hint.inner_limit, hint.offset = sign * np.radians(118), np.radians(120), 0.0
    rig.operator = lambda: (rig.shoulder, *across_180(rig, -sign * np.radians(160)), rig.outward)
    wanted, _ = hint.wanted_angle(tuple(rig.operator()), DT)
    assert np.degrees(wanted) * -sign == pytest.approx(120, abs=1)
    held = rig.arm.joints(np.linalg.inv(rig.torso) @ rig.hand, hint.angle, hint.followed)
    steps = []
    # Only the direction counts here. This angle is beyond the joint limits, where the hint would fade out.
    hint.within_limits, hint.fade_for = lambda step, *_: steps.append(step) or (hint.angle, held), lambda *_: 0.0
    hint.followed = held
    hint.move_towards(wanted, SWIVEL_SPEED, np.linalg.inv(rig.torso) @ rig.hand, rig.measured, DT)
    assert steps[0] * sign < 0, "over 0 degrees, outwards"


def across_180(rig, angle):
    """Elbow and wrist of an operator whose elbow is at this angle."""
    axis = unit(rig.wrist - rig.shoulder)
    zero, quarter = swivel_axes(axis, rig.outward)
    return (rig.shoulder + rig.wrist) / 2 + 0.2 * (np.cos(angle) * zero + np.sin(angle) * quarter), rig.wrist


def test_two_arms_are_fast_enough_for_60_hz():
    rig = Rig("1.2")
    rig.hold(0.2)
    rig.lift = np.radians(-60)  # the longest way: the angle is clipped at a limit in every tick
    body, hand, torso, measured = rig.operator(), rig.hand, rig.torso, rig.place(rig.measured)
    times = []
    for _ in range(300):
        start = time.thread_time()
        rig.hint.update(*body, hand, torso, measured, True, False, [], DT)
        times.append(time.thread_time() - start)
    assert 2 * np.median(times) < DT / 2
    print(f"one arm, clipped: {np.median(times) * 1e3:.2f} ms")


@every_arm
def test_a_late_robot_is_expected_at_the_angle_that_was_sent_as_far_as_the_hint_has_not_faded(wrist, side):
    rig = Rig(wrist, side)
    start = rig.arm.swivel(rig.measured)
    assert rig.hint.expected_angle(rig.place(rig.measured)) == pytest.approx(start)
    rig.hold(0.2)
    rig.lift = np.radians(20)
    rig.hold(1.0)  # the robot itself does not move
    assert abs(rig.hint.angle - start) > np.radians(15)
    assert rig.hint.expected_angle(rig.place(rig.measured)) == pytest.approx(rig.hint.angle)
    rig.hint.arms_fading = 0.5
    assert rig.hint.expected_angle(rig.place(rig.measured)) == pytest.approx((rig.hint.angle + start) / 2)


@pytest.mark.parametrize("side", ["right", "left"])
def test_an_elbow_gives_way_to_a_hand_that_needs_joints_beyond_their_limits(side):
    """In a simulator the robot otherwise kept a hand 19 cm away from its target."""
    mirror = np.ones(7) if side == "right" else np.array([1, -1, -1, 1, -1, 1, -1])
    rig = Rig("1.3", side)
    rig.measured = np.radians([-34, -7, -14, -109, 19, 49, 20]) * mirror
    start = rig.hand = rig.hand_pose(rig.measured)
    rig.hold(0.5)
    end = rig.hand_pose(np.radians([-56, -34, 33, -123, -83, 50, -89]) * mirror)
    assert rig.arm.limit_violation(rig.arm.joints(
        np.linalg.inv(rig.torso) @ end, rig.arm.swivel(rig.measured), rig.measured)) > 2 * LIMIT_MARGIN
    turn = R.from_matrix(start[:3, :3].T @ end[:3, :3]).as_rotvec()
    for part in np.linspace(0, 1, 90):
        rig.hand = np.eye(4)
        rig.hand[:3, 3] = (1 - part) * start[:3, 3] + part * end[:3, 3]
        rig.hand[:3, :3] = start[:3, :3] @ R.from_rotvec(part * turn).as_matrix()
        rig.tick()
    np.testing.assert_allclose(rig.hold(2.0), rig.arm.fixed_posture, atol=1e-6)


@pytest.mark.parametrize("side", ["right", "left"])
def test_an_elbow_waits_until_a_late_robot_is_through_the_posture_with_the_wrist_in_line(side):
    mirror = np.ones(7) if side == "right" else np.array([1, -1, -1, 1, -1, 1, -1])
    rig, beyond = Rig("1.2", side), np.radians([40, -40, 25, -138, -30, -40, 40]) * mirror
    rig.let_arm_5_through()
    rig.measured, rig.hand = beyond, rig.hand_pose(beyond)
    np.testing.assert_allclose(rig.hold(0.5), beyond, atol=1e-5)
    rig.measured = np.radians([48, -30, 15, -136, 10, 0, -5]) * mirror
    np.testing.assert_allclose(rig.hold(1.0), rig.arm.fixed_posture, atol=1e-6)
    rig.measured = beyond
    np.testing.assert_allclose(rig.hold(2.0), beyond, atol=np.radians(1))


@pytest.mark.parametrize("side", ["right", "left"])
def test_a_wrist_does_not_wind_up(side):
    """In a simulator a wound up wrist ended in a "Singularity" fault. Without the fade way 2 winds it up by 150 deg."""
    ready = np.radians([0, -15, 0, -120, 0, 30, 0])
    lowest, highest = np.radians([-30, -60, -20, -145, -60, -60, -60]), np.radians([60, -10, 50, -90, 60, 60, 60])
    mirror = np.ones(7) if side == "right" else np.array([1, -1, -1, 1, -1, 1, -1])
    for seed in range(6):
        rig, rng = Rig("1.2", side), np.random.default_rng(seed)
        rig.let_arm_5_through()
        rig.hold(0.2)
        hands = [rig.hand_pose(joints * mirror)
                 for joints in (ready, *(rng.uniform(lowest, highest) for _ in range(4)), ready)]
        lifts = np.r_[0, np.radians(rng.uniform(0, 60, 5))]
        for a, b, lift, next_lift in zip(hands, hands[1:], lifts, lifts[1:]):
            turn = R.from_matrix(a[:3, :3].T @ b[:3, :3]).as_rotvec()
            for part in np.arange(0, 1, DT):
                rig.hand[:3, 3] = (1 - part) * a[:3, 3] + part * b[:3, 3]
                rig.hand[:3, :3] = a[:3, :3] @ R.from_rotvec(part * turn).as_matrix()
                rig.lift = (1 - part) * lift + part * next_lift
                joints = rig.tick()
                rig.measured = rig.measured + (joints - rig.measured) * DT / 0.5  # as late as in the simulator
                assert np.abs(joints - rig.arm.fixed_posture)[[4, 6]].max() < np.radians(90), seed


@every_arm
@pytest.mark.parametrize("shown", [True, False])
def test_the_elbow_keeps_a_wanted_angle_only_within_the_limits_of_the_command(wrist, side, shown):
    """The robot turns the elbow for the hand, so the predicted posture has to do it as well."""
    rig, rng = Rig(wrist, side), np.random.default_rng(2)
    rig.limits.guide_elbow(shown)
    farthest = 1.6 if shown else np.array([2.6, 1.6, 2.6, 1.6, 1.6, 1.6, 1.6])  # past the limits of arm_0 and arm_2
    lower, upper = np.maximum(rig.limits.lower, -farthest), np.minimum(rig.limits.upper, farthest)
    lower[3] = rig.limits.lower[3]
    turned, chest = 0, np.linalg.inv(rig.torso)
    for _ in range(200):
        posture = rng.uniform(lower, upper)
        hand, wanted = chest @ rig.hand_pose(posture), wrapped(rig.arm.swivel(posture) + rng.uniform(-1.5, 1.5))
        joints = rig.arm.joints_within_limits(hand, wanted, posture)
        assert (joints >= rig.limits.lower - 1e-9).all() and (joints <= rig.limits.upper + 1e-9).all()
        np.testing.assert_allclose(chest @ rig.hand_pose(joints), hand, atol=1e-3)
        free = rig.arm.joints(hand, wanted, posture)
        if ((free < rig.limits.lower - 1e-6) | (free > rig.limits.upper + 1e-6)).any():
            turned += 1
        else:
            np.testing.assert_allclose(joints, free, atol=1e-9)
    assert turned > 20


@every_arm
def test_a_hint_follows_the_limits_of_the_command(wrist, side):
    """They close after a start from outside, and the hint must not go on asking for what the robot refuses."""
    rig = Rig(wrist, side)
    raised = np.radians([0, 88 * rig.sign, 0, -60, 0, 30, 0])
    rig.limits.start(raised)
    rig.measured, rig.hand = raised, rig.hand_pose(raised)
    np.testing.assert_allclose(rig.tick(), raised, atol=0.03)
    rig.limits.start(np.radians([0, 15 * rig.sign, 0, -120, 0, 30, 0]))
    assert abs(rig.tick()[1]) <= np.deg2rad(80) + 1e-9

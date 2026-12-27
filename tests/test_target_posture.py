"""python/target_posture.py against the forward kinematics of the real robot models."""
import numpy as np
import pytest

from arm_limits import ArmLimits
from body_command import TORSO_JOINTS, pose_from, torso_and_head_limits
from fake_robot import translation
from robot_models import RobotModel
from target_posture import TargetPosture
from torso_reach import TorsoReach


@pytest.fixture(scope="module", params=["a", "m"])
def robot(request):
    return RobotModel(request.param)


@pytest.fixture
def posture(robot):
    limits = torso_and_head_limits(robot.dynamics, robot.joint_names)
    reach = TorsoReach(robot.dynamics, robot.joint_names, {name: limits[name] for name in TORSO_JOINTS})
    arm_limits = {side: ArmLimits(robot.dynamics, robot.joint_names, side) for side in ("right", "left")}
    return TargetPosture(robot.dynamics, robot.joint_names, reach, arm_limits)


def hands_at(robot, q, reference):
    return {side: (reference, robot.pose(q, f"link_{side}_arm_6", reference)) for side in ("right", "left")}


@pytest.mark.parametrize("reference", ["base", "link_torso_5"])
def test_the_joints_put_the_torso_and_the_hands_on_their_targets(robot, posture, reference):
    now = robot.ready()
    later = robot.ready(torso_1=50, torso_2=-85, torso_3=50, right_arm_1=-30, right_arm_3=-100, left_arm_5=45)
    joints = posture.joint_positions(now, robot.pose(now), robot.pose(later), hands_at(robot, later, reference), {})
    for link in ("link_torso_5", "link_right_arm_6", "link_left_arm_6"):
        assert robot.pose(joints, link) == pytest.approx(robot.pose(later, link), abs=1e-3)


def test_an_elbow_goes_to_the_angle_that_was_sent(robot, posture):
    now = robot.ready()
    arm = posture.arms["right"]
    angle = arm.swivel(now[arm.indices]) - np.deg2rad(30)
    joints = posture.joint_positions(now, robot.pose(now), robot.pose(now), hands_at(robot, now, "base"),
                                     {"right": angle})
    assert arm.swivel(joints[arm.indices]) == pytest.approx(angle)
    assert robot.pose(joints, "link_right_arm_6") == pytest.approx(robot.pose(now, "link_right_arm_6"), abs=1e-3)
    others = [i for i in range(len(now)) if i not in arm.indices]
    assert joints[others] == pytest.approx(now[others], abs=1e-3)


def test_the_hands_can_arrive_before_the_torso(robot, posture):
    now = robot.ready()
    later = robot.ready(torso_1=50, torso_2=-85, torso_3=50, right_arm_1=-20, left_arm_3=-110)
    hands = hands_at(robot, later, "base")
    at_targets, hands_first = posture.on_the_way(now, robot.pose(now), robot.pose(later), hands, {})
    assert robot.pose(at_targets) == pytest.approx(robot.pose(later), abs=1e-3)
    assert robot.pose(hands_first) == pytest.approx(robot.pose(now), abs=1e-6)
    for side, (_, hand) in hands.items():
        assert robot.pose(hands_first, f"link_{side}_arm_6") == pytest.approx(hand, abs=1e-3)


@pytest.mark.parametrize("shift, turn_deg, late", [(0.005, 0.5, False), (0.02, 0.0, True), (0.0, 3.0, True)])
def test_a_torso_that_is_nearly_there_is_not_late(robot, posture, shift, turn_deg, late):
    """The second posture costs time in every command."""
    q = robot.ready()
    target = robot.pose(q) @ pose_from([shift, 0, 0, 0, 0, np.deg2rad(turn_deg)])
    assert (posture.on_the_way(q, robot.pose(q), target, hands_at(robot, q, "base"), {})[1] is not None) == late
    on_the_chest = hands_at(robot, q, "link_torso_5")
    assert posture.on_the_way(q, robot.pose(q), target, on_the_chest, {})[1] is None, "they come with the torso"


@pytest.mark.parametrize("shown", [True, False])
@pytest.mark.parametrize("side", ["right", "left"])
@pytest.mark.parametrize("place, reaches", [
    ({}, True), ({"arm_1": 40, "arm_3": -60}, True), ({"arm_0": 60, "arm_3": -110}, True),
    ({"arm_0": -40, "arm_3": -5}, False), ({"arm_3": -165}, False)])  # too far, too close
def test_whether_an_arm_reaches_a_place_does_not_depend_on_where_it_is(robot, posture, side, shown, place, reaches):
    outward = -1 if side == "right" else 1
    degrees = {f"{side}_{joint}": angle * (outward if joint == "arm_1" else 1) for joint, angle in place.items()}
    q = robot.ready(**degrees)
    posture.arms[side].limits.guide_elbow(shown)
    assert posture.reaches(side, robot.pose(q, f"link_{side}_arm_6"), robot.pose(q)) == reaches


@pytest.mark.parametrize("side", ["right", "left"])
def test_a_hand_that_turns_too_far_keeps_its_place(robot, posture, side):
    q, arm = robot.ready(), posture.arms[side]
    end = 50 if robot.name == "m" else 110  # of arm_5
    wanted = robot.pose(robot.ready(**{f"{side}_arm_5": end + 30}), f"link_{side}_arm_6")
    turned = posture.turned_back(side, wanted, q, robot.pose(q))
    assert turned[:3, 3] == pytest.approx(wanted[:3, 3])
    joints = posture.joint_positions(q, robot.pose(q), robot.pose(q), {side: ("base", turned)}, {})
    assert robot.pose(joints, f"link_{side}_arm_6") == pytest.approx(turned, abs=1e-3)
    assert np.rad2deg(joints[arm.indices][5]) == pytest.approx(end - 2, abs=0.1)
    within = robot.pose(robot.ready(**{f"{side}_arm_5": end - 5}), f"link_{side}_arm_6")
    assert posture.turned_back(side, within, q, robot.pose(q)) is within


def test_a_hand_that_is_at_the_end_of_its_range_may_stay_there(robot, posture):
    end = 50 if robot.name == "m" else 110
    q = robot.ready(right_arm_5=end - 0.5)
    hand = robot.pose(q, "link_right_arm_6")
    assert posture.turned_back("right", hand, q, robot.pose(q)) == pytest.approx(hand, abs=1e-6)


def test_a_part_that_cannot_reach_its_target_keeps_its_measured_joints(robot, posture):
    q = robot.ready()
    hands = hands_at(robot, q, "base")
    hands["right"] = "base", translation(2.0, 0, 0) @ hands["right"][1]
    joints = posture.joint_positions(q, robot.pose(q), translation(0, 0, 1.0) @ robot.pose(q), hands, {})
    assert joints == pytest.approx(q, abs=1e-3)


def test_the_predicted_arm_keeps_to_the_limits_of_the_command(robot, posture):
    """Otherwise the distances would be those of a posture that the robot never takes."""
    now, limits = robot.ready(), posture.arms["right"].limits
    raised = robot.ready(right_arm_0=-40, right_arm_1=-70, right_arm_3=-90)
    hands = hands_at(robot, raised, "link_torso_5")
    angle = posture.arms["right"].swivel(raised[posture.arms["right"].indices])
    beyond = 0
    for turned in np.deg2rad([-60, -30, 30, 60]):
        joints = posture.joint_positions(now, robot.pose(now), robot.pose(now), hands, {"right": angle + turned})
        arm = joints[posture.arms["right"].indices]
        assert (arm >= limits.lower - 1e-9).all() and (arm <= limits.upper + 1e-9).all()
        assert robot.pose(joints, "link_right_arm_6", "link_torso_5") == pytest.approx(hands["right"][1], abs=1e-3)
        free = posture.arms["right"].joints(hands["right"][1], angle + turned, arm)
        beyond += bool(((free < limits.lower) | (free > limits.upper)).any())
    assert beyond


def test_no_hand_turns_farther_than_the_limits_of_the_command(robot, posture):
    now, arm = robot.ready(), posture.arms["right"]
    if not arm.limits.wrist_can_align:
        pytest.skip("the command limits no wrist joint here")
    beyond = robot.pose(robot.ready(right_arm_5=0), "link_right_arm_6")
    turned = posture.turned_back("right", beyond, now, robot.pose(now))
    assert turned[:3, 3] == pytest.approx(beyond[:3, 3], abs=1e-9)
    joints = arm.joints(np.linalg.inv(robot.pose(now)) @ turned, arm.swivel(now[arm.indices]), now[arm.indices])
    assert joints[5] >= np.deg2rad(15) and np.rad2deg(joints[5]) < 20

"""python/target_posture.py against the forward kinematics of the real robot models."""
import numpy as np
import pytest

from body_command import TORSO_JOINTS, command_limits
from fake_robot import translation
from robot_models import RobotModel
from target_posture import TargetPosture
from torso_reach import TorsoReach


@pytest.fixture(scope="module", params=["a", "m"])
def robot(request):
    return RobotModel(request.param)


@pytest.fixture
def posture(robot):
    limits = command_limits(robot.dynamics, robot.joint_names)
    reach = TorsoReach(robot.dynamics, robot.joint_names, {name: limits[name] for name in TORSO_JOINTS})
    return TargetPosture(robot.dynamics, robot.joint_names, reach)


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


def test_a_part_that_cannot_reach_its_target_keeps_its_measured_joints(robot, posture):
    q = robot.ready()
    hands = hands_at(robot, q, "base")
    hands["right"] = "base", translation(2.0, 0, 0) @ hands["right"][1]
    joints = posture.joint_positions(q, robot.pose(q), translation(0, 0, 1.0) @ robot.pose(q), hands, {})
    assert joints == pytest.approx(q, abs=1e-3)

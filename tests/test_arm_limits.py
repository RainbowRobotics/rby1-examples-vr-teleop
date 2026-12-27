"""python/arm_limits.py: the limits keep the arms out of singular postures, for all robots, and never end a command."""
import numpy as np
import pytest

import arm_limits
import arm_model
from arm_limits import ALIGNED_WRIST_ARM_5_RANGE, ARM_1_LOWEST, ARM_3_RANGE, ArmLimits
from robot_models import SUPPORTED, RobotModel

ROBOT_STOPS_AT = 1e4  # its parameter manipulability_threshold


class ArmMap:
    """The number that the robot tests, for many postures of one arm at once: the condition number of J J^T."""

    def __init__(self, robot, side="right"):
        names = robot.joint_names
        state = robot.dynamics.make_state(["link_torso_5", f"link_{side}_arm_6"], names)
        state.set_q(np.zeros(len(names)))
        robot.dynamics.compute_forward_kinematics(state)
        robot.dynamics.compute_diff_forward_kinematics(state)
        self.columns = [names.index(f"{side}_arm_{i}") for i in range(7)]
        self.screws = np.array(robot.dynamics.compute_space_jacobian(state, 0, 1))[:, self.columns].T
        self.hand = np.array(robot.dynamics.compute_transformation(state, 0, 1))[:3, 3]
        self.lower, self.upper = (np.array(limit(state))[self.columns] for limit in (
            robot.dynamics.get_limit_q_lower, robot.dynamics.get_limit_q_upper))

    def __call__(self, postures):
        """`postures`: (n, 7). Each screw is moved by the joints before it."""
        turn, shift, axes, moments = np.tile(np.eye(3), (len(postures), 1, 1)), np.zeros((len(postures), 3)), [], []
        for angles, screw in zip(postures.T, self.screws):
            axis, moment = turn @ screw[:3], turn @ screw[3:]
            axes.append(axis)
            moments.append(moment + np.cross(shift, axis))
            x, y, z = screw[:3]
            skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
            sine, versine = np.sin(angles)[:, None, None], (1 - np.cos(angles))[:, None, None]
            step = np.eye(3) + sine * skew + versine * skew @ skew
            point = np.cross(screw[:3], screw[3:])  # of the axis
            shift = shift + np.einsum("nij,nj->ni", turn, point - np.einsum("nij,j->ni", step, point))
            turn = turn @ step
        hand = shift + turn @ self.hand
        jacobian = np.concatenate([axes, np.array(moments) + np.cross(axes, hand[None])], axis=2).transpose(1, 0, 2)
        sizes = np.linalg.svd(jacobian, compute_uv=False)
        return (sizes[:, 0] / np.maximum(sizes[:, -1], 1e-9)) ** 2

    def worst(self, lower, upper):
        """The largest number in this range: random postures, and a search around the worst of them."""
        rng = np.random.default_rng(1)
        postures = rng.uniform(lower, upper, (20000, 7))
        numbers = self(postures)
        best = np.argsort(-numbers)[:60]
        postures, numbers = postures[best], numbers[best]
        for size in np.geomspace(0.3, 2e-3, 30):
            tried = np.clip(postures + rng.normal(0, size, (12, 60, 7)), lower, upper)
            found = self(tried.reshape(-1, 7)).reshape(12, 60)
            better = found.max(axis=0) > numbers
            postures[better] = tried[found.argmax(axis=0), np.arange(60)][better]
            numbers = np.maximum(numbers, found.max(axis=0))
        return numbers.max()


@pytest.fixture(scope="module", params=SUPPORTED, ids=lambda which: "-".join(which))
def robot(request):
    return RobotModel(*request.param)


def test_a_straight_arm_is_one_that_can_stop_the_robot(robot):
    for side in ("right", "left"):
        limits, number = ArmLimits(robot.dynamics, robot.joint_names, side), ArmMap(robot, side)
        for angle in range(-150, 2):
            posture = robot.ready(**{f"{side}_arm_3": angle})[number.columns]
            if limits.is_straight(posture):
                assert angle > -46
            else:
                assert number(posture[None]).max() < 0.4 * ROBOT_STOPS_AT


def test_no_posture_within_the_limits_stops_the_robot(robot):
    for side in ("right", "left"):
        limits = ArmLimits(robot.dynamics, robot.joint_names, side)
        number = ArmMap(robot, side)
        assert number.worst(limits.lower, limits.upper) < 0.8 * ROBOT_STOPS_AT
        assert number.worst(number.lower, number.upper) > 100 * ROBOT_STOPS_AT  # where the robot itself may go


def test_every_limit_is_needed(robot):
    limits = ArmLimits(robot.dynamics, robot.joint_names, "right")
    number, joints = ArmMap(robot), [int(name[-1]) for name, _, _ in limits.for_command()]
    assert joints == ([1, 3, 5] if limits.wrist_can_align else [1, 3])
    looser = {1: (ARM_1_LOWEST - np.deg2rad(20), None), 3: (None, 0.0), 5: (np.deg2rad(5), None)}
    if limits.wrist_can_align:
        looser[3] = None, ARM_3_RANGE[1]  # what the other wrist can have
    for joint in joints:
        lower, upper = limits.lower.copy(), limits.upper.copy()
        if looser[joint][0] is not None:
            lower[joint] = looser[joint][0]
        if looser[joint][1] is not None:
            upper[joint] = looser[joint][1]
        assert number.worst(lower, upper) > ROBOT_STOPS_AT, joint


def test_the_map_is_the_number_of_the_sdk_s_own_jacobian(robot):
    side, q = "left", np.deg2rad([20.0, 40.0, -30.0, -100.0, 25.0, 40.0, -15.0])
    whole = np.zeros(len(robot.joint_names))
    whole[ArmMap(robot, side).columns] = q
    links = ["link_torso_5", f"link_{side}_arm_6"]
    state = robot.dynamics.make_state(links, robot.joint_names)
    state.set_q(whole)
    robot.dynamics.compute_forward_kinematics(state)
    robot.dynamics.compute_diff_forward_kinematics(state)
    jacobian = np.array(robot.dynamics.compute_body_jacobian(state, 0, 1))[:, ArmMap(robot, side).columns]
    assert ArmMap(robot, side)(q[None])[0] == pytest.approx(np.linalg.cond(jacobian @ jacobian.T), rel=1e-6)


def test_the_wrist_decides_and_not_the_letter_of_the_model():
    for name, version in (("a", "1.2"), ("m", "1.0"), ("m", "1.2"), ("m", "1.3")):
        robot = RobotModel(name, version)
        limits = {joint: np.rad2deg([lower, upper]).round(1).tolist() for joint, lower, upper in (
            *ArmLimits(robot.dynamics, robot.joint_names, "right").for_command(),
            *ArmLimits(robot.dynamics, robot.joint_names, "left").for_command())}
        aligned = version != "1.3"
        expected = {"right_arm_1": [-80, 1], "left_arm_1": [-1, 80]}
        for side in ("right", "left"):
            expected[f"{side}_arm_3"] = [-149, -45 if aligned else -28.6]
            if aligned:
                expected[f"{side}_arm_5"] = [15, 110]
        assert limits == expected, (name, version)


def test_an_upper_arm_whose_elbow_is_not_shown_cannot_turn_over():
    for wrist in ("1.2", "1.3"):
        for side in ("right", "left"):
            limits = ArmLimits(*arm_model.load(wrist), side)
            with_elbow = limits.for_command()
            limits.guide_elbow(shown=False)
            expected = {f"{side}_arm_0": (-120, 90), f"{side}_arm_2": (-90, 90)}  # backward is the same on both sides
            assert {name: tuple(np.rad2deg([lower, upper]).round(3)) for name, lower, upper in limits.for_command()
                    if name in expected} == expected
            limits.guide_elbow(shown=True)
            assert limits.for_command() == with_elbow and not expected.keys() & {name for name, _, _ in with_elbow}


@pytest.fixture(params=[(wrist, side, shown) for wrist in ("1.2", "1.3") for side in ("right", "left")
                        for shown in (True, False)], ids=lambda which: "-".join(map(str, which)))
def limits(request):
    wrist, side, shown = request.param
    limits = ArmLimits(*arm_model.load(wrist), side)
    limits.guide_elbow(shown)
    return limits


def limits_now(limits):
    return np.array([limits.lower, limits.upper])


READY = np.deg2rad([0.0, 15.0, 0.0, -120.0, 0.0, 30.0, 0.0])


def outside(limits):
    """The elbow above the shoulder and the arm nearly straight; with the wrist of version 1.2 turned through its line."""
    joints = np.deg2rad([0.0, 100.0, 0.0, -20.0, 0.0, -10.0, 0.0])
    joints[1] *= -1 if limits.names[0].startswith("right") else 1
    return joints


def test_a_start_from_outside_gets_limits_around_the_joints_and_a_start_from_inside_does_not(limits):
    before = limits_now(limits)
    start = outside(limits)
    limits.start(start)
    for name, lower, upper in limits.for_command():
        joint = int(name[-1])
        assert lower + np.deg2rad(1) < start[joint] < upper - np.deg2rad(1)
        assert np.deg2rad(3) > max(before[0][joint] - lower, 0) - max(before[0][joint] - start[joint], 0) >= 0
        assert np.deg2rad(3) > max(upper - before[1][joint], 0) - max(start[joint] - before[1][joint], 0) >= 0
    ready = READY * np.where(np.arange(7) == 1, np.sign(start[1]), 1)
    limits.start(ready)
    np.testing.assert_array_equal(limits_now(limits), before)


def test_a_limit_closes_behind_the_joint_and_never_opens_again(limits):
    """The joint swings, as fast as it can, and comes in slowly. The robot's answer is one command old."""
    normal, start, period = limits_now(limits), outside(limits), 1 / 30
    limits.start(start)
    ready = READY * np.where(np.arange(7) == 1, np.sign(start[1]), 1)
    path = [start]
    for step in range(300):
        towards = start + (ready - start) * min(1.0, step / 200)
        swing = 0.45 * limits.speed * period * (1 if step // 3 % 2 else -1)
        path.append(np.clip(towards + swing, *limits_now(limits)))
    last = limits_now(limits)
    for answered, arrives in zip(path, path[1:]):
        limits.close_behind(answered, period)
        now = limits_now(limits)
        assert np.all(now[0] >= last[0]) and np.all(now[1] <= last[1])
        assert np.all(now[0] <= normal[0]) and np.all(now[1] >= normal[1])
        assert np.all(now[0] <= arrives) and np.all(arrives <= now[1]), "the robot would end the command here"
        last = now
    np.testing.assert_array_equal(last, normal)


@pytest.mark.parametrize("planned_deg, measured_deg, keeps", [
    (2.0, 30.0, True), (4.9, 6.0, True), (-1.0, 5.0, True),  # in one step out of the margin
    (5.1, 30.0, False),  # not held back before
    (2.0, 1.0, False), (4.0, 3.0, False)])  # held back by this limit now, and no longer than there
def test_a_limit_goes_on_holding_a_joint_back_that_leaves_it_in_one_step(limits, planned_deg, measured_deg, keeps):
    ready = READY * np.where(np.arange(7) == 1, np.sign(outside(limits)[1]), 1)
    assert not limits.keeps_brake(ready, ready)
    lower, upper = limits_now(limits)
    for joint in range(7):
        for limit, inwards in ((lower, 1), (upper, -1)):
            planned, measured = ready.copy(), ready.copy()
            planned[joint] = limit[joint] + inwards * np.deg2rad(planned_deg)
            measured[joint] = limit[joint] + inwards * np.deg2rad(measured_deg)
            assert limits.keeps_brake(planned, measured) == keeps, joint


def test_an_arm_reaches_the_end_of_its_range_only_at_a_limit_of_the_command(limits):
    ready = READY * np.where(np.arange(7) == 1, np.sign(outside(limits)[1]), 1)
    assert not limits.is_reached(ready)
    at_the_end = ready.copy()
    at_the_end[1] = np.copysign(np.deg2rad(79.5), ready[1])
    assert limits.is_reached(at_the_end)
    at_a_limit_of_the_robot = ready.copy()
    at_a_limit_of_the_robot[6] = limits.upper[6]
    assert not limits.is_reached(at_a_limit_of_the_robot)


def test_hand_targets_end_before_the_arm_stands_at_its_limit(limits):
    assert limits.folded_reach < limits.stretched_reach
    straightest = -0.6 if not limits.wrist_can_align else -np.deg2rad(45) - 0.1
    dynamics, names = arm_model.load("1.2" if limits.wrist_can_align else "1.3")
    side = limits.names[0].split("_")[0]
    state = dynamics.make_state([f"link_{side}_arm_0", f"link_{side}_arm_6"], names)
    q = np.zeros(len(names))
    q[names.index(f"{side}_arm_3")] = straightest
    state.set_q(q)
    dynamics.compute_forward_kinematics(state)
    distance = np.linalg.norm(dynamics.compute_transformation(state, 0, 1)[:3, 3])
    assert limits.stretched_reach == pytest.approx(distance, abs=1e-6)
    assert arm_limits.STRETCHED_MARGIN > ALIGNED_WRIST_ARM_5_RANGE[0] / 3

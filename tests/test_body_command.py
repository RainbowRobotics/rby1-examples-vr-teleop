"""python/body_command.py and python/torso_reach.py, with the kinematics of the real robot models."""
import numpy as np
import pytest
import rby1_sdk as rby
from scipy.spatial.transform import Rotation as R

import fake_robot
from fake_robot import FakeRobot, RecordingBuilder, SentCommand, translation
from robot_models import RobotModel

import body_command
from arm_limits import ArmLimits
from body_command import (BodyCommandBuilder, BodyTargets, SmoothFollower, TargetLimiter, lean_and_yaw, pose_from)
from grip_control import GripControl
from settings import Settings

DT = 1 / 30
MAX_PITCH = np.deg2rad(25)
NO_LIMIT = 1e-9


@pytest.fixture(scope="module", params=["a", "m"])
def robot(request):
    return RobotModel(request.param)


@pytest.fixture(scope="module")
def model_m():
    return RobotModel("m")


def arm_limits(robot):
    return {side: ArmLimits(robot.dynamics, robot.joint_names, side) for side in ("right", "left")}


def limiter_at(robot, pose=None, head=(0.0, 0.0), max_pitch=MAX_PITCH):
    folded = arm_limits(robot)["right"].folded_reach
    limiter = TargetLimiter(robot.dynamics, robot.joint_names, robot.name, max_pitch, folded)
    limiter.reset(robot.pose(robot.ready()) if pose is None else pose, head)
    return limiter


def torso(x=0.10, y=0.0, z=1.12, roll=0.0, pitch=10.0, yaw=0.0):
    return pose_from(np.r_[x, y, z, np.deg2rad([roll, pitch, yaw])])


def settle(limiter, target, seconds=8.0, **options):
    for _ in range(round(seconds / DT)):
        pose = limiter.limit_torso_pose(target, DT, **options)
    return pose


def distance(a, b):
    """In m and deg."""
    turn = R.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude()
    return np.linalg.norm(a[:3, 3] - b[:3, 3]), np.rad2deg(turn)


def random_pose(rng, position=0.6, lean=80, yaw=120):
    return torso(*rng.uniform(-position, position, 2), 1.0 + rng.uniform(-position, position),
                 *rng.uniform(-lean, lean, 2), rng.uniform(-yaw, yaw))


# Coordinates of the lean


def test_lean_and_yaw_undo_pose_from():
    rng = np.random.default_rng(0)
    for _ in range(200):
        pose = random_pose(rng)
        assert np.allclose(pose_from(np.r_[pose[:3, 3], lean_and_yaw(pose[:3, :3])]), pose)


def test_euler_pitch_is_never_larger_than_the_limited_pitch():
    for roll in range(-15, 16, 5):
        for pitch in range(-20, 46, 5):
            for yaw in (-45, 0, 45):
                euler_pitch = -np.arcsin(torso(roll=roll, pitch=pitch, yaw=yaw)[2, 0])
                assert abs(np.rad2deg(euler_pitch)) <= abs(pitch) + 1e-9


# Range


@pytest.mark.parametrize("name, x, y", [("m", (-0.20, 0.30), 0.20), ("a", (0.05, 0.15), 0.05)])
def test_torso_stays_within_the_range_of_the_model(name, x, y):
    limiter = limiter_at(RobotModel(name))
    high = settle(limiter, torso(1, 1, 2, 40, 80, 90))
    assert high[:3, 3] == pytest.approx([x[1], y, 1.20], abs=1e-3)
    assert np.rad2deg(lean_and_yaw(high[:3, :3])) == pytest.approx([15, 25, 45], abs=0.1)
    low = settle(limiter, torso(-1, -1, 0, -40, -80, -90))
    assert low[:3, 3] == pytest.approx([x[0], -y, 0.80], abs=1e-3)
    assert np.rad2deg(lean_and_yaw(low[:3, :3])) == pytest.approx([-15, -20, -45], abs=0.1)


def test_a_target_inside_the_range_is_reached(robot):
    target = torso(0.12, 0.03, 1.0, 5, 20, 10)
    metres, degrees = distance(settle(limiter_at(robot), target), target)
    assert metres < 1e-3 and degrees < 0.1


def test_forward_range_shrinks_while_the_base_moves(robot):
    limiter = limiter_at(robot)
    assert settle(limiter, torso(1))[0, 3] == pytest.approx({"m": 0.30, "a": 0.15}[robot.name], abs=1e-3)
    assert settle(limiter, torso(1), base_moving=True)[0, 3] == pytest.approx(
        {"m": 0.15, "a": 0.10}[robot.name], abs=1e-3)


def test_height_and_lean_are_not_traded_for_each_other(model_m):
    """On hold: the torso cannot have both here, and nothing may decide between them yet."""
    target = torso(0.0, 0.0, 0.85, pitch=25)
    limiter = limiter_at(model_m)
    metres, degrees = distance(settle(limiter, target), target)
    assert metres < 1e-3 and degrees < 0.1
    assert "torso_3" in limiter.unreachable(target)


def test_a_start_outside_the_range_does_not_jump(robot):
    start = torso(0.36, -0.26, 0.74, -20, 50, 60)
    limiter = limiter_at(robot, start)
    assert distance(limiter.limit_torso_pose(start, DT), start) == pytest.approx((0, 0), abs=1e-4)
    # It may come back into the range, but not leave it again.
    farther = torso(0.5, -0.5, 0.5, -40, 80, 90)
    assert distance(settle(limiter, farther), start) == pytest.approx((0, 0), abs=1e-4)
    settle(limiter, torso())
    back = settle(limiter, farther)
    assert back[0, 3] <= {"m": 0.30, "a": 0.15}[robot.name] + 1e-9 and back[2, 3] >= 0.80 - 1e-9
    assert np.rad2deg(lean_and_yaw(back[:3, :3]))[1] <= 25 + 1e-6


@pytest.mark.parametrize("change", [(5, 0), (0, 1)], ids=["5 mm", "1 deg"])
def test_small_input_changes_make_small_output_changes(robot, change):
    rng = np.random.default_rng(1)
    for _ in range(60):
        target = random_pose(rng, lean=100, yaw=170)
        direction, axis = (v / np.linalg.norm(v) for v in rng.normal(size=(2, 3)))
        other = target.copy()
        other[:3, 3] += direction * change[0] / 1000
        other[:3, :3] = R.from_rotvec(axis * np.deg2rad(change[1])).as_matrix() @ other[:3, :3]
        limiter = limiter_at(robot)
        before = settle(limiter, target)
        metres, degrees = distance(before, settle(limiter, other, 1.0))
        assert metres <= 0.010 and degrees <= 3


def test_turning_past_180_deg_does_not_swing_the_torso(robot):
    limiter = limiter_at(robot)
    yaws = []
    for yaw in np.arange(0, 270, 1.0):
        yaws.append(lean_and_yaw(limiter.limit_torso_pose(torso(yaw=yaw), DT)[:3, :3])[2])
    assert np.rad2deg(yaws[-1]) == pytest.approx(45, abs=0.1) and np.all(np.diff(yaws) >= -1e-9)


# Motion


def speeds(poses, dt):
    position = np.array([pose[:3, 3] for pose in poses])
    velocity = np.diff(position, axis=0) / dt
    turn = np.array([R.from_matrix(b[:3, :3] @ a[:3, :3].T).as_rotvec() for a, b in zip(poses, poses[1:])]) / dt
    return velocity, turn


@pytest.mark.parametrize("dt", [1 / 60, 1 / 30, 1 / 10])
def test_speed_and_acceleration_are_limited_for_any_target(robot, dt):
    rng = np.random.default_rng(2)
    limiter = limiter_at(robot, max_pitch=np.deg2rad(45))
    poses = [limiter.limit_torso_pose(None, dt)] * 2
    for _ in range(150):
        target = random_pose(rng)
        poses += [limiter.limit_torso_pose(target, dt) for _ in range(rng.integers(1, 20))]
    velocity, turn = speeds(poses, dt)
    assert np.linalg.norm(velocity, axis=1).max() <= 0.3 + NO_LIMIT
    assert np.linalg.norm(np.diff(velocity, axis=0) / dt, axis=1).max() <= 2.0 + 1e-6
    # The limits hold for lean and yaw together. The angular velocity can be up to a fifth larger when both change.
    assert np.rad2deg(np.linalg.norm(turn, axis=1).max()) <= 45 * 1.2
    assert np.linalg.norm(np.diff(turn, axis=0) / dt, axis=1).max() <= 5 * 1.2 + 1


def test_the_end_of_the_range_is_never_overshot_whatever_the_ticks():
    rng = np.random.default_rng(3)
    follower = SmoothFollower([-0.2, -0.2, 0.8], [0.3, 0.2, 1.2], 0.3, 2.0)
    follower.reset([0.0, 0.0, 1.0])
    fastest = 0.0
    for _ in range(500):
        goal = follower.limit(rng.uniform(-1, 2, 3))
        for _ in range(rng.integers(1, 40)):
            value = follower.step(goal, rng.choice([0.001, 0.016, 0.033, 0.1, 2.0]))
            fastest = max(fastest, np.linalg.norm(follower.velocity))
            assert np.all(value >= [-0.2 - 1e-9, -0.2 - 1e-9, 0.8 - 1e-9])
            assert np.all(value <= [0.3 + 1e-9, 0.2 + 1e-9, 1.2 + 1e-9])
    assert fastest == pytest.approx(0.3, abs=1e-6)


def test_no_target_and_nan_bring_the_torso_smoothly_to_rest(robot):
    for lost in (None, np.full((4, 4), np.nan)):
        limiter = limiter_at(robot, torso(0.10, 0, 1.15))
        moving = [limiter.limit_torso_pose(torso(0.10, 0, 0.80), DT) for _ in range(15)]
        heights = [pose[2, 3] for pose in moving[-1:] + [limiter.limit_torso_pose(lost, DT) for _ in range(60)]]
        assert heights[0] - heights[-1] < 0.05
        assert np.all(np.diff(heights) <= 1e-9), "it must not come back"
        assert heights[-1] == pytest.approx(heights[-10], abs=1e-6)
        assert np.all(np.isfinite(limiter.limit_torso_pose(torso(), DT)))


def test_a_late_tick_does_not_catch_up(robot):
    limiter = limiter_at(robot)
    settle(limiter, torso(z=1.19), 0.5)
    before = limiter.limit_torso_pose(torso(z=0.80), DT)
    assert distance(before, limiter.limit_torso_pose(torso(z=0.80), 5.0))[0] <= 0.03 + NO_LIMIT


# Hands and head


def test_hand_stays_within_reach(robot):
    limiter = limiter_at(robot)
    shoulder = np.array([0.0, -0.2, 1.3])
    near, far = translation(0.3, -0.2, 1.3), translation(0.9, -0.2, 1.3)
    assert np.allclose(limiter.limit_hand(near, shoulder, 0.55), near)
    assert limiter.limit_hand(far, shoulder, 0.55)[:3, 3] == pytest.approx([0.55, -0.2, 1.3])


def test_head_stays_within_the_limits_of_the_model():
    fake = FakeRobot()
    fake.joint_range = np.deg2rad(30)
    names = list(rby.Model_M().robot_joint_names)
    limiter = TargetLimiter(fake.get_dynamics(), names, "m", MAX_PITCH, 0.2)
    limiter.reset(torso(), np.deg2rad([31, 0]))
    first = limiter.limit_head(np.deg2rad([80, -80]), DT)
    assert np.rad2deg(first[0]) <= 29 + 1e-9, "the robot refuses a target beyond its limit"
    path = [first] + [limiter.limit_head(np.deg2rad([80, -80]), DT) for _ in range(90)]
    assert np.rad2deg(path[-1]) == pytest.approx([29, -29], abs=0.1)
    speed = np.linalg.norm(np.diff(path, axis=0), axis=1) / DT
    assert np.rad2deg(speed.max()) <= 90 + 1e-6 and np.abs(np.diff(speed)).max() / DT <= 10 + 1e-6


@pytest.fixture
def hand(robot):
    """A limiter whose right hand has begun to follow from the ready pose, and what follow_hand() needs."""
    limiter, q = limiter_at(robot), robot.ready()
    chest, start = robot.pose(q), robot.pose(q, "link_right_arm_6")
    shoulder = robot.pose(q, "link_right_arm_0")[:3, 3]
    limiter.near_collision(q)
    limiter.start_hand("right", start, chest)
    return limiter, start, lambda target, dt=DT, torso_pose=chest: limiter.follow_hand(
        "right", target, torso_pose, shoulder, 0.7, dt)


def test_a_hand_moves_and_turns_at_most_at_its_speed(hand):
    _, start, follow_hand = hand
    target = start @ translation(0.1, 0.0, -0.1)
    target[:3, :3] = R.from_euler("z", -90, degrees=True).as_matrix() @ start[:3, :3]
    poses = [start] + [follow_hand(target) for _ in range(40)]
    steps = np.array([distance(a, b) for a, b in zip(poses, poses[1:])])
    assert steps[:, 0].max() == pytest.approx(1.0 * DT, abs=1e-6)
    assert np.deg2rad(steps[:, 1].max()) == pytest.approx(3.0 * DT, abs=1e-6)
    assert distance(poses[-1], target) == pytest.approx((0, 0), abs=1e-4)
    assert distance(follow_hand(start, dt=5.0), target)[0] <= 0.1 + NO_LIMIT, "a late tick does not catch up"


@pytest.mark.parametrize("link", ["link_right_arm_4", "link_right_arm_5"])
def test_a_hand_with_a_near_arm_only_moves_away_from_the_torso_and_goes_along_with_it(hand, link):
    limiter, start, follow_hand = hand
    point = start[:3, 3]
    limiter.nearest = [body_command.NearPair(("link_torso_5", link), (point - [0.2, 0, 0], point), 0.04)]
    towards, sideways, away = ([x, y, 0] for x, y in ((-0.2, 0.0), (-0.2, -0.1), (0.05, 0.0)))
    assert distance(follow_hand(translation(*towards) @ start), start)[0] < 1e-6
    assert limiter.stopped_hands == {"right"}
    for _ in range(20):
        moved = follow_hand(translation(*sideways) @ start)
    assert moved[:3, 3] - start[:3, 3] == pytest.approx([0, -0.1, 0], abs=5e-3)
    for _ in range(20):
        moved = follow_hand(translation(*away) @ start)
    assert moved[:3, 3] - start[:3, 3] == pytest.approx([0.05, 0, 0], abs=1e-3) and not limiter.stopped_hands
    pushed = follow_hand(start, torso_pose=translation(0.01, 0, 0) @ limiter.hands["right"][0]
                         @ np.linalg.inv(limiter.hands["right"][1]))
    assert pushed[0, 3] - moved[0, 3] == pytest.approx(0.01, abs=1e-6)


def in_front_of_the_chest(hand, distance):
    """A pair of the chest and the right hand in this pose."""
    point = hand[:3, 3]
    return body_command.NearPair(("link_torso_5", "link_right_arm_5"), (point - [0.2, 0, 0], point), distance)


def test_a_hand_does_not_come_back_with_the_chest_while_the_late_torso_is_in_the_way(robot, hand):
    limiter, start, follow_hand = hand
    chest, back = robot.pose(robot.ready()), translation(-0.05, 0, 0)
    limiter.nearest_to_late_torso = [in_front_of_the_chest(start, 0.05)]
    waiting = follow_hand(back @ start, torso_pose=back @ chest)
    assert distance(waiting, start)[0] < 1e-6 and limiter.stopped_hands == {"right"}
    limiter.nearest_to_late_torso = []  # it has arrived
    for _ in range(5):
        moved = follow_hand(back @ start, torso_pose=back @ chest)
    assert distance(moved, back @ start)[0] < 1e-6


def test_a_late_torso_blocks_neither_a_hand_that_moves_away_nor_a_bow(robot, hand):
    limiter, start, follow_hand = hand
    limiter.nearest_to_late_torso = [in_front_of_the_chest(start, 0.03)]
    for _ in range(5):
        moved = follow_hand(translation(0.1, 0.05, 0) @ start)
    assert moved[:3, 3] - start[:3, 3] == pytest.approx([0.1, 0.05, 0], abs=5e-3)
    chest = limiter.limit_torso_pose(None, DT)
    for _ in range(30):
        bowed = limiter.limit_torso_pose(translation(0.04, 0, 0) @ chest, DT)
    assert bowed[0, 3] - chest[0, 3] == pytest.approx(0.04, abs=1e-3)


@pytest.mark.parametrize("where", ["nearest_at_targets", "nearest_to_late_torso"])
def test_a_hand_target_that_is_too_near_goes_back_to_the_limit(hand, where):
    """The operator's hand is still. The chest has turned to the hand, or the elbow has moved the forearm."""
    limiter, start, follow_hand = hand
    moved, gaps = start, []
    for _ in range(60):
        gaps.append(0.02 + moved[0, 3] - start[0, 3])
        setattr(limiter, where, [in_front_of_the_chest(moved, gaps[-1])])
        moved = follow_hand(start)
    assert np.diff(gaps).max() <= 0.3 * DT + NO_LIMIT and gaps[15] > 0.045
    assert gaps[-1] == pytest.approx(0.05, abs=1e-3)


def test_a_hand_does_not_come_closer_to_the_shoulder_than_the_elbow_bends(robot, hand):
    _, start, follow_hand = hand
    shoulder = robot.pose(robot.ready(), "link_right_arm_0")[:3, 3]
    target = np.array(start)
    target[:3, 3] = shoulder + [0.05, 0.0, 0.0]
    for _ in range(90):
        moved = follow_hand(target)
    folded = robot.pose(robot.q(right_arm_3=-144), "link_right_arm_6", "link_right_arm_0")
    assert np.linalg.norm(moved[:3, 3] - shoulder) == pytest.approx(np.linalg.norm(folded[:3, 3]), abs=1e-3)
    outside = shoulder + 1.5 * (moved[:3, 3] - shoulder)
    target[:3, 3] = outside
    for _ in range(30):
        moved = follow_hand(target)
    assert moved[:3, 3] == pytest.approx(outside, abs=1e-3), "the way back is free"


# Self-collision

FOREARM_AT_CHEST = {"right_arm_0": -20, "right_arm_1": -15, "right_arm_2": 30, "right_arm_3": -130, "left_arm_1": 60}


def follow(limiter, q, target, **options):
    limiter.near_collision(q)
    return limiter.limit_torso_pose(target, DT, **options)


def test_ready_pose_is_not_near_a_collision(robot):
    limiter = limiter_at(robot)
    assert not limiter.near_collision(robot.ready())
    assert min(pair.distance for pair in limiter.nearest) > 0.12


def test_only_arms_are_compared_with_the_torso_and_with_each_other(robot):
    """Neighbouring links are always close. If the SDK ever reported them, the torso could not move."""
    limiter = limiter_at(robot)
    state = limiter.distances.dyn_state
    state.set_q(robot.ready())
    robot.dynamics.compute_forward_kinematics(state)
    pairs = robot.dynamics.detect_collisions_or_nearest_links(state, 1000)
    sides = [{body_command.arm_side(pair.link1), body_command.arm_side(pair.link2)} for pair in pairs]
    assert len(pairs) == 43
    assert all(side in ({None, "right"}, {None, "left"}, {"right", "left"}) for side in sides)


def test_torso_stops_only_towards_a_near_forearm(model_m):
    q = model_m.ready(**FOREARM_AT_CHEST)
    limiter = limiter_at(model_m)
    assert limiter.near_collision(q)
    nearest = limiter.nearest[0]
    assert set(nearest.links) == {"link_torso_5", "link_right_arm_5"} and 0 < nearest.distance < 0.05
    start = limiter.limit_torso_pose(None, DT)
    for _ in range(30):
        towards = follow(limiter, q, torso(0.30, 0, start[2, 3]))
    assert distance(start, towards)[0] < 1e-6
    for _ in range(30):
        away = follow(limiter, q, torso(-0.10, 0, start[2, 3]))
    assert away[0, 3] < start[0, 3] - 0.1


def test_torso_may_move_with_a_near_forearm_that_comes_along(model_m):
    q = model_m.ready(**FOREARM_AT_CHEST)
    limiter = limiter_at(model_m)
    start = limiter.limit_torso_pose(None, DT)
    for _ in range(30):
        moved = follow(limiter, q, torso(0.30, 0, start[2, 3]), hands_on_chest=frozenset({"right"}))
    assert moved[0, 3] > start[0, 3] + 0.1


def test_an_arm_on_its_way_to_the_torso_counts_as_close_but_not_one_on_its_way_to_the_other_arm(model_m):
    limiter, ready = limiter_at(model_m), model_m.ready()
    assert not limiter.near_collision(ready, at_targets=model_m.ready(**FOREARM_AT_CHEST))
    assert limiter.near_arms() == {"right"} and not limiter.near_links()
    limiter.near_collision(ready, at_targets=model_m.ready(right_arm_2=30, left_arm_2=-30))
    assert limiter.near_arms() == set()


def test_torso_may_move_while_the_hands_are_close_to_each_other(model_m):
    q = model_m.ready(right_arm_2=30, left_arm_2=-30)
    limiter = limiter_at(model_m)
    assert limiter.near_collision(q)
    assert {body_command.arm_side(link) for link in limiter.nearest[0].links} == {"right", "left"}
    start = limiter.limit_torso_pose(None, DT)
    for _ in range(45):
        lower = follow(limiter, q, torso(start[0, 3], 0, 0.9))
    assert lower[2, 3] < start[2, 3] - 0.1


def test_a_near_forearm_that_follows_stops_the_shift_but_not_the_turn(model_m):
    """The hand turns with the operator. A torso that stays behind would be turned into."""
    chest = np.array([0.2, -0.1, 1.1])  # its right half comes forward when it turns left
    for following, turns in ((frozenset(), False), (frozenset({"right"}), True)):
        limiter = limiter_at(model_m)
        limiter.nearest = [
            body_command.NearPair(("link_torso_5", "link_right_arm_4"), (chest, chest + [0.04, 0, 0]), 0.04)]
        for _ in range(30):
            pose = limiter.limit_torso_pose(torso(0.30, yaw=40), DT, hands_following=following)
        assert pose[0, 3] == pytest.approx(0.10, abs=0.01) and limiter.torso_stopped
        assert (np.rad2deg(lean_and_yaw(pose[:3, :3])[2]) > 20) == turns


def test_drawing_back_goes_before_a_contact(robot):
    """The robot must not fall over while the base brakes."""
    forward = {"m": (0.30, 0.15), "a": (0.15, 0.10)}[robot.name]
    limiter = limiter_at(robot, torso(forward[0]))
    chest = np.array([0.1, 0.0, 1.0])
    limiter.nearest = [body_command.NearPair(("link_torso_5", "link_right_arm_4"), (chest, chest - [0.04, 0, 0]), 0.04)]
    assert settle(limiter, torso(forward[1]), 3.0)[0, 3] == pytest.approx(forward[0], abs=1e-3)
    assert settle(limiter, None, 3.0, base_moving=True)[0, 3] == pytest.approx(forward[1], abs=1e-3)


def test_torso_brakes_before_it_is_near(model_m):
    """The forearm stays in place while the chest approaches it, as with a closed grip."""
    q = model_m.ready(**{**FOREARM_AT_CHEST, "right_arm_3": -110})
    limiter = limiter_at(model_m)
    limiter.near_collision(q)
    pair = min(limiter.nearest, key=lambda near: near.distance)
    assert pair.distance > 0.09
    chest, forearm = (pair.points if body_command.arm_side(pair.links[1]) else pair.points[::-1])
    links = pair.links if body_command.arm_side(pair.links[1]) else pair.links[::-1]
    radii = np.linalg.norm(forearm - chest) - pair.distance
    now = start = limiter.limit_torso_pose(None, DT)
    gaps = []
    for _ in range(90):
        point = (now @ np.linalg.inv(start) @ np.r_[chest, 1])[:3]
        gaps.append(np.linalg.norm(forearm - point) - radii)
        limiter.nearest = [body_command.NearPair(links, (point, forearm), gaps[-1])]
        now = limiter.limit_torso_pose(torso(0.30, 0, start[2, 3]), DT)
    assert 0.035 < min(gaps) < 0.06


# Reach


def test_torso_kinematics_match_the_sdk(robot):
    limiter = limiter_at(robot)
    rng = np.random.default_rng(4)
    for _ in range(300):
        angles = [rng.uniform(*limiter.reach.limits[f"torso_{i}"]) for i in range(6)]
        roll = 1.016411 * angles[3] - 1.626717, -0.992927 * angles[3] + 1.591474
        angles[4] = np.clip(angles[4], *roll)
        q = robot.q(**{f"torso_{i}": np.rad2deg(angle) for i, angle in enumerate(angles)})
        pose = robot.pose(q)
        if np.deg2rad(-100) < sum(angles[1:4]) < np.deg2rad(100):
            assert limiter.reach.joint_positions(pose) == pytest.approx(angles, abs=1e-6)
            assert limiter.unreachable(pose) is None


def test_unreachable_poses_name_the_joint(model_m):
    limiter = limiter_at(model_m)
    assert limiter.unreachable(torso(z=1.6)) == "torso_1 and torso_2 cannot reach that far"
    assert "torso_3 would need" in limiter.unreachable(torso(0.0, 0, 0.90, pitch=50))
    assert "torso_0" in limiter.unreachable(torso(y=0.35))
    # At this lean torso_3 is at about 80 deg, which leaves torso_4 only a part of its 30 deg.
    q = model_m.q(torso_1=40, torso_2=-90, torso_3=80, torso_4=20)
    assert "torso_4" in limiter.unreachable(model_m.pose(q))


def test_the_torso_is_judged_by_what_its_ranges_leave_of_the_target(model_m):
    """This lean would reach the height, but it is cut to 25 deg. The other target is only outside the ranges."""
    limiter = limiter_at(model_m)
    for target, reachable, cut_reachable in ((torso(0.30, 0, 0.85, pitch=33), True, False),
                                             (torso(0.15, 0, 1.22, pitch=44), False, True)):
        settle(limiter, target, 0.1)
        assert (limiter.unreachable(target) is None) == reachable
        assert (limiter.unreachable(limiter.torso_goal) is None) == cut_reachable


# Commands


@pytest.fixture
def recorder():
    return type("Sdk", (), {name: staticmethod(lambda *a, _name=name: RecordingBuilder(_name, *a))
                            for name in fake_robot.BUILDERS})


def build(recorder, robot, no_head=False, **changes):
    targets = BodyTargets(**{"torso": torso(), "right_hand": translation(0.4, -0.2, 0.9),
                             "left_hand": translation(0.4, 0.2, 0.9), "head": np.array([0.1, 0.2]), **changes})
    builder = BodyCommandBuilder(recorder, robot.dynamics, robot.joint_names, DT, arm_limits(robot))
    return builder.build(targets, no_head)


def sent(command):
    return SentCommand.parse(RecordingBuilder("RobotCommandBuilder").set_command(command))


def parts(command):
    body = command.child("set_body_command")
    return {name: dict(body.child(f"set_{name}_command").calls) for name in ("torso", "right_arm", "left_arm")}


def test_command_carries_the_targets(recorder, robot):
    command = sent(build(recorder, robot, left_reference="link_torso_5", base_velocity=(0.1, -0.2, 0.3),
                         reset_reference=frozenset({"torso", "left"})))
    assert np.allclose(command.targets["link_torso_5"], torso())
    assert np.allclose(command.targets["link_right_arm_6"], translation(0.4, -0.2, 0.9))
    assert command.references == {"link_torso_5": "base", "link_right_arm_6": "base",
                                  "link_left_arm_6": "link_torso_5"}
    assert command.resets == {"link_torso_5": True, "link_right_arm_6": False, "link_left_arm_6": True}
    assert command.head == [0.1, 0.2]
    assert command.base_linear == pytest.approx([0.1, -0.2]) and command.base_angular == 0.3
    assert (command.base_hold, command.body_hold) == (0.5, 1.0)


def test_head_is_left_out_on_request(recorder, robot):
    assert sent(build(recorder, robot, no_head=True)).head is None
    assert sent(build(recorder, robot, head=None)).head is None


def test_gains_are_those_of_the_grip_mode(recorder, robot):
    """Everything but the times, which follow the higher command rate, and the limits of the arms."""
    args = fake_robot.teleop.parse_args(["--local_ip", "127.0.0.1", "--meta_quest_ip", "127.0.0.1"])
    state = fake_robot.teleop.VRControlState()
    grip_mode = GripControl(recorder, args, robot.dynamics, robot.joint_names, state)
    state.torso_locked_pose = torso()
    state.right_hand_locked_pose, state.left_hand_locked_pose = translation(0.4, -0.2, 0.9), translation(0.4, 0.2, 0.9)
    expected, actual = parts(grip_mode.command()), parts(build(recorder, robot))
    for part, calls in expected.items():
        assert calls.keys() == actual[part].keys()
        skipped = {"add_joint_limit"} if part != "torso" else set()
        for name in calls.keys() - {"set_command_header", "set_minimum_time"} - skipped:
            for want, got in zip(calls[name], actual[part][name], strict=False):
                assert np.all(np.asarray(want) == np.asarray(got)), (part, name)
    assert actual["torso"]["set_minimum_time"] == (pytest.approx(1.02 / 30),)


def test_elbow_target_is_weak_but_not_ignored(recorder, robot):
    elbow = np.deg2rad([5.0, -30.0, 10.0, -100.0, 0.0, 30.0, 0.0])
    built = parts(build(recorder, robot, right_elbow=elbow))
    position, _, k_p, k_d, cost_weight = built["right_arm"]["set_nullspace_joint_target"]
    assert np.allclose(position, elbow) and (k_p, k_d, cost_weight) == (0.05, 0.3, 1e-2)
    left = built["left_arm"]["set_nullspace_joint_target"]
    assert np.allclose(left[0], np.deg2rad([0, 15, 0, -120, 0, 40, 0])) and left[2:] == (0.2, 0.3, 1e-3)


def test_joint_limits_never_exceed_the_model(recorder, robot):
    fake = FakeRobot()
    fake.joint_range = 1.0
    limits = sent(BodyCommandBuilder(recorder, fake.get_dynamics(), robot.joint_names, DT, arm_limits(robot)).build(
        BodyTargets(torso(), translation(0.4, -0.2, 0.9), translation(0.4, 0.2, 0.9)))).joint_limits
    assert {name: limit for name, limit in limits.items() if name.startswith("torso")} == {
        "torso_1": (-0.523598776, 1.0), "torso_2": (-1.0, -0.2)}


def test_the_command_has_the_arm_limits_that_hold_now(recorder, robot):
    limits = arm_limits(robot)
    builder = BodyCommandBuilder(recorder, robot.dynamics, robot.joint_names, DT, limits)

    def in_command(side):
        command = sent(builder.build(BodyTargets(torso(), translation(0.4, -0.2, 0.9), translation(0.4, 0.2, 0.9))))
        return {name: limit for name, limit in command.joint_limits.items() if name.startswith(side)}

    before = {side: in_command(side) for side in limits}
    outside = np.deg2rad([0, -95, 0, -90, 0, 30, 0])
    limits["right"].start(outside)
    assert in_command("right")["right_arm_1"][0] < outside[1] and in_command("left") == before["left"]


def test_real_sdk_builds_the_command(robot):
    targets = BodyTargets(torso(), translation(0.4, -0.2, 0.9), translation(0.4, 0.2, 0.9), head=[0.0, 0.1],
                          right_elbow=np.zeros(7))
    command = BodyCommandBuilder(rby, robot.dynamics, robot.joint_names, DT, arm_limits(robot)).build(targets, no_head=False)
    assert isinstance(rby.RobotCommandBuilder().set_command(command), rby.RobotCommandBuilder)
    assert Settings.dt == 0.1, "the grip mode keeps its own period"

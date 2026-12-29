import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from fake_robot import LEFT_ARM, RIGHT_ARM, TORSO, FakeHeadset, FakeRobot, hand, pose, teleop, use_fake_gripper


def test_a_dry_run_only_reads_the_robot(session, monkeypatch):
    gripper = use_fake_gripper(monkeypatch)
    s = session(dry_run=True, no_gripper=False)
    s.headset.show(hand(primary=True), hand())
    s.wait(0.2)
    s.headset.show(hand(grip=1.0, trigger=1.0, stick=(0, 1)), hand(grip=1.0))
    s.wait(0.5)
    assert teleop.SystemContext.vr_state.is_right_following
    s.headset.show(hand(secondary=True), hand(primary=True))
    s.wait(0.3)
    assert [event for _, event in s.robot.log] == ["connect"]
    assert not s.robot.sent and gripper.target_q is None and not s.failures


def test_disabled_parts_do_not_follow(session):
    s = session(disable={"left_arm", "torso"}, base_speed=0.0)
    head = pose(0, 1.6, 0)
    s.begin(head)
    before = s.last
    s.headset.show(hand(grip=1.0), hand(grip=1.0), head)
    s.wait(0.3)
    s.headset.move(hand(pose(0, 0, 0.1), grip=1.0, stick=(1, 1)), hand(pose(0, 0, 0.1), grip=1.0, stick=(1, 1)),
                   pose(0, 1.5, 0))
    s.wait(0.5)
    np.testing.assert_allclose(s.moved(RIGHT_ARM, before), (0.1, 0, 0), atol=1e-3)
    for link in (LEFT_ARM, TORSO):
        np.testing.assert_allclose(s.moved(link, before), 0, atol=1e-9)
    assert not s.last.base_linear.any() and s.last.base_angular == 0


def unity(yaw=0.0, pitch=0.0):
    """Unity head rotation: yaw to the right, then pitch down (degrees)."""
    return tuple(Rotation.from_euler("YX", [yaw, pitch], degrees=True).as_quat())


@pytest.mark.parametrize("facing", [unity(), unity(pitch=40), unity(yaw=90), unity(yaw=-150, pitch=60)])
def test_the_torso_follows_the_head_in_all_directions(session, facing):
    s = session()
    s.begin(pose(0, 1.6, 0, facing))
    before = s.last
    s.headset.show(hand(grip=1.0), hand(grip=1.0), pose(0, 1.6, 0, facing))
    s.wait(0.3)
    level = Rotation.from_euler("Y", Rotation.from_quat(facing).as_euler("YXZ")[0])
    right, up, forward = level.apply([0.1, -0.05, 0.15])
    s.headset.show(hand(grip=1.0), hand(grip=1.0), pose(right, 1.6 + up, forward, facing))
    s.wait(0.5)
    np.testing.assert_allclose(s.moved(TORSO, before), (0.15, -0.1, -0.05), atol=1e-4)


@pytest.mark.parametrize("head, expected", [((5, 0, 5), (0.3, -0.2)), ((-5, 0, -5), (-0.2, 0.2))])
def test_the_torso_stops_before_the_robot_tips_over(session, head, expected):
    s = session()
    s.begin(pose(0, 1.6, 0))
    s.headset.show(hand(grip=1.0), hand(grip=1.0), pose(0, 1.6, 0))
    s.wait(0.3)
    s.headset.show(hand(grip=1.0), hand(grip=1.0), pose(head[0], 1.6, head[2]))
    s.wait(0.5)
    np.testing.assert_allclose(s.last.targets[TORSO][:2, 3], expected, atol=1e-6)


@pytest.mark.parametrize("model, farthest", [("m", (0.30, 0.20)), ("a", (0.15, 0.05)), ("A", (0.15, 0.05))])
def test_each_model_has_its_own_torso_range(model, farthest):
    start, head = np.eye(4), np.eye(4)
    start[:3, 3], head[:3, 3] = (0.10, 0.0, 1.0), (1.0, 1.0, 0.0)
    target = teleop.torso_target_in_all_directions(np.eye(4), head, start, model)
    np.testing.assert_allclose(target[:2, 3], farthest)


def test_a_torso_outside_the_range_does_not_jump_back(session):
    start = np.eye(4)
    start[:3, 3] = 0.4, -0.3, 1.0
    np.testing.assert_allclose(teleop.torso_target_in_all_directions(np.eye(4), np.eye(4), start), start)


@pytest.mark.parametrize("whole_body", [False, True])
@pytest.mark.parametrize("robot_range, torso_1_upper, torso_2_lower", [
    (10.0, None, np.deg2rad(-140)),  # a robot that still reports a wider range than torso_2 has
    (1.0, 1.0, -1.0),
])
def test_commands_keep_the_joints_inside_the_range_of_the_robot(session, whole_body, robot_range, torso_1_upper,
                                                                torso_2_lower):
    robot = FakeRobot()
    robot.joint_range = robot_range
    s = session(robot=robot, whole_body=whole_body)
    s.begin()
    assert s.last.joint_limits["torso_2"] == pytest.approx((torso_2_lower, -0.2))
    assert s.last.joint_limits["torso_1"][1] == pytest.approx(torso_1_upper or (1.3 if whole_body else 1.6))


def test_grippers_that_do_not_answer_are_left_out(session, monkeypatch):
    gripper = use_fake_gripper(monkeypatch)
    gripper.initialize = lambda **_: False
    s = session(no_gripper=False)
    s.begin()
    s.headset.move(hand(trigger=1.0), hand())
    s.wait(0.3)
    assert gripper.target_q is None and not s.failures


def test_a_ends_the_program_when_the_robot_was_powered_off(session):
    s = session()
    s.begin()
    s.headset.show(hand(secondary=True), hand())
    s.wait(0.3)
    s.robot.enabled = False
    sent, ready_poses = len(s.robot.sent), len(s.robot.events("ready.start"))
    s.headset.show(hand(primary=True), hand())
    s.wait(1.0)
    assert not s.thread.is_alive()
    assert len(s.robot.sent) == sent and len(s.robot.events("ready.start")) == ready_poses


def test_base_speed_is_the_full_stick_speed(session):
    s = session(base_speed=0.1)
    s.begin()
    s.headset.show(hand(stick=(0, 1)), hand(stick=(1, 0)))
    s.wait(2.5)
    assert s.last.base_linear[0] == pytest.approx(0.1, abs=0.002)
    assert s.last.base_angular == pytest.approx(-0.1, abs=0.002)


def test_the_control_manager_mode_is_selectable(session):
    assert session().robot.events("enable unlimited=True")
    assert session(standard_mode=True).robot.events("enable unlimited=False")


def test_a_second_input_source_is_ignored(session):
    s = session()
    s.begin()
    other = FakeHeadset(s.port)
    other.show(hand(stick=(0, 1), primary=True), hand())
    s.wait(0.6)
    other.closed = True
    assert len(s.robot.events("ready.start")) == 1 and not s.last.base_linear.any()


def test_a_taken_port_ends_the_program_instead_of_running_without_input(session):
    first = session()
    second = session(local_port=first.port)
    assert "in use" in second.failures["main"] and not second.robot.events("power_on")


@pytest.mark.parametrize("arguments, expected", [
    (["--webxr"], {"local_ip": "127.0.0.1", "meta_quest_ip": "127.0.0.1", "base_speed": 0.3}),
    (["--webxr", "--base_speed", "0.7"], {"base_speed": 0.7}),
    (["--webxr", "--disable", "base,torso"], {"base_speed": 0.0, "disable": {"base", "torso"}}),
    (["--local_ip", "a", "--meta_quest_ip", "b"], {"base_speed": 0.7, "webxr": False, "dry_run": False,
                                                   "standard_mode": False, "local_port": 5005, "rby1_model": "m"}),
])
def test_command_line_defaults(arguments, expected):
    args = vars(teleop.parse_args(arguments))
    assert {name: args[name] for name in expected} == expected


@pytest.mark.parametrize("arguments, expected", [
    ([], True), (["--torso_all_directions"], True), (["--no_torso_all_directions"], False),
    (["--whole_body"], True), (["--cartesian_position"], True)])
def test_the_torso_follows_in_all_directions_by_default(arguments, expected):
    assert teleop.parse_args(["--webxr", *arguments]).torso_all_directions is expected


@pytest.mark.parametrize("arguments", [[], ["--local_ip", "a"], ["--webxr", "--disable", "leg"],
                                       ["--webxr", "--base_speed", "2"]])
def test_command_line_errors(arguments):
    with pytest.raises(SystemExit):
        teleop.parse_args(arguments)


def test_position_control_sends_the_same_targets_without_impedance(session):
    s = session(cartesian_position=True)
    s.begin(pose(0, 1.6, 0))
    before = s.last
    assert set(before.resets.values()) == {None}
    s.headset.show(hand(grip=1.0), hand(secondary=True), pose(0, 1.6, 0))
    s.wait(0.3)
    s.headset.move(hand(pose(0, 0, -0.1), grip=1.0), hand(secondary=True), pose(0, 1.5, 0))
    s.wait(0.5)
    np.testing.assert_allclose(s.moved(RIGHT_ARM, before), (-0.1, 0, 0), atol=1e-3)
    np.testing.assert_allclose(s.moved(TORSO, before), (0, 0, -0.1), atol=1e-4)
    assert s.last.references == {TORSO: "base", RIGHT_ARM: "base", LEFT_ARM: TORSO}


def test_position_control_keeps_the_hand_within_reach(session):
    s = session(cartesian_position=True)  # the fake arm is stretched in the ready pose
    s.begin()
    shoulder = s.robot.poses["link_right_arm_0"][:3, 3]
    reach = np.linalg.norm(s.last.targets[RIGHT_ARM][:3, 3] - shoulder)
    s.headset.show(hand(grip=1.0), hand())
    s.wait(0.3)
    s.headset.move(hand(pose(0, 0, 0.4), grip=1.0), hand())
    s.wait(0.5)
    target = s.last.targets[RIGHT_ARM][:3, 3]
    assert np.linalg.norm(target - shoulder) == pytest.approx(reach, abs=1e-6)
    np.testing.assert_allclose(np.cross(target - shoulder, (0.8, 0, -0.4)), 0, atol=1e-3)


def test_position_control_excludes_whole_body():
    with pytest.raises(SystemExit):
        teleop.parse_args(["--webxr", "--cartesian_position", "--whole_body"])

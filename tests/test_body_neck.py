"""--body_tracking with the headset around the neck: the whole way from the page's frame to the robot command."""
import logging
import types

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from body_session import GRIPS, NO_GRIPS, BodySession, ScriptedOperator, body_control
from fake_robot import TORSO, teleop
from rby1_xr_teleop.scripted import HAND_OUT
from rby1_xr_teleop.state import RobotInfo
from rby1_xr_teleop.xr_frame import XRFrame
from robot_models import RobotModel
from test_body_teleoperation import VERSIONS, assert_safe, joint_motion
from trunk import LIFTED, NO_FRONT, STAND_UPRIGHT, TOO_LOW, HeadsetTrunk

HANGING = (0.05, 0.0, -0.55)
OUT = {"right_hand": HAND_OUT, "left_hand": HAND_OUT}
DOWN = {"right_hand": HANGING, "left_hand": HANGING}


@pytest.fixture
def run(monkeypatch):
    return lambda script, **options: BodySession(monkeypatch, script, **options)


# Where a headset is after it was taken off, from the middle of the shoulders.
TABLE = {"hang": (0.15, 0.4, -0.55), "mount": (0.0, 40.0, 8.0)}
CHAIR = {"hang": (0.6, 0.0, -0.90), "mount": (0.0, 60.0, 0.0)}
SHELF = {"hang": (0.15, 0.5, -0.10), "mount": (0.0, 20.0, 40.0)}
OVER_THE_HEAD = {"hang": (0.25, 0.1, 0.40), "mount": (0.0, 10.0, 8.0)}


def put_on(s, **operator):
    """Arms out, right A, and hands down before the second right A."""
    yield from s.hold(0.3, wear="neck", body_tracked=False, **operator)
    yield from s.move(0.4, **OUT)
    yield from s.press_a()
    yield 0.6
    yield from s.move(0.2, **DOWN)
    yield 0.8


def rpy(pose):
    return Rotation.from_matrix(pose[:3, :3]).as_euler("xyz", degrees=True)


@pytest.mark.parametrize("facing", [0, 45, 90, 180])
def test_a_bow_is_a_bow_forward_whatever_the_heading_and_the_hands(run, facing):
    def script(s):
        yield from put_on(s, body_deg=float(facing))
        yield from s.hold(2.2, **GRIPS)
        s.mark("bow")
        yield from s.move(1.0, bow_deg=20.0)
        yield 1.0

    s = run(script)
    assert s.moved("torso", "bow")[0] > 0.1
    np.testing.assert_allclose(rpy(s.sent[-1].targets.torso), [0, 20, 0], atol=2.0)
    assert s.followed("bow") == {"right", "left", "torso"}


def test_nothing_moves_without_grips(run):
    def script(s):
        yield from put_on(s)
        s.mark("free")
        yield from s.move(0.5, bow_deg=30.0, body_deg=20.0)
        yield from s.hold(0.5, right_squeeze=1.0)
        s.mark("one")
        yield from s.move(0.5, bow_deg=0.0)
        yield 0.5

    s = run(script)
    assert s.moved("torso", "free")[0] < 1e-6
    assert s.followed("free", "one") == {"right"} and s.followed("one") == {"right"}


def test_a_squeeze_after_a_pause_does_not_repeat_what_happened_in_it(run):
    def script(s):
        yield from put_on(s)
        yield from s.hold(2.2, **GRIPS)
        yield from s.hold(0.5, **NO_GRIPS)
        s.mark("pause")
        yield from s.move(1.0, xy=(0.5, 0.0), bow_deg=15.0)
        yield from s.hold(1.5, **GRIPS)

    s = run(script)
    assert "torso" in s.followed("pause") and s.moved("torso", "pause")[0] < 0.005


@pytest.mark.parametrize("fault", [{"head_tracked": False}, {"hang": (0.15, 0.0, 0.0)}, {"mount": (10.0, 90.0, 8.0)}])
def test_after_a_loss_nothing_moves_without_a_new_squeeze(run, fault):
    def script(s):
        yield from put_on(s)
        yield from s.hold(2.2, **GRIPS)
        s.mark("fault")
        yield from s.hold(0.3, **fault)
        s.mark("stopped")
        yield from s.hold(0.7, head_tracked=True)
        s.mark("grace over")
        yield 0.2
        s.mark("later")
        yield from s.move(0.5, bow_deg=20.0)
        yield 0.5
        s.mark("one new squeeze")
        yield from s.hold(0.1, right_squeeze=0.0)
        yield from s.hold(1.0, right_squeeze=1.0)
        s.mark("both open")
        yield from s.hold(0.1, **NO_GRIPS)
        yield from s.hold(1.0, **GRIPS)

    s = run(script)
    assert s.moved("torso", "fault", "one new squeeze")[0] < 0.02
    assert "torso" not in s.followed("stopped", "both open")
    assert s.followed("later", "one new squeeze") == set()
    assert s.followed("one new squeeze", "both open") == set()  # the left grip is still held from before the loss
    assert s.followed("both open") == {"right", "left", "torso"}


def test_a_headset_on_its_way_to_the_face_stops_the_robot(run):
    def script(s):
        yield from put_on(s)
        yield from s.hold(2.2, **GRIPS)
        s.mark("lift")
        yield from s.move(1.2, hang=(0.1, 0.0, 0.25), mount=(0.0, 0.0, 0.0))
        s.mark("face")
        yield 1.0
        s.mark("squeeze")
        yield from s.hold(0.1, **NO_GRIPS)
        yield from s.hold(1.0, **GRIPS)

    s = run(script)
    assert s.moved("torso", "lift")[0] < 0.20 and "torso" not in s.followed("face")
    assert s.followed("squeeze") == set() and s.note_at("squeeze") == LIFTED


@pytest.mark.parametrize("place", [TABLE, CHAIR])
@pytest.mark.parametrize("seen", [True, False])
def test_a_headset_that_lies_somewhere_low_does_not_start_an_arm(run, place, seen):
    """The arm would move by more than half a metre, to where the hand is from the headset."""
    def script(s):
        yield from put_on(s)
        yield from s.hold(1.0, right_squeeze=1.0)
        yield from s.hold(0.3, **NO_GRIPS)
        s.op.head_tracked = seen
        yield from s.move(1.0, right_hand=(0.35, 0.0, -0.3), **place)
        yield from s.hold(1.0, head_tracked=True)
        s.mark("squeeze")
        yield from s.hold(1.0, **GRIPS)
        s.mark("told")
        yield from s.hold(0.1, **NO_GRIPS)
        yield from s.move(1.0, hang=(0.15, 0.0, -0.1), mount=(10.0, 40.0, 8.0))
        yield 0.3
        s.mark("around the neck")
        yield from s.hold(1.0, **GRIPS)

    s = run(script)
    assert s.followed("squeeze", "told") == set() and s.note_at("told") == TOO_LOW
    assert s.moved("right", "squeeze", "told")[0] < 1e-6
    assert s.followed("around the neck") == {"right", "left", "torso"}


def test_a_headset_that_was_taken_off_needs_right_a_also_at_the_same_height(run):
    def script(s):
        yield from put_on(s)
        yield from s.hold(1.0, right_squeeze=1.0)
        yield from s.hold(0.3, **NO_GRIPS)
        yield from s.move(0.8, **OVER_THE_HEAD)
        yield from s.move(0.8, **SHELF)
        yield 0.5
        s.mark("squeeze")
        yield from s.hold(1.0, **GRIPS)
        s.mark("told")
        yield from s.hold(0.1, **NO_GRIPS)
        yield from s.move(1.0, hang=(0.15, 0.0, -0.1), mount=(5.0, 50.0, 0.0))
        s.mark("around the neck")
        yield from s.hold(1.0, **GRIPS)
        yield from s.hold(0.1, **NO_GRIPS)
        yield from put_on(s)
        s.mark("a")
        yield from s.hold(1.0, **GRIPS)

    s = run(script)
    assert s.followed("squeeze", "a") == set() and s.note_at("told") == LIFTED
    assert s.followed("a") == {"right", "left", "torso"}


def test_each_first_right_a_takes_the_headset_as_it_hangs_then(run):
    def script(s):
        yield from put_on(s)
        yield from s.hold(0.5, **GRIPS)
        yield from s.hold(0.2, right_b=True, **NO_GRIPS)
        s.set(right_b=False)
        yield from s.move(1.0, hang=(0.10, 0.0, 0.12), mount=(-10.0, 60.0, -35.0))  # too high for the last right A
        yield from put_on(s)
        yield from s.hold(1.0, **GRIPS)
        s.mark("bow")
        yield from s.move(1.0, bow_deg=20.0)
        yield 1.0

    s = run(script)
    assert s.followed("bow") == {"right", "left", "torso"}
    np.testing.assert_allclose(rpy(s.sent[-1].targets.torso), [0, 20, 0], atol=1.0)


@pytest.mark.parametrize("mount", [(0.10, 0.0, -0.20), (0.15, 0.0, -0.10), (0.20, 0.0, 0.12)])
@pytest.mark.parametrize("motion", [{"bow_deg": 45.0}, {"xy": (2.0, -0.5)}, {"body_deg": 25.0, "bow_deg": -5.0}])
def test_what_an_operator_does_between_two_squeezes_refuses_nothing(run, mount, motion):
    def script(s):
        yield from put_on(s, hang=mount)
        yield from s.hold(0.5, **GRIPS)
        yield from s.hold(0.3, **NO_GRIPS)
        yield from s.move(1.5, **motion)
        s.mark("squeeze")
        yield from s.hold(0.5, **GRIPS)

    assert run(script).followed("squeeze") == {"right", "left", "torso"}


@pytest.mark.parametrize("operator, note", [
    ({"right_hand": (0.3, 0.0, -0.32), "left_hand": (0.3, 0.0, -0.32)}, NO_FRONT),  # forearms forward
    ({**DOWN}, NO_FRONT), ({**OUT, "left_tracked": False}, NO_FRONT),
    # The middle of these hands is 0.29 m in front of the headset.
    ({"right_hand": (0.75, 0.0, 0.0), "left_hand": (0.03, 0.05, -0.6), "hang": (0.10, 0.0, -0.10)}, NO_FRONT),
    ({**OUT, **TABLE}, TOO_LOW), ({**OUT, **CHAIR, "hang": (0.2, 0.0, -0.90)}, TOO_LOW)])
def test_right_a_needs_both_arms_out_and_the_headset_at_the_neck(run, operator, note):
    def script(s):
        yield from s.hold(0.8, wear="neck", body_tracked=False, **operator)
        yield from s.press_a()
        yield 1.5
        s.mark("end")

    s = run(script)
    assert not s.sent and "ready.start" not in str(s.robot.log) and s.note_at("end") == note


@pytest.mark.parametrize("bow, stands_up, starts", [(29.0, False, False), (29.0, True, True), (10.0, False, True)])
def test_a_bow_during_the_ready_pose_does_not_tilt_the_front(run, bow, stands_up, starts):
    """The front is taken at the second right A, which comes by itself after the ready pose."""
    def script(s):
        yield from s.hold(0.3, wear="neck", body_tracked=False, mount=(12.0, 70.0, 12.0))
        yield from s.move(0.4, **OUT)
        yield from s.press_a()
        yield 0.6
        yield from s.move(0.4, bow_deg=bow, body_deg=20.0, **DOWN)
        yield 0.8  # the ready pose is over
        s.mark("bent")
        if stands_up:
            yield from s.move(0.5, bow_deg=0.0)
        yield 1.8
        s.mark("waited")
        yield from s.move(0.5, bow_deg=0.0)
        yield from s.hold(1.0, **GRIPS)
        s.mark("bow")
        yield from s.move(1.0, bow_deg=20.0)
        yield 1.0

    s = run(script)
    if not starts:
        assert not s.sent and s.note_at("waited") == STAND_UPRIGHT
        return
    if stands_up:
        assert not [sent for sent in s.sent if sent.time <= s.marks["bent"]]
    np.testing.assert_allclose(rpy(s.sent[-1].targets.torso), [0, 20, 0], atol=1.0)


@pytest.mark.parametrize("down", [0, 40, 80, 95])
@pytest.mark.parametrize("facing", [-120.0, 0.0, 45.0])
@pytest.mark.parametrize("bow", [0.0, 25.0, 60.0])
def test_the_turn_of_the_operator_is_known_at_any_tilt_and_in_a_bow(down, facing, bow):
    trunk = HeadsetTrunk(body_control.core_settings(teleop.parse_args(["--webxr", "--body_tracking"]), "neck"),
                         RobotInfo())
    operator = ScriptedOperator(wear="neck", body_tracked=False, mount=(10.0, float(down), 8.0))

    def see():
        trunk.core = types.SimpleNamespace(last_frame=XRFrame(head=operator.xr_frame().head))

    see()
    trunk.guard.pose = trunk.core.last_frame.head
    trunk.first_right_a_done()
    operator.body_deg, operator.bow_deg = facing, bow
    see()
    assert np.rad2deg(trunk.turn()) == pytest.approx(facing, abs=1e-6)


def test_a_headset_that_only_repeats_its_last_pose_stops_the_robot(run):
    def script(s):
        yield from put_on(s)
        yield from s.hold(1.0, **GRIPS)
        yield from s.move(0.3, bow_deg=5.0)
        s.mark("frozen")
        yield from s.hold(0.4, head_frozen=True)
        s.mark("torso stops")
        yield 1.1
        s.mark("arms stop")
        yield 0.5
        s.mark("end")

    s = run(script)
    assert "torso" in s.followed("frozen", "torso stops") and "torso" not in s.followed("torso stops")
    assert s.followed("arms stop") == set() and s.note_at("end") == HeadsetTrunk.lost


def test_the_operator_has_to_face_the_way_of_the_chest(run):
    def script(s):
        yield from put_on(s)
        yield from s.move(0.5, body_deg=45.0)
        s.mark("turned")
        yield from s.hold(1.0, **GRIPS)
        s.mark("told")
        yield from s.hold(0.1, **NO_GRIPS)
        yield from s.move(0.5, body_deg=20.0)
        yield from s.hold(1.0, **GRIPS)

    s = run(script)
    assert s.followed("turned", "told") == set() and "Turn right" in s.note_at("told")
    assert s.followed("told") == {"right", "left", "torso"}


@pytest.mark.parametrize("held", [GRIPS, NO_GRIPS])
def test_another_way_to_wear_the_headset_ends_teleoperation(run, held):
    def script(s):
        yield from put_on(s)
        yield from s.hold(2.2, **held)
        s.mark("change")
        yield from s.hold(0.5, wear="head", body_tracked=True)
        s.mark("changed")
        yield from s.hold(0.1, **NO_GRIPS)
        yield from s.hold(1.0, **GRIPS)

    s = run(script)
    assert not s.between("changed") and "The way to wear the headset has changed" in s.note_at("changed")
    assert s.robot.events("stream.cancel")


@pytest.mark.parametrize("after", [0.3, 0.8, 1.06])  # with stretched arms, in the ready pose, in the take-over
def test_the_way_of_wearing_may_not_change_during_the_start(run, after):
    def script(s):
        yield from s.hold(0.3, wear="neck", body_tracked=False)
        yield from s.move(0.4, **OUT)
        yield from s.press_a()
        yield after - 0.2
        assert not s.sent
        yield from s.hold(2.0, wear="head", body_tracked=True)

    assert not run(script).sent


def test_no_elbow_no_steps_and_a_wrong_body_is_ignored(run):
    def script(s):
        yield from put_on(s)
        yield from s.hold(2.2, body_tracked=True, shoulder_shift=(0.0, 0.0, -0.3), **GRIPS)
        s.mark("click")
        yield from s.hold(0.2, left_click=True)
        yield from s.move(0.5, xy=(0.3, 0.0))
        yield 0.5

    s = run(script)
    assert all(sent.targets.right_elbow is None and sent.targets.left_elbow is None for sent in s.sent)
    assert not any(np.any(sent.targets.base_velocity) for sent in s.sent)


def test_the_head_keeps_its_gaze_while_the_torso_bows(run):
    def script(s):
        yield from put_on(s)
        yield from s.hold(2.2, **GRIPS)
        s.mark("bow")
        yield from s.move(1.0, bow_deg=20.0)
        yield 1.0

    s = run(script)
    np.testing.assert_allclose(np.rad2deg(s.sent[-1].targets.head), [0, -20], atol=2.0)


def test_a_dry_run_names_the_way_of_wearing(run, caplog):
    def script(s):
        yield from put_on(s)
        yield from s.hold(1.5, **GRIPS)

    with caplog.at_level(logging.INFO):
        s = run(script, dry_run=True)
    lines = [record.message for record in caplog.records if "following:" in record.message]
    assert not s.sent and "headset around the neck" in lines[-1] and "elbow" not in lines[-1]


def test_both_ways_work_in_turn(run):
    def script(s):
        yield from s.start()
        yield from s.hold(2.2, **GRIPS)
        yield from s.hold(0.2, right_b=True, **NO_GRIPS)
        s.set(right_b=False)
        yield from put_on(s)
        s.mark("neck")
        yield from s.hold(1.0, **GRIPS)

    s = run(script)
    assert s.followed("neck") == {"right", "left", "torso"}


@pytest.mark.parametrize("name", ["a", "m"])
def test_a_session_on_a_robot_with_joints_keeps_every_limit(monkeypatch, name):
    def script(s):
        yield from put_on(s, mount=(-8.0, 70.0, -10.0))
        yield from s.move(0.3, right_hand=(0.35, 0.0, -0.25), left_hand=(0.35, 0.0, -0.25))
        s.mark("squeeze")
        yield from s.hold(2.0, **GRIPS)
        s.mark("bow")
        yield from s.move(0.8, bow_deg=8.0)
        yield 1.0
        s.mark("bent")
        yield from s.move(0.5, bow_deg=50.0, body_deg=60.0, xy=(0.6, -0.3))  # farther than the robot goes
        yield 1.0
        yield from s.hold(0.3, right_stick=(0.0, 1.0), left_stick=(1.0, 0.0))
        yield from s.hold(0.3, head_tracked=False)
        yield from s.hold(0.8, head_tracked=True)
        s.set(right_stick=(0.0, 0.0), left_stick=(0.0, 0.0), **NO_GRIPS)
        yield from s.move(0.5, bow_deg=0.0, body_deg=0.0)
        yield from s.hold(1.5, **GRIPS)
        yield from s.move(1.0, **OVER_THE_HEAD)
        yield from s.move(0.3, **TABLE)
        yield 1.0

    model = RobotModel(name)
    s = BodySession(monkeypatch, script, VERSIONS[name], model)
    assert_safe(s, model)
    still = joint_motion(s, "squeeze", "bow")
    assert max(value for joint, value in still.items() if "arm" in joint or "torso" in joint) < 0.5, still
    upright, bent = ([sent for sent in s.sent if sent.time <= s.marks[mark]][-1] for mark in ("bow", "bent"))
    np.testing.assert_allclose(rpy(bent.measured[TORSO]) - rpy(upright.measured[TORSO]), [0, 8, 0], atol=1.0)

"""--body_tracking with the headset around the neck: the whole way from the page's frame to the robot command."""
import logging
import types

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from body_input import MAX_CARRIED_BY_A_HAND_M, MAX_CARRIED_M, CarriedAway
from body_session import FRAME_S, GRIPS, NO_GRIPS, BodySession, ScriptedOperator, body_control
from fake_robot import TORSO, teleop
from rby1_xr_teleop.scripted import HAND_OUT, HAND_REST
from rby1_xr_teleop.state import RobotInfo
from rby1_xr_teleop.xr_frame import XRFrame
from robot_models import RobotModel
from test_body_teleoperation import VERSIONS, assert_safe, joint_motion
from trunk import CARRIED_AWAY, HANDS_ABOVE_HEADSET, LIFTED, NO_FRONT, OTHER_ORIGIN, STAND_UPRIGHT, TOO_LOW, HeadsetTrunk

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


def beside(degrees, length=0.60):
    """Both arms stretched, but to the left of where the chest points."""
    hand = (length * np.cos(np.deg2rad(degrees)), length * np.sin(np.deg2rad(degrees)), 0.0)
    return {"right_hand": hand, "left_hand": hand}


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
        yield from s.move(1.0, xy=(0.5, 0.0))
        yield from s.hold(1.5, **GRIPS)

    s = run(script)
    assert "torso" in s.followed("pause") and s.moved("torso", "pause")[0] < 0.005


def test_a_squeeze_after_a_bow_leads_the_torso_slowly_to_the_operators_lean(run):
    def script(s):
        yield from put_on(s)
        yield from s.hold(2.2, **GRIPS)
        yield from s.hold(0.5, **NO_GRIPS)
        yield from s.move(1.0, xy=(0.5, 0.0), bow_deg=15.0)
        s.mark("squeeze")
        yield from s.hold(0.5, **GRIPS)
        s.mark("on the way")
        yield 2.5
        s.mark("there")

    s = run(script)
    assert 0.5 < s.moved("torso", "squeeze", "on the way")[1] < 6
    shift, turn = s.moved("torso", "squeeze", "there")
    assert turn == pytest.approx(15, abs=0.5) and shift < 0.2, "the bow counts, the walk does not"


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


@pytest.mark.parametrize("seconds", [0.8, 2.0])
def test_a_headset_that_is_laid_down_with_closed_grips_stops_the_robot(run, seconds):
    def script(s):
        yield from put_on(s)
        yield from s.hold(1.0, **GRIPS)
        s.mark("down")
        yield from s.move(seconds, **CHAIR)
        s.mark("lies")
        yield 1.1
        s.mark("stopped")
        yield 0.5
        s.mark("end")

    s = run(script)
    assert s.moved("torso", "down")[0] < 0.6 and "torso" not in s.followed("lies")  # CHAIR is 0.92 m away
    assert s.followed("stopped") == set() and s.note_at("end") == TOO_LOW


@pytest.mark.parametrize("motion, note", [(OVER_THE_HEAD, LIFTED), (TABLE, TOO_LOW)])
def test_with_open_grips_the_operator_is_not_told_to_squeeze_when_that_is_refused(run, motion, note):
    def script(s):
        yield from put_on(s)
        yield from s.hold(1.0, **GRIPS)
        yield from s.hold(0.3, **NO_GRIPS)
        s.mark("open")
        yield from s.move(0.8, **motion)
        yield 0.5
        s.mark("end")

    s = run(script)
    assert s.note_at("open") == body_control.ARM_WILL_MOVE and s.note_at("end") == note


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


def headset_beside(forward, left):
    """Carried from the neck to a place at its own height, tilted a little on the way."""
    return {"hang": (0.15 + forward, left, -0.10), "mount": (10.0, 60.0, 40.0)}


@pytest.mark.parametrize("way", [(0.5, 0.0), (-0.4, 0.0), (0.0, 0.5), (0.0, -0.5), (0.4, 0.35)])
@pytest.mark.parametrize("held", [GRIPS, {"right_squeeze": 1.0}, {"left_y": True}], ids=["both", "one", "Y"])
def test_a_headset_that_is_carried_away_at_its_own_height_stops_the_robot(run, way, held):
    def script(s):
        yield from put_on(s)
        yield from s.move(0.4, right_hand=(0.35, 0.0, -0.25), left_hand=(0.35, 0.0, -0.25))
        yield from s.hold(1.0, **GRIPS)
        yield from s.hold(0.2, **NO_GRIPS)
        yield from s.hold(1.5, **held)
        s.mark("away")
        yield from s.move(1.2, **headset_beside(*way))
        s.mark("stopped")
        yield 1.0
        yield from s.hold(0.2, left_y=False, **NO_GRIPS)
        s.mark("squeeze")
        yield from s.hold(1.0, **GRIPS)
        s.mark("told")
        yield from s.hold(0.1, **NO_GRIPS)
        yield from s.move(0.5, hang=(0.15, 0.0, -0.1), mount=(10.0, 40.0, 8.0))
        yield from put_on(s)
        s.mark("a")
        yield from s.hold(1.0, **GRIPS)

    s = run(script)
    assert s.followed("away", "stopped") and not s.followed("stopped", "a") and s.note_at("told") == CARRIED_AWAY
    assert s.moved("right", "away", "a")[0] < 0.33  # the headset moves 0.4 to 0.53 m
    assert s.followed("a") == {"right", "left", "torso"}


def test_hands_that_go_the_other_way_do_not_come_along_with_the_headset(run):
    """The operator reaches forward while the headset is pulled off to the back."""
    def script(s):
        yield from put_on(s)
        yield from s.move(0.4, right_hand=(0.35, 0.0, -0.25), left_hand=(0.35, 0.0, -0.25))
        yield from s.hold(2.0, **GRIPS)
        yield from s.move(1.2, **headset_beside(-0.4, 0.0), right_hand=(0.6, 0.0, -0.2), left_hand=(0.6, 0.0, -0.2))
        s.mark("stopped")
        yield 0.5

    s = run(script)
    assert not s.followed("stopped") and s.note_at("stopped") == CARRIED_AWAY


@pytest.mark.parametrize("taker, other", [("right", "left"), ("left", "right")])
def test_a_headset_that_one_of_the_gripping_hands_takes_away_stops_the_robot(run, taker, other):
    def script(s):
        yield from put_on(s)
        yield from s.move(0.4, right_hand=(0.1, 0.0, -0.25), left_hand=(0.1, 0.0, -0.25))
        yield from s.hold(2.0, **GRIPS)
        s.mark("away")
        yield from s.move(1.2, **headset_beside(0.45, 0.0), **{f"{taker}_hand": (0.52, 0.0, -0.2)})
        s.mark("stopped")
        yield 0.5

    s = run(script)
    assert not s.followed("stopped") and s.note_at("stopped") == CARRIED_AWAY
    assert s.moved(other, "away")[0] < MAX_CARRIED_BY_A_HAND_M + 0.05, "the hand that stays"


@pytest.mark.parametrize("comes_along, limit", [((), MAX_CARRIED_M), (("left",), MAX_CARRIED_BY_A_HAND_M),
                                                (("right", "left"), np.inf)])
def test_how_far_a_headset_may_go_from_the_gripping_hands(comes_along, limit):
    for distance in (MAX_CARRIED_M, MAX_CARRIED_BY_A_HAND_M, 0.6):
        for past in (-0.01, 0.01):
            carried, way = CarriedAway(), np.array([distance + past, 0.0, 0.0])
            noticed = [carried.update(way * part, np.array([0.0, 0.0, 1.0]),
                                      {side: way * part * (side in comes_along) for side in ("right", "left")},
                                      {"right", "left"}, part) for part in (0.0, 1.0)]
            assert noticed == [False, distance + past > limit]


@pytest.mark.parametrize("motion", [
    {"xy": (0.0, 0.6)}, {"xy": (0.7, 0.0)}, {"xy": (-0.4, 0.4)},  # steps: the hands come along
    {"bow_deg": 40.0}, {"body_deg": 40.0}, {"body_deg": -35.0, "bow_deg": 25.0},
    {"right_hand": (0.1, -0.45, 0.0), "left_hand": (0.1, -0.35, 0.0)}, {"right_hand": (0.0, 0.1, -0.6)},
    {"hang": (0.15, 0.08, -0.16), "mount": (25.0, 55.0, 0.0)}], ids=str)
def test_no_work_looks_like_a_headset_that_is_carried_away(run, motion):
    def script(s):
        yield from put_on(s)
        yield from s.move(0.4, right_hand=(0.35, 0.0, -0.25), left_hand=(0.35, 0.0, -0.25))
        yield from s.hold(2.0, **GRIPS)
        s.mark("work")
        start = {name: getattr(s.op, name) for name in motion}
        yield from s.move(0.8, **motion)
        yield 0.5
        yield from s.move(0.8, **start)
        yield 0.5

    s = run(script)
    assert all(sent.following == {"right", "left", "torso"} for sent in s.between("work"))


def test_a_bow_over_hands_that_stay_is_no_carried_headset():
    """The hands rest on a table. Without the tilt the way of the headset would count."""
    hands = {side: np.array([0.5, y, 0.9]) for side, y in (("right", -0.2), ("left", 0.2))}
    for tilts in (True, False):
        carried, noticed = CarriedAway(), []
        for angle in np.deg2rad(np.linspace(0, 45, 72)):
            spine = np.array([np.sin(angle), 0.0, np.cos(angle)])
            headset = np.array([0.0, 0.0, 0.95]) + 0.5 * spine
            noticed.append(carried.update(headset, spine if tilts else np.array([0.0, 0.0, 1.0]), hands,
                                          {"right", "left"}, angle))
        assert any(noticed) != tilts


@pytest.mark.parametrize("side", ["right", "left"])
@pytest.mark.parametrize("turn", [25.0, -25.0])
def test_the_guessed_shoulders_turn_with_the_chest(run, side, turn):
    """The operator turns on the spot with the hand kept in front of the shoulder, and so does the robot's hand."""
    def script(s):
        yield from put_on(s, hang=(0.05, 0.0, -0.10))
        yield from s.move(0.4, right_hand=(0.35, 0.0, -0.25), left_hand=(0.35, 0.0, -0.25))
        yield from s.hold(2.5, **GRIPS)
        s.mark("turn")
        yield from s.move(1.0, body_deg=turn)
        yield 1.5

    s = run(script)
    def on_chest(sent):
        return (np.linalg.inv(sent.targets.torso) @ sent.pose(side))[:3, 3]
    before = [sent for sent in s.sent if sent.time <= s.marks["turn"]][-1]
    np.testing.assert_allclose(on_chest(s.sent[-1]), on_chest(before), atol=0.02)


def test_the_robot_chooses_the_elbows_only_where_nobody_shows_them(run):
    def script(s):
        yield from put_on(s)
        assert {limits.elbow_shown for limits in s.mode.arm_limits.values()} == {False}
        yield from s.hold(0.2, right_b=True)
        yield from s.hold(0.3, wear="head", body_tracked=True, right_b=False)
        yield from s.start()

    s = run(script)
    assert {limits.elbow_shown for limits in s.mode.arm_limits.values()} == {True}
    s = run(script, disable={"elbow"})
    assert {limits.elbow_shown for limits in s.mode.arm_limits.values()} == {False}


@pytest.mark.parametrize("held", [GRIPS, NO_GRIPS])
def test_another_origin_of_the_poses_needs_right_a(run, held):
    """The view was reset, or the operator has left VR and started it again."""
    def script(s):
        yield from put_on(s)
        yield from s.hold(1.0, **GRIPS)
        yield from s.hold(0.3, **held)
        s.vr_input.feed('{"hands": {}, "paused": true}')  # the page pauses at both
        s.set(origin=2, body_deg=20.0)  # all poses are turned, but the operator is not
        yield 0.5
        s.mark("squeeze")
        yield from s.hold(0.1, **NO_GRIPS)
        yield from s.hold(1.0, **GRIPS)
        s.mark("told")
        yield from s.hold(0.1, **NO_GRIPS)
        yield from put_on(s)
        s.mark("a")
        yield from s.hold(1.0, **GRIPS)
        s.mark("bow")
        yield from s.move(1.0, bow_deg=20.0)
        yield 1.0

    s = run(script)
    assert s.followed("squeeze", "a") == set() and s.note_at("told") == OTHER_ORIGIN
    assert s.followed("bow") == {"right", "left", "torso"}
    np.testing.assert_allclose(rpy(s.sent[-1].targets.torso), [0, 20, 0], atol=1.0)


def test_another_origin_during_the_ready_pose_ends_the_start(run):
    def script(s):
        yield from s.hold(0.3, wear="neck", body_tracked=False)
        yield from s.move(0.4, **OUT)
        yield from s.press_a()
        while not s.robot.events("ready.start"):
            yield FRAME_S
        s.set(origin=2, body_deg=20.0)  # the pause of the page is too short for the motion to notice it
        yield 3.5
        s.mark("end")

    s = run(script)
    assert not s.sent and s.note_at("end") == OTHER_ORIGIN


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
    (beside(35.0), NO_FRONT), (beside(-45.0), NO_FRONT), (beside(80.0), NO_FRONT),
    ({**OUT, "left_hand": (0.45, -0.35, 0.0)}, NO_FRONT),  # one arm across the chest
    ({"right_hand": (0.6, 0.4, 0.0), "left_hand": (0.6, -0.4, 0.0)}, NO_FRONT),  # crossed
    ({"right_hand": (0.6, 0.15, 0.0), "left_hand": (0.6, -0.15, 0.0)}, NO_FRONT),  # hands together: no line
    ({**OUT, "hang": (0.2, -0.35, -0.10)}, NO_FRONT),  # beside the neck
    ({**OUT, **TABLE}, HANDS_ABOVE_HEADSET), ({**OUT, **CHAIR, "hang": (0.2, 0.0, -0.90)}, HANDS_ABOVE_HEADSET),
    ({"right_hand": (0.3, 0.0, 0.52), "left_hand": (0.3, 0.0, 0.52)}, HANDS_ABOVE_HEADSET)])  # arms raised by 60 deg
def test_right_a_needs_both_arms_out_and_the_headset_at_the_neck(run, operator, note):
    def script(s):
        yield from s.hold(0.8, wear="neck", body_tracked=False, **operator)
        yield from s.press_a()
        yield 1.5
        s.mark("end")

    s = run(script)
    assert not s.sent and "ready.start" not in str(s.robot.log) and s.note_at("end") == note


@pytest.mark.parametrize("operator", [
    beside(12.0), beside(-12.0), {"right_hand": (0.60, 0.05, 0.0), "left_hand": (0.52, -0.05, 0.05)},
    {**OUT, "body_deg": 130.0, "mount": (12.0, 80.0, 15.0), "hang": (0.12, 0.03, -0.20)}])
def test_right_a_forgives_what_a_careful_operator_gets_wrong(run, operator):
    def script(s):
        yield from s.hold(0.8, wear="neck", body_tracked=False, **operator)
        yield from s.press_a()
        yield 1.5

    assert run(script).sent


@pytest.mark.parametrize("onset", [0.40, 0.42, 0.424, 0.428, 0.432, 0.436, 0.44, 0.46])
def test_a_controller_that_is_lost_at_right_a_does_not_change_the_front(run, onset):
    """0.6 s after the press the core takes the front. Without both hands that is where this headset looks: backwards."""
    def script(s):
        yield from s.hold(0.3, wear="neck", body_tracked=False, mount=(15.0, 95.0, 8.0))
        yield from s.move(0.4, **OUT)
        yield from s.press_a()
        yield onset
        yield from s.hold(FRAME_S, left_tracked=False)
        yield from s.hold(1.5, left_tracked=True, **DOWN)
        s.mark("started")
        yield from s.hold(1.0, **GRIPS)
        yield from s.move(1.0, bow_deg=20.0)
        yield 1.0

    s = run(script)
    if s.sent:
        np.testing.assert_allclose(rpy(s.sent[-1].targets.torso), [0, 20, 0], atol=1.0)
    else:
        assert s.note_at("started") == NO_FRONT


@pytest.mark.parametrize("sees_again", [True, False])
def test_a_headset_that_repeats_its_pose_through_the_ready_pose_does_not_give_the_front(run, sees_again):
    def script(s):
        yield from s.hold(0.3, wear="neck", body_tracked=False)
        yield from s.move(0.4, **OUT)
        yield from s.press_a()
        yield 0.5
        s.op.head_frozen = True
        yield from s.move(0.3, body_deg=25.0, **DOWN)
        yield 1.0
        s.mark("frozen")
        yield 0.3
        s.op.head_frozen = not sees_again
        yield 2.0
        s.mark("end")
        yield from s.hold(1.0, **GRIPS)
        yield from s.move(1.0, bow_deg=20.0)
        yield 1.0

    s = run(script)
    assert s.robot.events("ready.done") and not [sent for sent in s.sent if sent.time <= s.marks["frozen"]]
    if sees_again:
        np.testing.assert_allclose(rpy(s.sent[-1].targets.torso), [0, 20, 0], atol=1.0)
    else:
        assert not s.sent and s.note_at("end") == HeadsetTrunk.not_seen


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


@pytest.mark.parametrize("turned", [-60, 90, 180])
def test_a_squeeze_makes_the_way_the_operator_has_turned_to_the_new_front(run, turned):
    def script(angle):
        def turns_and_bows(s):
            yield from put_on(s)
            yield from s.hold(0.5, **GRIPS)
            yield from s.hold(0.2, **NO_GRIPS)
            yield from s.move(1.5, body_deg=float(angle), right_hand=HAND_REST, left_hand=HAND_REST)
            yield 0.5
            s.mark("squeeze")
            yield from s.hold(2.2, **GRIPS)
            yield from s.move(1.0, bow_deg=15.0)
            yield 1.0
        return turns_and_bows

    s, straight = run(script(turned)), run(script(0))
    assert s.followed("squeeze") == straight.followed("squeeze") == {"right", "left", "torso"}
    sent, expected = s.between("squeeze"), straight.between("squeeze")
    assert len(sent) == len(expected) and s.moved("torso", "squeeze")[0] > 0.05
    for a, b in zip(sent, expected):
        for part in ("torso", "right", "left"):
            np.testing.assert_allclose(a.pose(part), b.pose(part), atol=5e-4)


def test_a_headset_that_points_away_from_the_hands_does_not_show_the_front(run):
    """It was turned by a hand or on the neck, not by the operator."""
    def script(s):
        yield from put_on(s)
        yield from s.move(1.5, body_deg=90.0, right_hand=(0.0, -0.25, -0.35), left_hand=(0.0, -0.25, -0.35))
        yield 0.5
        s.mark("squeeze")
        yield from s.hold(1.0, **GRIPS)
        s.mark("end")

    s = run(script)
    assert not s.followed("squeeze") and s.note_at("end") == body_control.YOU_HAVE_TURNED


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


@pytest.mark.parametrize("event", ["_measure_arms", "ready.start", "ready.done", "_take_over"])
def test_the_way_of_wearing_may_not_change_during_the_start(run, monkeypatch, event):
    begun = []
    for name in ("_measure_arms", "_take_over"):
        def noted(mode, *args, _name=name, _method=getattr(body_control.BodyControl, name)):
            begun.append(_name)
            return _method(mode, *args)

        monkeypatch.setattr(body_control.BodyControl, name, noted)

    def script(s):
        yield from s.hold(0.3, wear="neck", body_tracked=False)
        yield from s.move(0.4, **OUT)
        s.op.right_a = True
        while event not in begun and not s.robot.events(event):
            yield FRAME_S
        assert not s.sent
        yield from s.hold(2.0, wear="head", body_tracked=True, right_a=False)

    s = run(script)
    assert not s.sent
    # At the end of the motion the program still checks whether the arms have arrived. It ends there, not a step later.
    assert ("_take_over" in begun) == (event == "_take_over")


def test_the_way_of_wearing_may_not_change_before_a_repeated_ready_pose(run, monkeypatch):
    monkeypatch.setattr(body_control.BodyControl, "_hands_off_ready", lambda mode: 1.0)  # an arm that never gets there

    def script(s):
        yield from s.hold(0.3, wear="neck", body_tracked=False)
        yield from s.move(0.4, **OUT)
        s.op.right_a = True
        while len(s.robot.events("ready.start")) < 2:
            yield FRAME_S
        yield from s.hold(3.0, wear="head", body_tracked=True, right_a=False)

    s = run(script)
    assert not s.sent and len(s.robot.events("ready.start")) == 2 and s.robot.events("ready.cancel")


def test_an_arm_that_rests_keeps_its_posture(run):
    """Nobody shows its elbow, and the robot would turn the arm to the fixed posture while the hand stays."""
    joints = np.deg2rad([10.0, -20.0, 30.0, -90.0, 20.0, 40.0, 10.0])

    def script(s):
        yield from put_on(s)
        yield from s.hold(1.0, **GRIPS)
        s.robot.planned = joints
        yield 0.2
        s.mark("rest")
        yield from s.hold(0.5, right_squeeze=0.0)
        s.robot.planned = joints + 0.1  # it need not stay
        yield 0.2
        s.robot.end_part("left_arm")
        yield 0.5
        s.mark("squeeze")
        yield from s.hold(0.5, right_squeeze=1.0)

    s = run(script)
    assert len(s.robot.events("stream.create")) == 2
    resting = [sent for sent in s.between("rest", "squeeze") if "right" not in sent.following]
    assert len(resting) > 20
    for sent in resting:
        np.testing.assert_array_equal(sent.targets.right_elbow, joints)
    assert s.sent[-1].targets.right_elbow is None and "right" in s.sent[-1].following


def test_no_elbow_and_a_wrong_body_is_ignored(run):
    def script(s):
        yield from put_on(s)
        yield from s.hold(2.2, body_tracked=True, shoulder_shift=(0.0, 0.0, -0.3), **GRIPS)

    s = run(script)
    assert all(getattr(sent.targets, f"{side}_elbow") is None for sent in s.sent for side in sent.following - {"torso"})


@pytest.mark.parametrize("grips", [{}, GRIPS], ids=["X alone", "with both grips"])
def test_the_base_follows_the_headset_after_x(run, grips):
    """The core reads turns from shoulders, which only the headset shows here."""
    def script(s):
        yield from put_on(s)
        yield from s.hold(2.2, **grips)
        s.mark("x")
        yield from s.hold(0.2, left_x=True)
        yield from s.move(2.0, xy=(0.3, 0.1), body_deg=30.0)
        yield 2.0
        s.mark("end")

    s = run(script)
    odometry = s.robot.odometry
    assert odometry[:2, 2] == pytest.approx((0.3, 0.1), abs=0.04)
    assert np.rad2deg(np.arctan2(odometry[1, 0], odometry[0, 0])) == pytest.approx(30, abs=2)
    assert s.moved("torso", "x", "end")[0] < 1e-3


def test_the_torso_goes_on_from_where_it_is_after_the_drive(run):
    def script(s):
        yield from put_on(s)
        yield from s.hold(2.2, **GRIPS)
        s.mark("x")
        yield from s.hold(0.2, left_x=True)
        yield from s.move(1.5, xy=(-0.3, 0.0))
        yield 1.0
        s.set(left_x=False)
        yield 0.1
        yield from s.press_x()
        yield 1.5

    s = run(script)
    assert s.sent[-1].following == {"right", "left", "torso"}
    assert s.moved("torso", "x")[0] < 0.01


def test_a_headset_that_is_taken_off_ends_the_drive(run):
    def script(s):
        yield from put_on(s)
        yield from s.press_x()
        s.mark("off")
        yield from s.hold(1.0, head_tracked=False)
        s.set(head_tracked=True)
        yield from s.move(0.5, xy=(0.2, 0.0))
        s.mark("end")

    s = run(script)
    speeds = [sent.targets.base_velocity for sent in s.between("off", "end")]
    assert not np.any(speeds[10:])


def test_the_head_keeps_its_gaze_while_the_torso_bows_and_the_core_warns_of_nothing(run, caplog):
    def script(s):
        yield from put_on(s)
        yield from s.hold(2.2, **GRIPS)
        s.mark("bow")
        yield from s.move(1.0, bow_deg=20.0)
        yield 1.0

    s = run(script)
    assert not [record.message for record in caplog.records if record.name.startswith("rby1_xr_teleop")
                and record.levelno >= logging.WARNING]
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

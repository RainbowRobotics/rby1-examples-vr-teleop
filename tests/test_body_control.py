"""--body_tracking from the headset's frames to the targets: scripted operators, a following robot and faults."""
import logging
import subprocess
import types

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from arm_watch import PATH_S, STUCK_S, TURNED_OVER_S, WARNING_S
from body_command import NEAR_COLLISION_M
from body_session import (GRIPS, NO_GRIPS, BodySession, MeasuredPosture, RecordingArmLimits, RecordingLimiter,
                          body_control)
from fake_robot import LEFT_ARM, READY_POSES, RIGHT_ARM, TORSO, FakeRobot, teleop, translation
from late_arm import BRAKES_WITHIN_M, HOLDS_S, STOP_AHEAD_M
from rby1_xr_teleop.scripted import HAND_OUT, HAND_REST
from recovery import (CONTROL_TAKEN, FAULT, RESTARTS_PER_MINUTE, SINGULARITY_FAULT, START_INTERRUPTED,
                      WEAR_CHANGED)
from trunk import BodyTrunk

arm_version = body_control.arm_version

STILL = 1e-3  # m: the tracking noise of the script
HAND_FORWARD = (0.35, 0.0, -0.25)
ALL = {"right", "left", "torso"}


@pytest.fixture
def run(monkeypatch):
    return lambda script, **options: BodySession(monkeypatch, script, **options)


def ready_motions(s):
    return len(s.robot.events("ready.start"))


# Start -----------------------------------------------------------------------------


def test_the_first_squeeze_moves_nothing_and_the_arms_then_follow(run):
    def script(s):
        yield from s.start()
        yield from s.move(0.3, right_hand=HAND_FORWARD)  # it is the squeeze that counts, not where the hand was at A
        s.mark("squeeze")
        yield from s.hold(3.0, **GRIPS)
        s.mark("forward")
        yield from s.move(0.5, right_hand=(0.45, 0.0, -0.25))
        yield 0.5

    s = run(script)
    for part, link in (("right", RIGHT_ARM), ("left", LEFT_ARM), ("torso", TORSO)):
        assert s.moved(part, "squeeze", "forward")[0] < STILL
        np.testing.assert_allclose(s.between("squeeze", "forward")[0].pose(part), READY_POSES[link], atol=STILL)
    assert s.moved("right", "forward")[0] == pytest.approx(0.1 * 0.5855 / 0.6, abs=0.003)
    assert s.followed("squeeze") == ALL and ready_motions(s) == 1
    assert [elbow.calls.count("reset") for elbow in s.mode.elbows.values()] == [1, 1]


def test_commands_go_out_at_30_hz_and_the_state_comes_at_100(run):
    def script(s):
        yield from s.start()
        s.mark("a")
        yield 2.0

    s = run(script)
    assert len(s.between("a")) == pytest.approx(60, abs=2) and s.robot.state_rate == 100.0


def test_a_later_squeeze_takes_the_arm_to_the_hand_in_a_ramp(run):
    def script(s):
        yield from s.start()
        yield from s.hold(2.5, **GRIPS)
        yield from s.hold(0.2, **NO_GRIPS)
        yield from s.move(0.3, right_hand=(0.45, 0.0, -0.15))
        s.mark("squeeze")
        yield from s.hold(2.5, right_squeeze=1.0)

    s = run(script)
    poses = [(sent.time, sent.pose("right")[:3, 3]) for sent in s.between("squeeze")]
    speeds = [np.linalg.norm(b - a) / (t1 - t0) for (t0, a), (t1, b) in zip(poses, poses[1:])]
    assert s.moved("right", "squeeze")[0] > 0.2 and max(speeds) < 0.4


@pytest.mark.parametrize("fault, note", [
    ({"hands": HAND_REST}, body_control.NO_ARM_LENGTH), ({"body_tracked": False}, BodyTrunk.not_seen)])
def test_a_start_that_cannot_work_moves_nothing_and_says_why(run, fault, note):
    def script(s):
        s.set(**{name: value for name, value in fault.items() if name != "hands"})
        yield 0.5
        yield from s.start(**{name: value for name, value in fault.items() if name == "hands"})
        yield from s.hold(1.0, **GRIPS)
        s.mark("refused")
        s.set(body_tracked=True, **NO_GRIPS)
        yield 0.5
        yield from s.start()

    s = run(script)
    assert s.note_at("refused") == note
    assert ready_motions(s) == 1 and min(sent.time for sent in s.sent) > s.marks["refused"]


def test_the_page_tells_the_operator_to_keep_the_arms_out(run):
    def script(s):
        yield from s.start()

    s = run(script)
    assert body_control.KEEP_ARMS_STRETCHED in [status.get("note") for _, status in s.statuses]
    states = [status["state"] for _, status in s.statuses]
    assert states.index("ready_pose") < states.index("teleoperation")


def test_the_ready_pose_is_repeated_while_an_arm_is_still_on_its_way(run):
    """An arm that gives way can be far behind when the motion ends, and the first squeeze would keep it there."""
    def script(s):
        def slide(_):
            done = s.robot.events("ready.done")
            if len(done) == 1 and s.clock.now < done[0] + 0.3:
                s.robot.poses = {**s.robot.poses, RIGHT_ARM: translation(0.002, 0, 0) @ s.robot.poses[RIGHT_ARM]}

        s.clock.every(0.01, 0.001, slide)
        yield from s.start()
        yield 1.0
        s.mark("squeeze")
        yield from s.hold(1.0, **GRIPS)

    s = run(script)
    assert ready_motions(s) == 2
    np.testing.assert_allclose(s.between("squeeze")[0].pose("right"), READY_POSES[RIGHT_ARM], atol=STILL)


def test_the_ready_pose_is_repeated_when_an_arm_stops_far_from_it(run, monkeypatch):
    """A simulated robot that starts with hanging arms is still 15 cm below when the motion ends, and stays there."""
    off = iter([0.15, 0.02])
    monkeypatch.setattr(body_control.BodyControl, "_hands_off_ready", lambda mode: next(off))

    def script(s):
        yield from s.start()
        yield 1.0

    s = run(script)
    assert ready_motions(s) == 2 and s.statuses[-1][1]["state"] == "teleoperation"


def test_an_arm_that_stays_away_from_the_ready_pose_is_reported_before_anything_follows(run, monkeypatch):
    """The operator sees the panel and not the terminal. Only a right A after the message starts with such arms."""
    monkeypatch.setattr(body_control.BodyControl, "_hands_off_ready", lambda mode: 0.15)

    def script(s):
        for attempt in ("first", "second"):
            yield from s.start()
            yield 2.0
            yield from s.hold(0.5, **GRIPS)
            s.mark(attempt)
            yield from s.hold(0.2, **NO_GRIPS)

    s = run(script)
    assert s.note_at("first") == body_control.ARMS_NOT_READY and ready_motions(s) == 2 * body_control.READY_ATTEMPTS
    assert [status for t, status in s.statuses if t <= s.marks["first"]][-1]["state"] == "press_a"
    assert min(sent.time for sent in s.sent) > s.marks["first"] and s.followed("first") == ALL
    np.testing.assert_allclose(s.between("first")[0].pose("right"), READY_POSES[RIGHT_ARM], atol=STILL)


def test_a_right_b_after_that_message_starts_from_the_beginning(run, monkeypatch):
    monkeypatch.setattr(body_control.BodyControl, "_hands_off_ready", lambda mode: 0.15)

    def script(s):
        yield from s.start()
        yield 2.0
        yield from s.move(0.4, right_hand=HAND_OUT, left_hand=HAND_OUT)
        yield from s.press_a()
        yield 0.7
        yield from s.hold(0.1, right_b=True)
        yield from s.hold(0.5, right_b=False)
        yield from s.start()
        yield 2.0
        s.mark("end")

    s = run(script)
    assert not s.sent and s.note_at("end") == body_control.ARMS_NOT_READY


def test_arms_that_never_come_to_rest_do_not_start(run):
    def script(s):
        s.clock.every(0.01, 0.001, lambda _: s.robot.poses.update(
            {RIGHT_ARM: translation(0.002, 0, 0) @ s.robot.poses[RIGHT_ARM]}))
        for attempt in ("first", "second"):
            yield from s.start()
            yield from s.hold(3.0, **GRIPS)
            s.mark(attempt)
            yield from s.hold(0.2, **NO_GRIPS)

    s = run(script)
    assert not s.sent and s.note_at("first") == s.note_at("second") == body_control.ARMS_STILL_MOVE


def test_b_during_the_ready_pose_stops_and_a_starts_again(run):
    def script(s):
        s.robot.ready_s = 1.0
        yield from s.move(0.4, right_hand=(0.6, 0, 0), left_hand=(0.6, 0, 0))
        yield from s.press_a()
        yield 0.7
        yield from s.hold(0.1, right_b=True)
        yield from s.hold(0.5, right_b=False, **GRIPS)
        s.mark("stopped")
        yield from s.hold(0.2, **NO_GRIPS)
        s.robot.ready_s = 0.4
        yield from s.start()
        yield from s.hold(0.5, **GRIPS)

    s = run(script)
    assert len(s.robot.events("ready.cancel")) == 1 and min(sent.time for sent in s.sent) > s.marks["stopped"]
    assert s.followed("stopped") == ALL


@pytest.mark.parametrize("cause", ["right_b", "link"])
def test_a_stop_before_the_ready_pose_prevents_it(run, cause):
    def script(s):
        yield from s.move(0.4, right_hand=(0.6, 0, 0), left_hand=(0.6, 0, 0))
        yield from s.press_a()
        if cause == "link":
            s.link = False
        else:
            s.op.right_b = True
        yield 0.5
        s.link, s.op.right_b = True, False
        yield 1.5

    s = run(script)
    assert not ready_motions(s) and not s.sent


@pytest.mark.parametrize("cause, note", [
    ("right_b", body_control.STRETCH_ARMS), ("link", START_INTERRUPTED), ("wear", WEAR_CHANGED)])
@pytest.mark.parametrize("ready_s", [0.0, 1.0], ids=["while the arms are measured", "in the ready pose"])
def test_the_operator_is_told_why_a_start_was_broken_off(run, cause, note, ready_s):
    """Until the next right A. Whoever has pressed right B knows it."""
    def script(s):
        s.robot.ready_s = 1.0
        yield from s.move(0.4, right_hand=HAND_OUT, left_hand=HAND_OUT)
        yield from s.press_a()
        yield 0.1 + 0.6 * ready_s
        if cause == "link":
            s.link = False
        s.set(right_b=cause == "right_b", wear="neck" if cause == "wear" else "head")
        yield 0.4
        s.link = True
        s.set(right_b=False, wear="head")
        yield 3.0
        s.mark("end")
        s.robot.ready_s = 0.4
        yield from s.start()

    s = run(script)
    assert s.note_at("end") == note and s.statuses[-1][1].get("note") is None and s.sent
    assert min(sent.time for sent in s.sent) > s.marks["end"]


def test_a_body_that_is_lost_before_anything_follows_is_not_told_to_open_the_grips(run, caplog):
    def script(s):
        yield from s.start()
        yield from s.hold(0.5, body_tracked=False)
        yield from s.hold(0.5, body_tracked=True)
        s.mark("squeeze")
        yield from s.hold(0.5, **GRIPS)

    assert run(script).followed("squeeze") == ALL
    assert not [record for record in caplog.records if BodyTrunk.warning in record.message]


def test_a_body_that_is_lost_during_the_ready_pose_ends_the_start(run):
    def script(s):
        s.robot.ready_s = 1.0
        yield from s.move(0.4, right_hand=(0.6, 0, 0), left_hand=(0.6, 0, 0))
        yield from s.press_a()
        yield 0.6
        yield from s.hold(4.0, body_tracked=False)
        s.mark("end")

    s = run(script)
    assert ready_motions(s) == 1 and not s.sent and s.note_at("end") == BodyTrunk.not_seen


def test_grips_held_through_the_start_do_not_count(run):
    def script(s):
        s.set(**GRIPS)
        yield from s.start()
        s.mark("started")
        yield from s.move(0.5, right_hand=HAND_FORWARD, lean=(0.05, 0.0))
        yield 0.5
        s.mark("open")
        yield from s.hold(0.1, **NO_GRIPS)
        yield from s.hold(0.5, **GRIPS)

    s = run(script)
    assert not s.followed("started", "open") and s.note_at("open") == body_control.SQUEEZE_AGAIN
    assert s.followed("open") == ALL


def test_a_held_through_a_lost_controller_is_one_press(run):
    def script(s):
        yield from s.move(0.4, right_hand=(0.6, 0, 0), left_hand=(0.6, 0, 0))
        yield from s.hold(2.0, right_a=True)
        yield from s.hold(0.5, right_tracked=False)
        yield from s.hold(2.0, right_tracked=True)

    s = run(script)
    assert ready_motions(s) == 1 and not s.robot.events("stream.cancel")


@pytest.mark.parametrize("facing", [0, 45, 90, 180])
def test_forward_is_where_the_operator_faces_at_a(run, facing):
    def script(s):
        s.set(body_deg=facing)
        yield 0.5
        yield from s.start()
        yield from s.hold(0.5, **GRIPS)
        s.mark("still")
        yield 0.2
        yield from s.move(0.5, lean=(0.08, 0.0))
        yield from s.move(0.5, chest_pitch_deg=20.0)
        yield 0.3

    s = run(script)
    before, after = s.between("still")[0].pose("torso"), s.sent[-1].pose("torso")
    np.testing.assert_allclose(after[:3, 3] - before[:3, 3], (0.08, 0, 0), atol=2 * STILL)
    turned = Rotation.from_matrix(after[:3, :3] @ before[:3, :3].T).as_euler("xyz", degrees=True)
    np.testing.assert_allclose(turned, (0, 20, 0), atol=0.1)


# Tracking faults ---------------------------------------------------------------------


def lose_body(s, seconds):
    yield from s.hold(seconds, body_tracked=False)
    s.set(body_tracked=True)


def shift(name):
    def fault(s):
        yield from s.hold(1.5, **{name: (0.06, 0.0, 0.0)})
    return fault


def spoil(s):
    s.set(spoil={"right-arm-upper": [float("nan")] * 7})
    yield 0.5
    s.set(spoil={})


def freeze(s):
    yield from s.hold(0.5, frozen=True)
    s.set(frozen=False)


def stretch(s):
    yield from s.move(1.0, bone_scale=1.3)


def cut_link(s):
    s.link = False
    yield 0.5
    s.link = True


@pytest.mark.parametrize("fault", [
    lambda s: lose_body(s, 0.5), lambda s: lose_body(s, 2.0), shift("chest_shift"), shift("shoulder_shift"), spoil,
    freeze, stretch, cut_link], ids=["0.5 s", "2 s", "chest", "shoulder", "nan", "frozen", "bones", "link"])
def test_after_a_loss_nothing_moves_without_a_new_squeeze(run, fault):
    def script(s):
        yield from s.start()
        yield from s.hold(2.5, **GRIPS)
        s.mark("fault")
        yield from fault(s)
        yield 1.0
        s.mark("over")
        yield from s.move(0.5, right_hand=HAND_FORWARD, left_hand=HAND_FORWARD, lean=(0.1, 0.0), neck_deg=30.0)
        yield 1.0
        s.mark("open")
        yield from s.hold(0.1, **NO_GRIPS)
        yield from s.hold(2.5, **GRIPS)

    s = run(script)
    assert not s.followed("over", "open")
    for part in ALL:
        assert s.moved(part, "over", "open") == pytest.approx((0, 0), abs=1e-9)
        assert s.moved(part, "fault", "over")[0] < 0.07  # an arm may go on for a second with the last shoulder
    held_head = tuple(s.between("over")[0].targets.head)
    assert {tuple(sent.targets.head) for sent in s.between("over", "open")} == {held_head}
    assert s.note_at("open") in (BodyTrunk.lost, body_control.SQUEEZE_AGAIN)
    assert s.followed("open") == ALL and s.moved("right", "open")[0] > 0.05


def test_after_a_loss_the_torso_stops_at_once_and_the_arms_after_a_second(run):
    def script(s):
        yield from s.start()
        yield from s.hold(2.5, **GRIPS)
        s.mark("lost")
        yield from s.hold(2.0, body_tracked=False)

    s = run(script)

    def last(part):
        return max(sent.time for sent in s.sent if part in sent.following) - s.marks["lost"]

    assert last("torso") < 0.25 and last("right") == pytest.approx(BodyTrunk.arm_grace_s, abs=0.06)
    assert all("hold" in elbow.calls for elbow in s.mode.elbows.values())


def test_a_missing_frame_is_no_loss(run):
    def script(s):
        yield from s.start()
        yield from s.hold(2.5, **GRIPS)
        s.mark("gap")
        for _ in range(10):
            yield from s.hold(1 / 72, body_tracked=False)
            yield from s.hold(0.1, body_tracked=True)
        s.mark("lean")
        yield from s.move(0.5, lean=(0.05, 0.0))
        yield 0.2

    s = run(script)
    assert all(sent.following == ALL for sent in s.between("gap"))
    assert s.moved("torso", "lean")[0] == pytest.approx(0.05, abs=STILL)


def test_a_loss_of_the_body_also_counts_while_left_y_is_held(run):
    def script(s):
        yield from s.start()
        yield from s.hold(0.5, **GRIPS)
        yield from s.hold(0.2, **NO_GRIPS)
        yield from s.hold(0.5, left_y=True)
        yield from lose_body(s, 0.5)
        yield 0.5
        s.mark("back")
        yield from s.move(0.5, lean=(0.05, 0.0))
        s.mark("open")
        yield from s.hold(0.1, left_y=False)
        yield from s.hold(0.5, left_y=True)

    s = run(script)
    assert not s.followed("back", "open") and s.followed("open") == {"torso"}


@pytest.mark.parametrize("seconds", [0.02, 1.0])
def test_a_malformed_pose_of_a_controller_stops_only_its_arm(run, seconds):
    def script(s):
        yield from s.start()
        yield from s.hold(2.5, **GRIPS)
        s.mark("malformed")
        yield from s.hold(seconds, malformed=frozenset({"right"}))
        s.set(malformed=frozenset())
        yield 0.3
        s.mark("over")
        yield from s.move(0.3, right_hand=HAND_FORWARD, left_hand=HAND_FORWARD)
        s.mark("squeeze")
        yield from s.hold(0.1, right_squeeze=0.0)
        yield from s.hold(0.5, right_squeeze=1.0)

    s = run(script)
    assert all("left" in sent.following for sent in s.between("malformed"))
    assert s.followed("over", "squeeze") == {"left"} and s.followed("squeeze") == ALL


@pytest.mark.parametrize("device", ["head", "right", "left"])
def test_right_b_counts_with_a_malformed_pose(run, device):
    def script(s):
        yield from s.start()
        yield from s.hold(1.0, **GRIPS)
        yield from s.hold(1.0, malformed=frozenset({device}))
        s.mark("b")
        yield from s.hold(0.1, right_b=True)

    s = run(script)
    assert all(sent.time - s.marks["b"] < 0.04 for sent in s.between("b"))


def test_one_grip_again_moves_one_arm(run):
    def script(s):
        yield from s.start()
        yield from s.hold(2.5, **GRIPS)
        yield from lose_body(s, 1.5)
        yield 0.5
        yield from s.hold(0.1, right_squeeze=0.0)
        s.mark("right")
        yield from s.hold(0.5, right_squeeze=1.0)
        s.mark("left")
        yield from s.hold(0.1, left_squeeze=0.0)
        yield from s.hold(0.5, left_squeeze=1.0)

    s = run(script)
    assert s.followed("right", "left") == {"right"} and s.followed("left") == ALL


def test_a_late_loop_needs_a_new_squeeze(run):
    def script(s):
        yield from s.start()
        yield from s.hold(2.5, **GRIPS)
        s.robot.send_delay_s = 0.7
        yield 0.5
        s.robot.send_delay_s = 0.0
        yield 1.0
        s.mark("late")
        yield from s.move(0.5, right_hand=HAND_FORWARD, lean=(0.05, 0.0))

    s = run(script)
    assert len(s.robot.events("stream.create")) == 2 and s.between("late") and not s.followed("late")


@pytest.mark.parametrize("turned", [-60, 90, 180])
@pytest.mark.parametrize("inputs, parts", [({"left_y": True}, {"torso"}), (GRIPS, ALL)])
def test_a_squeeze_makes_the_way_the_operator_has_turned_to_the_new_front(run, inputs, parts, turned):
    """All commands are those of an operator who has done the same without turning, but for the jitter of the tracking,
    which does not turn along.
    """
    def script(angle):
        def turns_and_works(s):
            yield from s.start()
            yield from s.hold(0.5, **GRIPS)
            yield from s.hold(0.2, **NO_GRIPS)
            yield from s.move(1.0, body_deg=float(angle))
            yield 0.5
            s.mark("squeeze")
            yield from s.hold(2.5, **inputs)
            yield from s.move(0.5, chest_pitch_deg=12.0, lean=(0.05, 0.0), right_hand=HAND_FORWARD)
            yield 0.5
        return turns_and_works

    s, straight = run(script(turned)), run(script(0))
    assert s.followed("squeeze") == straight.followed("squeeze") == parts
    assert s.moved("torso", "squeeze")[0] > 0.04
    sent, expected = s.between("squeeze"), straight.between("squeeze")
    assert len(sent) == len(expected)
    for a, b in zip(sent, expected):
        for part in ("torso", "right", "left"):
            np.testing.assert_allclose(a.pose(part), b.pose(part), atol=5e-4)
        np.testing.assert_allclose(a.targets.head, b.targets.head, atol=5e-4)
        for elbow in ("right_elbow", "left_elbow"):
            x, y = getattr(a.targets, elbow), getattr(b.targets, elbow)
            assert (x is None) == (y is None)
            if x is not None:
                np.testing.assert_allclose(x, y, atol=2e-3)


def test_a_small_turn_keeps_the_front(run):
    """Reaching out with one arm turns the shoulders too."""
    def script(s):
        yield from s.start()
        yield from s.move(0.5, body_deg=25.0)
        yield 0.5
        yield from s.hold(0.5, **GRIPS)
        s.mark("lean")
        yield from s.move(0.5, lean=(0.08, 0.0))
        yield 0.5

    s = run(script)
    moved = s.sent[-1].pose("torso")[:3, 3] - s.between("lean")[0].pose("torso")[:3, 3]
    np.testing.assert_allclose(moved[:2], 0.08 * np.array([np.cos(np.deg2rad(25)), np.sin(np.deg2rad(25))]), atol=5e-3)


def test_the_front_stays_while_an_arm_follows(run):
    """Turning it then would swing that arm to the side."""
    def script(s):
        yield from s.start()
        yield from s.hold(2.5, right_squeeze=1.0)
        yield from s.move(1.5, body_deg=60.0)
        yield 0.5
        s.mark("second")
        yield from s.hold(0.5, left_squeeze=1.0)
        s.mark("open")
        yield from s.hold(0.4, **NO_GRIPS)
        s.mark("again")
        yield from s.hold(0.5, **GRIPS)

    s = run(script)
    assert s.followed("second", "open") == {"right"} and s.note_at("open") == body_control.YOU_HAVE_TURNED
    assert s.followed("again") == ALL


def test_a_squeeze_during_a_turn_does_not_count(run):
    def script(s):
        yield from s.start()
        yield from s.move(1.0, body_deg=60.0)
        s.mark("turning")
        s.set(right_squeeze=1.0)
        yield from s.move(0.5, body_deg=90.0)
        yield 0.5
        s.mark("open")
        yield from s.hold(0.4, **NO_GRIPS)
        s.mark("again")
        yield from s.hold(0.5, right_squeeze=1.0)

    s = run(script)
    assert not s.followed("turning", "open") and s.note_at("open") == body_control.YOU_HAVE_TURNED
    assert s.followed("again") == {"right"}


@pytest.mark.parametrize("stopped_in, press_after_s", [
    (lambda s: (s.robot, "get_control_manager_state"), 0.0), (lambda s: (s.vr_input, "read"), 0.3)],
    ids=["after right A is read", "before"])
def test_a_right_a_that_the_robot_answers_too_late_starts_nothing(run, stopped_in, press_after_s):
    """The operator has given up by then. A call to a silent robot stops all threads, so the packets wait too."""
    def script(s):
        yield from s.move(0.4, right_hand=HAND_OUT, left_hand=HAND_OUT)
        yield 0.6
        (owner, name), packets, feed = stopped_in(s), [], s.vr_input.feed
        original = getattr(owner, name)

        def answer_late():
            setattr(owner, name, original)
            s.vr_input.feed = packets.append
            s.clock.sleep(1.5)
            s.vr_input.feed = feed
            for packet in packets:
                feed(packet)
            return original()

        setattr(owner, name, answer_late)
        yield press_after_s
        s.set(right_a=True)
        yield from s.move(0.2, lean=(0.01, 0.0))
        s.set(right_a=False)
        yield from s.move(3.0, lean=(0.03, 0.0))
        assert not s.robot.events("ready.start")
        yield from s.press_a()
        yield 1.0

    assert run(script).robot.events("ready.start")


def test_an_arm_that_is_released_at_rest_keeps_the_target_that_was_sent_last(run):
    def script(s):
        yield from s.start()
        yield from s.hold(0.5, **GRIPS)
        yield from s.move(0.4, right_hand=HAND_FORWARD)
        yield 0.6
        yield from s.hold(1.0, right_squeeze=0.0)

    s = run(script)
    last = [i for i, sent in enumerate(s.sent) if "right" in sent.following][-1]
    for sent in s.sent[last:]:
        np.testing.assert_array_equal(sent.pose("right"), s.sent[last].pose("right"))


@pytest.mark.parametrize("fault", [{"right_squeeze": 0.0}, {"malformed": frozenset({"right"})}],
                         ids=["released", "lost"])
def test_an_arm_that_stops_following_during_a_motion_stops_near_the_place_where_it_is(run, fault):
    """A soft arm is late, so its last target can be far ahead. It must not jump back either."""
    def script(s):
        yield from s.start()
        yield from s.hold(2.5, **GRIPS)
        s.robot.pace = 0.04
        yield from s.move(0.4, right_hand=np.add(HAND_REST, (0.2, 0.1, 0.2)))
        yield from s.hold(1.5, **fault)

    s = run(script)
    last = [i for i, sent in enumerate(s.sent) if "right" in sent.following][-1]
    target, held = s.sent[last].pose("right"), s.sent[last + 1:]
    measured = held[0].measured[RIGHT_ARM]
    assert np.linalg.norm((target - measured)[:3, 3]) > STOP_AHEAD_M + 0.04, "the last target is far ahead"
    ahead = (held[0].pose("right") - measured)[:3, 3]
    assert np.linalg.norm(ahead) <= STOP_AHEAD_M + 1e-9 and ahead @ (target - measured)[:3, 3] > 0
    for sent in held:
        np.testing.assert_array_equal(sent.pose("right"), held[0].pose("right"))
    assert not any("right" in sent.targets.reset_reference for sent in held), "the robot goes on from what it planned"


@pytest.mark.parametrize("now, free_m", [(0.2, 0.045), (0.2, 0.0), (0.03, 0.045)], ids=["near", "at once", "is close"])
def test_an_arm_that_stops_following_does_not_stop_in_the_torso(run, monkeypatch, now, free_m):
    """`now`: its distance from the torso. It gets too small when the hand goes on for more than `free_m`."""
    sessions = []

    def to_torso_at(limiter, side, hand):
        ahead = np.linalg.norm((hand - sessions[0].robot.poses[RIGHT_ARM])[:3, 3])
        return now if ahead <= free_m else min(now, NEAR_COLLISION_M) - 0.001

    monkeypatch.setattr(RecordingLimiter, "to_torso", {"right": now})
    monkeypatch.setattr(RecordingLimiter, "to_torso_at", to_torso_at)
    monkeypatch.setattr(MeasuredPosture, "joint_positions", lambda *arguments: arguments[4]["right"][1])

    def script(s):
        sessions.append(s)
        yield from s.start()
        yield from s.hold(2.5, **GRIPS)
        s.robot.pace = 0.04
        yield from s.move(0.4, right_hand=np.add(HAND_REST, (0.2, 0.1, 0.2)))
        yield from s.hold(1.0, right_squeeze=0.0)

    s = run(script)
    held = s.sent[[i for i, sent in enumerate(s.sent) if "right" in sent.following][-1] + 1:]
    ahead = np.linalg.norm((held[0].pose("right") - held[0].measured[RIGHT_ARM])[:3, 3])
    assert ahead == pytest.approx(STOP_AHEAD_M / 2 if free_m else 0.0, abs=1e-6)
    for sent in held:
        np.testing.assert_array_equal(sent.pose("right"), held[0].pose("right"))


# Parts ---------------------------------------------------------------------------------


def test_left_y_needs_one_squeeze_of_each_arm_and_then_takes_the_hands_along(run):
    def script(s):
        yield from s.start()
        s.mark("early")
        yield from s.hold(0.3, left_y=True)
        s.mark("grips")
        yield from s.hold(0.1, left_y=False)
        yield from s.hold(0.3, **GRIPS)
        yield from s.hold(0.3, **NO_GRIPS)
        s.mark("y")
        yield from s.hold(0.1, left_y=True)
        yield from s.move(0.5, lean=(0.1, 0.0))
        yield 0.5
        s.mark("grip")
        yield from s.hold(0.5, right_squeeze=1.0)

    s = run(script)
    assert not s.followed("early", "grips") and s.note_at("grips") == body_control.GRIPS_BEFORE_Y
    assert s.followed("y", "grip") == {"torso"}
    end = s.between("y", "grip")[-1]
    assert (end.targets.right_reference, end.targets.left_reference) == ("link_torso_5", "link_torso_5")
    for part in ALL:
        assert s.moved(part, "y", "grip")[0] == pytest.approx(0.1, abs=0.005)
    assert s.sent[-1].targets.right_reference == "base" and s.sent[-1].targets.left_reference == "link_torso_5"


@pytest.mark.parametrize("disable, inputs, following", [
    ({"right_arm", "left_arm"}, GRIPS, set()), ({"right_arm", "left_arm"}, {"left_y": True}, {"torso"}),
    ({"left_arm"}, {"right_squeeze": 1.0}, {"right", "torso"}), ({"torso"}, GRIPS, {"right", "left"})])
def test_only_enabled_parts_follow_and_count(run, disable, inputs, following):
    def script(s):
        yield from s.start()
        s.mark("a")
        yield from s.hold(0.5, **inputs)
        yield from s.move(0.4, right_hand=HAND_FORWARD, left_hand=HAND_FORWARD, lean=(0.05, 0.0))

    s = run(script, disable=disable)
    assert s.followed("a") == following
    assert set(s.mode.elbows) == {"right", "left"} - {part.removesuffix("_arm") for part in disable}
    for part in {"right", "left", "torso"} - following:
        if s.sent[-1].targets.torso is s.sent[0].targets.torso:
            assert s.moved(part, "a")[0] < STILL


def test_every_reference_reset_is_sent_once(run):
    def script(s):
        yield from s.start()
        s.mark("a")
        yield from s.hold(0.5, right_squeeze=1.0)
        yield from s.hold(0.5, left_squeeze=1.0)
        for _ in range(5):  # at different phases of the 30 Hz
            yield from s.hold(0.11, right_squeeze=0.0)
            yield from s.hold(0.11, right_squeeze=1.0)

    s = run(script)
    assert s.sent[0].targets.reset_reference == ALL
    resets = [set(sent.targets.reset_reference) for sent in s.between("a") if sent.targets.reset_reference]
    assert resets == [{"right"}, {"left"}] + [{"right"}] * 5, "the torso goes on from its last target"


def test_the_head_follows_the_headset_only_while_a_grip_is_held(run):
    def script(s):
        yield from s.start()
        s.mark("open")
        yield from s.move(0.3, neck_deg=20.0)
        s.mark("held")
        yield from s.hold(0.2, right_squeeze=1.0)
        yield from s.move(0.3, neck_deg=40.0, neck_pitch_deg=-10.0)
        yield 0.5

    s = run(script)
    assert np.abs([sent.targets.head for sent in s.between("open", "held")]).max() < 1e-6
    np.testing.assert_allclose(np.rad2deg(s.sent[-1].targets.head), (20, 10), atol=1.0)


def test_the_head_does_not_move_the_torso(run):
    def script(s):
        yield from s.start()
        yield from s.hold(0.5, **GRIPS)
        s.mark("look")
        yield from s.move(0.4, neck_deg=40.0, neck_pitch_deg=-30.0)
        yield 0.5

    s = run(script)
    assert s.followed("look") == ALL and np.rad2deg(s.sent[-1].targets.head[0]) > 30
    metres, degrees = s.moved("torso", "look")
    assert metres < STILL and degrees < 0.01


@pytest.mark.parametrize("options, expected", [({"no_head": True}, None), ({"disable": {"head"}}, (0.0, 0.0))])
def test_the_head_can_be_left_alone(run, options, expected):
    def script(s):
        yield from s.start()
        yield from s.hold(0.2, right_squeeze=1.0)
        yield from s.move(0.5, neck_deg=40.0)

    s = run(script, **options)
    heads = {None if sent.targets.head is None else tuple(sent.targets.head) for sent in s.sent}
    assert heads == {expected}


def test_the_elbow_gets_the_hand_target_that_is_sent(run):
    def script(s):
        yield from s.start()
        yield from s.hold(0.5, **GRIPS)
        yield from s.move(0.3, right_hand=HAND_FORWARD)

    s = run(script)
    for side, sign in (("right", -1), ("left", 1)):
        call = s.mode.elbows[side].calls[-1]
        np.testing.assert_array_equal(call["hand_target"], s.sent[-1].pose(side))
        np.testing.assert_allclose(call["outward"], (0, sign, 0), atol=1e-6)
        assert call["engaged"] and call["dt"] == pytest.approx(1 / 30, abs=1e-3)
        assert call["elbow"][2] < call["shoulder"][2]
        assert getattr(s.sent[-1].targets, f"{side}_elbow") is not None
    assert run(script, disable={"elbow"}).sent[-1].targets.right_elbow is None


def test_limits_get_what_they_need(run, monkeypatch):
    monkeypatch.setattr(RecordingLimiter, "out_of_reach", "torso_3 at its limit")

    def script(s):
        yield from s.start()
        yield from s.hold(1.0, **GRIPS)
        s.mark("end")

    s = run(script, rby1_model="M", torso_max_pitch=30.0)
    limiter = s.mode.limiter
    assert limiter.model == "m" and limiter.torso_max_pitch == pytest.approx(np.deg2rad(30))
    hand = [call for call in limiter.calls if call[0] == "hand"][-1]
    np.testing.assert_allclose(hand[1], READY_POSES["link_left_arm_0"][:3, 3])
    assert hand[2] == s.mode.arm_limits["left"].stretched_reach
    assert [call[0] for call in limiter.calls].count("reset") == 1
    assert s.note_at("end") == body_control.TORSO_OUT_OF_REACH


# Base ------------------------------------------------------------------------------------


def base_speeds(s, first, last=None):
    return np.array([sent.targets.base_velocity for sent in s.between(first, last)])


def test_sticks_need_a_grip_and_keep_to_the_base_speed(run):
    def script(s):
        yield from s.start()
        s.mark("open")
        yield from s.hold(0.5, right_stick=(0.0, 1.0))
        s.mark("grip")
        yield from s.hold(1.0, right_squeeze=1.0)
        yield from s.hold(0.5, right_stick=(1.0, 1.0), left_stick=(1.0, 0.0))
        s.mark("release")
        yield from s.hold(0.6, right_squeeze=0.0)
        s.mark("end")

    s = run(script, base_speed=0.2)
    assert not base_speeds(s, "open", "grip").any()
    moving = base_speeds(s, "grip", "release")
    assert np.linalg.norm(moving[:, :2], axis=1).max() == pytest.approx(0.2, abs=1e-6)
    assert moving[-1][2] < 0 and not s.sent[-1].targets.base_velocity[0]


@pytest.mark.parametrize("released", [{"right_stick": (0.0, 0.0)}, {"right_squeeze": 0.0}], ids=["stick", "grip"])
def test_the_base_stands_still_when_a_lost_controller_is_back_with_its_stick_pushed(run, released):
    def script(s):
        yield from s.start()
        s.mark("drive")
        yield from s.hold(0.5, right_stick=(0.0, 1.0), **GRIPS)
        s.mark("lost")
        yield from s.hold(0.5, right_tracked=False)
        yield from s.hold(1.0, right_tracked=True)
        s.mark("released")
        yield from s.hold(0.2, **released)
        s.mark("again")
        yield from s.hold(0.5, right_stick=(0.0, 1.0), **GRIPS)

    s = run(script)
    assert base_speeds(s, "drive", "lost")[-1].any() and "left" in s.followed("lost", "released")
    assert not base_speeds(s, "lost", "released")[2:].any() and base_speeds(s, "again")[-1].any()


def test_the_base_stands_still_when_the_odometry_is_back(run):
    def script(s):
        yield from s.start()
        s.mark("drive")
        yield from s.hold(0.5, right_stick=(0.0, 1.0), **GRIPS)
        odometry, s.robot.odometry = s.robot.odometry, np.full((3, 3), np.nan)
        s.mark("lost")
        yield 0.3
        s.robot.odometry = odometry
        yield 0.5
        s.mark("released")
        yield from s.hold(0.2, right_stick=(0.0, 0.0))
        s.mark("again")
        yield from s.hold(0.5, right_stick=(0.0, 1.0))

    s = run(script)
    assert base_speeds(s, "drive", "lost")[-1].any()
    assert not base_speeds(s, "lost", "released")[2:].any() and base_speeds(s, "again")[-1].any()


@pytest.mark.parametrize("grips", [{}, GRIPS], ids=["X alone", "with both grips"])
def test_the_base_repeats_the_operators_steps_after_x(run, grips):
    """In place of the torso."""
    def script(s):
        yield from s.start()
        yield from s.hold(0.5, **grips)
        s.mark("click")
        yield from s.press_x()
        yield from s.move(1.5, xy=(0.3, 0.1))
        yield 1.5
        s.mark("end")

    s = run(script)
    np.testing.assert_allclose(s.robot.odometry[:2, 2], (0.3, 0.1), atol=0.02)
    assert np.linalg.norm(base_speeds(s, "click")[:, :2], axis=1).max() <= 0.3 + 1e-6
    assert s.moved("torso", "click", "end")[0] < STILL and "torso" not in s.between("click")[5].following
    assert np.linalg.norm(s.robot.odometry[:2, 2]) > 0.3
    assert s.followed("click") == ({"right", "left"} if grips else set())


def test_x_alone_moves_only_the_base(run):
    def script(s):
        yield from s.start()
        yield from s.hold(0.5, **GRIPS)
        yield from s.hold(0.5, **NO_GRIPS)
        s.mark("x")
        yield from s.hold(0.2, left_x=True)
        yield from s.move(1.0, xy=(0.2, 0.0), body_deg=20.0, right_hand=HAND_FORWARD)
        yield 1.0
        s.mark("end")

    s = run(script)
    assert np.rad2deg(np.arctan2(*s.robot.odometry[[1, 0], 0])) == pytest.approx(20, abs=2)
    assert all(s.moved(part, "x", "end")[0] < STILL for part in ("torso", "right", "left"))
    heads = np.array([sent.targets.head for sent in s.between("x", "end")])
    np.testing.assert_allclose(heads - heads[0], 0, atol=1e-6)


def test_x_that_was_held_at_right_a_waits_for_a_new_press(run):
    def script(s):
        s.set(left_x=True)
        yield from s.start()
        s.mark("held")
        yield from s.move(0.5, xy=(0.2, 0.0))
        s.mark("again")
        yield from s.hold(0.2, left_x=False)
        yield from s.hold(0.2, left_x=True)
        yield from s.move(0.5, xy=(0.4, 0.0))

    s = run(script)
    assert not base_speeds(s, "held", "again").any() and base_speeds(s, "again").any()


def test_a_second_x_ends_it_and_the_torso_follows_again(run):
    def script(s):
        yield from s.start()
        yield from s.hold(0.5, **GRIPS)
        yield from s.press_x()
        s.mark("on")
        yield from s.move(0.5, xy=(0.1, 0.0))
        yield 0.5
        s.mark("second")
        yield from s.press_x()
        s.mark("off")
        yield from s.move(0.3, chest_pitch_deg=10.0)
        yield 0.5

    s = run(script)
    assert "torso" not in s.followed("on", "second") and base_speeds(s, "on", "second").any()
    assert "torso" in s.followed("off") and not base_speeds(s, "off")[2:].any()


def test_every_press_of_x_switches(run):
    def script(s):
        yield from s.start()
        for press in range(4):
            yield from s.press_x(0.05)
            yield 0.1
            s.mark(press)
            yield from s.move(0.4, xy=(0.1 * (press + 1), 0.0))
            yield 0.3
        s.mark(4)

    s = run(script)
    assert [bool(base_speeds(s, press, press + 1)[2:].any()) for press in range(4)] == [True, False, True, False]


def test_x_during_the_ready_pose_does_not_count(run):
    def script(s):
        yield from s.move(0.4, right_hand=HAND_OUT, left_hand=HAND_OUT)
        yield from s.press_a()
        yield 0.7
        yield from s.press_x(0.1)
        yield 1.2
        s.mark("ready")
        yield from s.move(0.5, xy=(0.3, 0.0))

    s = run(script)
    assert s.sent and not base_speeds(s, "ready").any()


def test_a_lost_link_ends_it_although_no_button_is_held(run):
    def script(s):
        yield from s.start()
        yield from s.press_x()
        yield from s.move(0.4, xy=(0.15, 0.0))
        s.mark("lost")
        s.link = False
        yield 1.0
        s.link = True
        s.mark("back")
        yield from s.move(0.5, xy=(0.4, 0.0))

    s = run(script)
    assert base_speeds(s, "lost")[0].any() and not base_speeds(s, "back").any()


def test_the_torso_waits_when_the_base_stops_by_itself(run):
    """The operator is still walking, and the torso must not take up the steps in place of the base."""
    def script(s):
        yield from s.start()
        yield from s.hold(0.5, **GRIPS)
        yield from s.press_x()
        s.set(body_tracked=False)
        yield 0.4
        s.set(body_tracked=True)
        s.mark("ended")
        yield from s.move(0.5, xy=(0.3, 0.0))
        yield 6.0
        s.mark("squeeze")
        yield from s.hold(0.2, **NO_GRIPS)
        yield from s.hold(0.5, **GRIPS)

    s = run(script)
    assert "torso" not in s.followed("ended", "squeeze") and "torso" in s.followed("squeeze")
    assert s.statuses[-1][1].get("note") is None
    assert (s.statuses[-1][1]["base"], s.statuses[-1][1]["base_losses"]) == (False, 1)


def test_x_after_a_turn_takes_the_new_front(run):
    """The operator has turned without the robot. A step forward is then forward for the robot too."""
    def script(s):
        yield from s.start()
        yield from s.move(1.0, body_deg=90.0)
        yield 0.5
        s.mark("x")
        yield from s.hold(0.2, left_x=True)
        yield from s.move(1.0, xy=(0.0, 0.3))
        yield 1.0

    s = run(script)
    np.testing.assert_allclose(s.robot.odometry[:2, 2], (0.3, 0.0), atol=0.03)


def test_x_during_a_turn_waits(run):
    def script(s):
        yield from s.start()
        yield from s.move(0.5, body_deg=60.0)
        s.mark("x")
        s.set(left_x=True)
        yield from s.move(0.5, body_deg=120.0)
        yield 0.5
        s.mark("end")

    s = run(script)
    assert not base_speeds(s, "x").any() and s.note_at("end") == body_control.PRESS_X_AGAIN


def test_a_headset_that_moves_against_the_neck_moves_no_base(run, monkeypatch):
    """Eyes are before and above the neck: the operator looks down, turns, and the headset even jumps."""
    def script(s):
        position = type(s.op).head_position

        def eyes(op):
            forward = Rotation.from_euler("z", op.body_deg + op.neck_deg, degrees=True).apply([0.12 + look["down"], 0, 0])
            return position(op) + forward - [0.0, 0.0, look["down"] / 2]

        look = {"down": 0.0}
        monkeypatch.setattr(type(s.op), "head_position", eyes)
        yield from s.start()
        yield from s.press_x()
        yield 0.5
        s.mark("look")
        for _ in range(30):
            look["down"] += 0.12 / 30
            yield 1 / 60
        yield from s.move(0.5, neck_deg=60.0)
        look["down"] = 0.5
        yield 0.5
        look["down"] = 0.0
        yield from s.move(0.5, neck_deg=0.0)
        s.mark("turn")
        yield from s.move(2.0, body_deg=90.0)
        yield 1.0
        s.mark("walk")
        yield from s.move(1.0, xy=(0.0, 0.2))
        yield 1.0

    s = run(script)
    assert not base_speeds(s, "look", "turn").any()
    turned = base_speeds(s, "turn", "walk")
    assert abs(turned[:, 2]).max() > 0.1 and np.linalg.norm(turned[:, :2], axis=1).max() < 0.03
    np.testing.assert_allclose(s.robot.odometry[:2, 2], (0.0, 0.2), atol=0.04)
    assert s.statuses[-1][1]["base"] and s.statuses[-1][1]["base_losses"] == 0


def test_the_page_learns_of_every_change_of_the_base(run):
    def script(s):
        yield from s.start()
        for _ in range(2):
            yield from s.press_x()
            yield 0.2
        yield from s.move(0.3, body_deg=60.0)
        s.set(left_x=True)
        yield from s.move(0.5, body_deg=120.0)  # refused while turning

    s = run(script)
    changes = [(status["base"], status["base_losses"]) for _, status in s.statuses if "base" in status]
    assert [change for i, change in enumerate(changes) if not i or change != changes[i - 1]] == [
        (False, 0), (True, 0), (False, 0), (False, 1)]


def test_the_page_reminds_that_a_new_squeeze_moves_the_arm(run):
    def script(s):
        yield from s.start()
        s.mark("first")
        yield from s.hold(0.5, **GRIPS)
        s.mark("held")
        yield from s.hold(0.3, right_squeeze=0.0)
        s.mark("released")

    s = run(script)
    assert s.note_at("first") is None and s.note_at("held") is None
    assert s.note_at("released") == body_control.ARM_WILL_MOVE


@pytest.mark.parametrize("options", [{}, {"no_odometry": True}])
def test_a_stick_that_tilts_with_x_moves_nothing(run, options):
    options = dict(options)
    no_odometry = options.pop("no_odometry", False)

    def script(s):
        yield from s.start()
        if no_odometry:
            s.robot.odometry = np.full((3, 3), np.nan)
        yield from s.hold(0.5, **GRIPS)
        s.mark("click")
        yield from s.hold(1.0, left_x=True, left_stick=(0.8, 0.0), right_stick=(0.0, 0.9))
        yield from s.hold(0.2, left_x=False)
        if not no_odometry:  # without it the base has not begun to follow
            yield from s.press_x()
        yield 0.3
        s.mark("centre")
        yield from s.hold(0.2, left_stick=(0.0, 0.0), right_stick=(0.0, 0.0))
        yield from s.hold(0.5, right_stick=(0.0, 0.9))

    s = run(script, **options)
    assert not base_speeds(s, "click", "centre").any()
    assert base_speeds(s, "centre").any() == (not no_odometry)


def test_model_a_does_not_follow_steps(run):
    def script(s):
        yield from s.start()
        yield from s.hold(0.5, **GRIPS)
        s.mark("click")
        yield from s.hold(0.2, left_x=True)
        yield from s.move(0.5, xy=(0.2, 0.0))

    assert not base_speeds(run(script, rby1_model="a"), "click").any()


@pytest.mark.parametrize("fault", ["body", "state", "controller"])
def test_a_base_that_lost_its_reference_waits_for_a_new_press(run, fault):
    def script(s):
        yield from s.start()
        yield from s.hold(0.5, **GRIPS)
        s.mark("click")
        yield from s.hold(0.2, left_x=True)
        yield from s.move(0.4, xy=(0.15, 0.0))
        s.mark("fault")
        if fault == "body":
            yield from s.hold(0.5, body_tracked=False)
        elif fault == "controller":
            yield from s.hold(0.5, left_tracked=False)
        else:
            s.robot.publishes = False
            yield 0.5
        s.mark("over")
        s.robot.publishes = True
        s.set(body_tracked=True, left_tracked=True)
        yield from s.move(0.5, xy=(0.4, 0.0))
        yield 0.5
        s.mark("again")
        yield from s.hold(0.2, left_x=False, **NO_GRIPS)
        yield from s.hold(0.4, **GRIPS)
        yield from s.hold(0.2, left_x=True)
        yield from s.move(0.4, xy=(0.55, 0.0))

    s = run(script)
    assert base_speeds(s, "click", "fault")[-1].any() and not base_speeds(s, "over", "again").any()
    assert base_speeds(s, "again").any()


def test_a_base_speed_of_zero_leaves_the_base_out(run):
    def script(s):
        yield from s.start()
        yield from s.hold(0.5, right_stick=(0.0, 1.0), **GRIPS)
        yield from s.hold(0.2, left_x=True)
        yield from s.move(0.4, xy=(0.15, 0.0))

    s = run(script, base_speed=0.0)
    assert s.sent[-1].following == {"right", "left"} | {"torso"}
    assert not np.any([sent.targets.base_velocity for sent in s.sent])


# Stop and reports --------------------------------------------------------------------------


def test_right_b_stops_everything_before_the_core_hears_of_it(run):
    def script(s):
        yield from s.start()
        yield from s.hold(0.5, right_stick=(0.0, 1.0), **GRIPS)
        core_step = s.mode.core.step

        def step(frame, *arguments):
            if frame.right is not None and frame.right.secondary:
                assert s.robot.events("stream.cancel")
                s.mark("core")
            return core_step(frame, *arguments)

        s.mode.core.step = step
        s.mark("b")
        yield from s.hold(1.0, right_b=True)

    s = run(script)
    assert s.marks["core"] - s.marks["b"] < 0.05 and s.mode.core.stopped
    assert all(sent.time - s.marks["b"] < 0.04 for sent in s.between("b"))
    assert not (s.vr_state.is_right_following or s.vr_state.is_torso_following)


# The robot gives up by itself ----------------------------------------------------------------


def end_part(s, *parts):
    """As the robot does it now and then, without a message."""
    s.mark("ended")
    s.robot.end_part(*parts)


def states_after(s, mark):
    return {status["state"] for t, status in s.statuses if t > s.marks[mark]}


@pytest.mark.parametrize("part", ["right_arm", "torso"])
def test_a_part_that_the_robot_gave_up_goes_on_without_a_new_squeeze(run, part, caplog):
    def script(s):
        yield from s.start()
        yield from s.hold(1.0, **GRIPS)
        end_part(s, part)
        yield 0.3
        s.mark("back")
        yield from s.move(0.5, right_hand=(0.45, 0.0, -0.25), lean=(0.05, 0.0))
        yield 0.5

    s = run(script)
    assert s.robot.events("stream.cancel")[0] < s.robot.events("stream.create")[1] < s.marks["back"]
    assert s.between("ended")[1].targets.reset_reference == {"right", "left", "torso"}, "a new stream has no reference"
    assert s.followed("back") == ALL and s.moved("right", "back")[0] > 0.05 and s.moved("torso", "back")[0] > 0.03
    assert states_after(s, "ended") <= {"teleoperation"}
    assert max(np.diff([t for t in s.tick_times if t > s.marks["ended"]])) < 0.02, "no tick waited for the robot"
    assert any(part in record.message and "new command stream" in record.message for record in caplog.records)


def hold_back(s, link):
    """Something in the way keeps this arm where it is."""
    place = s.robot.poses[link]

    def keep(_):
        s.robot.poses = {**s.robot.poses, link: place}

    s.clock.every(0.01, 0.0069, keep)


@pytest.mark.parametrize("motion, goes_on", [
    ({"right_hand": np.add(HAND_REST, (0.05, 0.0, 0.0))}, True), ({"right_hand": np.add(HAND_REST, (0.15, 0.0, 0.0))}, False),
    ({"hands_down_deg": 20.0}, True), ({"hands_down_deg": 45.0}, False)])
def test_only_a_part_that_is_close_to_its_target_goes_on(run, motion, goes_on):
    """Otherwise a held arm would jump to the hand as soon as it is free."""
    def script(s):
        yield from s.start()
        yield from s.hold(1.0, **GRIPS)
        hold_back(s, RIGHT_ARM)
        yield from s.move(0.5, **motion)
        yield 0.5
        end_part(s, "left_arm")
        yield 0.3
        s.mark("back")
        yield 0.5
        s.mark("squeeze")
        yield from s.hold(0.1, right_squeeze=0.0)
        yield from s.hold(0.5, right_squeeze=1.0)

    s = run(script)
    if goes_on:
        assert s.followed("back", "squeeze") == ALL
        return
    # Both hands turn, and only the right one is held back.
    assert "right" not in s.followed("back", "squeeze") and "left" in s.followed("back", "squeeze")
    np.testing.assert_allclose(s.between("back")[0].pose("right"), s.robot.poses[RIGHT_ARM], atol=STILL)
    assert s.note_at("squeeze") == body_control.SQUEEZE_AGAIN and "right" in s.followed("squeeze")


def test_an_arm_that_the_robot_would_hold_back_gets_a_new_stream_and_everything_goes_on(run, monkeypatch, caplog):
    """See ArmLimits.keeps_brake()."""
    def script(s):
        yield from s.start()
        for side in ("right", "left") * RESTARTS_PER_MINUTE:
            yield from s.hold(0.8, right_stick=(0.0, 1.0), **GRIPS)
            monkeypatch.setattr(RecordingArmLimits, "keep_brake", {side})
            yield from s.hold(0.1, **{f"{side}_squeeze": 0.0})
            s.mark("squeeze")
            yield from s.hold(0.05, **{f"{side}_squeeze": 1.0})
            monkeypatch.setattr(RecordingArmLimits, "keep_brake", set())
            yield 0.4
            s.mark("back")
            yield 0.2

    s = run(script)
    cancels, creates = s.robot.events("stream.cancel"), s.robot.events("stream.create")
    assert len(cancels) == 2 * RESTARTS_PER_MINUTE and len(creates) == 1 + len(cancels)
    first = s.between("squeeze")[0]
    assert first.targets.reset_reference >= {"left"} and first.time <= cancels[-1], "the arm stops at once"
    assert creates[-1] - cancels[-1] < s.robot.restart_s + 0.03
    assert s.followed("back") == ALL and s.sent[-1].targets.base_velocity[0] > 0.1
    assert states_after(s, "squeeze") <= {"teleoperation"} and not any("by itself" in r.message for r in caplog.records)


@pytest.mark.parametrize("held", [NO_GRIPS, {"left_squeeze": 0.0}, {"right_squeeze": 0.0, "left_y": True}],
                         ids=["all", "one", "on the chest"])
def test_what_rests_does_not_sink_when_the_robot_ends_a_command(run, held):
    def script(s):
        s.robot.hangs_m = 0.03
        yield from s.start()
        yield from s.hold(1.0, **GRIPS)
        yield from s.hold(1.0, **held)
        s.mark("rest")
        for part in ("left_arm", "torso", "right_arm"):
            end_part(s, part)
            yield 0.5

    s = run(script)
    assert len(s.robot.events("stream.create")) == 4
    resting = ALL - s.between("rest")[-1].following
    assert resting == {"all": ALL, "one": {"left", "torso"}, "on the chest": {"right"}}[
        "all" if held is NO_GRIPS else "on the chest" if "left_y" in held else "one"]
    for part in resting - ({"right"} if "left_y" in held else set()):
        assert s.moved(part, "rest")[0] < 1e-6, part
    if "left_y" in held:
        assert {sent.targets.right_reference for sent in s.between("rest")} == {TORSO}
        np.testing.assert_allclose(s.sent[-1].targets.right_hand, s.between("rest")[0].targets.right_hand, atol=1e-9)


def test_what_rests_far_from_its_target_stays_where_it_is(run):
    """Somebody has pushed the arm away."""
    def script(s):
        yield from s.start()
        yield from s.hold(1.0, **GRIPS)
        yield from s.hold(0.5, **NO_GRIPS)
        s.robot.poses = {**s.robot.poses, RIGHT_ARM: translation(0.0, 0.0, 0.15) @ s.robot.poses[RIGHT_ARM]}
        hold_back(s, RIGHT_ARM)
        yield 0.1
        end_part(s, "left_arm")
        yield 0.1
        s.mark("back")
        yield 0.5

    s = run(script)
    np.testing.assert_allclose(s.between("back")[0].pose("right"), s.robot.poses[RIGHT_ARM], atol=STILL)


def test_a_hand_that_is_let_go_during_the_change_of_the_stream_stops_near_where_it_is(run):
    def script(s):
        s.robot.restart_s = 0.3
        s.robot.pace = 0.05
        yield from s.start()
        yield from s.hold(1.0, **GRIPS)
        yield from s.move(0.3, right_hand=np.add(HAND_REST, (0.09, 0.0, 0.0)))
        end_part(s, "torso")
        yield 0.05
        s.set(right_squeeze=0.0)
        yield 0.6
        s.mark("back")

    s = run(script)
    first = next(sent for sent in s.between("ended") if sent.targets.reset_reference)
    ahead = np.linalg.norm(first.pose("right")[:3, 3] - first.measured[RIGHT_ARM][:3, 3])
    assert "right" not in first.following and 0.0 < ahead <= STOP_AHEAD_M + 1e-6


def release_right(s):
    yield from s.hold(0.1, right_squeeze=0.0)
    yield from s.hold(0.1, right_squeeze=0.0)


@pytest.mark.parametrize("cause, follows", [
    (release_right, {"left"}), (lambda s: lose_body(s, 0.5), set()), (cut_link, set())], ids=["grip", "body", "link"])
def test_a_loss_during_the_change_of_the_stream_wins(run, cause, follows):
    def script(s):
        s.robot.restart_s = 0.45
        yield from s.start()
        yield from s.hold(1.0, **GRIPS)
        end_part(s, "left_arm")
        yield 0.05
        yield from cause(s)
        yield 0.5
        s.mark("back")
        yield from s.move(0.5, right_hand=HAND_FORWARD, left_hand=HAND_FORWARD)

    s = run(script)
    assert len(s.robot.events("stream.create")) == 2 and s.between("back")
    assert s.followed("ended") - ALL == set() and s.followed("back") == follows


def test_right_b_during_the_change_of_the_stream_wins(run):
    def script(s):
        s.robot.restart_s = 0.45
        yield from s.start()
        yield from s.hold(1.0, **GRIPS)
        end_part(s, "left_arm")
        yield 0.05
        yield from s.hold(0.1, right_b=True)
        s.set(right_b=False)
        s.mark("b")
        yield 1.0

    s = run(script)
    assert not s.between("b") and len(s.robot.events("stream.create")) == 1 and states_after(s, "b") <= {"press_a"}


def test_a_part_that_ends_again_and_again_stops_everything_and_is_named(run, caplog):
    allowed = RESTARTS_PER_MINUTE

    def end_every(s, seconds, times):
        for _ in range(times):
            end_part(s, "torso")
            yield seconds

    def script(s):
        yield from s.start()
        yield from s.hold(1.0, **GRIPS)
        yield from end_every(s, 61 / allowed, allowed + 2)  # one at a time is no reason to stop
        s.mark("often")
        yield 61.0
        yield from end_every(s, 2.0, allowed)
        s.mark("last")
        assert s.robot.following is not None
        end_part(s, "torso")
        yield 1.0
        s.mark("end")

    s = run(script)
    assert s.followed("often", "last") == ALL
    assert len(s.robot.events("stream.create")) == 1 + 2 * allowed + 2 and len(s.between("last")) == 1
    assert s.note_at("end").startswith("The robot stopped following: torso") and states_after(s, "end") <= {"press_a"}
    assert sum("Opening a new command stream" in record.message for record in caplog.records) == 2 * allowed + 2


def test_a_new_start_may_replace_the_stream_again(run):
    def script(s):
        yield from s.start()
        for _ in range(RESTARTS_PER_MINUTE + 1):
            s.robot.end_part("torso")
            yield 0.5
        s.mark("stopped")
        yield 0.3
        yield from s.start()
        yield from s.hold(1.0, **GRIPS)
        end_part(s, "torso")
        yield 0.5
        s.mark("back")
        yield 0.5

    s = run(script)
    assert s.note_at("stopped").startswith("The robot stopped following: torso") and s.followed("back") == ALL


@pytest.mark.parametrize("way", ["all parts", "expired", "never ready"])
def test_control_that_somebody_else_has_ended_is_not_taken_back(run, way):
    def script(s):
        yield from s.start()
        yield from s.hold(1.0, **GRIPS)
        if way == "all parts":
            end_part(s, "torso", "right_arm", "left_arm")
            s.robot.finished_parts = ["component_based_command"]
        elif way == "expired":
            s.mark("ended")
            s.robot.stream_error = True
        else:
            end_part(s, "torso")
            s.robot.restart_s = 60.0
        yield 2.5
        s.robot.finished_parts, s.robot.stream_error, s.robot.busy_until = (), False, 0.0
        s.mark("end")
        yield 1.0
        s.mark("a")
        s.set(**NO_GRIPS)
        yield from s.start()
        yield from s.hold(0.5, **GRIPS)

    s = run(script)
    assert len(s.between("ended", "a")) <= 1 and len(s.robot.events("stream.create")) == 2
    assert s.note_at("end") == CONTROL_TAKEN
    assert s.followed("a") == ALL


@pytest.mark.parametrize("frozen_in, stream_ended", [
    ("observe", False), ("step", False), ("command", False), ("observe", True), ("step", True)])
def test_after_a_frozen_program_everything_begins_again_from_the_measured_pose(run, frozen_in, stream_ended):
    """The part of the base has expired by then, and the operator's hands may be anywhere."""
    frozen = body_control.Settings.mobile_control_hold_time + 0.1

    def script(s):
        yield from s.start()
        yield from s.hold(1.0, **GRIPS)
        s.mark("frozen")
        mode = s.mode
        original = getattr(mode, frozen_in)
        if stream_ended:
            end_part(s, "torso")
            yield 0.05

        def freeze_once(*arguments):
            setattr(mode, frozen_in, original)
            s.clock.sleep(frozen)
            return original(*arguments)

        setattr(mode, frozen_in, freeze_once)
        yield from s.move(0.1, right_hand=(0.45, 0.0, -0.15))
        yield frozen + 0.5
        s.mark("over")
        yield 0.3

    s = run(script)
    sent = [sent for sent in s.between("frozen") if sent.time > s.marks["frozen"] + 0.1]
    assert len(s.robot.events("stream.create")) == 2 and s.robot.events("stream.create")[1] <= sent[0].time
    assert not any(sent.following for sent in sent) and s.note_at("over") == body_control.SQUEEZE_AGAIN
    np.testing.assert_allclose(sent[0].pose("right"), sent[0].measured[RIGHT_ARM], atol=STILL)


# A minor fault -------------------------------------------------------------------------------


def test_a_minor_fault_ends_the_motion_but_not_the_program(run):
    def script(s):
        yield from s.start()
        yield from s.hold(1.0, **GRIPS)
        s.mark("fault")
        s.robot.fault = "MinorFault"
        yield 1.0
        yield from s.hold(0.5, **NO_GRIPS)
        yield from s.hold(1.0, **GRIPS)
        s.mark("a")
        s.set(**NO_GRIPS)
        yield from s.start()
        s.mark("again")
        yield from s.hold(0.5, **GRIPS)

    s = run(script)
    assert s.note_at("a") == FAULT
    assert [event for t, event in s.robot.log if t > s.marks["fault"]] == [
        "stream.cancel", "reset_fault", "enable unlimited=True", "ready.start", "ready.done", "stream.create"]
    assert min(s.robot.events("reset_fault")) > s.marks["a"], "only right A resets it"
    assert not s.between("fault", "a") and s.followed("again") == ALL


def test_the_operator_is_told_when_an_arm_was_close_to_a_singular_posture_before_the_fault(run):
    def script(s):
        yield from s.start()
        yield from s.hold(1.0, **GRIPS)
        s.robot.manipulability = 9000.0
        yield 0.1
        s.robot.fault = "MinorFault"
        yield 0.5
        s.mark("end")

    assert run(script).note_at("end") == SINGULARITY_FAULT


def test_a_fault_that_stays_is_told_and_moves_nothing(run):
    def script(s):
        yield from s.start()
        yield 0.5
        s.mark("fault")
        s.robot.fault, s.robot.leaves_fault = "MinorFault", False
        yield 0.5
        s.mark("a")
        yield from s.start()
        s.mark("end")

    s = run(script)
    assert not s.between("fault") and ready_motions(s) == 1 and s.note_at("end") == FAULT
    assert s.robot.events("reset_fault") and s.statuses[-1][1]["state"] == "press_a"


def test_a_fault_during_the_ready_pose_ends_the_start(run):
    def script(s):
        s.clock.every(0.01, 0.0, lambda _: setattr(
            s.robot, "fault", "MinorFault" if s.robot.events("ready.start") and "a" not in s.marks else None))
        yield from s.start()
        yield 0.5
        s.mark("a")
        yield from s.start()
        yield 0.5

    s = run(script)
    assert s.note_at("a") == FAULT
    assert s.sent and min(sent.time for sent in s.sent) > s.marks["a"]


@pytest.mark.parametrize("fault", ["MajorFault", "power", "servo"])
def test_the_program_ends_after_anything_worse_than_a_minor_fault(run, fault):
    def script(s):
        yield from s.start()
        yield from s.hold(1.0, **GRIPS)
        s.robot.fault = fault if fault == "MajorFault" else "MinorFault"
        s.robot.powered, s.robot.servos_on = fault != "power", fault != "servo"
        yield 0.5
        yield from s.start()

    with pytest.raises(SystemExit):
        run(script)


# Every fault at every moment ------------------------------------------------------------------


def while_the_arms_are_measured(s):
    yield from s.move(0.4, right_hand=HAND_OUT, left_hand=HAND_OUT)
    yield from s.press_a()
    yield 0.1


def in_the_ready_pose(s):
    s.robot.ready_s = 1.5
    yield from while_the_arms_are_measured(s)
    yield 0.7


def before_the_first_stream(s):
    s.clock.every(0.005, 0.0, lambda _: setattr(s.robot, "busy_until", 1e9) if s.robot.events("ready.done") else None)
    yield from s.start()


def while_the_stream_is_replaced(s):
    s.robot.restart_s = 1.0
    yield from s.start()
    yield from s.hold(1.0, **GRIPS)
    end_part(s, "torso")
    yield 0.1


def in_teleoperation(s):
    yield from s.start()
    yield from s.hold(1.0, **GRIPS)


MOMENTS = [while_the_arms_are_measured, in_the_ready_pose, before_the_first_stream, while_the_stream_is_replaced,
           in_teleoperation]


def fails(s, **state):
    s.mark("fault")
    for name, value in {**state, "stream_error": True}.items():
        setattr(s.robot, name, value)


@pytest.mark.parametrize("fault", [{"fault": "MajorFault"}, {"enabled": False, "powered": False, "servos_on": False},
                                   {"enabled": False}], ids=["major", "power", "disabled"])
@pytest.mark.parametrize("moment", MOMENTS)
def test_the_program_ends_at_once_when_the_robot_is_off(monkeypatch, moment, fault):
    """And not with the note that somebody else controls the robot."""
    session = {}

    def script(s):
        session["s"] = s
        yield from moment(s)
        fails(s, **fault)
        yield 6.0  # as long as the arms are measured and the robot is waited for before the ready pose
        s.mark("too late")

    with pytest.raises(SystemExit, match="powered off or stopped by a fault"):
        BodySession(monkeypatch, script)
    s = session["s"]
    if moment in (before_the_first_stream, while_the_stream_is_replaced, in_teleoperation):
        assert s.clock.now - s.marks["fault"] < 0.1


@pytest.mark.parametrize("moment", MOMENTS)
def test_a_minor_fault_is_told_soon_at_every_moment(run, moment):
    def script(s):
        yield from moment(s)
        fails(s, fault="MinorFault")
        s.robot.busy_until = 0.0
        yield 0.1 if moment not in (while_the_arms_are_measured, in_the_ready_pose) else 5.0
        s.mark("told")
        yield 1.0

    s = run(script)
    assert s.note_at("told") == FAULT and s.statuses[-1][1].items() >= {
        "state": "press_a", "stopped": True, "note": FAULT}.items()
    assert not s.robot.events("reset_fault") and len(s.between("fault")) <= 1


def in_idle(s):
    yield 0.5


def after_somebody_took_the_control(s):
    yield from in_teleoperation(s)
    s.robot.stream_error = True
    yield 0.5
    assert s.statuses[-1][1]["note"] == CONTROL_TAKEN
    s.robot.stream_error = False


def together_with_right_b(s):
    yield from in_teleoperation(s)
    s.robot.fault = "MinorFault"
    yield from s.hold(0.1, right_b=True)
    s.set(right_b=False)


@pytest.mark.parametrize("moment", [in_idle, after_somebody_took_the_control, together_with_right_b])
def test_right_a_only_tells_a_fault_that_the_operator_does_not_know(run, moment):
    """It would move the torso and both arms, and nobody has looked at the robot yet."""
    def script(s):
        yield from moment(s)
        s.set(**NO_GRIPS)
        s.robot.fault = "MinorFault"
        yield 0.5
        s.mark("first")
        yield from s.start()
        s.mark("second")
        yield from s.start()
        s.mark("squeeze")
        yield from s.hold(0.5, **GRIPS)

    s = run(script)
    assert s.note_at("second") == FAULT and s.followed("squeeze") == ALL
    assert not [t for t in s.robot.events("ready.start") + s.robot.events("reset_fault")
                if s.marks["first"] < t < s.marks["second"]]


@pytest.mark.parametrize("moment", [in_teleoperation, while_the_stream_is_replaced, before_the_first_stream])
def test_a_fault_is_told_also_when_the_headset_is_put_around_the_neck(run, moment):
    def script(s):
        yield from moment(s)
        s.set(wear="neck")
        fails(s, fault="MinorFault")
        yield 0.5
        s.mark("told")

    assert run(script).note_at("told") == FAULT


def test_a_robot_that_does_not_become_ready_is_not_an_arm_in_the_way(run):
    def script(s):
        s.clock.every(0.005, 0.0, lambda _: setattr(s.robot, "busy_until", s.clock.now + 9.0))
        yield from s.start()
        yield 5.0
        s.mark("end")

    s = run(script)
    assert s.note_at("end") == CONTROL_TAKEN and not s.robot.events("ready.start") and not s.sent


# The stream with the state of the robot ------------------------------------------------------


@pytest.mark.parametrize("moment", [in_idle, in_teleoperation])
def test_the_stream_with_the_state_is_opened_again_when_it_has_ended(run, moment):
    def script(s):
        yield from moment(s)
        s.mark("ended")
        s.robot.end_state_stream()
        yield 0.9
        s.mark("missing")
        yield 0.5
        s.mark("back")
        s.set(**NO_GRIPS)
        yield 0.1
        if moment is in_idle:
            yield from s.start()
        s.mark("squeeze")
        yield from s.hold(0.5, **GRIPS)

    s = run(script)
    assert [t - s.marks["ended"] for t in s.robot.events("state.again")] == [pytest.approx(1.0, abs=0.05)]
    assert s.note_at("missing") == (body_control.NO_STATE if moment is in_idle else body_control.STATE_IS_OLD)
    assert s.note_at("back") == (body_control.STRETCH_ARMS if moment is in_idle else body_control.SQUEEZE_AGAIN)
    assert not s.followed("missing", "squeeze") and s.followed("squeeze") == ALL


def test_right_a_moves_nothing_while_the_robot_does_not_tell_its_state(run):
    """Nobody could tell where it is, or whether it has arrived."""
    def script(s):
        yield 0.5
        s.robot.publishes = False
        yield 0.3
        yield from s.start()
        s.mark("refused")
        yield 2.0
        s.robot.publishes = True
        yield 0.3
        s.mark("back")
        yield from s.start()

    s = run(script)
    assert s.note_at("refused") == body_control.NO_STATE and s.note_at("back") == body_control.STRETCH_ARMS
    assert len(s.robot.events("state.again")) == pytest.approx(3, abs=1), "once per second"
    assert min(s.robot.events("ready.start")) > s.marks["back"] and s.sent


@pytest.mark.parametrize("moment", [while_the_arms_are_measured, in_the_ready_pose])
def test_a_start_without_the_state_of_the_robot_says_so(run, moment):
    """And not that an arm stays away from the ready pose."""
    def script(s):
        yield from moment(s)
        s.robot.publishes = False
        yield 3.0
        s.robot.publishes = True
        yield 0.2
        s.mark("end")

    s = run(script)
    assert s.note_at("end") == body_control.NO_STATE and not s.sent
    assert ready_motions(s) == (moment is in_the_ready_pose)


# What the robot says about its arms ------------------------------------------------------------


def test_the_operator_is_warned_before_the_robot_stops_itself(run, caplog):
    def script(s):
        yield from s.start()
        yield from s.hold(1.0, **GRIPS)
        s.robot.manipulability = 1900.0
        yield 0.5
        s.mark("fine")
        s.robot.manipulability = 2100.0
        yield 0.1
        s.robot.manipulability = 100.0
        yield 0.5
        s.mark("near")
        yield WARNING_S
        s.mark("over")
        s.set(**NO_GRIPS)
        s.robot.manipulability = 2100.0
        yield 0.5
        s.mark("open")

    s = run(script)
    assert s.note_at("fine") is None and s.note_at("near") == body_control.NEAR_SINGULAR and s.note_at("over") is None
    assert s.note_at("open") == body_control.ARM_WILL_MOVE, "it concerns an arm that follows"
    assert any("right_arm" in record.message and body_control.NEAR_SINGULAR in record.message for record in caplog.records)


def test_a_hand_that_its_arm_cannot_follow_is_explained(run, monkeypatch):
    def script(s):
        yield from s.start()
        yield from s.hold(1.0, **GRIPS)
        hold_back(s, RIGHT_ARM)
        yield from s.move(0.5, right_hand=np.add(HAND_REST, (0.1, 0.0, 0.0)))
        yield 1.0
        s.mark("something in the way")
        RecordingArmLimits.at_limit = {"right"}
        yield 0.3
        s.mark("a moment")
        yield 0.5
        s.mark("behind")
        yield from s.move(0.3, right_hand=HAND_REST)
        yield 0.2
        s.mark("back")

    monkeypatch.setattr(RecordingArmLimits, "at_limit", frozenset())
    s = run(script)
    assert s.note_at("something in the way") is None and s.note_at("a moment") is None
    assert s.note_at("behind") == body_control.HAND_STAYS_BEHIND and s.note_at("back") is None


@pytest.mark.parametrize("out_of_reach", [set(), {"right"}])
def test_the_operator_is_told_how_to_free_an_arm_that_is_stuck(run, monkeypatch, out_of_reach):
    monkeypatch.setattr(MeasuredPosture, "out_of_reach", out_of_reach)
    monkeypatch.setattr(RecordingArmLimits, "at_limit", {"right"})  # the other note says more only at first

    def script(s):
        yield from s.start()
        yield from s.hold(1.0, **GRIPS)
        hold_back(s, RIGHT_ARM)
        yield from s.move(0.5, right_hand=np.add(HAND_REST, (0.2, 0.0, 0.0)))
        yield 1.0
        s.mark("a moment")
        yield STUCK_S + PATH_S - 0.5
        s.mark("stuck")
        yield from s.hold(0.2, right_squeeze=0.0)
        s.mark("let go")

    s = run(script)
    assert s.note_at("a moment") == body_control.HAND_STAYS_BEHIND
    assert s.note_at("stuck") == (body_control.HAND_STAYS_BEHIND if out_of_reach else body_control.ARM_IS_STUCK)
    assert s.note_at("let go") == body_control.ARM_WILL_MOVE


@pytest.mark.parametrize("angle, in_the_way, told", [(150.0, True, True), (-150.0, True, True), (150.0, False, False),
                                                     (90.0, True, False)])
def test_the_operator_is_told_how_to_free_an_arm_that_has_turned_over(run, angle, in_the_way, told):
    def script(s):
        yield from s.start()
        yield from s.hold(1.0, **GRIPS)
        s.robot.planned = np.deg2rad([0.0, -20.0, angle, -90.0, 0.0, 40.0, 0.0])
        if in_the_way:
            hold_back(s, RIGHT_ARM)
        yield from s.move(0.5, right_hand=np.add(HAND_REST, (0.2, 0.0, 0.0)))
        yield 1.0
        s.mark("a moment")
        yield TURNED_OVER_S
        s.mark("over")

    s = run(script)
    assert s.note_at("a moment") is None
    assert s.note_at("over") == (body_control.ARM_TURNED_OVER if told else None)


def test_an_arm_that_is_about_to_touch_the_torso_starts_anew_from_where_it_is(run):
    """The robot would else go on to the target that it has planned, through the torso."""
    def script(s):
        yield from s.start()
        yield from s.hold(1.0, right_squeeze=1.0)
        s.mark("near")
        for distance in np.arange(BRAKES_WITHIN_M + 0.02, 0.0, -0.005):
            s.mode.limiter.to_torso = {"right": distance, "left": distance}
            yield 1 / 30
        yield 0.1
        s.mark("there")
        yield 0.5

    s = run(script)
    during = s.between("near", "there")
    assert not any("left" in sent.targets.reset_reference for sent in during), "it does not follow"
    resets = [sent for sent in during if "right" in sent.targets.reset_reference]
    assert resets and not any(sent.targets.reset_reference for sent in s.between("there"))
    assert s.mode.limiter.calls.count(("start", "right")) == 1 + len(resets)
    assert s.mode.arm_limits["right"].calls.count("start") == 2 + len(resets), "the limits open again too"


@pytest.mark.parametrize("new_stream", [False, True])
@pytest.mark.parametrize("way", [-0.1, 0.1])
def test_a_hand_that_was_stopped_at_the_torso_waits_unless_the_operator_moves_away(run, monkeypatch, way, new_stream):
    monkeypatch.setattr(RecordingArmLimits, "keep_brake", {"right"} if new_stream else set())

    def script(s):
        yield from s.start()
        yield from s.hold(1.0, **GRIPS)
        streams = len(s.robot.events("stream.create"))
        for distance in (0.05, 0.04, 0.03, 0.025):
            s.mode.limiter.to_torso = {"right": distance}
            yield 1 / 30
        s.mark("stopped")
        hand = np.add(HAND_REST, (way, 0.0, 0.0))
        yield from s.move(HOLDS_S - 0.15, right_hand=hand, left_hand=hand)
        s.mark("moved")
        yield 1.0
        s.mark("a moment later")
        yield 0.1
        assert (len(s.robot.events("stream.create")) > streams) == new_stream

    s = run(script)
    right, left = (s.moved(side, "stopped", "moved")[0] for side in ("right", "left"))
    assert left > 0.05 and (right > 0.05 if way > 0 else right < 1e-6)
    assert s.note_at("moved") == (None if way > 0 else body_control.ARM_IS_CLOSE) and s.note_at("a moment later") is None
    assert s.moved("right", "stopped", "a moment later")[0] > 0.08, "no hand gets stuck"


def test_the_limits_of_the_arms_start_at_every_reset_and_then_close(run):
    def script(s):
        yield from s.start()
        yield 0.5
        s.mark("squeeze")
        yield from s.hold(1.0, right_squeeze=1.0)

    s = run(script)
    right, left = (s.mode.arm_limits[side].calls for side in ("right", "left"))
    assert right.count("start") == 2 and left.count("start") == 1 and right[0] == left[0] == "start"
    closings = [call for call in right if call != "start"]
    assert len(closings) == len(s.sent) - 2
    assert all(age == pytest.approx(1 / 30, abs=0.01) for _, _, age in closings)
    np.testing.assert_array_equal(closings[-1][1], np.full(7, 0.5))


def test_the_published_state_has_the_measured_and_the_wanted_poses(run):
    def script(s):
        yield from s.start()
        yield from s.hold(0.5, **GRIPS)
        yield from s.move(0.5, lean=(0.05, 0.0), right_stick=(0.0, 1.0))

    s = run(script)
    state, last = s.vr_state, s.sent[-1]
    assert state.is_right_following and state.is_left_following and state.is_torso_following
    np.testing.assert_array_equal(state.torso_locked_pose, last.targets.torso)
    np.testing.assert_array_equal(state.right_hand_locked_pose, last.pose("right"))
    np.testing.assert_allclose(state.torso_current_pose, last.measured[TORSO], atol=0.02)
    np.testing.assert_array_equal(state.base_start_pose, s.sent[0].measured[TORSO])
    assert state.mobile_linear_velocity[0] > 0 and not np.allclose(state.right_controller_start_pose, np.eye(4))


def test_the_published_state_has_the_hands_that_are_held_on_the_chest(run):
    def script(s):
        yield from s.start()
        yield from s.hold(0.5, **GRIPS)
        yield from s.hold(0.2, **NO_GRIPS)
        yield from s.hold(0.5, left_y=True)

    s = run(script)
    for side in ("right", "left"):
        np.testing.assert_array_equal(getattr(s.vr_state, f"{side}_T_torso2hand_locked"),
                                      getattr(s.sent[-1].targets, f"{side}_hand"))


def test_the_time_of_a_command_is_the_time_between_two(run):
    def script(s):
        yield from s.start()

    s = run(script)
    assert s.mode.builder.period_s == pytest.approx(s.mode.tick_s * s.mode.send_every)


def test_a_dry_run_prints_the_targets(run, caplog):
    def script(s):
        yield from s.start()
        yield from s.hold(1.5, **GRIPS)

    with caplog.at_level(logging.INFO):
        s = run(script, dry_run=True)
    lines = [record.message for record in caplog.records if "following:" in record.message]
    assert not s.sent and not ready_motions(s) and "following: left, right, torso | torso x" in lines[-1]


# Options -------------------------------------------------------------------------------------


@pytest.mark.parametrize("arguments", [
    ["--local_ip", "a", "--meta_quest_ip", "b"], ["--webxr", "--whole_body"], ["--webxr", "--cartesian_position"],
    ["--webxr", "--torso_all_directions"], ["--webxr", "--no_torso_all_directions"],
    ["--webxr", "--torso_max_pitch", "0"],
    ["--webxr", "--torso_max_pitch", "60"], ["--webxr", "--rby1_model", "ub"], ["--webxr", "--disable", "leg"]])
def test_options_that_do_not_fit_body_tracking(arguments):
    with pytest.raises(SystemExit):
        teleop.parse_args(["--body_tracking", *arguments])


def test_options_of_body_tracking():
    args = teleop.parse_args(["--webxr", "--body_tracking", "--disable", "head,elbow,body_drive"])
    assert args.torso_max_pitch == 25.0 and args.disable == {"head", "elbow", "body_drive"} and args.base_speed == 0.3
    assert teleop.select_control_mode(args) is body_control.BodyControl
    assert teleop.parse_args(["--webxr", "--body_tracking", "--disable", "base"]).base_speed == 0.0


@pytest.mark.parametrize("arguments, message", [
    (["--webxr", "--disable", "head"], "--disable head needs --body_tracking"),
    (["--webxr", "--torso_max_pitch", "40"], "--torso_max_pitch needs --body_tracking"),
    (["--disable", "head"], "--disable head needs --body_tracking"),
    (["--body_tracking"], "--body_tracking needs --webxr"),
    (["--body_tracking", "--disable", "head"], "--body_tracking needs --webxr")])
def test_the_message_names_the_missing_option(arguments, message, capsys):
    with pytest.raises(SystemExit):
        teleop.parse_args(arguments)
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("options, asks", [([], False), (["--body_tracking"], True)])
def test_the_page_asks_for_the_body_only_with_the_option(monkeypatch, options, asks):
    started = []
    monkeypatch.setattr(subprocess, "Popen", lambda command, **_: started.append(command))
    teleop.start_webxr_bridge(teleop.parse_args(["--webxr", *options]))
    assert ("--body" in started[0]) == asks


@pytest.mark.parametrize("version, arm", [("1.0", "1.2"), ("1.1", "1.2"), ("1.2", "1.2"), ("1.3", "1.3"),
                                          ("v1.2", "1.2"), ("1.3.0", "1.3")])
def test_known_robot_versions(version, arm):
    assert arm_version(version) == arm


@pytest.mark.parametrize("version", ["", "1.4", "2.0", "1.30", "0.9"])
def test_an_unknown_robot_is_refused_before_it_is_powered(session, version):
    robot = FakeRobot()
    robot.get_robot_info = lambda: types.SimpleNamespace(robot_model_version=version)
    # Without --webxr no bridge is started; the refusal is the same.
    s = session(robot=robot, body_tracking=True)
    s.wait(0.2)
    assert "supports the robot versions" in s.failures["main"] and not robot.events("power_on")

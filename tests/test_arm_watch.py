"""python/arm_watch.py: what the robot's answers mean for the limits of an arm and for the operator."""
import numpy as np
import pytest

import arm_model
from arm_limits import ArmLimits
from arm_watch import (LEFT_BEHIND_M, LEFT_BEHIND_S, PATH_S, STUCK_M, STUCK_S, TURNED_OVER_M, TURNED_OVER_S, WARNING_S,
                       ArmWatch)
from command_feedback import ArmReport, arm_report
from fake_robot import command_feedback

READY = np.deg2rad([0.0, -15.0, 0.0, -120.0, 0.0, 30.0, 0.0])
AT_LIMIT = np.deg2rad([0.0, -80.0, 0.0, -90.0, 0.0, 30.0, 0.0])
OUTSIDE = np.deg2rad([0.0, -95.0, 0.0, -90.0, 0.0, 30.0, 0.0])
PERIOD_S = 1 / 30
OFF = LEFT_BEHIND_M + 0.01


@pytest.fixture
def watch():
    return ArmWatch(ArmLimits(*arm_model.load("1.3"), "right"))


def lower_arm_1(watch):
    return np.rad2deg(watch.limits.lower[1])


def test_the_limits_open_at_a_start_and_close_with_the_posture_that_the_robot_plans_with(watch):
    """The measured joints of a soft arm say nothing about it, and nothing is known before the first answer."""
    watch.before_command(OUTSIDE, starts=True, now=0.0)
    opened = lower_arm_1(watch)
    assert opened < -95
    watch.before_command(READY, starts=False, now=PERIOD_S)
    assert lower_arm_1(watch) == opened
    watch.answered(ArmReport(READY, 100.0), 0.0, now=PERIOD_S)
    watch.before_command(OUTSIDE, starts=False, now=2 * PERIOD_S)
    assert lower_arm_1(watch) == pytest.approx(-80)


def test_an_answer_from_before_a_start_does_not_close_the_limits(watch):
    watch.answered(ArmReport(READY, 100.0), 0.0, now=0.0)
    watch.before_command(OUTSIDE, starts=True, now=PERIOD_S)
    watch.answered(None, 0.0, now=PERIOD_S)  # the first answer of a stream has no posture
    watch.before_command(OUTSIDE, starts=False, now=2 * PERIOD_S)
    assert lower_arm_1(watch) < -95


def test_the_warning_begins_above_2000_and_stays_long_enough_to_be_read(watch):
    watch.answered(ArmReport(READY, 2000.0), 0.0, now=1.0)
    assert not watch.near_singular(1.0)
    watch.answered(ArmReport(READY, 2001.0), 0.0, now=2.0)
    watch.answered(ArmReport(READY, 100.0), 0.0, now=2.1)
    assert watch.near_singular(2.0 + WARNING_S - 0.1) and not watch.near_singular(2.0 + WARNING_S + 0.1)


@pytest.mark.parametrize("posture, off, behind", [(AT_LIMIT, OFF, True), (AT_LIMIT, 0.0, False), (READY, OFF, False)])
def test_a_hand_stays_behind_when_its_arm_stands_at_a_limit(watch, posture, off, behind):
    for step in range(30):
        watch.answered(ArmReport(posture, 100.0), off, now=step * PERIOD_S)
        assert not watch.left_behind(step * PERIOD_S) or step * PERIOD_S > LEFT_BEHIND_S
    assert watch.left_behind(29 * PERIOD_S) == behind
    watch.answered(ArmReport(posture, 100.0), 0.0, now=30 * PERIOD_S)
    assert not watch.left_behind(30 * PERIOD_S)


def test_a_new_beginning_away_from_a_limit_that_the_plan_was_close_to_keeps_its_brake(watch):
    watch.before_command(READY, starts=True, now=0.0)
    assert not watch.keeps_brake, "a new stream knows of no plan"
    watch.answered(ArmReport(AT_LIMIT, 100.0), 0.0, now=0.0)
    watch.before_command(READY, starts=False, now=PERIOD_S)
    assert not watch.keeps_brake, "the plan leaves the limit by itself"
    watch.before_command(READY, starts=True, now=PERIOD_S)
    assert watch.keeps_brake
    watch.forget()
    watch.before_command(READY, starts=True, now=2 * PERIOD_S)
    assert not watch.keeps_brake, "a new stream has taken it away"


def test_a_plan_that_runs_into_a_limit_is_there_before_the_answer_says_it(watch):
    for angle in (-66.0, -72.0):
        watch.answered(ArmReport(np.where(np.arange(7) == 1, np.deg2rad(angle), READY), 100.0), 0.0, now=0.0)
    watch.before_command(READY, starts=True, now=PERIOD_S)
    assert watch.keeps_brake


@pytest.mark.parametrize("joint, angle, off, over", [
    (2, 140.0, TURNED_OVER_M, True), (2, -175.0, TURNED_OVER_M, True), (0, -175.0, TURNED_OVER_M, True),
    (0, 160.0, TURNED_OVER_M, True), (0, -175.0, TURNED_OVER_M - 0.01, False), (2, 120.0, 0.3, False),
    (0, -140.0, 0.3, False)])
def test_an_arm_has_turned_over_when_it_stays_so_and_does_not_reach_its_target(watch, joint, angle, off, over):
    posture = READY.copy()
    posture[joint] = np.deg2rad(angle)
    for now in np.arange(0.0, TURNED_OVER_S + 0.2, PERIOD_S):
        watch.answered(ArmReport(posture, 100.0), off, now)
        assert watch.turned_over(now) == (over and now > TURNED_OVER_S)
    watch.answered(ArmReport(READY, 100.0), off, now)
    assert not watch.turned_over(now)


def stuck_at(watch, hand, target, in_reach=True):
    """`hand` and `target`: time (s) -> x (m). Returns when the arm counted as stuck."""
    for now in np.arange(0.0, STUCK_S + 2.0, PERIOD_S):
        watch.follows(np.array([hand(now), 0.0, 0.0]), np.array([target(now), 0.0, 0.0]), lambda: in_reach, now)
        if watch.stuck(now):
            return now
    return None


@pytest.mark.parametrize("hand, target, in_reach, stuck", [
    (lambda t: 0.0, lambda t: STUCK_M + 0.01, True, True),
    (lambda t: 0.0, lambda t: STUCK_M - 0.01, True, False),
    (lambda t: 0.0, lambda t: STUCK_M + 0.01, False, False),  # too high, or behind the back
    (lambda t: 0.4 * (t - 0.8 * PATH_S), lambda t: 0.4 * t, True, False),  # late, on the way of its target
    (lambda t: 0.4 * (t - PATH_S) - STUCK_M - 0.02, lambda t: 0.4 * t, True, True)])
def test_an_arm_is_stuck_when_it_stays_away_from_where_it_could_be(watch, hand, target, in_reach, stuck):
    at = stuck_at(watch, hand, target, in_reach)
    assert (at is not None) == stuck and (at is None or STUCK_S < at < STUCK_S + 0.1)
    watch.before_command(READY, starts=True, now=10.0)
    assert not watch.stuck(10.0)


def test_the_report_of_an_arm_is_read_from_the_feedback():
    path = "component_based_command.body_command.body_component_based_command.left_arm_command" \
           ".cartesian_impedance_control_command"
    feedback = command_feedback(values={f"{path}.set_position": READY, f"{path}.manipulability": 1234.0})
    report = arm_report(feedback, "left")
    np.testing.assert_array_equal(report.planned, READY)
    assert report.manipulability == 1234.0
    assert arm_report(feedback, "right") is None and arm_report(command_feedback(), "left") is None

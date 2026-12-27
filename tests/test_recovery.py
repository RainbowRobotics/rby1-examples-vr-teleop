"""What recovery.py decides, as a table: every cause in every state. The way there is tested in test_body_control.py."""
import math

import pytest

import fake_robot  # noqa: F401 - adds the path of the program
from command_feedback import ALL_PARTS
from control_mode import ControlLoss
from recovery import (CONTROL_TAKEN, FAULT, GOES_ON_WITHIN_M, GOES_ON_WITHIN_TURN, RESTARTS_PER_MINUTE,
                      SINGULARITY_FAULT, WEAR_CHANGED, Recovery)
from settings import Settings

PART, TAKEN, MINOR = ControlLoss.PART, ControlLoss.TAKEN, ControlLoss.FAULT
STRETCH = "Stretch both arms straight forward, then press A"
NOTHING, TORSO, SOME = frozenset(), frozenset({"torso"}), frozenset({"torso", "right_arm", "mobility"})
CLOSE = {"right": (0.0, 0.0)}


def end_part_often(recovery):
    for second in range(RESTARTS_PER_MINUTE):
        recovery.answered(TORSO)
        assert recovery.control_lost(PART, False, second)


def change_wear(recovery):
    recovery.wear_changed = True


def nothing(recovery):
    pass


@pytest.mark.parametrize("before, ended, why, near_singular, reason", [
    # One or more parts: a new stream, unless it has happened too often.
    (nothing, TORSO, PART, False, None),
    (nothing, SOME, PART, True, None),
    (end_part_often, TORSO, PART, False, f"The robot stopped following: torso. {STRETCH}"),
    (end_part_often, SOME, PART, False, f"The robot stopped following: base, right_arm, torso. {STRETCH}"),
    # The robot does not end all of them by itself, whatever tells it.
    (nothing, ALL_PARTS, PART, False, CONTROL_TAKEN),
    (nothing, NOTHING, TAKEN, False, CONTROL_TAKEN),
    (nothing, TORSO, TAKEN, True, CONTROL_TAKEN),
    (end_part_often, NOTHING, TAKEN, False, CONTROL_TAKEN),
    # Nothing goes on after another way to wear the headset.
    (change_wear, NOTHING, PART, False, WEAR_CHANGED),
    (change_wear, TORSO, PART, False, WEAR_CHANGED),
    (change_wear, NOTHING, TAKEN, False, WEAR_CHANGED),
    # A fault says more than all of that.
    *((before, ended, MINOR, singular, SINGULARITY_FAULT if singular else FAULT)
      for before in (nothing, end_part_often, change_wear) for ended in (NOTHING, TORSO, ALL_PARTS)
      for singular in (False, True))])
def test_what_happens_after_the_robot_has_stopped_following(before, ended, why, near_singular, reason):
    recovery = Recovery()
    before(recovery)
    assert recovery.answered(ended) == (ended == NOTHING and not recovery.wear_changed)
    assert recovery.control_lost(why, near_singular, now=10.0) == (reason is None)
    assert (recovery.reason, recovery.stopped_itself) == (reason, reason is not None)
    assert recovery.fault_told == (why is MINOR)


def test_a_stop_is_forgotten_with_the_next_right_a():
    recovery = Recovery()
    end_part_often(recovery)
    recovery.wear_changed = True
    recovery.control_lost(MINOR, False, 5.0)
    recovery.begin()
    assert (recovery.reason, recovery.stopped_itself, recovery.fault_told, recovery.wear_changed) == (
        None, False, False, False)
    recovery.answered(TORSO)
    assert recovery.control_lost(PART, False, 6.0), "the restarts count from the start"


def test_a_part_may_end_again_a_minute_later():
    recovery = Recovery()
    end_part_often(recovery)
    recovery.answered(TORSO)
    assert recovery.control_lost(PART, False, 60.0)
    assert not recovery.control_lost(PART, False, 60.5), "only the oldest one no longer counts"


def test_a_refused_start_is_not_a_stop():
    recovery = Recovery()
    recovery.refuse("The arm length is not known")
    assert (recovery.reason, recovery.stopped_itself) == ("The arm length is not known", False)


def test_a_stream_that_the_program_replaces_keeps_everything_and_is_no_restart():
    recovery = Recovery()
    end_part_often(recovery)
    recovery.renew()
    far = {"right": (2.0, 3.0), "torso": (0.0, 0.0)}
    assert recovery.parts_that_go_on(far, 0.1) == {"right", "torso"}
    assert recovery.parts_that_go_on(far, 0.1) == set(), "the stream after that has another reason"
    recovery.answered(TORSO)
    assert recovery.control_lost(PART, False, 60.0), "only the restarts count"
    assert recovery.parts_that_go_on(far, 0.1) == {"torso"}
    recovery.renew()
    assert recovery.parts_that_go_on(far, Settings.mobile_control_hold_time + 0.01) == set()


@pytest.mark.parametrize("ended_by_robot, silent_s, off_target, goes_on", [
    (True, 0.1, {"right": (0.0, 0.0), "torso": (0.09, 0.0)}, {"right", "torso"}),
    (True, 0.1, {"right": (GOES_ON_WITHIN_M, 0.0), "left": (0.0, 0.0)}, {"left"}),
    (True, 0.1, {"right": (0.0, GOES_ON_WITHIN_TURN), "left": (0.0, 0.0)}, {"left"}),
    (True, 0.1, {}, set()),
    (True, Settings.mobile_control_hold_time + 0.01, CLOSE, set()),
    (True, math.inf, CLOSE, set()),
    (False, 0.1, CLOSE, set())])
def test_what_goes_on_in_a_new_stream(ended_by_robot, silent_s, off_target, goes_on):
    recovery = Recovery()
    if ended_by_robot:
        recovery.answered(TORSO)
        recovery.control_lost(PART, False, 1.0)
    assert recovery.parts_that_go_on(off_target, silent_s) == goes_on
    assert recovery.parts_that_go_on(CLOSE, 0.1) == set(), "the stream after that has another reason"

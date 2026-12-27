"""python/late_arm.py: where an arm that comes late stops when it no longer follows."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from body_command import motion_between
from fake_robot import translation
from late_arm import STOP_AHEAD_M, STOP_AHEAD_TURN, HandStop

PERIOD_S = 1 / 30


def follow(stop, places, seconds=0.5):
    """`places`: time (s) -> measured pose and target. Returns the last measured pose and the last target."""
    for now in np.arange(0.0, seconds, PERIOD_S):
        measured, target = places(now)
        stop.follows(measured, target, now)
    return measured, target


def turned(degrees, x=0.0):
    pose = translation(x, 0.0, 0.0)
    pose[:3, :3] = Rotation.from_euler("z", degrees, degrees=True).as_matrix()
    return pose


def test_a_hand_on_its_way_stops_a_little_ahead_of_where_it_is():
    stop = HandStop()
    measured, target = follow(stop, lambda now: (turned(20 * now, 0.5 * now), turned(60, 0.5 * now + 0.3)))
    shift, turn = motion_between(measured, stop.stop(measured))
    np.testing.assert_allclose(shift, [STOP_AHEAD_M, 0.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(turn, [0.0, 0.0, STOP_AHEAD_TURN], atol=1e-9)


def test_a_hand_that_only_turns_is_on_its_way_too():
    stop = HandStop()
    measured, target = follow(stop, lambda now: (turned(40 * now), turned(90)))
    assert np.linalg.norm(motion_between(measured, stop.stop(measured))[1]) == pytest.approx(STOP_AHEAD_TURN)


def test_a_hand_that_has_not_begun_to_move_does_not_go_to_a_target_that_has():
    stop = HandStop()
    measured, _ = follow(stop, lambda now: (turned(0.0), turned(0.0, 1.0 * now)))
    assert stop.stop(measured)[0, 3] == pytest.approx(STOP_AHEAD_M)


def test_a_loaded_arm_at_rest_keeps_the_target_that_carries_it():
    stop = HandStop()
    measured, target = follow(stop, lambda now: (translation(0.0, 0.0, -0.2), translation(0.0, 0.0, 0.0)))
    np.testing.assert_array_equal(stop.stop(measured), target)


def test_a_hand_is_told_to_stop_once():
    stop = HandStop()
    measured, _ = follow(stop, lambda now: (turned(0.0, now), turned(0.0, now + 0.3)))
    assert stop.stop(measured) is not None and stop.stop(measured) is None
    follow(stop, lambda now: (turned(0.0, now), turned(0.0, now + 0.3)))
    stop.forget()
    assert stop.stop(measured) is None

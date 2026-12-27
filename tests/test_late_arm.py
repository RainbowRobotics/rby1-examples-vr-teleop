"""python/late_arm.py: where an arm that comes late stops when it no longer follows, and when it stops at the torso."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from body_command import motion_between
from fake_robot import translation
from late_arm import (BRAKES_WITHIN_M, BRAKING_S, FREE_AGAIN_M, HOLDS_S, PAUSE_S, STOP_AHEAD_M, STOP_AHEAD_TURN, HandStop,
                      TorsoBarrier)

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


def stops_of(barrier, distances, start=0.0):
    return [round(distance, 4) for step, distance in enumerate(distances)
            if barrier.stops(distance, start + step * PERIOD_S)]


def test_an_arm_that_closes_in_on_the_torso_is_stopped_before_it_touches_it():
    stopped = stops_of(TorsoBarrier(), np.arange(0.10, 0.0, -0.004))
    assert stopped and BRAKES_WITHIN_M < stopped[0] < BRAKES_WITHIN_M + 0.12 * BRAKING_S


@pytest.mark.parametrize("distances", [np.arange(0.0, 0.10, 0.004), np.full(60, 0.01), np.arange(0.10, 0.043, -0.004),
                                       0.02 + 0.0004 * np.arange(60) % 2], ids=["away", "at rest", "far", "trembles"])
def test_an_arm_that_does_not_close_in_is_left_alone(distances):
    assert not stops_of(TorsoBarrier(), distances)


def test_an_arm_is_stopped_again_only_when_it_comes_closer_or_was_away():
    barrier = TorsoBarrier()
    there_and_back = [0.034, 0.028, 0.034]
    assert stops_of(barrier, there_and_back) == [0.028]
    assert not stops_of(barrier, there_and_back, start=1.0), "it would never get anywhere"
    assert stops_of(barrier, [0.028, 0.020], start=2.0) == [0.020]
    stops_of(barrier, [BRAKES_WITHIN_M + FREE_AGAIN_M + 0.001], start=3.0)
    assert stops_of(barrier, there_and_back, start=4.0) == [0.028]


def test_an_arm_that_has_got_away_a_little_is_not_let_closer_than_before():
    """A slow arm needs seconds to get out of the reach of the barrier, and can turn back to the torso on the way."""
    barrier = TorsoBarrier()
    assert stops_of(barrier, np.arange(0.020, 0.010, -0.002))
    away_and_back = [*np.arange(0.010, 0.028, 0.001), *np.arange(0.028, 0.0, -0.003)]
    assert stops_of(barrier, away_and_back, start=1.0)[0] > 0.015


def test_a_fast_arm_is_stopped_earlier():
    slow, fast = (stops_of(TorsoBarrier(), np.arange(0.12, 0.0, -speed * PERIOD_S))[0] for speed in (0.05, 0.5))
    assert slow < BRAKES_WITHIN_M + 0.05 * BRAKING_S and 0.05 < fast < BRAKES_WITHIN_M + 0.5 * BRAKING_S


def test_a_stopped_hand_stays_until_it_is_led_away_from_the_torso():
    held, away = translation(0.3, 0.2, 0.0), np.array([1.0, 0.0, 0.0])
    nearer, along, farther = (translation(0.3 + x, 0.2 + y, 0.0) for x, y in ((-0.05, 0.1), (0.005, 0.1), (0.015, -0.1)))
    barrier = TorsoBarrier()
    assert barrier.target(nearer, held, away) is nearer, "nothing has stopped it"
    assert stops_of(barrier, [0.034, 0.028])
    assert barrier.target(nearer, held, away) is held and barrier.target(along, held, away) is held
    assert barrier.target(farther, held, away) is farther and barrier.target(nearer, held, away) is nearer


@pytest.mark.parametrize("distance, after, holds", [
    (0.028, HOLDS_S - 0.1, True), (0.028, HOLDS_S + 0.1, False),
    (BRAKES_WITHIN_M + FREE_AGAIN_M - 0.001, 0.1, True), (BRAKES_WITHIN_M + FREE_AGAIN_M + 0.001, 0.1, False)])
def test_a_stopped_hand_is_free_after_a_moment_or_when_the_arm_is_away(distance, after, holds):
    barrier = TorsoBarrier()
    assert stops_of(barrier, [0.034, 0.028]) and barrier.holds
    stops_of(barrier, [distance], start=PERIOD_S + after)
    assert barrier.holds == holds


def test_the_arm_gets_a_moment_to_stop():
    barrier = TorsoBarrier()
    times = [step * PERIOD_S for step, distance in enumerate(np.arange(0.04, -0.06, -0.01))
             if barrier.stops(distance, step * PERIOD_S)]
    assert min(np.diff(times)) > PAUSE_S

"""torso_reference.py: errors of the torso's rest and of the operator's posture do not add up over many squeezes."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import fake_robot  # noqa: F401  puts python/ on the path
from body_session import GRIPS, NO_GRIPS, TORSO, BodySession, FollowingRobot
from torso_reference import APPROACH_TURN_SPEED, HIP_BELOW_CHEST_M, Approach, TorsoReference, split_yaw

MOUNT = Rotation.from_euler("zyx", [8, 35, 10], degrees=True)  # how a tracked frame may sit on the chest


def pose(position, rotation):
    result = np.eye(4)
    result[:3, 3], result[:3, :3] = position, rotation.as_matrix()
    return result


def chest(turn=0.0, bow=0.0, place=(0.0, 0.0), height=1.3):
    """An operator who faces `turn` and bows forward by `bow` (deg) about the pivot."""
    trunk = Rotation.from_euler("z", turn, degrees=True) * Rotation.from_euler("y", bow, degrees=True)
    pivot = np.array([*place, height - HIP_BELOW_CHEST_M])
    return pose(pivot + trunk.apply([0, 0, HIP_BELOW_CHEST_M]), trunk * MOUNT)


def torso(yaw=0.0, pitch=0.0, place=(0.0, 0.0), height=1.1):
    return pose([*place, height], Rotation.from_euler("z", yaw, degrees=True)
                * Rotation.from_euler("y", pitch, degrees=True))


def begin(reference, chest_pose, turn, torso_pose):
    return reference.begin(chest_pose, np.deg2rad(turn), torso_pose)


@pytest.mark.parametrize("turn, bow, yaw, pitch", [(0, 0, 0, 0), (20, 10, -15, 5), (-25, -5, 30, -10)])
def test_the_first_squeeze_moves_nothing(turn, bow, yaw, pitch):
    rest = torso(yaw, pitch, (0.05, -0.02))
    np.testing.assert_allclose(begin(TorsoReference(HIP_BELOW_CHEST_M), chest(turn, bow), turn, rest), rest, atol=1e-9)


@pytest.mark.parametrize("turn", [0, 25])
def test_an_upright_operator_gets_an_upright_torso_from_any_rest(turn):
    reference = TorsoReference(HIP_BELOW_CHEST_M)
    begin(reference, chest(turn), turn, torso())
    target = begin(reference, chest(turn, place=(2.0, 1.0)), turn, torso(yaw=10, pitch=-19, height=1.05))
    np.testing.assert_allclose(target[:3, :3], torso(yaw=10)[:3, :3], atol=1e-9)  # the yaw goes on
    assert target[2, 3] == pytest.approx(1.1)
    # It straightens up about its hip, and does not follow the walk.
    np.testing.assert_allclose(target[:2, 3], HIP_BELOW_CHEST_M * np.sin(np.deg2rad(19)) * np.array(
        [np.cos(np.deg2rad(10)), np.sin(np.deg2rad(10))]), atol=1e-9)


@pytest.mark.parametrize("turn", [0, 20, -30])
def test_a_squeeze_in_the_same_posture_moves_nothing(turn):
    """What followed before the pause and what begins after it are the same."""
    reference = TorsoReference(HIP_BELOW_CHEST_M)
    start, bowed = chest(turn), chest(turn, 15)
    home = begin(reference, start, turn, torso(yaw=10))
    followed = np.eye(4)
    followed[:3, :3] = bowed[:3, :3] @ start[:3, :3].T @ home[:3, :3]
    followed[:3, 3] = home[:3, 3] + bowed[:3, 3] - start[:3, 3]
    np.testing.assert_allclose(begin(reference, bowed, turn, followed), followed, atol=1e-9)


def test_forget_takes_a_new_reference():
    reference = TorsoReference(HIP_BELOW_CHEST_M)
    begin(reference, chest(), 0, torso())
    reference.forget()
    rest = torso(pitch=-10)
    np.testing.assert_allclose(begin(reference, chest(bow=20), 0, rest), rest, atol=1e-9)


def test_the_approach_starts_where_the_torso_is_and_is_slow():
    rest, target = torso(pitch=-10, height=1.05), torso()
    approach = Approach(rest, target, 5.0)
    np.testing.assert_allclose(approach.pose(target, 5.0), rest, atol=1e-9)
    times = np.arange(5.0, 7.0, 0.01)
    poses = [approach.pose(target, now) for now in times]
    turns = [Rotation.from_matrix(b[:3, :3] @ a[:3, :3].T).magnitude() / 0.01 for a, b in zip(poses, poses[1:])]
    assert max(turns) <= 1.5 * APPROACH_TURN_SPEED + 1e-6
    np.testing.assert_allclose(poses[-1], target, atol=1e-9)


# The whole program -----------------------------------------------------------------

@pytest.mark.parametrize("pause", ["x", "grips"])
@pytest.mark.parametrize("wear", ["head", "neck"])
def test_the_torso_does_not_drift(monkeypatch, wear, pause):
    """A soft torso that rests 1 deg behind, and an operator who bows a little while the torso does not follow."""
    class Sagging(FollowingRobot):
        def _measure(self):
            q = super()._measure()
            sagging = self.history[-1][TORSO] = self.history[-1][TORSO].copy()
            sagging[:3, :3] = Rotation.from_euler("y", -1, degrees=True).as_matrix() @ sagging[:3, :3]
            return q

    def bow(degrees):
        if wear == "neck":
            return {"bow_deg": degrees}
        return {"chest_pitch_deg": degrees, "chest_shift": (HIP_BELOW_CHEST_M * np.sin(np.deg2rad(degrees)), 0, 0)}

    def script(s):
        s.set(wear=wear, hang=(0.15, 0.0, 0.0))  # at the height above the hip that the program assumes
        yield from s.start()
        yield from s.hold(1.0, **GRIPS)
        s.mark("first")
        for _ in range(6):
            if pause == "x":
                yield from s.hold(0.2, left_x=True)
                yield from s.move(0.5, **bow(3.0))
                yield from s.hold(0.2, left_x=False)
            else:
                yield from s.hold(0.2, **NO_GRIPS)
                yield from s.move(0.5, **bow(3.0))
                yield from s.hold(0.4, **GRIPS)
            yield from s.move(0.5, **bow(0.0))
            yield 0.6
        s.mark("last")

    monkeypatch.setattr("body_session.FollowingRobot", Sagging)
    s = BodySession(monkeypatch, script)
    assert "torso" in s.sent[-1].following
    first, last = ([sent for sent in s.sent if sent.time <= s.marks[mark]][-1].pose("torso")
                   for mark in ("first", "last"))
    lean = split_yaw(Rotation.from_matrix(last[:3, :3] @ first[:3, :3].T))[0].magnitude()
    assert np.rad2deg(lean) < 0.5
    np.testing.assert_allclose(last[:3, 3], first[:3, 3], atol=0.02)

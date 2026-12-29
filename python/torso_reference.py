"""Ties the lean and the height of the robot's torso to those of the operator for as long as right A is not pressed again.

The core's clutch starts anew from the measured torso at every squeeze. The soft torso rests a little behind its target,
and the operator does not stand exactly as before, so both errors would stay in the target and add up.
"""
import math
from typing import Optional

import numpy as np
from scipy.spatial.transform import Rotation

# How far the hip, about which the operator bows, is below the tracked point. Assumed, not measured: an error of 10 cm
# shifts the torso by 1.7 cm for each 10 deg that the operator's lean has changed while the torso was at rest.
HIP_BELOW_CHEST_M, HIP_BELOW_NECK_HEADSET_M = 0.35, 0.45
# On the way to an operator who stands differently than when the torso came to rest. On average: it starts and ends
# gently and is 1.5 times as fast in between.
APPROACH_SPEED, APPROACH_TURN_SPEED = 0.05, math.radians(10)  # m/s, rad/s


def split_yaw(rotation: Rotation) -> tuple[Rotation, float]:
    """`rotation` = lean * yaw: the lean about a horizontal axis, and the angle about the vertical (rad)."""
    x, y, z, w = rotation.as_quat()
    yaw = 2 * math.atan2(z, w)
    return rotation * Rotation.from_euler("z", -yaw), yaw


class TorsoReference:
    """Poses are 4x4: `chest` is the tracked one, `torso` the target that the robot was sent last."""

    def __init__(self, hip_below_m: float):
        self._hip_below_m = hip_below_m
        self._facing_at_start: Optional[Rotation] = None  # the chest, as if the operator had faced forward

    def forget(self) -> None:
        self._facing_at_start = None

    def begin(self, chest: np.ndarray, operator_turn: float, torso: np.ndarray) -> np.ndarray:
        """Where the torso belongs while the chest is there. It begins to follow now.

        The first time that is where it is. Later the lean and the height are those that belong to the operator's, and
        the place and the yaw go on from the last target, because the operator may have walked or turned meanwhile.
        """
        turn = Rotation.from_euler("z", operator_turn)
        facing = turn.inv() * Rotation.from_matrix(chest[:3, :3])
        torso_lean, torso_yaw = split_yaw(Rotation.from_matrix(torso[:3, :3]))
        if self._facing_at_start is None:
            self._facing_at_start, self._chest_height = facing, chest[2, 3]
            # Seen from the operator, who may be turned a little.
            self._torso_lean, self._torso_height = turn.inv() * torso_lean * turn, torso[2, 3]
            return torso.copy()
        change, _ = split_yaw(facing * self._facing_at_start.inv())
        lean, _ = split_yaw(turn * change * self._torso_lean * turn.inv())
        pose = np.eye(4)
        pose[:3, :3] = (lean * Rotation.from_euler("z", torso_yaw)).as_matrix()
        pose[:2, 3] = torso[:2, 3] + self._bow_offset(lean) - self._bow_offset(torso_lean)
        pose[2, 3] = self._torso_height + chest[2, 3] - self._chest_height
        return pose

    def _bow_offset(self, lean: Rotation) -> np.ndarray:
        """How far a lean about the hip shifts the tracked point sideways, [x, y] (m)."""
        return self._hip_below_m * lean.apply([0.0, 0.0, 1.0])[:2]


class Approach:
    """Leads from where the torso rests to a target that moves with the operator, without a jump."""

    def __init__(self, start: np.ndarray, target: np.ndarray, now: float):
        self._shift = start[:3, 3] - target[:3, 3]
        self._turn = Rotation.from_matrix(start[:3, :3] @ target[:3, :3].T).as_rotvec()
        self._start_time = now
        self._duration = max(np.linalg.norm(self._shift) / APPROACH_SPEED,
                             np.linalg.norm(self._turn) / APPROACH_TURN_SPEED, 1e-6)

    def pose(self, target: np.ndarray, now: float) -> np.ndarray:
        done = min(1.0, max(0.0, now - self._start_time) / self._duration)
        left = 1.0 - done * done * (3.0 - 2.0 * done)
        pose = target.copy()
        pose[:3, :3] = Rotation.from_rotvec(left * self._turn).as_matrix() @ target[:3, :3]
        pose[:3, 3] += left * self._shift
        return pose

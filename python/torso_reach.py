"""Tells why the torso cannot take a pose. It changes no target: limits belong to body_command.TargetLimiter."""
from functools import cached_property
from typing import Optional

import numpy as np

LINKS = ("base", "link_torso_1", "link_torso_2", "link_torso_3", "link_torso_5")
JOINTS = tuple(f"torso_{i}" for i in range(6))
# The robot software from 0.11.0 on narrows torso_4 while torso_3 leans forward. The URDF does not know about it.
TORSO_4_UPPER = (-0.992927, 1.591474)  # slope and offset over torso_3 (rad)
TORSO_4_LOWER = (1.016411, -1.626717)
TOLERANCE = np.deg2rad(0.1)


def _roll(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


class TorsoReach:
    """Inverse kinematics in closed form, so that an answer never depends on a starting guess.

    The axes of torso_0 and torso_1 cross in one point, and so do those of torso_3, torso_4 and torso_5. torso_1
    and torso_2 are an ordinary leg between the two points, and its knee only bends one way.
    """

    def __init__(self, dyn_robot, joint_names: list, limits: dict):
        """`limits`: joint name -> (lower, upper) in rad."""
        self.dyn_robot = dyn_robot
        self.joint_names = joint_names
        self.limits = limits

    @cached_property
    def _geometry(self) -> tuple:
        """Height of the lowest axis, then the lengths of shank, thigh and upper body (m)."""
        state = self.dyn_robot.make_state(list(LINKS), self.joint_names)
        state.set_q(np.zeros(len(self.joint_names)))
        self.dyn_robot.compute_forward_kinematics(state)
        heights = [self.dyn_robot.compute_transformation(state, 0, link)[2, 3] for link in range(1, len(LINKS))]
        return heights[0], *np.diff(heights)

    def joint_positions(self, pose: np.ndarray) -> Optional[np.ndarray]:
        """torso_0 to torso_5 for link_torso_5 at `pose` in the base frame. None if the legs are too short."""
        height, shank, thigh, upper_body = self._geometry
        hip = pose[:3, 3] - upper_body * pose[:3, 2] - [0, 0, height]
        torso_0 = np.arctan2(-hip[1] * np.sign(hip[2]), abs(hip[2]))  # never upside down
        forward, _, up = _roll(-torso_0) @ hip
        distance = np.hypot(forward, up)
        if not abs(shank - thigh) <= distance <= shank + thigh:
            return None
        knee = np.arccos(np.clip((distance**2 - shank**2 - thigh**2) / (2 * shank * thigh), -1, 1))
        torso_2 = -knee
        torso_1 = np.arctan2(forward, up) + np.arctan2(thigh * np.sin(knee), shank + thigh * np.cos(knee))

        # What is left is a turn about y, then x, then z.
        rest = _roll(-torso_0) @ pose[:3, :3]
        lean = np.arctan2(rest[0, 2], rest[2, 2])
        torso_4 = np.arcsin(np.clip(-rest[1, 2], -1, 1))
        torso_5 = np.arctan2(rest[1, 0], rest[1, 1])
        torso_3 = (lean - torso_1 - torso_2 + np.pi) % (2 * np.pi) - np.pi
        return np.array([torso_0, torso_1, torso_2, torso_3, torso_4, torso_5])

    def problem(self, pose: np.ndarray) -> Optional[str]:
        """Which joints would have to pass their limits, or None if the torso can take this pose."""
        q = self.joint_positions(pose)
        if q is None:
            return "torso_1 and torso_2 cannot reach that far"
        limits = dict(self.limits)
        lower, upper = limits["torso_4"]
        limits["torso_4"] = (max(lower, TORSO_4_LOWER[0] * q[3] + TORSO_4_LOWER[1]),
                             min(upper, TORSO_4_UPPER[0] * q[3] + TORSO_4_UPPER[1]))
        problems = []
        for name, angle in zip(JOINTS, q):
            low, high = limits[name]
            if not low - TOLERANCE <= angle <= high + TOLERANCE:
                limit = low if angle < low else high
                problems.append(f"{name} would need {np.rad2deg(angle):.0f} deg, its limit is {np.rad2deg(limit):.0f}")
        return "; ".join(problems) or None

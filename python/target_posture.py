"""The joints that the robot will have once it has caught up with the targets that were sent last."""
import math

import numpy as np

from elbow_hint import ArmGeometry
from torso_reach import JOINTS as TORSO_JOINTS, TorsoReach

# A torso that is less far behind its target counts as arrived.
TORSO_ARRIVED_M, TORSO_ARRIVED_TURN = 0.01, math.radians(1)


class TargetPosture:
    """Closed-form inverse kinematics for the torso and both arms.

    An impedance-controlled arm is far behind its target. What is too close at the target is too late to see at the
    measured joints.
    """

    def __init__(self, dyn_robot, joint_names: list, torso_reach: TorsoReach, arm_limits: dict):
        """`arm_limits`: side -> ArmLimits, those of the command."""
        joint_names = list(joint_names)
        self.arms = {side: ArmGeometry(dyn_robot, joint_names, side, limits) for side, limits in arm_limits.items()}
        self.torso_reach = torso_reach
        self.torso_indices = [joint_names.index(name) for name in TORSO_JOINTS]

    def on_the_way(self, measured: np.ndarray, torso_measured: np.ndarray, torso_target: np.ndarray, hands: dict,
                   elbow_angles: dict) -> tuple:
        """The joints at the targets, and those with only the hands there, or None when the torso is not late.

        Which part arrives first depends on the robot software: the arms with 0.12, the torso with 0.10. A torso that
        arrives first has no posture of its own here: in the simulator the arms hardly ever came close after that one.
        `hands`: side -> (reference, pose of link_*_arm_6), as sent. Poses are 4x4, the torso's in the base frame.
        `elbow_angles`: side -> ElbowHint.expected_angle(). An arm without one keeps the angle that it has.
        """
        at_targets = self.joint_positions(measured, torso_measured, torso_target, hands, elbow_angles)
        if not is_apart(torso_measured, torso_target) or all(reference != "base" for reference, _ in hands.values()):
            return at_targets, None
        return at_targets, self._with_hands(np.array(measured, dtype=float), torso_measured, hands, elbow_angles)

    def joint_positions(self, measured: np.ndarray, torso_measured: np.ndarray, torso_target: np.ndarray,
                        hands: dict, elbow_angles: dict) -> np.ndarray:
        """The joints at the targets, see on_the_way().

        A part that cannot reach its target keeps its measured joints: nobody knows where the robot takes it instead.
        """
        joints, chest = np.array(measured, dtype=float), torso_measured
        if self.torso_reach.problem(torso_target) is None:
            joints[self.torso_indices], chest = self.torso_reach.joint_positions(torso_target), torso_target
        return self._with_hands(joints, chest, hands, elbow_angles)

    def turned_back(self, side: str, hand: np.ndarray, measured: np.ndarray, torso_measured: np.ndarray) -> np.ndarray:
        """The hand in the same place, turned only as far as its arm can turn it. All poses in the base frame."""
        arm, on_chest = self.arms[side], np.linalg.inv(torso_measured) @ hand
        now = measured[arm.indices]
        turned = arm.turned_back(on_chest, arm.swivel(now), now)
        return hand if turned is on_chest else torso_measured @ turned

    def reaches(self, side: str, hand: np.ndarray, torso_measured: np.ndarray) -> bool:
        """Whether the arm could bring its hand to this place. Both poses in the base frame."""
        return self.arms[side].reaches(np.linalg.inv(torso_measured) @ hand)

    def _with_hands(self, joints: np.ndarray, chest: np.ndarray, hands: dict, elbow_angles: dict) -> np.ndarray:
        for side, (reference, hand) in hands.items():
            arm = self.arms[side]
            now = joints[arm.indices]
            on_chest = np.linalg.inv(chest) @ hand if reference == "base" else hand
            there = arm.joints_within_limits(on_chest, elbow_angles.get(side, arm.swivel(now)), now)
            if there is not None:
                joints[arm.indices] = there
        return joints


def is_apart(torso_measured: np.ndarray, torso_target: np.ndarray) -> bool:
    shift = torso_target[:3, 3] - torso_measured[:3, 3]
    turn_cosine = (np.sum(torso_target[:3, :3] * torso_measured[:3, :3]) - 1) / 2
    return math.sqrt(shift @ shift) > TORSO_ARRIVED_M or turn_cosine < math.cos(TORSO_ARRIVED_TURN)

"""The joints that the robot will have once it has caught up with the targets that were sent last."""
import numpy as np

from elbow_hint import ArmGeometry
from torso_reach import JOINTS as TORSO_JOINTS, TorsoReach


class TargetPosture:
    """Closed-form inverse kinematics for the torso and both arms.

    An impedance-controlled arm is far behind its target. What is too close at the target is too late to see at the
    measured joints.
    """

    def __init__(self, dyn_robot, joint_names: list, torso_reach: TorsoReach):
        joint_names = list(joint_names)
        self.arms = {side: ArmGeometry(dyn_robot, joint_names, side) for side in ("right", "left")}
        self.torso_reach = torso_reach
        self.torso_indices = [joint_names.index(name) for name in TORSO_JOINTS]

    def joint_positions(self, measured: np.ndarray, torso_measured: np.ndarray, torso_target: np.ndarray,
                        hands: dict, elbow_angles: dict) -> np.ndarray:
        """`hands`: side -> (reference, pose of link_*_arm_6), as sent. Poses are 4x4, the torso's in the base frame.
        `elbow_angles`: side -> ElbowHint.expected_angle(). An arm without one keeps the angle that it has.

        A part that cannot reach its target keeps its measured joints: nobody knows where the robot takes it instead.
        """
        joints, chest = np.array(measured, dtype=float), torso_measured
        if self.torso_reach.problem(torso_target) is None:
            joints[self.torso_indices], chest = self.torso_reach.joint_positions(torso_target), torso_target
        for side, (reference, hand) in hands.items():
            arm = self.arms[side]
            now = joints[arm.indices]
            on_chest = np.linalg.inv(chest) @ hand if reference == "base" else hand
            there = arm.joints(on_chest, elbow_angles.get(side, arm.swivel(now)), now)
            if there is not None:
                joints[arm.indices] = there
        return joints

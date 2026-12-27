"""How far the arms may go with --body_tracking: the joint limits of every arm command.

Within its own limits an arm can take postures in which its hand cannot move in every direction. When the posture that
the robot plans with comes near such a one, the robot stops with a "Singularity" fault. The limits keep those postures
out: within them the number that the robot tests stays below 8000, and it stops at 10000 (computed for all models).

A limit in a command replaces the robot's own. A joint outside its limit ends the command of its arm without a message,
so a limit gives way at a start and closes behind the joint.
"""
import numpy as np

# With the upper arm turned up farther, the shoulder loses a direction. Up to here the elbow stays below the shoulder
# sideways. In front right_arm_0 can still lift it above.
ARM_1_LOWEST = -np.deg2rad(80)
ARM_3_RANGE = (-2.6, -0.5)
# Up to version 1.2 right_arm_4 and right_arm_6 turn about the same line at right_arm_5 = 0, on Model A and on Model M
# alike. The wrist of version 1.3 has no such posture. So the wrist decides here, and not the letter of the model.
ALIGNED_WRIST_ARM_3_RANGE = (-2.6, -np.deg2rad(45))
ALIGNED_WRIST_ARM_5_RANGE = (np.deg2rad(15), np.deg2rad(110))
# Where nobody shows the robot an elbow, a hand close to the body can turn the upper arm over: arm_0 and arm_2 go half a
# turn, the elbow stands above or behind the shoulder, and no motion of the hand brings it back. Within these limits it
# mostly comes back by itself. After a fast motion over or behind the shoulder it can still stay away: see ArmWatch.stuck.
# They are the best of nine that were compared with scripted operators, and the hands came as close to their targets as
# without them.
OWN_ELBOW_RANGES = {0: (-np.deg2rad(120), np.deg2rad(90)), 2: (-np.deg2rad(90), np.deg2rad(90))}
MIRRORED_JOINTS = (1, 2, 4, 6)  # the left arm turns the other way; arm_0 swings both upper arms backward

# Hand targets keep arm_3 this far from its limits (rad). A straighter arm would stand at the limit, and with an arm
# that is folded farther the elbow wanders while the hand keeps its place.
STRETCHED_MARGIN, FOLDED_MARGIN = 0.1, np.deg2rad(5)
START_MARGIN = 0.05  # rad, for the motion since the joints were measured
ON_THE_WAY_S = 0.01  # for the robot's last answer and the next command
AT_LIMIT = np.deg2rad(1)
# The robot holds a joint back that it plans with this close to a limit. When its plan leaves this margin in one step,
# as at a new beginning, it goes on holding it back until the next command stream: the joint hardly turns one way.
BRAKING_MARGIN = np.deg2rad(5)
BRAKING_TOLERANCE = np.deg2rad(1)  # for the motion since the joints were measured


class ArmLimits:
    """The joint limits of one arm that hold now.

    The command, the elbow hint and the predicted posture share one object. Otherwise one of them could count on a
    posture that another one excludes.
    """

    def __init__(self, dyn_robot, joint_names: list, side: str):
        joint_names = list(joint_names)
        self._side = side
        self.names = [f"{side}_arm_{i}" for i in range(7)]
        indices = [joint_names.index(name) for name in self.names]
        state = dyn_robot.make_state([f"link_{side}_arm_0", f"link_{side}_arm_6"], joint_names)

        def at_arm_3(angle: float) -> float:
            """Moves only that joint. Returns the distance between shoulder and wrist, which it alone decides (m)."""
            joints = np.zeros(len(joint_names))
            joints[indices[3]] = angle
            state.set_q(joints)
            dyn_robot.compute_forward_kinematics(state)
            return float(np.linalg.norm(dyn_robot.compute_transformation(state, 0, 1)[:3, 3]))

        at_arm_3(0.0)
        dyn_robot.compute_diff_forward_kinematics(state)
        axes = np.asarray(dyn_robot.compute_space_jacobian(state, 0, 1))[:3, indices]
        self.wrist_can_align = bool(abs(axes[:, 4] @ axes[:, 6]) > 0.99)

        self._model_lower, self._model_upper, self.speed = (np.array(limit(state), dtype=float)[indices] for limit in (
            dyn_robot.get_limit_q_lower, dyn_robot.get_limit_q_upper, dyn_robot.get_limit_qdot_upper))
        self._ranges = {1: (ARM_1_LOWEST, np.inf), 3: ARM_3_RANGE}
        if self.wrist_can_align:
            self._ranges.update({3: ALIGNED_WRIST_ARM_3_RANGE, 5: ALIGNED_WRIST_ARM_5_RANGE})
        self.guide_elbow(shown=True)
        # The shortest and the longest distance between shoulder and wrist for a hand target (m).
        self.folded_reach = at_arm_3(self._lowest[3] + FOLDED_MARGIN)
        self.stretched_reach = at_arm_3(self._highest[3] - STRETCHED_MARGIN)

    def guide_elbow(self, shown: bool) -> None:
        """Call at right A. `shown`: the commands name an elbow. Otherwise the robot chooses it, within narrower limits."""
        ranges = self._ranges if shown else {**self._ranges, **OWN_ELBOW_RANGES}
        self.joints = sorted(ranges)  # those with a limit in the command
        # Where the arm may be for good, and what holds now.
        self._lowest, self._highest = self._model_lower.copy(), self._model_upper.copy()
        for joint, (lower, upper) in ranges.items():
            if self._side == "left" and joint in MIRRORED_JOINTS:
                lower, upper = -upper, -lower
            self._lowest[joint] = max(lower, self._lowest[joint])
            self._highest[joint] = min(upper, self._highest[joint])
        self.lower, self.upper = self._lowest.copy(), self._highest.copy()

    def start(self, joints: np.ndarray) -> None:
        """The robot begins again from these measured joints. One that is outside gets a limit just beyond it."""
        self.lower = np.maximum(self._model_lower, np.minimum(self._lowest, joints - START_MARGIN))
        self.upper = np.minimum(self._model_upper, np.maximum(self._highest, joints + START_MARGIN))

    def close_behind(self, planned: np.ndarray, age_s: float) -> None:
        """Takes back what start() has given, as far as the joints that the robot plans with have come back.

        `planned` is `age_s` old. By the time the next command arrives a joint can be this much farther out again, and
        a limit in front of it would end the command.
        """
        room = self.speed * (age_s + ON_THE_WAY_S)
        self.lower = np.maximum(self.lower, np.minimum(self._lowest, planned - room))
        self.upper = np.minimum(self.upper, np.maximum(self._highest, planned + room))

    def keeps_brake(self, planned: np.ndarray, measured: np.ndarray) -> bool:
        """Whether a new beginning from `measured` would leave a joint held back by the limit that `planned` is close to."""
        def nearest(joints: np.ndarray) -> np.ndarray:
            return np.array([joints - self.lower, self.upper - joints])

        return bool(np.any((nearest(planned) < BRAKING_MARGIN)
                           & (nearest(measured) > BRAKING_MARGIN - BRAKING_TOLERANCE)))

    def within(self, joints: np.ndarray) -> np.ndarray:
        return np.clip(joints, self.lower, self.upper)

    def for_command(self) -> list:
        """(name, lower, upper) of each limited joint, for add_joint_limit()."""
        return [(self.names[joint], float(self.lower[joint]), float(self.upper[joint])) for joint in self.joints]

    def is_straight(self, measured: np.ndarray) -> bool:
        """Straighter than for_command() lets the arm be for good. Such an arm is at a singular posture, or has to pass
        one on its way back: at 13 deg from straight, because its elbow is not on the line from shoulder to wrist.
        """
        return bool(measured[3] > self._highest[3])

    def is_reached(self, planned: np.ndarray) -> bool:
        """Whether a limited joint stands at the end of its range."""
        beyond = np.maximum(self._lowest + AT_LIMIT - planned, planned - self._highest + AT_LIMIT)
        return bool(beyond[self.joints].max() > 0)

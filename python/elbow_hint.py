"""Arm posture from the operator's elbow: where the elbow is while the hand stays where it has to be.

An arm has seven joints and a hand pose uses six, so one number is left: the angle by which the elbow has turned about
the line from the shoulder to the wrist. Only this angle is taken from the operator. It is zero when the elbow points
away from the chest, sideways. Measured from "down" it would jump when the hand hangs below the shoulder.
"""
import math

import numpy as np

from arm_limits import ArmLimits
from body_command import POSTURE, SelfDistance, arm_side, cross

SWIVEL_SPEED = np.deg2rad(60)  # rad/s
RETREAT_SPEED = np.deg2rad(20)  # rad/s, when the arm is close to another part of the robot
# A retreat has to pay: turning the elbow by RETREAT_PROBE must take the arm this much farther from what it is close to.
RETREAT_PROBE, RETREAT_GAIN_M = np.deg2rad(2), 0.001
RETREAT_FADE_SPEED = np.deg2rad(5)  # rad/s, how fast the operator gets the range behind it back
# Between two arms this far apart the hint gives way to the fixed posture. Two hands on one thing need no elbows apart,
# and with the wrist of version 1.3 an elbow that is held can turn the front of one hand into the other.
ARMS_FOLLOWED, ARMS_FADED = 0.20, 0.10  # m
ARMS_LOOKAHEAD_S = 0.5  # the elbow is slower than the hands, so it starts early when the arms close in
ARMS_FADE_BACK_S = 2.0  # slow, or the arms would swing: the fixed posture itself takes them apart
SMOOTHING_S = 0.1  # tracked elbows are noisy
LIMIT_MARGIN = np.deg2rad(5)  # the robot itself starts to push the joints back here
# A hand stops turning this far before a wrist joint ends: late enough for the hint to see the need for another elbow.
WRIST_MARGIN = np.deg2rad(2)
# The distance of the operator's elbow from the line shoulder-wrist. A straight arm has no elbow direction.
ELBOW_OFFSET_HELD, ELBOW_OFFSET_FOLLOWED = 0.05, 0.10  # m
SIDEWAYS_CONE = np.deg2rad(20)  # an arm along the zero direction has no angle either
WRIST_FADE = np.deg2rad(15)  # around the wrist posture in which arm_4 and arm_6 turn about the same line
# arm_4 or arm_6 this far from the fixed posture. A wrist that is wound up farther could only come back through
# arm_5 = 0, where no arm may go. Seen in the MuJoCo simulator at 140 deg on version 1.2.
WOUND_FOLLOWED, WOUND_FADED = np.deg2rad(70), np.deg2rad(90)
# How fast the joints have to be to follow the hand, as a part of what they can do.
LOAD_MOVING, LOAD_FOLLOWED, LOAD_FADED = 0.1, 0.3, 0.6
FADE_BACK_S = 0.5
SHORT_GAP_S = 0.2
REACHED_M = 0.02
CLIP_HALVINGS = 5  # the angle stops within 1/32 of one step of the limit
ROUNDING = 1e-6  # rad


IDENTITY = np.eye(3)


def wrapped(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def unit(vector: np.ndarray) -> np.ndarray:
    return vector / math.sqrt(vector @ vector)


def swivel_axes(axis: np.ndarray, outward: np.ndarray) -> tuple:
    """The directions of 0 and 90 degrees around a unit axis."""
    zero = unit(outward - axis * (axis @ outward))
    return zero, cross(axis, zero)


def swivel_angle(shoulder: np.ndarray, elbow: np.ndarray, wrist: np.ndarray, outward: np.ndarray) -> float:
    """Right-handed about shoulder -> wrist, so lifting the elbow decreases it on the right and increases it on the left.

    The operator and the robot use this same formula, so neither arm needs a sign of its own.
    """
    zero, quarter = swivel_axes(unit(wrist - shoulder), outward)
    return math.atan2((elbow - shoulder) @ quarter, (elbow - shoulder) @ zero)


def is_sideways(reach: np.ndarray, outward: np.ndarray) -> bool:
    """`outward` has the length 1."""
    return abs(reach @ outward) > math.cos(SIDEWAYS_CONE) * math.sqrt(reach @ reach)


class JointAxis:
    """Rotation about a fixed direction."""

    def __init__(self, direction: np.ndarray):
        x, y, z = self.direction = direction
        self.skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        self.skew_squared = self.skew @ self.skew

    def rotation(self, angle: float) -> np.ndarray:
        return IDENTITY + math.sin(angle) * self.skew + (1 - math.cos(angle)) * self.skew_squared

    def angle_between(self, start: np.ndarray, end: np.ndarray) -> float | None:
        """The turn that takes one vector to the other, or None when they lie on the axis."""
        sine, cosine = (self.skew @ start) @ end, start @ end - (self.direction @ start) * (self.direction @ end)
        return math.atan2(sine, cosine) if math.hypot(sine, cosine) > 1e-9 else None

    def angle_of(self, rotation: np.ndarray) -> float:
        """The angle of a rotation that is about this axis."""
        sine = self.direction @ (rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0],
                                 rotation[1, 0] - rotation[0, 1])
        return math.atan2(sine, rotation[0, 0] + rotation[1, 1] + rotation[2, 2] - 1)


class ThreeJoints:
    """Three consecutive joints whose axes meet in one point: the shoulder or the wrist."""

    def __init__(self, axes: list):
        self.first, self.second, self.third = first, second, third = axes
        # first . rotation . third depends on the second joint alone: constant + a cos + b sin.
        self.constant = (first.direction @ second.direction) * (second.direction @ third.direction)
        a = first.direction @ third.direction - self.constant
        b = first.direction @ (second.skew @ third.direction)
        self.size, self.middle = math.hypot(a, b), math.atan2(b, a)

    def alignment(self, angle: float) -> float:
        """first . rotation . third when the second joint has this angle."""
        return self.constant + self.size * math.cos(angle - self.middle)

    def rotation(self, angles: np.ndarray) -> np.ndarray:
        return self.first.rotation(angles[0]) @ self.second.rotation(angles[1]) @ self.third.rotation(angles[2])

    def angles(self, rotation: np.ndarray, near: np.ndarray) -> np.ndarray:
        """The joints that make this rotation: of the two solutions, the one closer to `near`."""
        turned = rotation @ self.third.direction
        spread = math.acos(min(1.0, max(-1.0, (self.first.direction @ turned - self.constant) / self.size)))
        solutions = []
        for q1 in (self.middle + spread, self.middle - spread):
            second = self.second.rotation(q1)
            q0 = self.first.angle_between(second @ self.third.direction, turned)
            if q0 is None:  # the first and the third axis are parallel: only their sum matters
                q0 = near[0]
            q2 = self.third.angle_of((self.first.rotation(q0) @ second).T @ rotation)
            solutions.append(near + wrapped(np.array([q0, q1, q2]) - near))
        return min(solutions, key=lambda q: np.abs(q - near).max())


class ArmGeometry:
    """An RB-Y1 arm in the frame of link_torso_5: the axes meet in the shoulder and in the wrist, the elbow is between."""

    def __init__(self, dyn_robot, joint_names: list, side: str, limits: ArmLimits):
        joint_names, self.limits = list(joint_names), limits
        self.indices = [joint_names.index(f"{side}_arm_{i}") for i in range(7)]
        state = dyn_robot.make_state(["link_torso_5"] + [f"link_{side}_arm_{i}" for i in range(7)], joint_names)
        state.set_q(np.zeros(len(joint_names)))
        dyn_robot.compute_forward_kinematics(state)
        dyn_robot.compute_diff_forward_kinematics(state)
        self.shoulder, elbow, wrist = (dyn_robot.compute_transformation(state, 0, link)[:3, 3] for link in (1, 4, 7))
        self.upper_arm, self.forearm = elbow - self.shoulder, wrist - elbow
        jacobian = np.asarray(dyn_robot.compute_space_jacobian(state, 0, 7))
        self.axes = [JointAxis(unit(jacobian[:3, index])) for index in self.indices]
        self.shoulder_joints, self.wrist_joints = ThreeJoints(self.axes[:3]), ThreeJoints(self.axes[4:])
        self.outward = np.array([0.0, math.copysign(1.0, self.shoulder[1]), 0.0])
        self.fixed_posture = POSTURE[side]  # what the robot gets without a hint
        self.speed = limits.speed

    @property
    def lower(self) -> np.ndarray:
        return self.limits.lower

    @property
    def upper(self) -> np.ndarray:
        return self.limits.upper

    @property
    def hand_carries_link_5(self) -> bool:
        """With such a wrist arm_6 turns link 5 about its own long axis: only the hand decides where that link is."""
        return self.limits.wrist_can_align

    def elbow_and_wrist(self, joints: np.ndarray) -> tuple:
        rotation = self.shoulder_joints.rotation(joints[:3])
        elbow = self.shoulder + rotation @ self.upper_arm
        return elbow, elbow + rotation @ self.axes[3].rotation(joints[3]) @ self.forearm

    def swivel(self, joints: np.ndarray) -> float:
        return swivel_angle(self.shoulder, *self.elbow_and_wrist(joints), self.outward)

    def is_sideways(self, hand: np.ndarray) -> bool:
        return is_sideways(hand[:3, 3] - self.shoulder, self.outward)

    def arm_3_for(self, distance: float) -> float | None:
        """The elbow joint sets the distance between shoulder and wrist. It bends to the negative side."""
        bend = self.axes[3]
        constant = (self.upper_arm @ bend.direction) * (bend.direction @ self.forearm)
        a = self.upper_arm @ self.forearm - constant
        b = self.upper_arm @ (bend.skew @ self.forearm)
        squares = self.upper_arm @ self.upper_arm + self.forearm @ self.forearm
        cosine = ((distance * distance - squares) / 2 - constant) / math.hypot(a, b)
        return wrapped(math.atan2(b, a) - math.acos(cosine)) if -1 < cosine < 1 else None

    def joints(self, hand: np.ndarray, swivel: float, near: np.ndarray) -> np.ndarray | None:
        """The seven joints that put link_*_arm_6 on this pose with this elbow angle, or None out of reach."""
        triangle = self._triangle(hand)
        if triangle is None:
            return None
        arm_3, rotation_3, at_rest, (axis, zero, quarter) = triangle
        elbow = math.cos(swivel) * zero + math.sin(swivel) * quarter
        shoulder_turn = np.column_stack((axis, elbow, cross(axis, elbow))) @ at_rest.T
        wrist_turn = (shoulder_turn @ rotation_3).T @ hand[:3, :3]
        return np.concatenate((self.shoulder_joints.angles(shoulder_turn, near[:3]), [arm_3],
                               self.wrist_joints.angles(wrist_turn, near[4:])))

    def _triangle(self, hand: np.ndarray) -> tuple | None:
        """Shoulder, elbow and wrist for a hand: arm_3, its rotation, the triangle's directions at zero angles as columns
        (to the wrist, to the elbow, across), and in the wanted place the direction to the wrist with its swivel_axes().
        """
        reach = hand[:3, 3] - self.shoulder
        distance = math.sqrt(reach @ reach)
        arm_3 = self.arm_3_for(distance)
        if arm_3 is None:
            return None
        rotation_3 = self.axes[3].rotation(arm_3)
        rest_axis = (self.upper_arm + rotation_3 @ self.forearm) / distance
        rest_elbow = unit(self.upper_arm - rest_axis * (rest_axis @ self.upper_arm))
        axis = reach / distance
        return (arm_3, rotation_3, np.column_stack((rest_axis, rest_elbow, cross(rest_axis, rest_elbow))),
                (axis, *swivel_axes(axis, self.outward)))

    def joints_within_limits(self, hand: np.ndarray, swivel: float, near: np.ndarray) -> np.ndarray | None:
        """joints(), but with the elbow turned as little as it takes to keep every joint within its limits.

        So does the robot, for which the hand goes before the elbow. Where no elbow angle does it, a joint ends at its
        limit and the hand is not on its pose.
        """
        joints = self.joints(hand, swivel, near)
        if joints is None:
            return None
        beyond = self._beyond_limits(joints)
        if beyond > ROUNDING:
            for angle in sorted(self._swivels_at_limits(hand), key=lambda angle: abs(wrapped(angle - swivel))):
                turned = self.joints(hand, angle, near)
                if self._beyond_limits(turned) < beyond:
                    joints, beyond = turned, self._beyond_limits(turned)
                    if beyond <= ROUNDING:
                        break
        return np.minimum(np.maximum(joints, self.lower), self.upper)

    def reaches(self, hand: np.ndarray) -> bool:
        """Whether the arm could bring the hand to this place, whatever posture it has now."""
        joints = self.joints_within_limits(hand, self.swivel(self.fixed_posture), self.fixed_posture)
        return joints is not None and np.linalg.norm(self.elbow_and_wrist(joints)[1] - hand[:3, 3]) < REACHED_M

    def _beyond_limits(self, joints: np.ndarray) -> float:
        """The elbow angle does not change arm_3."""
        beyond = np.maximum(self.lower - joints, joints - self.upper)
        beyond[3] = 0.0
        return max(0.0, beyond.max())

    def _swivels_at_limits(self, hand: np.ndarray) -> list:
        """The elbow angles at which a joint is at a limit. arm_4, and arm_0 and arm_2 with a hint for the elbow, can turn
        half a turn both ways.

        Each limit is a certain angle between a direction that stays and one that turns with the elbow. Its cosine is
        a sine wave over the elbow angle.
        """
        _, rotation_3, at_rest, (axis, zero, quarter) = self._triangle(hand)
        hand_axis = hand[:3, :3] @ self.axes[6].direction
        upper_arm_axis, forearm_axis = self.axes[2].direction, rotation_3 @ self.axes[4].direction
        directions = [(self.axes[0].direction, upper_arm_axis, self.shoulder_joints.alignment(limit))
                      for limit in (self.lower[1], self.upper[1])]
        directions += [(hand_axis, forearm_axis, self.wrist_joints.alignment(limit))
                       for limit in (self.lower[5], self.upper[5])]
        # The axis of arm_5 is square to that of arm_4. Seen from the hand it depends on arm_6 alone.
        directions += [(hand[:3, :3] @ self.axes[6].rotation(-limit) @ self.axes[5].direction, forearm_axis, 0.0)
                       for limit in (self.lower[6], self.upper[6])]
        # The axis of arm_1 is square to those of arm_0 and arm_2, and each of these decides alone where it is: seen from
        # the chest, and seen from the upper arm.
        first, second, third = self.axes[:3]
        if 0 in self.limits.joints:
            directions += [(first.rotation(limit) @ second.direction, upper_arm_axis, 0.0)
                           for limit in (self.lower[0], self.upper[0])]
        if 2 in self.limits.joints:
            directions += [(first.direction, third.rotation(-limit) @ second.direction, 0.0)
                           for limit in (self.lower[2], self.upper[2])]
        angles = []
        for staying, turning, wanted in directions:
            along, to_elbow, across = turning @ at_rest
            on_zero, on_quarter = staying @ zero, staying @ quarter
            cosine, sine = to_elbow * on_zero + across * on_quarter, to_elbow * on_quarter - across * on_zero
            size, middle = math.hypot(cosine, sine), math.atan2(sine, cosine)
            share = (wanted - along * (staying @ axis)) / max(size, 1e-9)
            if abs(share) <= 1:
                angles += [middle + math.acos(share), middle - math.acos(share)]
        return angles

    def turned_back(self, hand: np.ndarray, swivel: float, near: np.ndarray) -> np.ndarray:
        """The hand in the same place, turned only as far as arm_4 to arm_6 can turn it with this elbow angle.

        The axes of these joints meet in the wrist, so the place does not depend on them. A robot that is asked for more
        keeps the rotation and gives up the place: up to 40 cm in the simulator, with the 50 degrees of arm_5 of
        version 1.3. `near` are the joints that the arm has. Where they are beyond the margin they may stay.
        """
        joints = self.joints(hand, swivel, near)
        if joints is None:
            return hand
        wrist = np.minimum(np.maximum(joints[4:], np.minimum(self.lower + WRIST_MARGIN, near)[4:]),
                           np.maximum(self.upper - WRIST_MARGIN, near)[4:])
        if np.array_equal(wrist, joints[4:]):
            return hand
        turned = np.array(hand)
        turned[:3, :3] = hand[:3, :3] @ self.wrist_joints.rotation(joints[4:]).T @ self.wrist_joints.rotation(wrist)
        return turned

    def turn_to(self, hand: np.ndarray, joints: np.ndarray) -> float:
        """The angle by which the hand still has to turn from these joints to this pose."""
        rotation = np.eye(3)
        for axis, angle in zip(self.axes, joints):
            rotation = rotation @ axis.rotation(angle)
        return math.acos(min(1.0, max(-1.0, (np.sum(rotation * hand[:3, :3]) - 1) / 2)))

    def limit_violation(self, joints: np.ndarray) -> float:
        """How far a joint is inside the margin of its limits. The elbow angle does not change arm_3."""
        beyond = np.maximum(self.lower + LIMIT_MARGIN - joints, joints - self.upper + LIMIT_MARGIN)
        beyond[3] = 0.0
        return max(0.0, beyond.max())

    def wrist_freedom(self, joints: np.ndarray) -> float:
        """0 when arm_4 and arm_6 are in line and spin at any elbow motion, 1 far from it.

        That is at arm_5 = 0 for the wrists of version 1.0 to 1.2, and out of range for 1.3.
        """
        alignment = abs(self.axes[4].direction @ self.axes[5].rotation(joints[5]) @ self.axes[6].direction)
        return min(1.0, math.acos(min(1.0, alignment)) / WRIST_FADE)


class ElbowHint:
    """Turns the operator's elbow into a posture target of one robot arm.

    It goes on from the angle that was sent last, not from the measured one: a sagging arm would pull its own target
    along. The measured joints count only at the start and while the hint is faded out.
    """

    def __init__(self, dyn_robot, joint_names: list, side: str, limits: ArmLimits):
        self.arm = ArmGeometry(dyn_robot, joint_names, side, limits)
        self.side, self.distances = side, SelfDistance(dyn_robot, list(joint_names))
        self.reset()

    def reset(self) -> None:
        """Right A: the next squeeze pairs the operator's elbow with the robot's again."""
        self.angle = None  # as sent, after every limit
        self.joints = None  # as sent
        self.followed = None  # exactly for the hand and the angle, before fading and the limits of speed
        self.fading = 0.0  # 1: only the fixed posture is left
        self.arms_fading = 0.0  # the same because of the other arm
        self.arm_gap, self.closing_speed = math.inf, 0.0
        self.offset = None  # robot angle - operator angle
        self.elbow_direction = None
        # How far the angle may be from outwards, and how far it has to be: a retreat closes one side for a while.
        self.inner_limit, self.outer_limit = math.pi, 0.0
        self.waits_for_squeeze = False
        self.missing_s = 0.0

    def hold(self) -> None:
        """The body is lost: the elbow stays until this arm's grip has been open."""
        self.waits_for_squeeze = True

    def update(self, shoulder, elbow, wrist, chest_outward, hand_target: np.ndarray, torso_pose: np.ndarray,
               joint_positions: np.ndarray, engaged: bool, near_collision: bool, nearest: list, dt: float
               ) -> np.ndarray | None:
        """Seven joint targets for the nullspace of this hand target, or None to keep the fixed posture.

        The four body vectors are in robot axes. `chest_outward` points from the chest to this arm's side. None or
        a non-finite value means that the body is lost. `near_collision` is about this arm, `nearest` are the pairs of
        SelfDistance.
        The poses are base -> link_*_arm_6 and base -> link_torso_5.
        """
        dt = max(dt, 1e-3)  # speeds are divided by it
        body = self.visible_body((shoulder, elbow, wrist, chest_outward), engaged, dt)
        hand = np.linalg.inv(torso_pose) @ hand_target
        measured = np.asarray(joint_positions, dtype=float)[self.arm.indices]
        if self.joints is None:
            if not engaged or body is None or not self.begin(hand, measured):
                return None
        self.watch_other_arm(nearest, may_fade=body is not None, dt=dt)
        if self.arm.is_sideways(hand):
            self.keep_direction(hand)
            wanted, speed = self.angle, 0.0
        else:
            if near_collision and self.arms_fading < 1:
                wanted, speed = self.retreat(hand, joint_positions) if body else (self.angle, 0.0)
            else:
                wanted, speed = self.wanted_angle(body, dt)
        self.move_towards(wanted, speed, hand, measured, dt)
        # A hand that the arm cannot take has no joints within the limits. The robot must not be asked to pass them.
        return np.clip(self.joints, self.arm.lower, self.arm.upper)

    def expected_angle(self, joint_positions: np.ndarray) -> float:
        """The elbow angle of a robot that has caught up: the one sent last, as far as the hint has not faded."""
        measured = self.arm.swivel(np.asarray(joint_positions, dtype=float)[self.arm.indices])
        if self.joints is None:
            return measured
        return wrapped(measured + (1 - max(self.fading, self.arms_fading)) * wrapped(self.angle - measured))

    def visible_body(self, body: tuple, engaged: bool, dt: float) -> tuple | None:
        """The body if the elbow may follow it now."""
        visible = all(vector is not None and np.all(np.isfinite(vector)) for vector in body)
        self.missing_s = 0.0 if visible else self.missing_s + dt
        if self.missing_s > SHORT_GAP_S:
            self.hold()
        if not engaged:
            self.waits_for_squeeze = False
        if not (visible and engaged) or self.waits_for_squeeze:
            return None
        return tuple(np.asarray(vector, dtype=float) for vector in body)

    def begin(self, hand: np.ndarray, measured: np.ndarray) -> bool:
        """Starts from the angle that the arm has."""
        angle = self.arm.swivel(measured)
        joints = self.arm.joints(hand, angle, measured)
        if joints is None:
            return False
        self.angle, self.joints, self.followed = angle, joints, joints
        return True

    def keep_direction(self, hand: np.ndarray) -> None:
        """Where the robot arm points sideways the angle has no zero: the same angle would be another direction."""
        if self.elbow_direction is not None:
            zero, quarter = swivel_axes(unit(hand[:3, 3] - self.arm.shoulder), self.arm.outward)
            self.angle = math.atan2(self.elbow_direction @ quarter, self.elbow_direction @ zero)

    def watch_other_arm(self, nearest: list, may_fade: bool, dt: float) -> None:
        """Sets how much of the hint has to go because the arms are close or will be soon.

        A distance between the hands would not do: how far apart the arms are depends on how the hands are turned, and
        a hand can come to the other forearm. No elbow moves without a grip and a body.
        """
        gap = min((pair.distance for pair in nearest if {"right", "left"} == set(map(arm_side, pair.links))
                   and not (self.arm.hand_carries_link_5 and all(link.endswith("_arm_5") for link in pair.links))),
                  default=math.inf)
        if math.isfinite(gap) and math.isfinite(self.arm_gap):
            closing_speed = max(0.0, (self.arm_gap - gap) / dt)
            self.closing_speed += (closing_speed - self.closing_speed) * (1 - math.exp(-dt / SMOOTHING_S))
        else:
            self.closing_speed = 0.0
        self.arm_gap = gap
        if not may_fade:
            return
        expected_gap = gap - self.closing_speed * ARMS_LOOKAHEAD_S
        wanted = min(1.0, max(0.0, (ARMS_FOLLOWED - expected_gap) / (ARMS_FOLLOWED - ARMS_FADED)))
        way = max(1e-6, np.abs(self.arm.fixed_posture - self.followed).max())
        step = SWIVEL_SPEED * dt / way  # no joint target turns faster for it than the elbow may
        self.arms_fading += min(step, max(-min(step, dt / ARMS_FADE_BACK_S), wanted - self.arms_fading))

    def retreat(self, hand: np.ndarray, joint_positions: np.ndarray) -> tuple:
        """The angle to go to, and the speed for it, when this arm is close to something.

        Outwards leads away from the torso. With the wrist of version 1.3 it leads one hand into the other, so the
        distance decides. Where the hand itself is close no elbow helps, and it stays.
        """
        def distance(angle: float) -> float:
            joints = self.arm.joints(hand, angle, self.followed)
            if joints is None:
                return -math.inf
            positions = np.array(joint_positions, dtype=float)
            positions[self.arm.indices] = joints
            return self.distances.of_arm(self.side, positions)

        size, side, enough = abs(self.angle), math.copysign(1.0, self.angle), distance(self.angle) + RETREAT_GAIN_M
        outwards = distance(side * (size - RETREAT_PROBE)) if size > RETREAT_PROBE else -math.inf
        inwards = distance(side * (size + RETREAT_PROBE)) if size < math.pi - RETREAT_PROBE else -math.inf
        if max(outwards, inwards) <= enough:
            return self.angle, 0.0
        if outwards >= inwards:
            self.inner_limit, self.outer_limit = size, min(size, self.outer_limit)
            return 0.0, RETREAT_SPEED
        self.inner_limit, self.outer_limit = max(size, self.inner_limit), size
        return side * math.pi, RETREAT_SPEED

    def wanted_angle(self, body: tuple | None, dt: float) -> tuple:
        """The operator's angle in the range that is open, and the speed for it."""
        # The range comes back slowly, or the elbow would swing between the operator's angle and the retreat.
        self.inner_limit = min(math.pi, self.inner_limit + RETREAT_FADE_SPEED * dt)
        self.outer_limit = max(0.0, self.outer_limit - RETREAT_FADE_SPEED * dt)
        operator_angle, confidence = self.operator_elbow(body) if body else (0.0, 0.0)
        if self.offset is None and confidence == 1.0:
            self.offset = wrapped(self.angle - operator_angle)
        if self.offset is None or not confidence:
            return self.angle, 0.0
        wanted = wrapped(operator_angle + self.offset)
        size = min(self.inner_limit, max(self.outer_limit, abs(wanted)))
        if self.outer_limit and wanted * self.angle < 0:  # the way there leads through the closed range
            return math.copysign(self.outer_limit, self.angle), SWIVEL_SPEED * confidence
        return math.copysign(size, wanted), SWIVEL_SPEED * confidence

    @staticmethod
    def operator_elbow(body: tuple) -> tuple:
        """The operator's elbow angle, and from 0 to 1 how well the posture defines it."""
        shoulder, elbow, wrist, outward = body
        reach, outward_length = wrist - shoulder, math.sqrt(outward @ outward)
        distance = math.sqrt(reach @ reach)
        if distance < ELBOW_OFFSET_HELD or outward_length < 1e-6:
            return 0.0, 0.0
        axis, outward = reach / distance, outward / outward_length
        if is_sideways(axis, outward):
            return 0.0, 0.0
        offset = elbow - shoulder - axis * (axis @ (elbow - shoulder))
        confidence = ((math.sqrt(offset @ offset) - ELBOW_OFFSET_HELD) / (ELBOW_OFFSET_FOLLOWED - ELBOW_OFFSET_HELD))
        return swivel_angle(shoulder, elbow, wrist, outward), min(1.0, max(0.0, confidence))

    def move_towards(self, wanted: float, speed: float, hand: np.ndarray, measured: np.ndarray, dt: float) -> None:
        held = self.arm.joints(hand, self.angle, measured if self.fading else self.followed)
        if held is None:  # out of reach: keep the last target
            return
        self.fading = max(self.fading - dt / FADE_BACK_S, self.fade_for(held, hand, measured, dt))
        if self.fading:  # the robot picks the angle now, so go on from where it takes the arm
            self.angle = wrapped(self.angle + self.fading * wrapped(self.arm.swivel(measured) - self.angle))
            held = self.arm.joints(hand, self.angle, measured)
        longest_step = speed * (1 - self.fading) * self.arm.wrist_freedom(held) * dt
        way = wanted - self.angle
        if self.inner_limit == math.pi:  # otherwise the short way could lead across 180 degrees, which is closed
            way = wrapped(way)
        step = way * (1 - math.exp(-dt / SMOOTHING_S))
        self.angle, self.followed = self.within_limits(min(longest_step, max(-longest_step, step)), held, hand, dt)
        self.elbow_direction = self.arm.elbow_and_wrist(self.followed)[0] - self.arm.shoulder
        # The arms may be apart again soon, so for them only the target gives way and the angle stays.
        target = self.followed + max(self.fading, self.arms_fading) * (self.arm.fixed_posture - self.followed)
        most = self.arm.speed * dt
        self.joints = self.joints + np.minimum(most, np.maximum(-most, target - self.joints))

    def fade_for(self, held: np.ndarray, hand: np.ndarray, measured: np.ndarray, dt: float) -> float:
        """How much of the hint has to go, from 0 to 1, for the hand to move on with the elbow at the same angle.

        When a hand turns arm_5 through 0, a held elbow needs half a turn of arm_4 and arm_6, which are too slow for it.
        Another hand pose needs joints beyond their limits as long as the elbow is held. Both times the hand would be
        pushed off its target. With the fixed posture the elbow gives way and the hand stays exact.
        """
        load = np.max(np.abs(wrapped(held - self.followed)) / (self.arm.speed * dt))
        for_speed = (load - LOAD_FOLLOWED) / (LOAD_FADED - LOAD_FOLLOWED)
        for_wrist = (1 - self.arm.wrist_freedom(held)) * min(1.0, load / LOAD_MOVING)  # a hand at rest keeps its elbow
        # A late robot is still in that posture when its target has left it. There it does not turn the hand and pushes
        # the arm into the torso instead, as seen in the simulator.
        for_late_wrist = 1 - self.arm.wrist_freedom(measured)
        if for_late_wrist:
            for_late_wrist *= min(1.0, self.arm.turn_to(hand, measured) / WRIST_FADE - 1)
        wound = np.abs(held - self.arm.fixed_posture)[[4, 6]].max() if self.arm.limits.wrist_can_align else 0.0
        for_winding = (wound - WOUND_FOLLOWED) / (WOUND_FADED - WOUND_FOLLOWED)
        for_limits = self.arm.limit_violation(held) / LIMIT_MARGIN - 1  # from the limit itself to as far beyond it
        return min(1.0, max(0.0, for_speed, for_wrist, for_late_wrist, for_winding, for_limits))

    def within_limits(self, step: float, held: np.ndarray, hand: np.ndarray, dt: float) -> tuple:
        """As much of the step as keeps every joint out of its margin and below its speed: the angle and its joints."""
        def after(part):
            return self.arm.joints(hand, self.angle + part, held) if part else held

        joints = after(step)
        fastest = np.max(np.abs(joints - held) / (self.arm.speed * dt)) if step else 0.0
        if fastest > 1:
            step /= fastest
            joints = after(step)
        if not self.arm.limit_violation(joints):
            return wrapped(self.angle + step), joints
        if self.arm.limit_violation(held):
            return self.back_from_limit(step, held, after, dt)
        return self.up_to_limit(0.0, step, after)

    def back_from_limit(self, step: float, held: np.ndarray, after, dt: float) -> tuple:
        """The hand has taken a joint into its margin: turn the elbow whichever way brings the joint out."""
        largest = SWIVEL_SPEED * self.arm.wrist_freedom(held) * dt
        part = min((0.0, step, -largest, largest), key=lambda part: self.arm.limit_violation(after(part)))
        return self.up_to_limit(part, 0.0, after)

    def up_to_limit(self, good: float, bad: float, after) -> tuple:
        """The step closest to `bad` that still keeps the joints as they are at `good`: out of their margins."""
        if not self.arm.limit_violation(after(good)):
            for _ in range(CLIP_HALVINGS):
                middle = (good + bad) / 2
                good, bad = (good, middle) if self.arm.limit_violation(after(middle)) else (middle, bad)
        return wrapped(self.angle + good), after(good)

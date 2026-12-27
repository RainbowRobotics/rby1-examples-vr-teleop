"""The last step of body teleoperation: keeps the targets safe and turns them into a robot command."""
from dataclasses import dataclass
from typing import Callable, Iterator, Optional

import numpy as np
from scipy.spatial.transform import Rotation as R

from grip_control import within_reach
from settings import TORSO_2_LOWER_LIMIT, Settings
from torso_reach import JOINTS as TORSO_JOINTS, TorsoReach

CONTROL_HOLD_S = 1.0

# Range of link_torso_5 in the base frame (m). Forward it ends where the center of mass, with outstretched arms and
# 3 kg in each hand, is about 10 cm behind the front wheels. The support behind and beside a Model A is not known
# yet, so that one stays near its ready pose, which has x 0.10.
TORSO_X_RANGE = {"m": Settings.torso_x_range, "a": (0.05, 0.15)}
TORSO_Y_RANGE = {"m": Settings.torso_y_range, "a": (-0.05, 0.05)}
TORSO_Z_RANGE = (0.80, 1.20)
# Forward end while the base moves: braking the base at BASE_LINEAR_ACCELERATION also pushes the robot forward.
TORSO_X_MAX_BASE_MOVING = {"m": 0.15, "a": 0.10}
TORSO_ROLL_RANGE = (-np.deg2rad(15), np.deg2rad(15))
TORSO_PITCH_MIN = -np.deg2rad(20)
TORSO_YAW_RANGE = (-np.deg2rad(45), np.deg2rad(45))

TORSO_SPEED, TORSO_ACCELERATION = 0.3, 2.0  # m/s, m/s^2
TORSO_TURN_SPEED, TORSO_TURN_ACCELERATION = np.deg2rad(45), 5.0  # rad/s, rad/s^2
HEAD_SPEED, HEAD_ACCELERATION = np.deg2rad(90), 10.0  # rad/s, rad/s^2
# The robot refuses a head target beyond a limit, and with it the first command of a stream.
HEAD_LIMIT_MARGIN = np.deg2rad(1)
HAND_SPEED, HAND_TURN_SPEED = 1.0, 3.0  # m/s, rad/s, as in the core once its ramp after a squeeze is over
BASE_LINEAR_ACCELERATION, BASE_TURN_ACCELERATION = 1.0, 1.0  # m/s^2, rad/s^2

NEAR_COLLISION_M = 0.05
NEAREST_PAIRS = 30  # arms at the torso make many pairs, and the two arms must not be missing behind them
BRAKING_CHECK_M = 0.20  # pairs farther apart are out of reach even at full speed
# A hand slows down before its arm is near the torso. How far the robot is behind its targets does not matter here,
# because the distances are taken at the targets too.
HAND_BRAKING, HAND_REACTION_S = 5.0, 0.1  # m/s^2, s
STOPPED_WITHIN_M = 0.01  # farther away the hand only gets slower, which the operator need not be told
CONTACT_PASSES = 3  # near pairs are handled one by one, and the second may undo a part of the first
# A hand target that is too near already, because the chest or the elbow has come to it, goes back: the farther, the
# faster, up to the speed at which the torso may follow it.
RETURN_RATE, RETURN_SPEED = 5.0, 0.3  # 1/s, m/s

# A limit in a command replaces the robot's own. Those of the arms are in arm_limits.py.
TORSO_LIMITS = {"torso_1": (-0.523598776, 1.6), "torso_2": (TORSO_2_LOWER_LIMIT, -0.2)}

# The robot's solver ignores the weak elbow target at the default cost_weight, so that one is higher with it.
ELBOW_GAINS = (0.05, 0.3, 1e-2)  # k_p, k_d, cost_weight
POSTURE_GAINS = (0.2, 0.3, 1e-3)
POSTURE_WEIGHT = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5]) * 2
POSTURE = {"right": np.deg2rad([0.0, -15.0, 0.0, -120.0, 0.0, 40.0, 0.0]),
           "left": np.deg2rad([0.0, 15.0, 0.0, -120.0, 0.0, 40.0, 0.0])}


@dataclass
class BodyTargets:
    """What the robot is asked to do in one command. Poses are 4x4, angles in rad."""

    torso: np.ndarray  # link_torso_5 in the base frame
    right_hand: np.ndarray  # link_right_arm_6 in the frame of right_reference
    left_hand: np.ndarray
    right_reference: str = "base"  # or "link_torso_5"
    left_reference: str = "base"
    head: Optional[np.ndarray] = None  # head_0 and head_1
    base_velocity: tuple = (0.0, 0.0, 0.0)  # vx, vy (m/s), wz (rad/s)
    right_elbow: Optional[np.ndarray] = None  # all seven arm joints, or None for the fixed posture
    left_elbow: Optional[np.ndarray] = None
    reset_reference: frozenset = frozenset()  # of "torso", "right", "left"


def torso_and_head_limits(dyn_robot, joint_names: list) -> dict:
    """Joint name -> (lower, upper): the model's limits, narrowed by TORSO_LIMITS."""
    state = dyn_robot.make_state(["base"], joint_names)
    limits = {}
    for name, lower, upper in zip(joint_names, dyn_robot.get_limit_q_lower(state), dyn_robot.get_limit_q_upper(state)):
        if name.startswith(("torso", "head")):
            wanted_lower, wanted_upper = TORSO_LIMITS.get(name, (-np.inf, np.inf))
            limits[name] = (max(wanted_lower, float(lower)), min(wanted_upper, float(upper)))
    return limits


def lean_and_yaw(rotation: np.ndarray) -> np.ndarray:
    """Splits a rotation into a yaw and a lean [roll, pitch] of the yawed body.

    Unlike with Euler angles, a bow of 90 deg is nothing special: roll and yaw do not jump there. The Euler pitch
    is never larger than the pitch of the lean, so a limit of the one holds for the other.
    """
    x, y, z, w = R.from_matrix(rotation).as_quat()
    yaw = 2 * np.arctan2(z, w)
    lean = (R.from_euler("z", -yaw) * R.from_quat([x, y, z, w])).as_rotvec()
    return np.array([lean[0], lean[1], yaw])


def pose_from(coordinates: np.ndarray) -> np.ndarray:
    """Pose with position coordinates[:3] and lean_and_yaw coordinates[3:]."""
    roll, pitch, yaw = coordinates[3:]
    pose = np.eye(4)
    pose[:3, :3] = (R.from_euler("z", yaw) * R.from_rotvec([roll, pitch, 0])).as_matrix()
    pose[:3, 3] = coordinates[:3]
    return pose


class SmoothFollower:
    """Follows a goal within a range, a speed and an acceleration, and comes to rest at the end of the range.

    Speed and acceleration hold for all axes together. Each axis can always brake with its own share of the
    acceleration, therefore no goal, no other axis and no late tick can push it over the end of the range.
    """

    LONGEST_STEP_S = 0.1  # after a pause the target goes on from where it was, it does not catch up

    def __init__(self, lower, upper, speed: float, acceleration: float):
        self.lower, self.upper = np.array(lower, dtype=float), np.array(upper, dtype=float)
        self.speed = speed
        self.axis_acceleration = acceleration / np.sqrt(len(self.lower))
        self.reset(np.clip(np.zeros(len(self.lower)), self.lower, self.upper))

    def reset(self, value) -> None:
        self.value = np.array(value, dtype=float)
        self.velocity = np.zeros_like(self.value)
        # A start outside the range must not make the target jump back into it: the range reaches that far
        # until the target has moved inside.
        self.reached_lower, self.reached_upper = np.minimum(self.lower, value), np.maximum(self.upper, value)

    def limit(self, goal: Optional[np.ndarray], upper=np.inf) -> np.ndarray:
        """The goal inside the range. None, or a goal with a NaN, is the point where braking now would end."""
        if goal is None or not np.all(np.isfinite(goal)):
            goal = self.value + self.velocity * np.abs(self.velocity) / (2 * self.axis_acceleration)
        return np.clip(goal, self.reached_lower, np.minimum(self.reached_upper, upper))

    def step(self, goal: np.ndarray, dt: float) -> np.ndarray:
        """`goal` comes from limit()."""
        dt = min(dt, self.LONGEST_STEP_S)
        if dt <= 0:
            return self.value.copy()
        distance = goal - self.value
        change = self.axis_acceleration * dt
        # The speed from which braking, after one more step, ends at the goal.
        wanted = np.sign(distance) * (np.sqrt(change**2 + 2 * self.axis_acceleration * np.abs(distance)) - change)
        wanted = self._within_speed(wanted)
        self.velocity = self._within_speed(self.velocity + np.clip(wanted - self.velocity, -change, change))
        self.value = self.value + self.velocity * dt
        self.reached_lower = np.minimum(self.lower, np.maximum(self.reached_lower, self.value))
        self.reached_upper = np.maximum(self.upper, np.minimum(self.reached_upper, self.value))
        return self.value.copy()

    def _within_speed(self, velocity: np.ndarray) -> np.ndarray:
        return velocity * min(1.0, self.speed / max(np.linalg.norm(velocity), 1e-9))


@dataclass(frozen=True)
class NearPair:
    """Two parts of the robot that may touch, with their closest points in the base frame."""

    links: tuple
    points: tuple
    distance: float


@dataclass(frozen=True)
class Contact:
    """What limits the next step of a hand target: it may come closer by `allowed` (m), or has to go back if negative.

    A small step comes closer by -away @ shift - turning @ turn.
    """

    away: np.ndarray  # unit vector to the side of the hand
    turning: np.ndarray  # m per rad of the turn
    allowed: float
    stops: bool = False  # the operator should know about it


def arm_side(link: str) -> Optional[str]:
    return next((side for side in ("right", "left") if link.startswith(f"link_{side}_arm")), None)


def at_torso(side: str, pairs: list) -> Iterator[tuple]:
    """The pairs of this arm with the torso, each with the number of the arm's link, its point there and the direction
    that leads it away. The points keep their sides when the bodies overlap, so it leads out of the torso then too.

    An upper arm stays with its shoulder, whatever the hand does, so arm_0 to arm_2 are left out.
    """
    for pair in pairs:
        if {arm_side(link) for link in pair.links} != {side, None}:
            continue
        arm_first = arm_side(pair.links[0]) is not None
        link = int(pair.links[0 if arm_first else 1][-1])
        if link >= 3:
            point, torso_point = pair.points if arm_first else pair.points[::-1]
            yield pair, link, point, (point - torso_point) / max(np.linalg.norm(point - torso_point), 1e-9)


class SelfDistance:
    """The distances between the parts of the robot that may touch: arms and torso, and one arm and the other.

    The SDK compares only these, so neighbouring links, which are always close, are never in its answer.
    """

    def __init__(self, dyn_robot, joint_names: list):
        self.dyn_robot = dyn_robot
        self.dyn_state = dyn_robot.make_state(["base"], joint_names)

    def nearest(self, joint_positions: np.ndarray) -> list:
        self.dyn_state.set_q(np.asarray(joint_positions, dtype=float))
        self.dyn_robot.compute_forward_kinematics(self.dyn_state)
        return [NearPair((pair.link1, pair.link2), (np.array(pair.position1), np.array(pair.position2)), pair.distance)
                for pair in self.dyn_robot.detect_collisions_or_nearest_links(self.dyn_state, NEAREST_PAIRS)]

    def of_arm(self, side: str, joint_positions: np.ndarray) -> float:
        """How far an arm is from everything else (m), and infinity if it is not among the nearest pairs."""
        return min((pair.distance for pair in self.nearest(joint_positions) if side in map(arm_side, pair.links)),
                   default=np.inf)


def pose_towards(pose: np.ndarray, target: np.ndarray, distance: float, angle: float) -> np.ndarray:
    """The hand pose on the way to `target` that is at most this far away and turned by at most this angle."""
    shift, turn = motion_between(pose, target)
    step = np.eye(4)
    step[:3, 3] = pose[:3, 3] + shift * min(1.0, distance / max(np.linalg.norm(shift), 1e-9))
    turn *= min(1.0, angle / max(np.linalg.norm(turn), 1e-9))
    step[:3, :3] = R.from_rotvec(turn).as_matrix() @ pose[:3, :3]
    return step


def step_towards(pose: np.ndarray, target: np.ndarray, dt: float) -> np.ndarray:
    """The next hand pose on the way to `target` within the speed limits."""
    return pose_towards(pose, target, HAND_SPEED * dt, HAND_TURN_SPEED * dt)


def closing_speed_allowed(distance: float) -> float:
    """The speed from which a hand, noticed HAND_REACTION_S late, still stops NEAR_COLLISION_M away."""
    room = max(0.0, distance - NEAR_COLLISION_M)
    return HAND_BRAKING * (np.sqrt(HAND_REACTION_S**2 + 2 * room / HAND_BRAKING) - HAND_REACTION_S)


def return_speed(distance: float) -> float:
    """How fast a hand target goes back that is nearer than NEAR_COLLISION_M."""
    return min(RETURN_SPEED, RETURN_RATE * max(0.0, NEAR_COLLISION_M - distance))


def cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """np.cross() takes ten times as long for one pair of vectors."""
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def motion_between(start: np.ndarray, end: np.ndarray) -> tuple:
    """The shift and the turn (rotation vector) from one pose to another, both in the frame of the poses."""
    return end[:3, 3] - start[:3, 3], R.from_matrix(end[:3, :3] @ start[:3, :3].T).as_rotvec()


class TargetLimiter:
    """The limits that hold whatever the operator does. Nothing here follows the operator by itself."""

    def __init__(self, dyn_robot, joint_names: list, model: str, torso_max_pitch: float, folded_reach: float):
        """`model` is "a" or "m", `torso_max_pitch` the lean of link_torso_5 in rad, not its change, `folded_reach` the
        distance between shoulder and wrist of an arm that is bent as far as it goes (m).
        """
        self.distances = SelfDistance(dyn_robot, joint_names)
        limits = torso_and_head_limits(dyn_robot, joint_names)
        self.reach = TorsoReach(dyn_robot, joint_names, {name: limits[name] for name in TORSO_JOINTS})
        self.folded_reach = folded_reach

        ranges = np.array([TORSO_X_RANGE[model], TORSO_Y_RANGE[model], TORSO_Z_RANGE])
        self.torso_position = SmoothFollower(ranges[:, 0], ranges[:, 1], TORSO_SPEED, TORSO_ACCELERATION)
        self.upper_base_moving = np.array([TORSO_X_MAX_BASE_MOVING[model], np.inf, np.inf])
        ranges = np.array([TORSO_ROLL_RANGE, (TORSO_PITCH_MIN, torso_max_pitch), TORSO_YAW_RANGE])
        self.torso_lean = SmoothFollower(ranges[:, 0], ranges[:, 1], TORSO_TURN_SPEED, TORSO_TURN_ACCELERATION)
        self.asked_yaw = 0.0
        self.torso_goal = np.eye(4)  # the last target inside the ranges, before speed and contacts
        self.torso_stopped = False  # by a near arm
        self.hands = {}  # side -> (last target in the base frame, the same in the frame of link_torso_5)
        self.stopped_hands = set()  # sides whose hand is kept from its target by the torso

        ranges = np.array([limits["head_0"], limits["head_1"]])
        self.head = SmoothFollower(ranges[:, 0] + HEAD_LIMIT_MARGIN, ranges[:, 1] - HEAD_LIMIT_MARGIN,
                                   HEAD_SPEED, HEAD_ACCELERATION)
        self.nearest: list = []  # pairs at the measured joints
        self.nearest_at_targets: list = []  # and at those that the robot is on its way to
        self.nearest_to_late_torso: list = []  # with the hands at their targets and the torso where it is

    def reset(self, torso_pose_measured: np.ndarray, head_measured: Optional[np.ndarray] = None) -> None:
        """Targets start from where the robot is, at rest."""
        self.torso_position.reset(torso_pose_measured[:3, 3])
        self.torso_lean.reset(lean_and_yaw(torso_pose_measured[:3, :3]))
        self.asked_yaw = self.torso_lean.value[2]
        self.torso_goal, self.torso_stopped = np.array(torso_pose_measured), False
        self.hands.clear()
        self.stopped_hands.clear()
        if head_measured is not None:
            # The robot refuses a head target beyond its limits, so here the start does not widen the range.
            self.head.reset(np.clip(head_measured, self.head.lower, self.head.upper))
        self.nearest, self.nearest_at_targets, self.nearest_to_late_torso = [], [], []

    def limit_torso_pose(self, target: Optional[np.ndarray], dt: float, base_moving: bool = False,
                         hands_on_chest: frozenset = frozenset(), hands_following: frozenset = frozenset()
                         ) -> np.ndarray:
        """The next pose of link_torso_5 in the base frame on the way to `target`. None brings the torso to rest.

        Height and lean are limited separately and never traded for each other: which of them should win where the
        torso cannot have both is not decided yet. Until then the robot keeps the lean and gives up the height,
        and unreachable() reports it. That decision belongs in this method and nowhere else.

        `hands_on_chest` names the hands ("right", "left") that are held relative to link_torso_5, `hands_following`
        those that follow the operator. An operator who turns or bows takes the hands along, so such a hand does not
        stop the torso's rotation: it would go on alone, into the chest. follow_hand() keeps it away instead.

        While the base moves, drawing back goes before the contact: falling over is worse than pushing an arm aside.
        """
        position = lean = None
        if target is not None and np.all(np.isfinite(target)):
            position, lean = target[:3, 3], lean_and_yaw(target[:3, :3])
            # An operator who turns past 180 deg must not send the torso from one end of its yaw to the other.
            lean[2] = self.asked_yaw + (lean[2] - self.asked_yaw + np.pi) % (2 * np.pi) - np.pi
            self.asked_yaw = lean[2]
        upper = self.upper_base_moving if base_moving else np.inf
        position, lean = self.torso_position.limit(position, upper), self.torso_lean.limit(lean)
        self.torso_goal = pose_from(np.r_[position, lean])
        shift_stopped = self._contact_ahead(hands_on_chest)(np.r_[position - self.torso_position.value, np.zeros(3)])
        turn_stopped = self._contact_ahead(hands_on_chest | hands_following)(
            np.r_[np.zeros(3), lean - self.torso_lean.value])
        if shift_stopped:
            position = self.torso_position.limit(None, upper)
        if turn_stopped:
            lean = self.torso_lean.limit(None)
        self.torso_stopped = shift_stopped or turn_stopped
        return pose_from(np.r_[self.torso_position.step(position, dt), self.torso_lean.step(lean, dt)])

    def limit_hand(self, target: np.ndarray, shoulder: np.ndarray, reach: float) -> np.ndarray:
        """The hand target within `reach` of the shoulder. Both are in the frame of the target."""
        return within_reach(target, shoulder, reach)

    def start_hand(self, side: str, hand: np.ndarray, torso_pose: np.ndarray) -> None:
        """A measured hand begins to follow, seen from the torso target that was sent last. Both in the base frame."""
        self.hands[side] = hand, np.linalg.inv(torso_pose) @ hand

    def carried_hand(self, side: str, torso_pose: np.ndarray) -> np.ndarray:
        """The last target of the hand, moved along with the chest."""
        return torso_pose @ self.hands[side][1]

    def follow_hand(self, side: str, target: np.ndarray, torso_pose: np.ndarray, shoulder: np.ndarray, reach: float,
                    dt: float, turned_back: Callable[[np.ndarray], np.ndarray] = lambda hand: hand) -> np.ndarray:
        """The next hand target on the way to `target`: within the speed limits, the reach and away from the torso and
        from the shoulder.

        `torso_pose` is the torso target that was sent last. Seen from the measured torso, a hand at rest would move on
        for as long as the torso is still catching up.
        Where the arm is near the torso, the hand goes along with the chest and may only move away from it. It is not
        kept from the other arm, because two hands have to be able to work on one thing.
        `turned_back` gives a hand pose the rotation that the arm can make in this place.
        """
        dt = min(dt, SmoothFollower.LONGEST_STEP_S)
        last = self.hands[side][0]
        moved = step_towards(last, self.limit_hand(target, shoulder, reach), dt)
        moved = step_towards(last, turned_back(moved), dt)
        hand = self._kept_away(side, last, self.carried_hand(side, torso_pose), moved, shoulder, dt)
        hand = self.limit_hand(hand, shoulder, reach)
        self.hands[side] = hand, np.linalg.inv(torso_pose) @ hand
        return hand

    def _kept_away(self, side: str, last: np.ndarray, carried: np.ndarray, hand: np.ndarray, shoulder: np.ndarray,
                   dt: float) -> np.ndarray:
        """`hand` without what brings its arm too close to the torso, compared with `carried`, the last target fixed to
        the chest, or what bends the arm farther than it can.
        """
        self.stopped_hands.discard(side)
        shift, turn = motion_between(carried, hand)
        contacts = self._contacts(side, last, carried, shoulder, dt)
        for _ in range(CONTACT_PASSES):
            kept = True
            for contact in contacts:
                by_turn, room = -contact.turning @ turn, max(0.0, contact.allowed)
                if by_turn > room + 1e-9:
                    turn, by_turn, kept = turn * room / by_turn, room, False
                excess = by_turn - contact.away @ shift - contact.allowed
                if excess > 1e-9:
                    shift, kept = shift + excess * contact.away, False
                    if contact.stops:
                        self.stopped_hands.add(side)
            if kept:
                break
        pose = np.eye(4)
        pose[:3, :3] = R.from_rotvec(turn).as_matrix() @ carried[:3, :3]
        pose[:3, 3] = carried[:3, 3] + shift
        return pose

    def _contacts(self, side: str, last: np.ndarray, carried: np.ndarray, shoulder: np.ndarray, dt: float) -> list:
        """The limits of a step from `carried`.

        A late torso has not come along: next to where it is now, the way from `last` to `carried` counts too.
        """
        chest_shift, chest_turn = motion_between(last, carried)
        from_shoulder = carried[:3, 3] - shoulder
        distance = max(np.linalg.norm(from_shoulder), 1e-9)
        # A target that is too close already, because the shoulder has moved, goes back at the speed of a hand.
        contacts = [Contact(from_shoulder / distance, np.zeros(3), max(distance - self.folded_reach, -HAND_SPEED * dt))]
        for pairs in (self.nearest, self.nearest_at_targets, self.nearest_to_late_torso):
            for pair, link, point, away in at_torso(side, pairs):
                if pair.distance >= BRAKING_CHECK_M:
                    continue
                # Links 5 and 6 turn with the hand. The forearm is taken to move like the hand, the careful choice.
                turning = cross(point - carried[:3, 3], away) if link >= 5 else np.zeros(3)
                speed = closing_speed_allowed(pair.distance)
                if pairs is not self.nearest:  # a measured arm is late too, and says nothing about the way back
                    speed -= return_speed(pair.distance)
                allowed = speed * dt
                if pairs is self.nearest_to_late_torso:
                    allowed += away @ chest_shift + turning @ chest_turn
                contacts.append(Contact(away, turning, allowed, pair.distance < NEAR_COLLISION_M + STOPPED_WITHIN_M))
        return contacts

    def limit_head(self, target: Optional[np.ndarray], dt: float) -> np.ndarray:
        """head_0 and head_1 on the way to `target`. None brings the head to rest."""
        return self.head.step(self.head.limit(None if target is None else np.asarray(target, dtype=float)), dt)

    def near_collision(self, joint_positions: np.ndarray, at_targets: Optional[np.ndarray] = None,
                       with_late_torso: Optional[np.ndarray] = None) -> bool:
        """Whether an arm is close to the torso or to the other arm. The robot does not prevent self-collisions.

        The limits of the torso and the hands use this measurement too, so it comes first in every period.
        `at_targets` are the joints that the robot is on its way to. The limits need them as well: the arms are up to
        half a second late, and a target that is stopped by the measured distance alone is already inside the torso.
        `with_late_torso` are the joints on the way there when the hands arrive first, or None when the torso is not
        late. A hand that is far enough from where the torso will be can be inside of where it still is.
        """
        self.nearest = self.distances.nearest(joint_positions)
        self.nearest_at_targets = [] if at_targets is None else self.distances.nearest(at_targets)
        self.nearest_to_late_torso = [] if with_late_torso is None else self.distances.nearest(with_late_torso)
        return any(pair.distance < NEAR_COLLISION_M for pair in self.nearest)

    def near_links(self) -> list:
        """The pairs of links that the last near_collision() found close to each other."""
        return [pair.links for pair in self.nearest if pair.distance < NEAR_COLLISION_M]

    def nearest_to_torso(self, side: str) -> tuple:
        """(distance, direction away from it) of the measured arm. Infinitely far if it is not among the nearest pairs."""
        return min(((pair.distance, away) for pair, _, _, away in at_torso(side, self.nearest)),
                   key=lambda place: place[0], default=(np.inf, np.zeros(3)))

    def to_torso_at(self, side: str, joint_positions: np.ndarray) -> float:
        """How far the arm would be from the torso with these joints (m)."""
        return min((pair.distance for pair, *_ in at_torso(side, self.distances.nearest(joint_positions))), default=np.inf)

    def near_arms(self) -> set:
        """The arms ("right", "left") that are close to anything, or on their way to the torso."""
        ahead = [pair.links for pair in self.nearest_at_targets if pair.distance < NEAR_COLLISION_M]
        to_torso = [links for links in ahead if None in map(arm_side, links)]
        return {arm_side(link) for links in self.near_links() + to_torso for link in links} - {None}

    def unreachable(self, torso_pose: np.ndarray) -> Optional[str]:
        """Why the torso cannot take this pose, or None if it can. For the operator and the log only."""
        return self.reach.problem(torso_pose)

    def _contact_ahead(self, hands_on_chest: frozenset) -> Callable[[np.ndarray], bool]:
        """Tells for a direction of the chest whether it leads to a contact that is already near."""
        now = np.r_[self.torso_position.value, self.torso_lean.value]
        velocity = np.r_[self.torso_position.velocity, self.torso_lean.velocity]
        pairs = [pair for pair in self.nearest + self.nearest_at_targets if pair.distance < BRAKING_CHECK_M]
        near = []
        for pair, closing_speed in zip(pairs, self._closing_rates(pairs, now, velocity, hands_on_chest)):
            braking_distance = max(0.0, closing_speed)**2 / (2 * self.torso_position.axis_acceleration)
            if pair.distance < NEAR_COLLISION_M + braking_distance:
                near.append(pair)
        return lambda direction: any(
            rate > 1e-9 for rate in self._closing_rates(near, now, direction, hands_on_chest))

    @staticmethod
    def _closing_rates(pairs: list, now: np.ndarray, direction: np.ndarray, hands_on_chest: frozenset) -> list:
        """How fast the parts of each pair approach each other when the chest starts in this direction."""
        if not pairs or not np.any(direction):
            return [0.0] * len(pairs)
        step = 1e-4
        motion = pose_from(now + step * direction) @ np.linalg.inv(pose_from(now))
        rates = []
        for pair in pairs:
            moved = [motion[:3, :3] @ point + motion[:3, 3]
                     if TargetLimiter._moves_with_chest(link, other, hands_on_chest) else point
                     for point, link, other in zip(pair.points, pair.links, reversed(pair.links))]
            rates.append((np.linalg.norm(np.subtract(*pair.points)) - np.linalg.norm(np.subtract(*moved))) / step)
        return rates

    @staticmethod
    def _moves_with_chest(link: str, other: str, hands_on_chest: frozenset) -> bool:
        side = arm_side(link)
        if side is not None:
            # A forearm stays with its hand, an upper arm with its shoulder.
            return side in hands_on_chest or link[-1] in "012"
        # The lower torso moves less than the chest. Counting it as the chest is the careful choice for a hand that
        # stays where it is; for a hand that comes along, counting it as still is.
        return link in ("link_torso_4", "link_torso_5") or arm_side(other) not in hands_on_chest


class BodyCommandBuilder:
    """Builds the command of one control period with the gains of the grip mode's impedance control."""

    def __init__(self, rby, dyn_robot, joint_names: list, period_s: float, arm_limits: dict):
        """`rby` is the SDK module: passed in, so that the tests can record what is built with it.

        `period_s` is the time between two commands, `arm_limits`: side -> ArmLimits.
        """
        self.rby = rby
        self.period_s = period_s
        self.arm_limits = arm_limits
        limits = torso_and_head_limits(dyn_robot, joint_names)
        self.torso_limits = [(name, *limits[name]) for name in TORSO_LIMITS]

    def build(self, targets: BodyTargets, no_head: bool = False):
        rby = self.rby
        command = rby.ComponentBasedCommandBuilder()
        if targets.head is not None and not no_head:
            command.set_head_command(
                rby.JointPositionCommandBuilder()
                .set_command_header(self._header(CONTROL_HOLD_S))
                .set_position([float(angle) for angle in targets.head])
                .set_minimum_time(self.period_s * 1.01)
            )
        vx, vy, wz = (float(value) for value in targets.base_velocity)
        command.set_mobility_command(
            rby.SE2VelocityCommandBuilder()
            .set_command_header(self._header(Settings.mobile_control_hold_time))
            .set_velocity(np.array([vx, vy]), wz)
            .set_acceleration_limit(np.full(2, BASE_LINEAR_ACCELERATION), BASE_TURN_ACCELERATION)
            .set_minimum_time(self.period_s * 1.01)
        )
        return command.set_body_command(
            rby.BodyComponentBasedCommandBuilder()
            .set_torso_command(self._torso(targets))
            .set_right_arm_command(self._arm("right", targets.right_reference, targets.right_hand,
                                             targets.right_elbow, "right" in targets.reset_reference))
            .set_left_arm_command(self._arm("left", targets.left_reference, targets.left_hand,
                                            targets.left_elbow, "left" in targets.reset_reference))
        )

    def _header(self, hold_s: float):
        return self.rby.CommandHeaderBuilder().set_control_hold_time(hold_s)

    def _impedance(self, stiffness: list, torque_limit: list, damping_ratio: float, reset: bool, limits: list):
        builder = (
            self.rby.CartesianImpedanceControlCommandBuilder()
            .set_command_header(self._header(CONTROL_HOLD_S))
            .set_minimum_time(self.period_s * 1.02)
            .set_joint_stiffness(stiffness)
            .set_joint_torque_limit(torque_limit)
            .set_joint_damping_ratio(damping_ratio)
            .set_stop_joint_position_tracking_error(0)
            .set_stop_orientation_tracking_error(0)
            .set_reset_reference(reset)
        )
        for limit in limits:
            builder.add_joint_limit(*limit)
        return builder

    def _torso(self, targets: BodyTargets):
        return self._impedance(
            [500.] * 6, [600] * 6, 0.7, "torso" in targets.reset_reference, self.torso_limits,
        ).add_target("base", "link_torso_5", targets.torso, 1, np.pi * 0.5, 20, np.pi * 40)

    def _arm(self, side: str, reference: str, hand: np.ndarray, elbow: Optional[np.ndarray], reset: bool):
        posture, gains = (POSTURE[side], POSTURE_GAINS) if elbow is None else (elbow, ELBOW_GAINS)
        return self._impedance(
            [80, 80, 80, 60, 60, 60, 60], [40, 40, 40, 30, 30, 30, 30], 0.85, reset,
            self.arm_limits[side].for_command(),
        ).set_nullspace_joint_target(
            np.asarray(posture, dtype=float), POSTURE_WEIGHT, *gains,
        ).add_target(reference, f"link_{side}_arm_6", hand, 2, np.pi * 2, 100, np.pi * 80)

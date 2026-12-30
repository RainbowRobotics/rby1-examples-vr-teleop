"""The headset's input for --body_tracking: from the packets' axes to the robot's, and when a body can be trusted.

The teleoperation core takes positions in metres in robot axes (x forward, y left, z up) and rotations that map the
WebXR axes of a device to robot axes. So the change of axes goes on the left only; on both sides, as in
grip_control.py, a level headset would read as one that looks straight down.
"""
import math
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.spatial.transform import Rotation

from rby1_xr_teleop.xr_frame import NUM_BODY_JOINTS, BodyJointIndex, BodyState, ControllerState, HeadState
from vr_input import SHORTEST_FRAME_S
from webxr_packet import (BODY_JOINTS, ROBOT_FROM_WEBXR, UNITY_FROM_GRIP_POSITION, UNITY_FROM_GRIP_ROTATION,
                          UNITY_FROM_WEBXR_POSE)

SIDES = ("right", "left")
CORE_JOINTS = {
    "hips": BodyJointIndex.PELVIS, "spine-upper": BodyJointIndex.SPINE3, "neck": BodyJointIndex.NECK,
    "left-arm-upper": BodyJointIndex.LEFT_SHOULDER, "left-arm-lower": BodyJointIndex.LEFT_ELBOW,
    "left-hand-wrist": BodyJointIndex.LEFT_WRIST, "right-arm-upper": BodyJointIndex.RIGHT_SHOULDER,
    "right-arm-lower": BodyJointIndex.RIGHT_ELBOW, "right-hand-wrist": BodyJointIndex.RIGHT_WRIST,
}
CORE_INDICES = [int(CORE_JOINTS[name]) for name in BODY_JOINTS]
CHEST, NECK = BODY_JOINTS.index("spine-upper"), BODY_JOINTS.index("neck")
# Shoulder, elbow and wrist as rows of a BodyPose.
ARM_ROWS = {side: [BODY_JOINTS.index(f"{side}-{joint}") for joint in ("arm-upper", "arm-lower", "hand-wrist")]
            for side in SIDES}

# Starting values, to be revised after measurements with the headset.
MAX_TRACKING_GAP_S = 0.2
MAX_GAP_SHIFT_M, MAX_GAP_TURN = 0.05, math.radians(10)
MAX_CHEST_SPEED, MAX_CHEST_TURN_RATE = 1.5, 4.0  # m/s, rad/s
MAX_SHOULDER_SPEED = 2.5  # m/s, also for the neck. Faster than the chest: a body that turns or bows swings them
MAX_BONE_CHANGE = 0.10
BONE_WINDOW_S = 0.5
MIN_BONE_SAMPLES = 5
TRACKING_SETTLE_S = 0.25
# A headset around the neck never gets this much higher than at right A, except in a hand that takes it off.
MAX_HEADSET_RISE_M = 0.15
# Something may only begin to follow above this. A bow of 45 deg, the most that --torso_max_pitch allows, lowers the
# headset by 0.31 m at most, one of 60 deg by 0.21 to 0.46 m. On a table it is about 0.5 m lower, on a chair 0.8 m.
MAX_HEADSET_DROP_M = 0.35
# Below this nothing goes on either. The torso of the robot goes down by 0.34 m at most, so a deeper crouch would move
# nothing.
LOWEST_HEADSET_M = 0.50
# A headset that is carried away at its own height, seen over the last moment. A chest that leans takes it along by the
# tilt times its height above the hips, and a chest that walks takes the hands along too. In the scripted work around
# the body nothing else moved it by more than 0.16 m while the hands stayed.
CARRIED_WINDOW_S = 1.5
HEADSET_ABOVE_HIPS_M = 0.45
MAX_CARRIED_M = 0.20
MAX_CARRIED_BY_A_HAND_M = 0.30  # one of the hands may be the one that takes it, and the other one stays
HAND_COMES_ALONG = 0.35  # a hand that moves this share of the way in the same direction
# Less than what a headset at rest changes by. Behind the low-pass of vr_input.py a pose that is repeated only comes
# closer and closer to the last one.
SAME_POSE = 1e-6  # m, and for each number of a quaternion


@dataclass(frozen=True)
class BodyPose:
    """The tracked joints in the order of BODY_JOINTS, in robot axes."""

    positions: np.ndarray  # (9, 3)
    orientations: np.ndarray  # (9, 4) xyzw

    def arm(self, side: str) -> np.ndarray:
        """Rows: shoulder, elbow, wrist."""
        return self.positions[ARM_ROWS[side]]

    @property
    def neck(self) -> np.ndarray:
        return self.positions[NECK]

    def outward(self, side: str) -> np.ndarray:
        """Unit vector from the chest to this side, along the line of the shoulders."""
        other = "left" if side == "right" else "right"
        line = self.arm(side)[0] - self.arm(other)[0]
        return line / max(np.linalg.norm(line), 1e-9)


# From the packets of vr_input.py ------------------------------------------------


def webxr_pose(pose: Optional[dict]) -> Optional[tuple]:
    """(position, Rotation) in WebXR axes of a pose in Unity axes, or None for one without a meaning."""
    if pose is None:
        return None
    # Both changes of axes only flip signs, so this one undoes itself.
    values = np.concatenate((pose["position"], pose["rotation"])).astype(float) * UNITY_FROM_WEBXR_POSE
    if not np.isfinite(values).all() or np.linalg.norm(values[3:]) < 1e-6:
        return None
    return values[:3], Rotation.from_quat(values[3:])


def grip_pose(controller: dict) -> Optional[tuple]:
    """The hand's real place: undoes controller_pose() of webxr_packet.py, which imitates the Unity app.

    The core measures the arm's length with it, and an offset of 5 cm would scale every motion.
    """
    pose = webxr_pose(controller)
    if pose is None:
        return None
    position, rotation = pose
    rotation = rotation * UNITY_FROM_GRIP_ROTATION.inv()
    return position - rotation.apply(UNITY_FROM_GRIP_POSITION), rotation


def in_robot_axes(pose: tuple) -> tuple:
    position, rotation = pose
    return ROBOT_FROM_WEBXR @ position, (Rotation.from_matrix(ROBOT_FROM_WEBXR) * rotation).as_quat()


def controller_state(controller: Optional[dict], *, grip: bool, stick=(0.0, 0.0), primary: bool = False
                     ) -> Optional[ControllerState]:
    """`grip` is a decision, not a value: the core counts 0.5 as closed, vr_input.py 0.8."""
    pose = None if controller is None else grip_pose(controller)
    if pose is None or not np.isfinite(stick).all():
        return None
    return ControllerState(*in_robot_axes(pose), squeeze=float(grip), trigger=0.0,
                           thumbstick=np.array(stick, dtype=float), primary=primary, secondary=False)


def head_state(head: Optional[dict]) -> Optional[HeadState]:
    pose = webxr_pose(head)
    return None if pose is None else HeadState(*in_robot_axes(pose), is_tracked=True)


def body_pose(body: Optional[dict]) -> Optional[BodyPose]:
    """None unless every joint can be used: half a body cannot be told from a wrong one."""
    if body is None:
        return None
    joints = [webxr_pose(body.get(name)) for name in BODY_JOINTS]
    if any(joint is None for joint in joints):
        return None
    positions, orientations = zip(*map(in_robot_axes, joints))
    return BodyPose(np.array(positions), np.array(orientations))


def unseen_body() -> BodyState:
    """To be filled in: none of its joints counts yet."""
    return BodyState(np.zeros((NUM_BODY_JOINTS, 3)), np.tile([0.0, 0.0, 0.0, 1.0], (NUM_BODY_JOINTS, 1)),
                     np.zeros(NUM_BODY_JOINTS, dtype=bool))


def body_state(body: Optional[BodyPose], sides_without_shoulder=()) -> Optional[BodyState]:
    if body is None:
        return None
    state = unseen_body()
    state.positions[CORE_INDICES], state.orientations[CORE_INDICES] = body.positions, body.orientations
    state.valid[CORE_INDICES] = True
    for side in sides_without_shoulder:
        state.valid[CORE_JOINTS[f"{side}-arm-upper"]] = False
    return state


def body_yaw(body: BodyState) -> float:
    """Where the line of the shoulders faces (rad, to the left), also where body_state() has declared one missing."""
    left, right = (body.positions[CORE_JOINTS[f"{side}-arm-upper"]] for side in ("left", "right"))
    return math.atan2(right[0] - left[0], left[1] - right[1])


def body_facing(yaw: float) -> BodyState:
    """A body with nothing but the line of the shoulders, which tells the core where the operator faces."""
    state = unseen_body()
    for side, distance in (("left", 0.2), ("right", -0.2)):
        joint = CORE_JOINTS[f"{side}-arm-upper"]
        state.positions[joint] = [-distance * math.sin(yaw), distance * math.cos(yaw), 0.0]
        state.valid[joint] = True
    return state


# Whether the body can be trusted ------------------------------------------------


class TrackingGuard(ABC):
    """Notices a lost pose, also one that comes back at another place.

    A short gap keeps the last pose. After a loss the pose counts again once it has been steady for a moment.
    WebXR reports no quality, so only what a real operator cannot do gives a loss away.
    Template method: update() has the rules, the subclasses say what a jump and a wrong pose are.
    """

    def __init__(self):
        self.pose = None
        self.usable = False
        self.last_good = -math.inf  # when the pose was last seen before a loss
        self._seen_at = -math.inf
        self._measured_at = None  # on the headset's clock
        self._steady_since = None
        self._gap = False

    def update(self, pose, measured_at: Optional[float], now: float) -> bool:
        """True when a usable pose was lost. `measured_at` is the headset's time of the packet, if it has one."""
        measured_at = now if measured_at is None else measured_at
        # A browser may go on returning the last pose after the tracking was lost. A real one never repeats exactly.
        if pose is None or self.pose is not None and self._same(pose, self.pose):
            self._gap |= pose is None
            return self._lose() if now - self._seen_at > MAX_TRACKING_GAP_S else False
        elapsed = math.inf if self._gap or self.pose is None else max(SHORTEST_FRAME_S, measured_at - self._measured_at)
        jumped = self.pose is not None and self._jumped(pose, elapsed)
        good_until = self._seen_at
        self.pose, self._seen_at, self._measured_at, self._gap = pose, now, measured_at, False
        lost = False
        if jumped:
            lost = self._lose(good_until)
            self.pose = pose
        if self._looks_wrong(now):
            lost |= self._lose(good_until)
            self.pose = pose
        if self._steady_since is None:
            self._steady_since = now
        self.usable = now - self._steady_since >= TRACKING_SETTLE_S
        return lost

    def start_anew(self) -> None:
        """Call after a time without update(): what was seen before it says nothing about now."""
        self._lose()

    def _lose(self, good_until: Optional[float] = None) -> bool:
        was_usable = self.usable
        if was_usable:
            self.last_good = self._seen_at if good_until is None else good_until
        self.pose, self.usable, self._steady_since, self._gap = None, False, None, False
        return was_usable

    @abstractmethod
    def _same(self, pose, last) -> bool:
        """Whether the headset has only repeated its last pose."""

    @abstractmethod
    def _jumped(self, pose, elapsed: float) -> bool:
        """Whether nobody moves like this in `elapsed` seconds, which is infinite after a gap."""

    @abstractmethod
    def _looks_wrong(self, now: float) -> bool:
        """Whether self.pose cannot be right, however it got there."""


def turn_between(a: np.ndarray, b: np.ndarray) -> float:
    return 2 * math.acos(min(1.0, abs(float(a @ b))))


class HeadsetGuard(TrackingGuard):
    """For a headset that hangs from the neck, where it may slip, fall or be taken off."""

    def __init__(self):
        super().__init__()
        self._height_at_a: Optional[float] = None
        # Since right A. Taken off over the head, it may be anywhere by now, also at the same height as before.
        self.lifted = False

    def remember_height(self) -> None:
        """Call at right A, while the operator stands upright."""
        self._height_at_a, self.lifted = self.pose.position[2], False

    def forget_height(self) -> None:
        self._height_at_a, self.lifted = None, False

    def is_too_low(self) -> bool:
        """Whether it lies somewhere, or the operator is bent too far to begin."""
        return None not in (self._height_at_a, self.pose) and self._rise() < -MAX_HEADSET_DROP_M

    def _rise(self) -> float:
        return self.pose.position[2] - self._height_at_a

    def _same(self, pose: HeadState, last: HeadState) -> bool:
        return (np.abs(pose.position - last.position).max() < SAME_POSE
                and np.abs(pose.orientation - last.orientation).max() < SAME_POSE)

    def _jumped(self, pose: HeadState, elapsed: float) -> bool:
        return (np.linalg.norm(pose.position - self.pose.position) > min(MAX_GAP_SHIFT_M, MAX_CHEST_SPEED * elapsed)
                or turn_between(pose.orientation, self.pose.orientation)
                > min(MAX_GAP_TURN, MAX_CHEST_TURN_RATE * elapsed))

    def _looks_wrong(self, now: float) -> bool:
        if self._height_at_a is None:
            return False
        self.lifted |= self._rise() > MAX_HEADSET_RISE_M
        return not -LOWEST_HEADSET_M <= self._rise() <= MAX_HEADSET_RISE_M


class CarriedAway:
    """Notices a headset that leaves the neck without getting higher, by the hands that hold the grips and stay."""

    def __init__(self):
        self._seen = deque()  # (time, headset, spine, hands), horizontal
        self._holding = set()

    def forget(self) -> None:
        self._seen.clear()

    def update(self, headset: np.ndarray, spine: np.ndarray, hands: dict, holding: set, now: float) -> bool:
        """`headset` and `hands` (side -> place) are in the room, `spine` is the unit vector up along the trunk, as if
        the headset still hung there. `holding` are the sides that have to stay for it.
        """
        if not holding <= self._holding:  # before this squeeze the headset may have been on its way to the neck
            self._seen.clear()
        self._holding = set(holding)
        while self._seen and now - self._seen[0][0] > CARRIED_WINDOW_S:
            self._seen.popleft()
        self._seen.append((now, headset[:2], spine[:2], {side: hand[:2] for side, hand in hands.items()}))
        _, headset_before, spine_before, hands_before = self._seen[0]
        way, lean = headset[:2] - headset_before, HEADSET_ABOVE_HIPS_M * (spine[:2] - spine_before)
        way = way - np.clip(way @ lean / max(lean @ lean, 1e-9), 0.0, 1.0) * lean
        distance = np.linalg.norm(way)
        if distance <= MAX_CARRIED_M or not holding or not holding <= hands.keys() & hands_before.keys():
            return False
        stay = [(hands[side][:2] - hands_before[side]) @ way < HAND_COMES_ALONG * distance**2 for side in holding]
        return all(stay) or distance > MAX_CARRIED_BY_A_HAND_M and any(stay)


class BodyGuard(TrackingGuard):
    """For the tracked body, which may also come back with another size."""

    def __init__(self):
        super().__init__()
        self._bones = deque()
        self._reference_bones = None

    @property
    def body(self) -> Optional[BodyPose]:
        return self.pose

    def remember_size(self) -> None:
        """Call when the robot begins to follow: from now on a change of the bones is a loss."""
        if self._reference_bones is None:
            self._reference_bones = self._median_bones()

    def forget_size(self) -> None:
        self._reference_bones = None

    def _same(self, body: BodyPose, last: BodyPose) -> bool:
        return np.array_equal(body.positions, last.positions) and np.array_equal(body.orientations, last.orientations)

    def _jumped(self, body: BodyPose, elapsed: float) -> bool:
        shift = np.linalg.norm(body.positions - self.body.positions, axis=1)
        shoulders_and_neck = [*(ARM_ROWS[side][0] for side in SIDES), NECK]
        return (shift[CHEST] > min(MAX_GAP_SHIFT_M, MAX_CHEST_SPEED * elapsed)
                or shift[shoulders_and_neck].max() > min(MAX_GAP_SHIFT_M, MAX_SHOULDER_SPEED * elapsed)
                or turn_between(body.orientations[CHEST], self.body.orientations[CHEST])
                > min(MAX_GAP_TURN, MAX_CHEST_TURN_RATE * elapsed))

    def _lose(self, good_until: Optional[float] = None) -> bool:
        self._bones.clear()
        self._reference_bones = None
        return super()._lose(good_until)

    def _measure_bones(self, now: float) -> None:
        lengths = [np.linalg.norm(np.diff(self.body.arm(side), axis=0), axis=1) for side in SIDES]
        self._bones.append((now, np.concatenate(lengths)))
        while now - self._bones[0][0] > BONE_WINDOW_S:
            self._bones.popleft()

    def _median_bones(self) -> Optional[np.ndarray]:
        """The median, because a single estimate of an elbow may be far off."""
        if len(self._bones) < MIN_BONE_SAMPLES:
            return None
        return np.median([lengths for _, lengths in self._bones], axis=0)

    def _looks_wrong(self, now: float) -> bool:
        self._measure_bones(now)
        lengths = self._median_bones()
        if lengths is None or self._reference_bones is None:
            return False
        return bool((abs(lengths - self._reference_bones) > MAX_BONE_CHANGE * self._reference_bones).any())

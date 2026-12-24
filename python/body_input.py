"""The headset's input for --body_tracking: from the packets' axes to the robot's, and when a body can be trusted.

The teleoperation core takes positions in metres in robot axes (x forward, y left, z up) and rotations that map the
WebXR axes of a device to robot axes. So the change of axes goes on the left only; on both sides, as in
grip_control.py, a level headset would read as one that looks straight down.
"""
import math
from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.spatial.transform import Rotation

from rby1_xr_teleop.xr_frame import NUM_BODY_JOINTS, BodyJointIndex, BodyState, ControllerState, HeadState
from webxr_packet import BODY_JOINTS, UNITY_FROM_GRIP_POSITION, UNITY_FROM_GRIP_ROTATION, UNITY_FROM_WEBXR_POSE

SIDES = ("right", "left")
ROBOT_FROM_WEBXR = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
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
MAX_BODY_GAP_S = 0.2
MAX_GAP_SHIFT_M, MAX_GAP_TURN = 0.05, math.radians(10)
MAX_CHEST_SPEED, MAX_CHEST_TURN_RATE = 1.5, 4.0  # m/s, rad/s
MAX_SHOULDER_SPEED = 2.5  # m/s, faster than the chest because a turning body swings them
MAX_BONE_CHANGE = 0.10
BONE_WINDOW_S = 0.5
MIN_BONE_SAMPLES = 5
BODY_SETTLE_S = 0.25
SHORTEST_FRAME_S = 1 / 90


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


def body_state(body: Optional[BodyPose], sides_without_shoulder=()) -> Optional[BodyState]:
    if body is None:
        return None
    positions, orientations = np.zeros((NUM_BODY_JOINTS, 3)), np.tile([0.0, 0.0, 0.0, 1.0], (NUM_BODY_JOINTS, 1))
    valid = np.zeros(NUM_BODY_JOINTS, dtype=bool)
    positions[CORE_INDICES], orientations[CORE_INDICES], valid[CORE_INDICES] = body.positions, body.orientations, True
    for side in sides_without_shoulder:
        valid[CORE_JOINTS[f"{side}-arm-upper"]] = False
    return BodyState(positions, orientations, valid)


def body_yaw(body: BodyState) -> float:
    """Where the line of the shoulders faces (rad, to the left), also where body_state() has declared one missing."""
    left, right = (body.positions[CORE_JOINTS[f"{side}-arm-upper"]] for side in ("left", "right"))
    return math.atan2(right[0] - left[0], left[1] - right[1])


# Whether the body can be trusted ------------------------------------------------


class BodyGuard:
    """Notices a lost body, also one that comes back at another place or with another size.

    A short gap keeps the last body. After a loss the body counts again once it has been steady for a moment.
    WebXR reports no quality, so only what a real body cannot do gives a loss away.
    """

    def __init__(self):
        self.body: Optional[BodyPose] = None
        self.usable = False
        self.last_good = -math.inf  # when the body was last seen before a loss
        self._seen_at = -math.inf
        self._measured_at = None  # on the headset's clock
        self._steady_since = None
        self._gap = False
        self._bones = deque()
        self._reference_bones = None

    def update(self, body: Optional[BodyPose], measured_at: Optional[float], now: float) -> bool:
        """True when a usable body was lost. `measured_at` is the headset's time of the packet, if it has one."""
        measured_at = now if measured_at is None else measured_at
        # A browser may go on returning the last pose after the tracking was lost. A real one never repeats exactly.
        if body is None or self._repeats(body):
            self._gap |= body is None
            return self._lose() if now - self._seen_at > MAX_BODY_GAP_S else False
        moved_too_far = self.body is not None and self._moved_too_far(body, measured_at)
        good_until = self._seen_at
        self.body, self._seen_at, self._measured_at, self._gap = body, now, measured_at, False
        lost = False
        if moved_too_far:
            lost = self._lose(good_until)
            self.body = body
        self._measure_bones(now)
        if self._bones_changed():
            lost |= self._lose(good_until)
            self.body = body
        if self._steady_since is None:
            self._steady_since = now
        self.usable = now - self._steady_since >= BODY_SETTLE_S
        return lost

    def remember_size(self) -> None:
        """Call when the robot begins to follow: from now on a change of the bones is a loss."""
        if self._reference_bones is None:
            self._reference_bones = self._median_bones()

    def forget_size(self) -> None:
        self._reference_bones = None

    def _repeats(self, body: BodyPose) -> bool:
        return (self.body is not None and np.array_equal(body.positions, self.body.positions)
                and np.array_equal(body.orientations, self.body.orientations))

    def _moved_too_far(self, body: BodyPose, measured_at: float) -> bool:
        elapsed = math.inf if self._gap else max(SHORTEST_FRAME_S, measured_at - self._measured_at)
        shift = np.linalg.norm(body.positions - self.body.positions, axis=1)
        cosine = abs(float(body.orientations[CHEST] @ self.body.orientations[CHEST]))
        shoulders = [ARM_ROWS[side][0] for side in SIDES]
        return (shift[CHEST] > min(MAX_GAP_SHIFT_M, MAX_CHEST_SPEED * elapsed)
                or shift[shoulders].max() > min(MAX_GAP_SHIFT_M, MAX_SHOULDER_SPEED * elapsed)
                or 2 * math.acos(min(1.0, cosine)) > min(MAX_GAP_TURN, MAX_CHEST_TURN_RATE * elapsed))

    def _lose(self, good_until: Optional[float] = None) -> bool:
        was_usable = self.usable
        if was_usable:
            self.last_good = self._seen_at if good_until is None else good_until
        self.body, self.usable, self._steady_since, self._gap = None, False, None, False
        self._bones.clear()
        self._reference_bones = None
        return was_usable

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

    def _bones_changed(self) -> bool:
        lengths = self._median_bones()
        if lengths is None or self._reference_bones is None:
            return False
        return bool((abs(lengths - self._reference_bones) > MAX_BONE_CHANGE * self._reference_bones).any())

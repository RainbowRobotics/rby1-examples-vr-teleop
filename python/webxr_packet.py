"""Turns the frames of the WebXR page into the packets vr_input.py and the Unity app speak.

Pure logic without I/O. Every axis, sign and pose convention of the browser lives here.

A frame: {"type": "frame", "time": ms, "tick": [id, received at ms] or null,
          "head": pose or null, "hands": {"right"|"left": {"grip": pose or null,
          "ray": pose or null, "tracked": bool, "buttons": [[pressed, value], ...],
          "axes": [...]}}}        pose = [x, y, z, qx, qy, qz, qw]
With body tracking also "body": {joint: pose} of BODY_JOINTS, or null while the headset loses the
body; without the key the browser gives none. "session" is then the WebXR session mode.
"wear" is "neck" while the headset hangs around the operator's neck, otherwise "head". With "neck", "origin" is a
number for the origin of the poses: it changes when the headset resets it and with every VR session.
"""
import math
from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation

MAX_FRAME_AGE_S = 0.2
POWER_OFF_HOLD_S = 1.0
TRACKING_SETTLE_S = 0.15
STICK_DEADBAND = 0.1

# Button and axis order of the "xr-standard" gamepad; 4 and 5 as in the Touch profiles.
TRIGGER, GRIP, STICK_CLICK, PRIMARY, SECONDARY = 0, 1, 3, 4, 5
STICK_X, STICK_Y = 2, 3

# The controller pose of the Unity app relative to the WebXR grip pose. main.py measures
# hand motion in this frame, so its orientation decides which way "forward" is. Inverse of
# the grip offset in Meta's own plugins: 60 deg about x, [0, -0.03, 0.04] m.
UNITY_FROM_GRIP_ROTATION = Rotation.from_euler("x", -60, degrees=True)
UNITY_FROM_GRIP_POSITION = np.array([0.0, -0.01964, -0.04598])

# Names of the WebXR Body Tracking module. "left-shoulder" would be the collarbone: the shoulder
# joint is "left-arm-upper". By name, because the numbering has changed between browser versions.
BODY_JOINTS = ("hips", "spine-upper", "neck", "left-arm-upper", "left-arm-lower", "left-hand-wrist",
               "right-arm-upper", "right-arm-lower", "right-hand-wrist")
# Robot axes (x forward, y left, z up) from WebXR axes (x right, y up, z backward).
ROBOT_FROM_WEBXR = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
# to_unity_axes() for [x, y, z, qx, qy, qz, qw].
UNITY_FROM_WEBXR_POSE = np.array([1, 1, -1, -1, -1, 1, 1])

RELEASED_BUTTONS = {"primaryButton": False, "secondaryButton": False, "trigger": 0.0, "grip": 0.0,
                    "thumbstickButton": False, "thumbstickAxis": [0.0, 0.0]}
MALFORMED_FRAME = (ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError, RecursionError)
NEUTRAL_POSE = {"position": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0]}
# Goes on to vr_input.py, which decides what a malformed pose costs. The buttons of the same frame must arrive there.
MALFORMED_POSE = {"position": None, "rotation": None}


def parse_pose(values):
    if len(values) != 7 or not all(math.isfinite(v) for v in values):
        raise ValueError("malformed pose")
    return np.array(values[:3], dtype=float), Rotation.from_quat(values[3:])


def device_poses(frame):
    """{"head"|"right"|"left": pose} of what the headset tracks, with None for a malformed pose."""
    values = {"head": frame.get("head"),
              **{side: hand["grip"] for side, hand in frame["hands"].items() if hand["tracked"] is True}}
    poses = {}
    for device, pose in values.items():
        if pose is None:
            continue
        try:
            poses[device] = parse_pose(pose)
        except (ValueError, TypeError, KeyError, OverflowError):
            poses[device] = None
    return poses


def parse_body(body):
    """One row [x, y, z, qx, qy, qz, qw] per joint of BODY_JOINTS, or None without a usable body."""
    try:
        poses = np.array([body[joint] for joint in BODY_JOINTS], dtype=float)
    except (ValueError, TypeError, KeyError, IndexError, OverflowError):
        return None
    if poses.shape != (len(BODY_JOINTS), 7) or not np.isfinite(poses).all():
        return None
    norms = np.linalg.norm(poses[:, 3:], axis=1)
    if not ((0.5 < norms) & (norms < 2.0)).all():
        return None
    poses[:, 3:] /= norms[:, None]
    return poses


def parse_wear(message):
    """How the headset is worn, in a frame or a packet: "neck", or "head" for everything else."""
    return "neck" if message.get("wear") == "neck" else "head"


def parse_origin(message):
    """Which origin the poses of a headset around the neck have, or None. Only a difference means something."""
    origin = message.get("origin")
    return origin if type(origin) is int and parse_wear(message) == "neck" else None


def controller_pose(grip):
    """The frame the Unity app reports, still in WebXR axes."""
    position, rotation = grip
    return position + rotation.apply(UNITY_FROM_GRIP_POSITION), rotation * UNITY_FROM_GRIP_ROTATION


def to_unity_axes(pose):
    """WebXR is right-handed with -z forward, Unity left-handed with +z forward."""
    (x, y, z), rotation = pose
    qx, qy, qz, qw = rotation.as_quat()
    return {"position": [float(x), float(y), float(-z)],
            "rotation": [float(-qx), float(-qy), float(qz), float(qw)]}


def apply_deadband(value):
    """Zero around the centre without a step at its edge."""
    if not math.isfinite(value):
        raise ValueError("malformed axis")
    return math.copysign(max(0.0, min(1.0, abs(value)) - STICK_DEADBAND) / (1 - STICK_DEADBAND), value)


class FrameClock:
    """Upper bound of a frame's age, without synchronised clocks.

    The page reports when it received the server's ticks. A tick cannot arrive before it
    was sent, so each one bounds the clock offset; the fastest recent tick bounds it best.
    TCP delivers a stalled connection's frames late and in a burst, and only their age
    tells those old poses from new ones.
    """

    def __init__(self, ticks=100):
        self._sent = {}
        self._offsets = deque(maxlen=ticks)
        self._last_tick = None

    def tick(self, now):
        tick_id = 0 if not self._sent else max(self._sent) + 1
        self._sent[tick_id] = now
        self._sent.pop(tick_id - 200, None)
        return tick_id

    def age(self, frame, now):
        tick = frame.get("tick")
        if tick is not None and tick[0] != self._last_tick and tick[0] in self._sent:
            self._last_tick = tick[0]
            self._offsets.append(self._sent[tick[0]] - tick[1] / 1000)
        if not self._offsets:
            return math.inf
        return now - (frame["time"] / 1000 + max(self._offsets))


class PowerOffHold:
    """X cuts the 48 V supply, so a page needs a deliberate press: one second, uninterrupted."""

    def __init__(self):
        self.interrupt()

    def interrupt(self):
        self._released, self._since, self.progress = False, None, 0.0

    def update(self, pressed, now):
        """Returns True once the hold is complete. `progress` runs from 0 to 1."""
        if not pressed:
            self._released, self._since = True, None
        elif self._released and self._since is None:
            self._since = now
        self.progress = 0.0 if self._since is None else min(1.0, (now - self._since) / POWER_OFF_HOLD_S)
        return self.progress >= 1.0


class PacketConverter:
    def __init__(self, body_tracking=False):
        """`body_tracking`: a malformed pose costs only its own device. See vr_input.py."""
        self._body_tracking = body_tracking
        self._power_off = PowerOffHold()
        self._last_pose = {}
        self._tracked_since = {}
        self._malformed_since = {}  # device -> when
        self._presses = {"stops": 0, "power_offs": 0}  # so far, sent with every packet from the first one on
        self._pressed = dict.fromkeys(self._presses, False)

    @property
    def power_off_progress(self):
        return self._power_off.progress

    def convert(self, frame, now):
        """Raises one of MALFORMED_FRAME for a frame that is malformed in anything but a pose: see pause_for_unreadable()."""
        packet, poses = {"timestamp": frame["time"] / 1000, "hands": {}}, device_poses(frame)
        self._note_malformed({device for device, pose in poses.items() if pose is None}, now)
        if "head" in poses:
            packet["head"] = to_unity_axes(poses["head"]) if poses["head"] else MALFORMED_POSE
        for side in ("right", "left"):
            if side in frame["hands"]:
                packet["hands"][side] = self._convert_hand(side, frame["hands"][side], poses, now)
        # Never an error: the same frame may carry a press of the stop button.
        body = parse_body(frame.get("body"))
        if body is not None:
            packet["body"] = dict(zip(BODY_JOINTS, (body * UNITY_FROM_WEBXR_POSE).round(5).tolist()))
        if parse_wear(frame) == "neck":
            packet["wear"] = "neck"
            if parse_origin(frame) is not None:
                packet["origin"] = parse_origin(frame)
        if "left" not in packet["hands"]:
            self._power_off.interrupt()
        return self._count_presses(packet)

    def pause(self, frame=None):
        """The packet for "do not move". A stop press in an outdated frame still counts."""
        self._power_off.interrupt()
        self._tracked_since.clear()
        packet = {"hands": {}, "paused": True}
        if frame is not None and self._stop_pressed(frame):
            packet["hands"]["right"] = {**NEUTRAL_POSE, "buttons": {**RELEASED_BUTTONS, "secondaryButton": True}}
        return self._count_presses(packet)

    def _count_presses(self, packet):
        """A program that stands still loses packets. The numbers still tell it of a stop when it goes on."""
        for name, side, button in (("stops", "right", "secondaryButton"), ("power_offs", "left", "primaryButton")):
            pressed = side in packet["hands"] and packet["hands"][side]["buttons"][button]
            self._presses[name] += pressed and not self._pressed[name]
            self._pressed[name] = pressed
            if self._presses[name]:
                packet[name] = self._presses[name]
        return packet

    def pause_for_unreadable(self, frame):
        """What the operator does now is not known, so this is a lost link. A stop press counts if it can be found."""
        try:
            return self.pause(frame)
        except MALFORMED_FRAME:
            return self.pause()

    @staticmethod
    def _stop_pressed(frame):
        buttons = frame["hands"].get("right", {}).get("buttons", [])
        return len(buttons) > SECONDARY and buttons[SECONDARY][0] is True

    def _note_malformed(self, malformed, now):
        """A pose has to settle after this as after any other gap of the same length."""
        for device in self._malformed_since.keys() - malformed:
            if now - self._malformed_since.pop(device) > MAX_FRAME_AGE_S:
                self._tracked_since.pop(device, None)
                if not self._body_tracking:
                    self._tracked_since.clear()
        for device in malformed:
            self._malformed_since.setdefault(device, now)

    def _convert_hand(self, side, hand, poses, now):
        """A controller out of the headset's view keeps its buttons; its pose does not count.

        The grip keeps its real value: a zero sent in its place would look like a release,
        and the arm would follow again without a new squeeze.
        """
        pose = self._last_pose.get(side, NEUTRAL_POSE)
        if side not in poses:
            self._tracked_since.pop(side, None)
        elif poses[side] is None:
            pose = MALFORMED_POSE
        else:
            pose = self._last_pose[side] = to_unity_axes(controller_pose(poses[side]))
            self._tracked_since.setdefault(side, now)
        settled = now - self._tracked_since.get(side, now) >= TRACKING_SETTLE_S

        pressed = [button[0] is True for button in hand["buttons"]]
        value = [float(button[1]) for button in hand["buttons"]]
        primary = pressed[PRIMARY]
        if side == "left":
            primary = self._power_off.update(primary, now)
        return {**pose, "tracked": settled, "buttons": {
            "primaryButton": primary, "secondaryButton": pressed[SECONDARY],
            "trigger": value[TRIGGER], "grip": value[GRIP],
            "thumbstickButton": pressed[STICK_CLICK],
            # Forward is negative in WebXR and positive in Unity.
            "thumbstickAxis": [apply_deadband(hand["axes"][STICK_X]), -apply_deadband(hand["axes"][STICK_Y])]}}

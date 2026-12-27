"""Operator input for main.py: receives the headset's UDP packets and decides what still counts.

Both the Unity app and webxr_bridge.py send this JSON:
    {"timestamp": s, "head": {position, rotation},
     "hands": {"right"|"left": {position, rotation, "buttons": {...}}}}
Poses use Unity axes (x right, y up, z forward), rotations are [x, y, z, w].
The bridge adds two optional keys: "paused": true when the operator cannot see the
robot, and "tracked": false on a hand whose pose is only the last known one. With body
tracking it also sends "body": {joint: [x, y, z, qx, qy, qz, qw]}, see webxr_packet.BODY_JOINTS,
and "wear": "neck" while the headset hangs around the neck instead of sitting on the face, then with "origin", a
number that changes with the origin of the poses.
"stops" and "power_offs" say how often right B was pressed and left X was held so far, once that has happened.

Safety rules, in one place:
  * no packet for STALE_AFTER_S, or "paused", is an interruption: no hands, no motion;
    so is another way to wear the headset, because its pose then means something else;
  * after an interruption a control counts only once it has been seen released;
    for a grip and a click of the stick, a controller that was not tracked is an interruption too;
  * the stop button (right B) always counts, and so does left X, which cuts the motor power: also in a packet that is
    malformed otherwise, and with the bridge also when the packets with the press were lost;
  * a packet with a malformed pose is lost as a whole apart from those two; with body tracking it costs only the
    device with that pose, which counts as not tracked, and every button counts;
  * a release between two reads is remembered, so an arm restarts from where it is.
"""
import json
import logging
import math
import socket
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from webxr_packet import BODY_JOINTS, NEUTRAL_POSE, parse_origin, parse_wear

STALE_AFTER_S = 0.2
BUTTON_EXPIRES_AFTER_S = 0.3
GRIP_PRESSED = 0.8
STICK_RELEASED = 0.15  # only for noticing a release; smaller values still drive the base
NEW_SAMPLE_WEIGHT = 0.7
# Beyond what an arm does during teleoperation: a tracking correction, not a movement.
MAX_HAND_SPEED = 6.0  # m/s
MAX_HAND_TURN_RATE = 40.0  # rad/s
SHORTEST_FRAME_S = 1 / 90  # frames may arrive closer together than they were sampled
HANDSHAKE_PERIOD_S = 0.5
LARGEST_DATAGRAM = 65535  # a truncated packet is lost as a whole, with its stop button
MALFORMED = (ValueError, KeyError, TypeError, AttributeError, OverflowError, RecursionError)


@dataclass(frozen=True)
class OperatorInput:
    """One control tick's view of the operator."""

    state: dict = field(default_factory=lambda: {"hands": {}})
    interrupted: bool = True
    # Followers that were released since the previous tick: "right" and "left" by their grips,
    # "torso" by the left Y button, "head" when its pose is missing.
    released: frozenset = frozenset()
    start_pressed: bool = False
    stop_pressed: bool = False
    # {joint: {"position", "rotation"}} in the axes of `state`, not filtered; None without a complete
    # body. Not a part of `state`, which main.py publishes.
    body: Optional[dict] = None
    # Hands whose grip is held but does not count before it has been open.
    waiting_grips: frozenset = frozenset()
    # Hands whose pose in `state` is measured. The others keep their last known pose there.
    tracked: frozenset = frozenset()
    # The headset's time of the newest packet in seconds: only differences mean something.
    measured_at: Optional[float] = None
    # How the operator wears the headset: "head" (on the face) or "neck" (hanging from the neck).
    wear: str = "head"
    # Around the neck: another number means another origin of the poses.
    origin: Optional[int] = None


class PoseFilter:
    """Low-pass on position and quaternion, restarted whenever tracking is interrupted."""

    def __init__(self):
        self.pose = None

    def reset(self):
        self.pose = None

    def update(self, position, rotation):
        if self.pose is not None:
            old_position, old_rotation = self.pose
            if np.dot(old_rotation, rotation) < 0:  # q and -q are the same rotation
                rotation = -rotation
            position = NEW_SAMPLE_WEIGHT * position + (1 - NEW_SAMPLE_WEIGHT) * old_position
            rotation = NEW_SAMPLE_WEIGHT * rotation + (1 - NEW_SAMPLE_WEIGHT) * old_rotation
            rotation = rotation / np.linalg.norm(rotation)
        self.pose = position, rotation
        return {"position": position.tolist(), "rotation": rotation.tolist()}


class JumpDetector:
    """Flags a pose that no hand could have reached since the previous packet."""

    def __init__(self):
        self.previous = None

    def reset(self):
        self.previous = None

    def jumped(self, position, rotation, timestamp):
        previous, self.previous = self.previous, (position, rotation, timestamp)
        if previous is None or timestamp is None or previous[2] is None:
            return False
        elapsed = max(SHORTEST_FRAME_S, timestamp - previous[2])
        turn = 2 * math.acos(min(1.0, abs(float(np.dot(previous[1], rotation)))))
        return (np.linalg.norm(position - previous[0]) > MAX_HAND_SPEED * elapsed
                or turn > MAX_HAND_TURN_RATE * elapsed)


class VRInput:
    def __init__(self, on_power_off=None, body_tracking=False):
        self.on_power_off = on_power_off
        self._body_tracking = body_tracking
        self._lock = threading.Lock()
        self._state = {"hands": {}}
        self._body = None
        self._tracked = frozenset()
        self._waiting_grips = frozenset()
        self._measured_at = None
        self._wear = "head"
        self._wear_changed = False
        self._origin = None
        self._last_packet = None
        self._paused = True
        # Controls that must be seen released before they count again.
        self._held_since_interruption = set()
        self._arm_release_gate()
        self._pressed = {}
        self._gripping = set()
        self._start_pressed_at = None
        self._unread_stops = 0  # presses of right B
        self._read_at = None
        self._x_open_at = -math.inf  # in a packet that was malformed otherwise
        self._counted = {}  # "stops" and "power_offs" in the last packet
        self._released = set()
        self._filters = {name: PoseFilter() for name in ("right", "left", "head")}
        self._jumps = {side: JumpDetector() for side in ("right", "left")}
        self._socket = None
        self._sender = None
        self._status = {}
        self._alarm = {}
        self._warned_at = {}
        self._closed = False
        self._announce_now = threading.Event()

    # Used by the control loop -------------------------------------------------

    def read(self):
        """Returns the input for this tick and clears the events it reports."""
        now = time.monotonic()
        with self._lock:
            self._read_at = now
            interrupted = self._is_interrupted(now) or self._wear_changed
            if interrupted:
                self._interrupt()
            result = OperatorInput(
                state={"hands": {}} if interrupted else self._state,
                interrupted=interrupted,
                released=frozenset(self._released),
                start_pressed=not interrupted and self._start_pressed_at is not None
                and now - self._start_pressed_at <= BUTTON_EXPIRES_AFTER_S,
                stop_pressed=self._unread_stops > 0,
                body=self._body,
                waiting_grips=self._waiting_grips,
                tracked=self._tracked,
                measured_at=self._measured_at,
                wear=self._wear,
                origin=self._origin)
            self._wear_changed = False
            self._released.clear()
            self._start_pressed_at = None
            self._unread_stops = 0
            return result

    def must_stop(self):
        """True when a motion in progress has to end. Leaves the events for read()."""
        now = time.monotonic()
        with self._lock:
            self._read_at = now
            return self._unread_stops > 0 or self._wear_changed or self._is_interrupted(now)

    @property
    def status(self):
        return self._status

    def set_status(self, **status):
        """Robot-side state that webxr_bridge.py shows to the operator."""
        if status != self._status:
            self._status = status
            self._announce_now.set()

    # Used by loop_watch.py ----------------------------------------------------

    def is_unread_for(self, seconds):
        """Whether the control loop has once asked for the input, but no longer does."""
        with self._lock:
            return self._read_at is not None and time.monotonic() - self._read_at > seconds

    @property
    def unread_stops(self):
        """How often right B was pressed since the control loop has asked last."""
        return self._unread_stops

    def set_alarm(self, note):
        """Shown to the operator in place of what the control loop has reported last. None takes it back."""
        alarm = {"state": "stalled", "right": False, "left": False, "torso": False, "note": note} if note else {}
        if alarm != self._alarm:
            self._alarm = alarm
            self._announce_now.set()

    @property
    def closed(self):
        return self._closed

    # Network ------------------------------------------------------------------

    def open(self, local_ip, local_port, headset_ip, headset_port):
        """Raises OSError when the port is taken: without input there is no teleoperation."""
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._socket.bind((local_ip, local_port))
        self._socket.settimeout(0.1)
        headset = (socket.gethostbyname(headset_ip), headset_port)
        threading.Thread(target=self._receive_loop, args=(headset[0],), daemon=True).start()
        threading.Thread(target=self._announce_loop, args=(headset, local_ip, local_port), daemon=True).start()

    def close(self):
        self._closed = True
        self._announce_now.set()

    def is_connected(self):
        with self._lock:
            return not self._is_interrupted(time.monotonic())

    def _receive_loop(self, headset_ip):
        with self._socket:
            while not self._closed:
                try:
                    data, sender = self._socket.recvfrom(LARGEST_DATAGRAM)
                except socket.timeout:
                    continue
                except OSError as error:  # Windows reports an unreachable headset here
                    logging.debug(f"UDP receive error: {error}")
                    continue
                if sender[0] == headset_ip and self._accept_sender(sender):
                    self.feed(data)

    def _accept_sender(self, sender):
        """One source at a time; another may take over once the first has gone silent."""
        now = time.monotonic()
        with self._lock:
            if sender != self._sender:
                if self._sender is not None and not self._is_stale(now):
                    self._warn("sender", f"Ignoring a second input source at {sender}; {self._sender} is active.")
                    return False
                self._sender = sender
                self._counted.clear()
        return True

    def _announce_loop(self, headset, local_ip, local_port):
        """Repeated because either side may start late or restart."""
        while not self._closed:
            self._announce_now.clear()
            message = {"ip": local_ip, "port": local_port, "status": {**self._status, **self._alarm}}
            try:
                self._socket.sendto(json.dumps(message).encode(), headset)
            except OSError as error:
                logging.debug(f"Handshake not sent: {error}")
            self._announce_now.wait(HANDSHAKE_PERIOD_S)

    # Packets ------------------------------------------------------------------

    def feed(self, data):
        packet = None
        try:
            packet = json.loads(data)
            hands = packet["hands"]
            paused = packet.get("paused") is True
            timestamp = _finite(packet["timestamp"]) if "timestamp" in packet else None
            hands = {side: self._read_hand(hands[side]) for side in ("right", "left") if side in hands}
            head = self._read_pose(packet.get("head"))
            # A paused packet says nothing about the headset.
            wear = None if paused else parse_wear(packet)
            origin = parse_origin(packet)
        except MALFORMED as error:
            self._warn("packet", f"Ignoring an invalid packet: {error!r}")
            self._feed_stops(packet)
            return
        body = self._read_body(packet.get("body"))
        now = time.monotonic()
        with self._lock:
            changed = wear not in (None, self._wear)
            if changed:
                self._wear, self._wear_changed = wear, True  # read() has to see it as well
            if paused or changed or self._is_stale(now):
                self._interrupt()
            self._last_packet = now
            self._paused = paused
            power_off = self._update_buttons(hands, paused, now, self._newly_counted(packet, "stops"))
            power_off |= self._newly_counted(packet, "power_offs") > 0
            if not paused:
                self._update_state(hands, head, timestamp)
                self._body = body
                self._measured_at = timestamp
                self._origin = origin
        if power_off:
            self._request_power_off()

    def _feed_stops(self, packet):
        """The rest of this packet cannot be used, and it does not count as a sign of life either."""
        now, power_off = time.monotonic(), False
        stop, x = _is_pressed(packet, "right", "secondaryButton"), _is_pressed(packet, "left", "primaryButton")
        with self._lock:
            self._unread_stops += max(bool(stop and not self._pressed.get("stop")), self._newly_counted(packet, "stops"))
            self._pressed["stop"] = stop or self._pressed.get("stop")
            power_off = self._newly_counted(packet, "power_offs") > 0
            if x is False:
                self._x_open_at, self._pressed["left"] = now, False
                self._held_since_interruption.discard(("left", "primary"))
            elif x and not self._pressed.get("left") and now - self._x_open_at <= STALE_AFTER_S:
                # Like the release gate, which every read() closes again while no packet counts.
                power_off = self._pressed["left"] = True
        if power_off:
            self._request_power_off()

    def _newly_counted(self, packet, name):
        """Presses since the last packet that has arrived. What the first one brings is from before this program."""
        count = packet.get(name, 0) if isinstance(packet, dict) else None
        if type(count) is not int:
            return 0
        before, self._counted[name] = self._counted.get(name, count), count
        return max(0, count - before)  # a bridge that was started again begins at 0

    def _read_hand(self, data):
        """(pose or None, buttons, tracked)"""
        buttons, pose = _parse_buttons(data["buttons"]), self._read_pose(data)
        return pose, buttons, pose is not None and data.get("tracked", True) is True

    def _read_pose(self, data):
        try:
            return _parse_pose(data)
        except MALFORMED as error:
            if not self._body_tracking:
                raise
            self._warn("pose", f"Ignoring an invalid pose: {error!r}")
            return None

    def _read_body(self, data):
        """A malformed body costs only the body: the packet may carry a press of the stop button."""
        try:
            return _parse_body(data)
        except (ValueError, KeyError, TypeError, IndexError, OverflowError) as error:
            self._warn("body", f"Ignoring an invalid body: {error!r}")
            return None

    def _warn(self, topic, message):
        """At most once per second and topic: packets arrive at the headset frame rate."""
        now = time.monotonic()
        if now - self._warned_at.get(topic, -math.inf) >= 1.0:
            self._warned_at[topic] = now
            logging.warning(message)

    def _request_power_off(self):
        if self.on_power_off is not None:
            # Not a daemon: main.py may exit on the stream error this causes, and the
            # request must still go out.
            threading.Thread(target=self._power_off, name="power_off").start()

    def _power_off(self):
        try:
            self.on_power_off()
        except Exception as error:  # noqa: BLE001 - whatever the SDK raises, input must live on
            logging.error(f"Power off failed: {error}")

    def _is_stale(self, now):
        return self._last_packet is None or now - self._last_packet > STALE_AFTER_S

    def _is_interrupted(self, now):
        return self._paused or self._is_stale(now)

    def _interrupt(self):
        self._state = {"hands": {}}
        self._body = None
        self._tracked = self._waiting_grips = frozenset()
        self._arm_release_gate()
        self._start_pressed_at = None
        self._release("right", "left", "head")
        self._released.add("torso")

    def _arm_release_gate(self):
        self._held_since_interruption = {
            (side, control) for side in ("right", "left") for control in ("primary", "grip", "stick", "click")}
        self._held_since_interruption.add(("left", "secondary"))

    def _release(self, *names):
        for name in names:
            self._released.add(name)
            self._filters[name].reset()
            if name in self._jumps:
                self._jumps[name].reset()

    def _is_blocked(self, side, control, active):
        """True while a control is still held from before an interruption."""
        if not active:
            self._held_since_interruption.discard((side, control))
        return (side, control) in self._held_since_interruption

    def _update_buttons(self, hands, paused, now, counted_stops):
        """Rising edges only: a held button is one press. Returns True for a new power-off press."""
        # A right hand that comes back with B down stops again: a press may have been missed.
        stop = "right" in hands and hands["right"][1]["secondaryButton"]
        self._unread_stops += max(bool(stop and not self._pressed.get("stop")), counted_stops)
        self._pressed["stop"] = stop
        if paused:
            return False
        power_off = False
        for side, (_, buttons, _) in hands.items():
            pressed = not self._is_blocked(side, "primary", buttons["primaryButton"]) and buttons["primaryButton"]
            if pressed and not self._pressed.get(side):
                if side == "right":
                    # A and B lie under the same thumb: a held stop button wins.
                    self._start_pressed_at = None if stop else now
                else:
                    power_off = True
            self._pressed[side] = pressed
        return power_off

    def _update_state(self, hands, head, timestamp):
        state, waiting_grips = {"hands": {}}, set()
        torso_button = "left" in hands and hands["left"][1]["secondaryButton"]
        torso_button = not self._is_blocked("left", "secondary", torso_button) and torso_button
        if not torso_button:
            self._released.add("torso")
        for side in ("right", "left"):
            pose, buttons, tracked = hands.get(side, (None, None, False))
            if pose is None or not tracked:
                self._release(side)
                self._held_since_interruption |= {(side, "grip"), (side, "click")}
            elif self._jumps[side].jumped(*pose, timestamp):
                logging.warning(f"The {side} controller pose jumped. Squeeze the grip again to continue.")
                self._release(side)
                self._held_since_interruption.add((side, "grip"))
            if buttons is None:
                continue
            grip, stick = buttons["grip"], buttons["thumbstickAxis"]
            if self._is_blocked(side, "grip", grip > GRIP_PRESSED) or not tracked:
                if grip > GRIP_PRESSED:
                    waiting_grips.add(side)
                grip = 0.0
            if self._is_blocked(side, "stick", max(map(abs, stick)) > STICK_RELEASED):
                stick = [0.0, 0.0]
            click = not self._is_blocked(side, "click", buttons["thumbstickButton"]) and buttons["thumbstickButton"]
            if grip <= GRIP_PRESSED:
                self._released.add(side)
                self._gripping.discard(side)
            elif side not in self._gripping:
                # The arm starts from this pose: what the filter still lags behind would
                # otherwise show up as arm motion.
                self._gripping.add(side)
                self._filters[side].reset()
            if pose is not None:
                place = self._filters[side].update(*pose)
            elif self._body_tracking:
                last = self._state["hands"].get(side, NEUTRAL_POSE)
                place = {"position": last["position"], "rotation": last["rotation"]}
            else:
                continue
            state["hands"][side] = {**place,
                                    "buttons": {**buttons, "grip": grip, "thumbstickAxis": stick,
                                                "thumbstickButton": click}}
        if "left" in state["hands"]:
            state["hands"]["left"]["buttons"]["secondaryButton"] = torso_button
        if head is None:
            self._release("head")
        else:
            state["head"] = self._filters["head"].update(*head)
        self._state, self._waiting_grips = state, frozenset(waiting_grips)
        self._tracked = frozenset(side for side, (_, _, tracked) in hands.items() if tracked)


def _finite(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("not a finite number")
    return value


def _parse_pose(data):
    """None for a missing pose: Unity omits it while the device is not tracked."""
    if data is None or "position" not in data or "rotation" not in data:
        return None
    position = np.array([_finite(v) for v in data["position"]])
    rotation = np.array([_finite(v) for v in data["rotation"]])
    norm = np.linalg.norm(rotation) if rotation.shape == (4,) else 0.0
    if position.shape != (3,) or not 0.5 < norm < 2.0:
        raise ValueError("malformed pose")
    return position, rotation / norm


def _parse_body(data):
    """None for a missing body. A body without one of its joints is an error."""
    if data is None:
        return None
    body = {}
    for joint in BODY_JOINTS:
        position, rotation = _parse_pose({"position": data[joint][:3], "rotation": data[joint][3:]})
        body[joint] = {"position": position.tolist(), "rotation": rotation.tolist()}
    return body


def _is_pressed(packet, side, button):
    """None without the buttons of that hand. The packet may be anything."""
    for key in ("hands", side, "buttons"):
        packet = packet.get(key) if isinstance(packet, dict) else None
    return packet.get(button) is True if isinstance(packet, dict) else None


def _parse_buttons(source):
    """Unity omits a button it cannot read."""
    buttons = {name: source.get(name) is True for name in ("primaryButton", "secondaryButton", "thumbstickButton")}
    for name in ("trigger", "grip"):
        buttons[name] = min(1.0, max(0.0, _finite(source.get(name, 0.0))))
    stick = [min(1.0, max(-1.0, _finite(v))) for v in source.get("thumbstickAxis", [0.0, 0.0])]
    if len(stick) != 2:
        raise ValueError("malformed thumbstick")
    buttons["thumbstickAxis"] = stick
    return buttons

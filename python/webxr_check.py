"""Measures what the headset really sends. Used by `python webxr_bridge.py --check`.

Pose: the angle between the browser's grip pose and its pointing ray is fixed per controller
type. webxr_packet.py assumes the one of the Quest Touch controllers; another angle means that
arms would move at a tilt.

Slide: squeeze a grip, move the hand about 30 cm forward and release. The reported direction is
the one in which main.py would move the arm. It follows how the controller is held.
"""
from collections import deque

import numpy as np

from webxr_packet import GRIP, controller_pose, parse_pose

REPORT_PERIOD_S = 5.0
SHORTEST_SLIDE_M = 0.10
# Pitch and outward yaw of the ray seen from the grip pose, as recorded in Meta's WebXR emulator.
TOUCH_RAY_PITCH_DEG, TOUCH_RAY_YAW_DEG = -45.0, 7.0
RAY_TOLERANCE_DEG = 5.0
# Robot axes (x forward, y left, z up) from WebXR axes (x right, y up, z backward).
ROBOT_FROM_WEBXR = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def arm_motion(start, end):
    """The direction in which main.py moves the arm: measured in the controller's start frame."""
    (start_position, start_rotation), (end_position, _) = start, end
    return ROBOT_FROM_WEBXR @ start_rotation.inv().apply(end_position - start_position)


def ray_angles(grip, ray):
    """Pitch and yaw in degrees from the grip pose to the pointing ray."""
    x, y, z = grip[1].inv().apply(ray[1].apply([0.0, 0.0, -1.0]))
    return np.degrees([np.arctan2(y, -z), np.arctan2(-x, np.hypot(y, z))])


def ray_fits(pitch, yaw):
    """True for the pose of the Quest Touch controllers."""
    return (abs(pitch - TOUCH_RAY_PITCH_DEG) < RAY_TOLERANCE_DEG
            and abs(abs(yaw) - TOUCH_RAY_YAW_DEG) < RAY_TOLERANCE_DEG)


class HeadsetCheck:
    label = None  # what --log adds to a frame; body_check.py uses it

    def __init__(self, print_line=print):
        self.message = "Squeeze a grip, move the hand 30 cm forward, release."
        self._print = print_line
        self._arrivals, self._ages = [], []
        self._angles = {side: deque(maxlen=500) for side in ("right", "left")}
        self._slides = {}
        self._next_report = None
        self._last_arrival = None

    def describe(self, user_agent):
        """What --log records about a connection."""
        return None

    def event(self, reason):
        """May return a record for --log; body_check.py uses it."""
        self._print(f"input paused: {reason}")
        if reason != "no input":  # a stalled network belongs into the gaps, a pause does not
            self._last_arrival = None
        self._slides.clear()

    def add(self, frame, now, age):
        if self._last_arrival is not None:
            self._arrivals.append(now - self._last_arrival)
        self._last_arrival = now
        self._ages.append(age)
        for side, hand in frame["hands"].items():
            if side in self._angles and hand["tracked"] is True and hand["grip"] is not None:
                self._add_hand(side, hand)
        self._next_report = self._next_report or now + REPORT_PERIOD_S
        if now >= self._next_report:
            self._report()
            self._next_report = now + REPORT_PERIOD_S

    def _add_hand(self, side, hand):
        grip = parse_pose(hand["grip"])
        if hand.get("ray") is not None:
            self._angles[side].append(ray_angles(grip, parse_pose(hand["ray"])))
        pose = controller_pose(grip)
        if hand["buttons"][GRIP][1] > 0.8:
            start, _ = self._slides.setdefault(side, (pose, pose))
            self._slides[side] = start, pose
        elif side in self._slides:
            self._finish_slide(side, *self._slides.pop(side))

    def _finish_slide(self, side, start, end):
        motion = arm_motion(start, end) * 100
        length = np.linalg.norm(motion)
        if length < SHORTEST_SLIDE_M * 100:
            return
        error = np.degrees(np.arccos(np.clip(motion[0] / length, -1, 1)))
        self.message = (f"{side}: arm would move [{motion[0]:+.0f}, {motion[1]:+.0f}, {motion[2]:+.0f}] cm "
                        f"(forward, left, up), {error:.0f} deg off straight ahead")
        self._print(self.message)

    def _report(self):
        if not self._arrivals:
            return
        gaps, ages = np.array(self._arrivals) * 1000, np.array(self._ages) * 1000
        line = (f"{1000 / gaps.mean():5.1f} frames/s | gap ms p50 {np.median(gaps):.0f} p99 {np.percentile(gaps, 99):.0f} "
                f"max {gaps.max():.0f} | age ms p50 {np.median(ages):.0f} p99 {np.percentile(ages, 99):.0f}")
        for side, angles in self._angles.items():
            if angles:
                pitch, yaw = np.median(angles, axis=0)
                line += f" | {side} pose {'OK' if ray_fits(pitch, yaw) else 'UNEXPECTED'} (ray {pitch:+.1f}, {yaw:+.1f} deg)"
        self._print(line)
        self._arrivals, self._ages = [], []

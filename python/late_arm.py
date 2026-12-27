"""An arm is soft and comes late: where it stops when it no longer follows, and when it has to stop at the torso."""
import math
from collections import deque
from typing import Optional

import numpy as np

from body_command import motion_between, pose_towards

# A hand that no longer follows can have its last target 30 cm ahead. It stops this far ahead of where it is. In the
# simulator it swung back from a nearer place.
STOP_AHEAD_M, STOP_AHEAD_TURN = 0.08, np.deg2rad(15)
# A hand that has arrived keeps its target: a loaded arm hangs below it, and would sink farther with a nearer one.
ARRIVED_S, ARRIVED_M, ARRIVED_TURN = 0.3, 0.015, np.deg2rad(3)

# The targets keep more distance from the torso, but the arm takes its own way to them. After a stop it goes on for about
# the time given here, so a fast one is stopped earlier.
BRAKES_WITHIN_M, BRAKING_S, CLOSING_SPEED = 0.03, 0.1, 0.03  # m, s, m/s
# Each stop starts the arm anew from where it is, so an arm that only trembles must not cause one after the other.
CLOSES_AGAIN_M, FREE_AGAIN_M, PAUSE_S = 0.007, 0.015, 0.1
LED_AWAY_M = 0.01  # more than a hand that is held still trembles
# Where the elbow is at the torso, hardly any motion of the hand leads away from there, so a stop does not last longer.
HOLDS_S = 1.0


class HandStop:
    """Finds the place where a hand stops that no longer follows the operator."""

    def __init__(self):
        self._followed = deque()  # (time, measured pose, target) of the last moment

    def forget(self) -> None:
        self._followed.clear()

    def follows(self, measured: np.ndarray, target: np.ndarray, now: float) -> None:
        """Call with every target of a hand that follows."""
        self._followed.append((now, np.array(measured), target))
        while now - self._followed[0][0] > ARRIVED_S:
            self._followed.popleft()

    def stop(self, measured: np.ndarray) -> Optional[np.ndarray]:
        """The pose to hold, or None when the hand has been told to stop already."""
        if not self._followed:
            return None
        _, measured_before, target_before = self._followed[0]
        target = self._followed[-1][2]
        self.forget()
        for now, before in ((measured, measured_before), (target, target_before)):
            shift, turn = motion_between(before, now)
            if np.linalg.norm(shift) > ARRIVED_M or np.linalg.norm(turn) > ARRIVED_TURN:
                return pose_towards(measured, target, STOP_AHEAD_M, STOP_AHEAD_TURN)
        return target


class TorsoBarrier:
    """Tells when an arm that follows is about to touch the torso, and holds its hand there for a moment, or until it is
    led away.
    """

    def __init__(self):
        self.forget()

    def forget(self) -> None:
        self.holds = False
        self._last: Optional[tuple] = None  # (time, distance)
        self._stopped_at, self._farthest_since = -math.inf, math.inf

    def stops(self, distance: float, now: float) -> bool:
        """Call in every period with the measured distance between the arm and the torso. True: stop it where it is."""
        last, self._last = self._last, (now, distance)
        self._farthest_since = max(self._farthest_since, distance)
        if distance > BRAKES_WITHIN_M + FREE_AGAIN_M:
            self.holds, self._farthest_since = False, math.inf
        if now - self._stopped_at > HOLDS_S:
            self.holds = False
        if last is None:
            return False
        closing = (last[1] - distance) / max(now - last[0], 1e-3)
        if closing <= CLOSING_SPEED or distance - closing * BRAKING_S >= BRAKES_WITHIN_M:
            return False
        if distance >= self._farthest_since - CLOSES_AGAIN_M or now - self._stopped_at <= PAUSE_S:
            return False
        self.holds, self._stopped_at, self._farthest_since = True, now, distance
        return True

    def target(self, wanted: np.ndarray, held: np.ndarray, away: np.ndarray) -> np.ndarray:
        """Where the hand goes: to `held`, its place at the chest, while it is stopped and not led `away` from there."""
        if self.holds and (wanted[:3, 3] - held[:3, 3]) @ away > LED_AWAY_M:
            self.holds = False
        return held if self.holds else wanted

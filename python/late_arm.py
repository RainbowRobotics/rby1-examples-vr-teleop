"""An arm is soft and comes late: where it stops when it no longer follows."""
from collections import deque
from typing import Optional

import numpy as np

from body_command import motion_between, pose_towards

# A hand that no longer follows can have its last target 30 cm ahead. It stops this far ahead of where it is. In the
# simulator it swung back from a nearer place.
STOP_AHEAD_M, STOP_AHEAD_TURN = 0.08, np.deg2rad(15)
# A hand that has arrived keeps its target: a loaded arm hangs below it, and would sink farther with a nearer one.
ARRIVED_S, ARRIVED_M, ARRIVED_TURN = 0.3, 0.015, np.deg2rad(3)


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

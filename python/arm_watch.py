"""Listens to what the robot reports about an arm: closes its limits and notices what the operator has to know."""
import math
from typing import Optional

import numpy as np

from arm_limits import ArmLimits
from command_feedback import ArmReport

# The robot stops at 10000. In the simulator an arm on its way there passed 2000 only 0.13 to 0.23 s earlier, so this
# explains a fault more often than it prevents one. It stays long enough to be read.
NEAR_SINGULAR_ABOVE, WARNING_S = 2000.0, 2.0
# A soft arm is this far behind a hand that moves with 0.2 m/s, but not for this long after the hand has stopped.
LEFT_BEHIND_M, LEFT_BEHIND_S = 0.05, 0.5
# A hand behind or above the shoulder can turn the whole upper arm over: arm_0 or arm_2 is then near half a turn, and the
# robot does not find the way back while the hand goes on. A raised arm looks the same, but its hand is at its target.
TURNED_OVER = {0: math.radians(150), 2: math.radians(130)}
TURNED_OVER_M, TURNED_OVER_S = 0.10, 2.0


class Lasting:
    """Something that only counts when it has gone on for a while."""

    def __init__(self, longer_than_s: float):
        self._longer_than_s = longer_than_s
        self._since: Optional[float] = None

    def update(self, holds: bool, now: float) -> None:
        if not holds:
            self._since = None
        elif self._since is None:
            self._since = now

    def __call__(self, now: float) -> bool:
        return self._since is not None and now - self._since > self._longer_than_s


class ArmWatch:
    def __init__(self, limits: ArmLimits):
        self.limits = limits
        self.keeps_brake = False  # a joint is held back until the next command stream, see ArmLimits.keeps_brake()
        self._near_singular_at = -math.inf
        self.forget()

    def forget(self) -> None:
        """A new stream, or a new beginning in it: nothing is planned yet."""
        self._report: Optional[ArmReport] = None
        self._planned_change = np.zeros(7)  # since the report before
        self._reported_at = -math.inf
        self.left_behind = Lasting(LEFT_BEHIND_S)  # at the end of its range, it cannot bring the hand to its target
        self.turned_over = Lasting(TURNED_OVER_S)

    def before_command(self, measured: np.ndarray, starts: bool, now: float) -> None:
        """Sets the limits of the next command. `starts`: the robot will plan from the measured joints again."""
        if starts:
            self.keeps_brake = self._report is not None and any(
                self.limits.keeps_brake(planned, measured)
                for planned in (self._report.planned, self._report.planned + self._planned_change))
            self.limits.start(measured)
            self.forget()
        elif self._report is not None:
            self.limits.close_behind(self._report.planned, now - self._reported_at)

    def answered(self, report: Optional[ArmReport], hand_off_m: float, now: float) -> None:
        """`hand_off_m`: how far the measured hand is from the target that was sent."""
        if report is None:
            return
        if self._report is not None:
            self._planned_change = report.planned - self._report.planned
        self._report, self._reported_at = report, now
        if report.manipulability > NEAR_SINGULAR_ABOVE:
            self._near_singular_at = now
        self.left_behind.update(self.limits.is_reached(report.planned) and hand_off_m >= LEFT_BEHIND_M, now)
        half_a_turn = any(abs(report.planned[joint]) > angle for joint, angle in TURNED_OVER.items())
        self.turned_over.update(half_a_turn and hand_off_m >= TURNED_OVER_M, now)

    def near_singular(self, now: float) -> bool:
        return now - self._near_singular_at < WARNING_S

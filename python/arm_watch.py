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


class ArmWatch:
    def __init__(self, limits: ArmLimits):
        self.limits = limits
        self._near_singular_at = -math.inf
        self.forget()

    def forget(self) -> None:
        """A new stream: nothing is planned yet."""
        self._report: Optional[ArmReport] = None
        self._reported_at = -math.inf
        self._behind_since: Optional[float] = None

    def before_command(self, measured: np.ndarray, starts: bool, now: float) -> None:
        """Sets the limits of the next command. `starts`: the robot will plan from the measured joints again."""
        if starts:
            self.limits.start(measured)
            self.forget()
        elif self._report is not None:
            self.limits.close_behind(self._report.planned, now - self._reported_at)

    def answered(self, report: Optional[ArmReport], hand_off_m: float, now: float) -> None:
        """`hand_off_m`: how far the measured hand is from the target that was sent."""
        if report is None:
            return
        self._report, self._reported_at = report, now
        if report.manipulability > NEAR_SINGULAR_ABOVE:
            self._near_singular_at = now
        if not self.limits.is_reached(report.planned) or hand_off_m < LEFT_BEHIND_M:
            self._behind_since = None
        elif self._behind_since is None:
            self._behind_since = now

    def near_singular(self, now: float) -> bool:
        return now - self._near_singular_at < WARNING_S

    def left_behind(self, now: float) -> bool:
        """The arm is at the end of its range and cannot bring the hand to its target."""
        return self._behind_since is not None and now - self._behind_since > LEFT_BEHIND_S

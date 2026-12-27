"""What --body_tracking does after the robot has stopped following although nobody has pressed right B."""
import logging
import math
from collections import deque
from typing import Optional

from command_feedback import ALL_PARTS
from control_mode import ControlLoss
from settings import Settings
from trunk import STRETCH_ARMS

# The robot ends the command of a part now and then without a reason in the motion: less than once per minute in the
# simulator. More often there is a reason, which a new stream does not take away.
RESTARTS_PER_MINUTE = 3
# A part goes on by itself after such an end only if it was this close to its target. That is how far a soft arm is
# behind a hand that moves with 0.4 m/s. What is farther off is held back by something, and would jump there.
GOES_ON_WITHIN_M, GOES_ON_WITHIN_TURN = 0.10, math.radians(30)
OPERATORS_NAMES = {"mobility": "base"}  # of parts that the robot calls differently

# Somebody has ended the control, or has it, or the robot is not ready for another reason: it tells no difference.
CONTROL_TAKEN = "The robot does not listen to this program any more. Somebody else may control it. " + STRETCH_ARMS
FAULT = f"The robot has stopped itself with a fault. Look at the robot. {STRETCH_ARMS} to reset the fault and start again"
SINGULARITY_FAULT = "An arm came to a posture that the robot does not allow. " + FAULT
START_INTERRUPTED = "The start was broken off: the headset was paused or its connection was lost. " + STRETCH_ARMS
WEAR_CHANGED = "The way to wear the headset has changed. " + STRETCH_ARMS


class Recovery:
    """Decides whether teleoperation goes on with a new command stream, and otherwise what the operator is told.

    The causes come from the robot's answers, from its control manager and from the headset, and may come together. So
    one place decides, without a robot or a clock of its own: tests/test_recovery.py has the table of all cases.
    """

    def __init__(self):
        self._restarted_at = deque(maxlen=RESTARTS_PER_MINUTE)
        self.begin()

    def begin(self) -> None:
        """Right A: what was before counts no longer."""
        self.reason: Optional[str] = None  # why teleoperation has ended or did not begin
        self.stopped_itself = False  # the reason is that of a stop which nobody has asked for here
        self.fault_told = False
        self.wear_changed = False  # nothing goes on after that
        self._ended_parts = frozenset()
        self._goes_on = False  # the next stream replaces one that the robot has ended, or this program itself
        self._all_go_on = False  # this program: nothing has kept a part from its target
        self._restarted_at.clear()

    def refuse(self, reason: Optional[str]) -> None:
        """Right A could not start teleoperation. None: it did."""
        self.reason, self.stopped_itself = reason, False

    def start_broken_off(self, by_operator: bool, wear_changed: bool) -> None:
        """The motion to the ready pose has ended without a start. A fault has told its reason already."""
        if self.reason is None and not by_operator:
            self.refuse(WEAR_CHANGED if wear_changed else START_INTERRUPTED)

    def answered(self, ended_parts: frozenset) -> bool:
        """The robot's answer to a command. False when the stream cannot go on, and control_lost() has to decide."""
        self._ended_parts = ended_parts
        return not (ended_parts or self.wear_changed)

    def control_lost(self, why: ControlLoss, near_singular: bool, now: float) -> bool:
        """Whether a new stream is wanted. If not, `reason` says why."""
        if why is ControlLoss.FAULT:  # first, because it means more than all the others
            self.fault_told = True
            return self._stop(SINGULARITY_FAULT if near_singular else FAULT)
        if self.wear_changed:
            return self._stop(WEAR_CHANGED)
        # The robot does not end all parts by itself.
        if why is ControlLoss.TAKEN or self._ended_parts == ALL_PARTS:
            return self._stop(CONTROL_TAKEN)
        ended = ", ".join(sorted(OPERATORS_NAMES.get(part, part) for part in self._ended_parts))
        if len(self._restarted_at) == RESTARTS_PER_MINUTE and now - self._restarted_at[0] < 60:
            return self._stop(f"The robot stopped following: {ended}. {STRETCH_ARMS}")
        logging.warning(f"The robot has ended the command of {ended} by itself. Opening a new command stream.")
        self._restarted_at.append(now)
        self._goes_on = True
        return True

    def renew(self) -> None:
        """This program replaces a stream that the robot still follows. That does not count as one of the restarts."""
        self._goes_on = self._all_go_on = True

    def _stop(self, reason: str) -> bool:
        self.reason, self.stopped_itself = reason, True
        return False

    def parts_that_go_on(self, off_target: dict, silent_s: float) -> set:
        """A new stream is there: what follows the operator without a new squeeze.

        `off_target` is how far each part that still follows is from its target (m, rad), and `silent_s` the time since
        the last command: after a frozen program the operator's hands may be anywhere.
        """
        goes_on, all_go_on = self._goes_on, self._all_go_on
        self._goes_on = self._all_go_on = False
        if not goes_on or silent_s > Settings.mobile_control_hold_time:
            return set()
        parts = {part for part, (distance, turn) in off_target.items()
                 if all_go_on or distance < GOES_ON_WITHIN_M and turn < GOES_ON_WITHIN_TURN}
        logging.warning(f"A new command stream is open. Still following: {', '.join(sorted(parts)) or 'nothing'}")
        return parts

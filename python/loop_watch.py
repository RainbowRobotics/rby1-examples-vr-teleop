"""Notices from outside when the control loop stands still, tells the operator, and lets right B work all the same.

Some calls of the SDK wait for the robot without a deadline. The loop stands still meanwhile, and without this the page
would go on showing what the loop has reported last, while nobody reads the stop button.
"""
import logging
import threading
import time
from typing import Callable

from vr_input import VRInput

# The commands of the arms expire after this time too. A shorter one would also report a robot that takes a moment.
SILENT_S = 1.0
PERIOD_S = 0.05

NO_ANSWER = "The program on the PC stands still. Press B to end the control of the robot"
ENDING = "B was pressed, but the robot does not answer. If it moves, use its emergency stop"
ENDED = "B has ended the control of the robot. If the program does not go on, start it again"


class LoopWatch:
    """Runs in a thread of its own, beside the control loop. It never sends a motion."""

    def __init__(self, vr_input: VRInput, cancel_control: Callable[[], bool]):
        self._vr_input, self._cancel_control = vr_input, cancel_control
        self._stands_still = False
        self._number = 0  # of this standstill
        self._ended_in = 0  # the number of the last one whose right B has ended the control: an answer may come late
        self._stops = 0  # presses of right B that were passed on to the robot since the loop stands still

    def start(self) -> None:
        threading.Thread(target=self._run, name="loop_watch", daemon=True).start()

    def _run(self) -> None:
        while not self._vr_input.closed:
            self.check()
            time.sleep(PERIOD_S)

    def check(self) -> None:
        if not self._vr_input.is_unread_for(SILENT_S):
            if self._stands_still:
                logging.warning("The control loop goes on.")
                self._vr_input.set_alarm(None)
                self._stands_still = False
                self._stops = 0
            return
        if not self._stands_still:
            logging.error("The control loop stands still.")
            self._stands_still = True
            self._number += 1
        stops = self._vr_input.unread_stops
        if stops > self._stops:
            self._stops = stops
            # In a thread, because this call has no deadline either.
            threading.Thread(target=self._end_control, args=(self._number,), name="end_control", daemon=True).start()
        self._vr_input.set_alarm(ENDED if self._ended_in == self._number else ENDING if self._stops else NO_ANSWER)

    def _end_control(self, number: int) -> None:
        logging.warning("Right B button pressed. Ending the control of the robot.")
        try:
            if self._cancel_control():
                self._ended_in = max(self._ended_in, number)
        except Exception as error:  # noqa: BLE001 - whatever the SDK raises, the next press must work again
            logging.error(f"The robot has not ended the control: {error}")

"""What main.py expects from a way of controlling the robot, and what it promises in return."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Optional

import numpy as np

from vr_input import OperatorInput


@dataclass(frozen=True)
class RobotState:
    """One measurement of the robot. Not part of VRControlState, whose fields other programs unpickle."""

    joint_positions: np.ndarray
    odometry: np.ndarray  # pose of the base on the floor, a 3x3 SE(2) matrix
    received_at: float  # time.monotonic()


class ControlLoss(Enum):
    """Why the robot no longer does what the stream asks for although nobody has pressed stop."""

    PART = "the robot has ended the command of one of its parts"
    TAKEN = "the robot takes no commands from this program, for example because somebody else has ended its control"
    FAULT = "the robot has stopped itself with a minor fault"


class StartCancelled(Exception):
    """The operator pressed stop or the headset link was lost while a mode was starting."""


class ControlMode(ABC):
    """Turns the operator's input into robot commands.

    Strategy pattern: main.run() alone owns the robot connection, the buttons, the grippers and the command
    stream, so every mode stops in the same way and a new one cannot weaken the safety rules.

    Order of the calls: observe() in every tick; idle() until right A is pressed; start(), and if it succeeds
    stream_started() and then step() in every tick, with command() and command_sent() after every
    `send_every`-th step(). stopped() ends it, and idle() follows again.
    """

    tick_s: float = 0.1
    # step() may run more often than the robot gets a command.
    send_every: int = 1
    state_rate_hz: float = 10.0
    # A late tick is followed by a whole free period, or with True by shorter ones that keep the average rate.
    keeps_pace: bool = False
    # True: control_lost() may ask for a new command stream, right A resets a minor fault, and the stream with the
    # robot's state is opened again. False: the first stops teleoperation, the second ends the program, and the state
    # stays as it is.
    recovers: bool = False

    # Shown to the operator while it is set, for example why start() refused.
    note: Optional[str] = None
    # Whether `note` says why teleoperation has ended although nobody here has asked for it.
    explains_stop: bool = False
    # Whether the base repeats the operator's steps, for a mode that can do that, and how often that has ended, or was
    # refused, without the operator.
    base_follows: Optional[bool] = None
    base_losses: int = 0
    # Whether the operator knows of the minor fault that holds the robot now. Right A does not reset it before that.
    fault_told: bool = False
    # Read after command_sent(): the mode asks for a new command stream although the robot follows this one.
    wants_new_stream: bool = False

    @classmethod
    def check_robot(cls, robot) -> None:
        """Called once after the connection, before the robot is powered. sys.exit() refuses this robot."""

    @classmethod
    def create(cls, rby, args, robot, joint_names: list, vr_state) -> "ControlMode":
        """Factory method: a mode that has to know more about the robot than its dynamics asks for it here."""
        return cls(rby, args, robot.get_dynamics(), joint_names, vr_state)

    def observe(self, operator: OperatorInput) -> None:
        """Sees each OperatorInput first, also those that step() never gets: its events are reported only once."""

    def idle(self, operator: OperatorInput, state: RobotState) -> None:
        """A tick without teleoperation. Nothing is sent to the robot."""

    def start(self, operator: OperatorInput, read_state: Callable[[], RobotState],
              next_operator: Callable[[], OperatorInput], move_to_ready_pose: Callable[[], bool]) -> bool:
        """Right A was pressed. Teleoperation begins only if this returns True.

        move_to_ready_pose() blocks, and returns False if the operator stopped it. To refuse without a motion,
        set `note` and return False before calling it. read_state() gives the newest state, also after the motion.

        The control loop stands still meanwhile, so a mode that needs time or fresh input must wait with
        next_operator(), never with a sleep: it cancels an earlier command stream, waits for the next tick, passes
        its input to observe() and returns it. It raises StartCancelled after a stop, a lost headset link or a change
        of how the headset is worn; let that pass, main.run() handles it and calls stopped().
        """
        return move_to_ready_pose()

    def stream_started(self) -> None:
        """The robot listens to a new command stream: after a start, a late control loop, control_lost() or
        `wants_new_stream`.

        The next step() begins from the measured pose; targets of an earlier stream no longer hold, except for a part
        that rests.
        """

    @abstractmethod
    def step(self, operator: OperatorInput, state: RobotState) -> None:
        """A tick of teleoperation. It also runs while the robot does not accept a stream yet."""

    @abstractmethod
    def command(self):
        """The rby.ComponentBasedCommandBuilder to send now."""

    def command_sent(self, feedback) -> bool:
        """Gets the robot's answer to command(), an rby.RobotCommandFeedback: see command_feedback.finished_parts().

        Returning False stops teleoperation; `note` can say why. With `recovers`, control_lost() is asked first.
        """
        return True

    def control_lost(self, why: ControlLoss) -> bool:
        """The robot no longer follows. Only called with `recovers`, also in start() and, for a fault, after idle().

        Returning True asks for a new stream. step() goes on until stream_started() tells that it is there. Returning
        False stops teleoperation; `note` can say why.
        """
        return False

    def describe_targets(self) -> Optional[str]:
        """What a dry run prints about once per second in place of a motion. None prints that nothing is sent."""
        return None

    def stopped(self) -> None:
        """Teleoperation was stopped or did not start. The command stream is already cancelled."""

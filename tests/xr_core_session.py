"""An operator, a robot that follows and the teleoperation core, one 60 Hz tick at a time. No threads, no waiting.

    s = CoreSession(torso_engage="always")
    s.start()
    command = s.hold(1.0, right_squeeze=1.0)

`step` replaces the core by anything with the same signature, for example an adapter around it.
"""
import numpy as np

from fake_robot import LEFT_ARM, READY_POSES, RIGHT_ARM, TORSO
from rby1_xr_teleop.core import XrTeleopCore
from rby1_xr_teleop.scripted import HAND_OUT, HAND_REST, FollowingRobot, Operator
from rby1_xr_teleop.settings import XrTeleopSettings
from rby1_xr_teleop.state import RobotInfo, RobotState

DT = 1 / 60
GRIPS = {"right_squeeze": 1.0, "left_squeeze": 1.0}
NO_GRIPS = {"right_squeeze": 0.0, "left_squeeze": 0.0}


def ready_state(**changes):
    fields = {"torso": READY_POSES[TORSO], "right_ee": READY_POSES[RIGHT_ARM], "left_ee": READY_POSES[LEFT_ARM],
              "head_q": np.array([0.0, 0.85]), "right_q": np.zeros(7), "left_q": np.zeros(7), "odometry": np.eye(3)}
    return RobotState(**{**fields, **changes})


class CoreSession:
    def __init__(self, *, step=None, state=None, info=None, follow=1.0, **settings):
        """`follow` is the part of the remaining distance the robot covers per tick."""
        self.operator = Operator()
        self.robot = FollowingRobot(state or ready_state(), dt=DT, follow=follow)
        self.core = XrTeleopCore(XrTeleopSettings(**settings), info or RobotInfo())
        self.core.reset(self.robot.state)
        self.step = step or self.core.step
        self.now = 0.0
        self.commands = []

    def tick(self, **operator):
        """One tick after changing these fields of the operator, who keeps them."""
        for name, value in operator.items():
            if not hasattr(self.operator, name):
                raise AttributeError(f"the operator has no {name}")
            setattr(self.operator, name, value)
        self.now += DT
        command = self.step(self.operator.xr_frame(), self.robot.state, self.now)
        self.robot.apply(command)
        self.commands.append(command)
        return command

    def hold(self, seconds, **operator):
        command = self.tick(**operator)
        for _ in range(round(seconds / DT) - 1):
            command = self.tick()
        return command

    def move(self, seconds, **targets):
        """Moves these fields of the operator in a straight line."""
        start = {name: np.asarray(getattr(self.operator, name), dtype=float) for name in targets}
        ticks = round(seconds / DT)
        for i in range(1, ticks + 1):
            values = {name: value + (np.asarray(targets[name]) - value) * i / ticks for name, value in start.items()}
            command = self.tick(**{name: float(v) if v.ndim == 0 else tuple(v) for name, v in values.items()})
        return command

    def press_a(self):
        """Right A, seen as a new press even if it was held before."""
        self.tick(right_a=False)
        command = self.tick(right_a=True)
        self.operator.right_a = False
        return command

    def start(self):
        """Arms straight out, right A, hands back to rest. The core follows from the next squeeze."""
        self.hold(0.6, right_hand=HAND_OUT, left_hand=HAND_OUT)
        self.press_a()
        assert self.core.started
        return self.move(0.4, right_hand=HAND_REST, left_hand=HAND_REST)

    def reset_at(self, state):
        """The robot was moved by somebody else, for example to its ready pose, and the core starts over from there."""
        self.robot.state = state
        self.core.reset(state)

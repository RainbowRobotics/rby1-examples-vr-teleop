"""Where --body_tracking measures the operator's trunk: at the tracked body, or at a headset that hangs from the neck.

Strategy pattern: BodyControl has one set of rules for losses, squeezes and turns, and asks the trunk only for what
differs, so that no rule can be forgotten in one of the two ways to wear the headset.
"""
import math
from abc import ABC, abstractmethod
from dataclasses import replace
from typing import Callable, Optional

import numpy as np
from scipy.spatial.transform import Rotation

from body_input import (CORE_JOINTS, BodyGuard, CarriedAway, HeadsetGuard, TrackingGuard, body_facing, body_pose, body_state,
                        body_yaw, controller_state, head_state)
from grip_control import heading
from rby1_xr_teleop.core import XrTeleopCore
from rby1_xr_teleop.gating import Gates
from rby1_xr_teleop.retargeters import wrap_pi
from rby1_xr_teleop.settings import XrTeleopSettings
from rby1_xr_teleop.so3 import quat_from_matrix
from rby1_xr_teleop.state import RobotInfo, RobotState
from rby1_xr_teleop.xr_frame import HeadState, XRFrame, rotate_frame_about_z
from torso_reference import HIP_BELOW_CHEST_M, HIP_BELOW_NECK_HEADSET_M, Approach, TorsoReference
from vr_input import GRIP_PRESSED, OperatorInput

# Each hand has to be this far in front of the headset at right A. Hands that hang down are behind it, and the robot
# would bow backwards. Arms of 0.52 m and more pass, also 12 deg off straight. A hand that hangs is at 0.12 m at most,
# but its middle with a stretched arm can be at 0.3 m, so the middle alone says nothing.
MIN_ARM_OUT_M = 0.25
# The front is the direction from the headset to the hands. It is wrong when both arms point beside the chest or the
# headset is not at the neck, and then a bow would lean the robot sideways. The line between the hands gives the front
# a second time. The limit refuses arms that are 30 deg beside the chest, and about 3 % of careless good starts (arms
# up to 20 deg off, one stretched 8 cm farther). Hands that are close together have no such line.
MAX_FRONT_ERROR = math.radians(25)
MIN_HANDS_APART_M = 0.15
# At a squeeze after a turn the hands only have to be somewhere before the chest.
MAX_HANDS_OFF_FRONT, MIN_HANDS_OUT_M = math.radians(45), 0.05
# How far a headset at the neck is before the axis that the operator turns about. Assumed, not measured. An error of
# 5 cm shifts the base by 2.6 cm in a turn of 30 deg.
HEADSET_BEFORE_AXIS_M = 0.15
# Stretched arms are at the height of the shoulders, at most this far above a headset that hangs from the neck.
MAX_HANDS_ABOVE_HEADSET_M = 0.45
# Between the two right A. Farther off, the operator is bent or the headset has moved on the chest.
MAX_TILT_CHANGE = math.radians(15)

STRETCH_ARMS = "Stretch both arms straight forward, then press A"
NO_FRONT = ("The robot cannot tell where you face. Stretch both arms straight ahead, your hands as far apart as your "
            "shoulders, then press A")
STAND_UPRIGHT = "Stand upright. " + STRETCH_ARMS
TOO_LOW = "The headset is too low. Hang it around your neck, stand upright and try again"
HANDS_ABOVE_HEADSET = ("Your hands are too high, or the headset is too low. Hang it around your neck, and hold your hands "
                       "at the height of your shoulders. " + STRETCH_ARMS)
LIFTED = "The headset was lifted. Hang it around your neck. " + STRETCH_ARMS
CARRIED_AWAY = ("The headset has moved away from your hands. Hang it around your neck. " + STRETCH_ARMS)
OTHER_ORIGIN = "VR was started again or its view was reset. Hang the headset around your neck. " + STRETCH_ARMS


class TurnableCore(XrTeleopCore):
    """The core takes the operator's forward direction only at right A. This one can also turn it later.

    And its torso does not drift: see torso_reference.py.
    """

    hip_below_m = HIP_BELOW_CHEST_M  # below the pose that moves the torso

    def __init__(self, settings: XrTeleopSettings, robot: RobotInfo):
        super().__init__(settings, robot)
        self._torso_reference, self._approach = TorsoReference(self.hip_below_m), None
        self._torso_sent: Optional[np.ndarray] = None

    def reset(self, state: RobotState) -> None:
        super().reset(state)
        self._torso_reference.forget()
        self._approach = None

    def torso_was_sent(self, pose: np.ndarray) -> None:
        """Where the torso rests or goes to, in the base frame. Before every step(), or the measured torso counts."""
        self._torso_sent = pose

    def _operator_turn(self, frame: XRFrame) -> float:
        """How far the operator is turned against the forward direction (rad, to the left)."""
        return body_yaw(frame.body)

    def _update_torso(self, frame: XRFrame, snap: RobotState, gates: Gates) -> None:
        clutch = self._clutch["torso"]
        followed = clutch is not None and clutch.engaged
        super()._update_torso(frame, snap, gates)
        if clutch is None or not clutch.engaged:
            self._approach = None
            return
        now = self._last_tick_t
        if not followed:
            chest = self._torso_driver_pose(frame)
            rest = snap.torso if self._torso_sent is None else self._torso_sent
            target = self._torso_reference.begin(chest, self._operator_turn(frame), rest)
            clutch.engage(chest[:3, 3], quat_from_matrix(chest[:3, :3]), target)
            self._approach = Approach(rest, target, now)
        self._torso_target = self._approach.pose(clutch.last_commanded, now)

    def turn_operator(self, by: float) -> None:
        """Everything goes on as if the operator had turned by this angle (rad, to the left) on the spot.

        The core does the same while the base follows the operator's turn, so what it has measured stays valid.
        """
        self._frame.yaw += by
        self._on_operator_frame_changed(turned_by=by)
        self._last_frame = rotate_frame_about_z(self._last_frame, by)

    @property
    def drives_with_operator(self) -> bool:
        """Whether the base follows the operator's steps and turns."""
        return self._body_drive is not None

    def _gates(self) -> Gates:
        """The core also wants a grip for this. Here X alone switches it: see BodyControl._switch_base()."""
        gates, settings = super()._gates(), self.settings
        may_drive = self._mode().active and settings.use_mobile_base and settings.body_drive_enabled
        return replace(gates, body_drive=may_drive, base=gates.base or may_drive and self.drives_with_operator)


class Trunk(ABC):
    """One way to wear the headset, with the core that works for it."""

    wear: str
    sees_body: bool  # and with it the operator's elbows
    not_seen: str
    lost: str
    warning: str
    arm_grace_s: float  # how long an arm goes on without the shoulder it is measured from
    moves_base = False  # whether the base follows it now, which needs no held button

    def __init__(self, core: TurnableCore, guard: TrackingGuard):
        self.core, self.guard = core, guard

    @abstractmethod
    def observe(self, operator: OperatorInput, now: float) -> bool:
        """Sees every input. True when a usable trunk was lost."""

    @abstractmethod
    def devices(self, operator: OperatorInput, arms_in_grace) -> dict:
        """The headset and the body for the core. `arms_in_grace` must not get a new shoulder."""

    @abstractmethod
    def let_torso_follow(self, follows: bool) -> None:
        """Decides in every tick, before the core's step()."""

    @abstractmethod
    def turn(self) -> float:
        """How far the operator is turned against the forward direction (rad, to the left), or NaN."""

    def shows_the_front(self) -> bool:
        """Whether turn() can be trusted to be the way the operator faces, also after a large turn."""
        return True

    def misplaced(self) -> Optional[str]:
        """Why nothing may begin to follow although the trunk is tracked, or None."""
        return None

    def followed(self, anything: bool) -> None:
        """Whether anything follows the operator."""

    # The core gets right A twice, before and after the motion to the ready pose.

    def refuses_start(self, frame: XRFrame) -> Optional[str]:
        """Why the first right A cannot work, beyond what the core notices itself, or None."""
        return None

    def first_right_a_done(self) -> None:
        """The core has started from stretched arms."""

    def robot_has_moved(self) -> None:
        """The motion to the ready pose is over. Nothing was observed meanwhile."""

    def not_ready(self) -> Optional[str]:
        """Why the second right A has to wait, or None."""
        return None if self.guard.usable else self.not_seen

    def at_right_a(self, frame: XRFrame) -> XRFrame:
        """What the core gets together with right A."""
        return frame

    def forget(self) -> None:
        """Teleoperation has ended or begins again."""


class BodyTrunk(Trunk):
    """The headset is on the face, and the browser tracks the body."""

    wear, sees_body = "head", True
    not_seen = "The headset does not see your body. Face forward, then press A"
    lost = "Body lost. Release the grips, then squeeze again"
    warning = "The body was lost or jumped. Release the grips and squeeze again to continue."
    arm_grace_s = 1.0

    def __init__(self, settings: XrTeleopSettings, robot: RobotInfo):
        super().__init__(WalkingNeckCore(settings, robot), BodyGuard())

    def observe(self, operator, now):
        return self.guard.update(body_pose(operator.body), operator.measured_at, now)

    def devices(self, operator, arms_in_grace):
        body = self.guard.body if self.guard.usable else None
        return {"head": head_state(operator.state.get("head")),
                "body": body_state(body, sides_without_shoulder=arms_in_grace)}

    def let_torso_follow(self, follows):
        self.core.settings.torso_source = "body" if follows else "none"

    def turn(self):
        body = self.core.last_frame.body  # turned the way right A has set it
        return math.nan if body is None else body_yaw(body)

    def followed(self, anything):
        if anything:
            self.guard.remember_size()
        else:
            self.guard.forget_size()


class WalkingNeckCore(TurnableCore):
    """The base follows the operator's neck instead of the headset.

    The headset is before and above the neck, so a look down or aside moves it by about 10 cm without any step.
    """

    def _update_body_drive(self, raw: XRFrame, snap: RobotState) -> None:
        neck = CORE_JOINTS["neck"]
        if raw.head is not None and raw.body is not None and raw.body.valid[neck]:
            raw = replace(raw, head=replace(raw.head, position=raw.body.positions[neck]))
        else:
            raw = replace(raw, head=None)  # lost: the headset instead would be a step
        super()._update_body_drive(raw, snap)


class HeadsetTrunk(Trunk):
    """The headset hangs from the neck and moves with the chest.

    The body is not used: the browser takes it for granted that the headset sits on a face, so its shoulders would be
    wrong. The core guesses the shoulders from the headset instead.
    """

    wear, sees_body = "neck", False
    not_seen = "The headset is not tracked. Hold still, then press A"
    lost = "Headset lost or moved too fast. Release the grips, then squeeze again"
    warning = "The headset was lost, jumped or was taken off. Release the grips and squeeze again to continue."
    arm_grace_s = 0.0  # it may be in a hand, or on its way there

    def __init__(self, settings: XrTeleopSettings, robot: RobotInfo):
        super().__init__(HeldTorsoCore(settings, robot, self._turn_of), HeadsetGuard())
        # The headset at the first right A, seen from the operator's front. It may hang askew and look anywhere.
        self._at_a: Optional[Rotation] = None
        # Of the poses. Another one means that the headset has reset its view, or a new VR session, before which it was
        # in the operator's hand. What right A has measured does not hold any longer then.
        self._origin = self._origin_at_a = None
        self._carried, self._carried_away = CarriedAway(), False  # since right A

    def observe(self, operator, now):
        self._origin = operator.origin
        lost = self.guard.update(head_state(operator.state.get("head")), operator.measured_at, now)
        if self._at_a is None or not self.guard.usable:
            self._carried.forget()
        elif self._leaves_the_hands(operator, now):
            self._carried_away = lost = True
            self.guard.start_anew()
        return lost

    def _leaves_the_hands(self, operator: OperatorInput, now: float) -> bool:
        hands, holding = {}, set()
        for side in operator.tracked & operator.state["hands"].keys():
            hand = operator.state["hands"][side]
            controller = controller_state(hand, grip=False)
            if controller is not None:
                hands[side] = controller.position
            buttons = hand["buttons"]
            if (buttons["grip"] > GRIP_PRESSED
                    or side == "left" and (self.moves_base or buttons["secondaryButton"])):
                holding.add(side)
        spine = self._change_since_a(self.guard.pose)[:, 2]
        return self._carried.update(self.guard.pose.position, spine, hands, holding, now)

    def devices(self, operator, arms_in_grace):
        # The headset gives both shoulders, so an arm in its grace keeps it from the other one too. Without a headset
        # turn() is NaN and nothing starts. The guard's pose is also there in a short gap, in which the core would
        # otherwise let go of the torso.
        return {"head": self.guard.pose if self.guard.usable and not arms_in_grace else None}

    def let_torso_follow(self, follows):
        self.core.let_torso_follow(follows)

    def turn(self):
        head = self.core.last_frame.head
        return math.nan if head is None else self._turn_of(head)

    def shows_the_front(self):
        """A headset in a hand can point anywhere. At the neck it points to where the operator's hands are."""
        frame = self.core.last_frame
        if frame.head is None or frame.right is None or frame.left is None:
            return False
        x, y, _ = (frame.right.position + frame.left.position) / 2 - frame.head.position
        off_front = abs(wrap_pi(math.atan2(y, x) - self.turn()))
        return math.hypot(x, y) >= MIN_HANDS_OUT_M and off_front <= MAX_HANDS_OFF_FRONT

    def _turn_of(self, head) -> float:
        return 0.0 if self._at_a is None else float(heading(self._change_since_a(head)))

    def _change_since_a(self, head) -> np.ndarray:
        """How the trunk has turned. The way the headset hangs is in both poses and drops out."""
        return (Rotation.from_quat(head.orientation) * self._at_a.inv()).as_matrix()

    def misplaced(self):
        if self._at_a is not None and self._origin != self._origin_at_a:
            return OTHER_ORIGIN
        if self.guard.lifted:
            return LIFTED
        if self._carried_away:
            return CARRIED_AWAY
        return TOO_LOW if self.guard.is_too_low() else None

    def refuses_start(self, frame):
        if self._at_a is not None:  # the hands may be anywhere now, and not_ready() has seen the headset
            return None
        if frame.head is None:
            return self.not_seen
        if frame.right is None or frame.left is None:
            return NO_FRONT
        hands = np.array([frame.right.position, frame.left.position]) - frame.head.position
        if hands.mean(axis=0)[2] > MAX_HANDS_ABOVE_HEADSET_M:
            return HANDS_ABOVE_HEADSET
        forward, right_to_left = hands.mean(axis=0)[:2], (hands[1] - hands[0])[:2]
        distance, apart = np.linalg.norm(forward), np.linalg.norm(right_to_left)
        if (hands[:, :2] @ forward).min() <= MIN_ARM_OUT_M * distance or apart < MIN_HANDS_APART_M:
            return NO_FRONT
        across_hands = np.array([right_to_left[1], -right_to_left[0]])
        return NO_FRONT if across_hands @ forward < math.cos(MAX_FRONT_ERROR) * apart * distance else None

    def first_right_a_done(self):
        self._at_a = Rotation.from_quat(self.core.last_frame.head.orientation)
        self._origin_at_a = self._origin
        self._carried_away = False
        self.guard.remember_height()

    def robot_has_moved(self):
        # The browser may have gone on returning an old pose, and the operator may have turned since.
        self.guard.start_anew()

    def not_ready(self):
        problem = self.misplaced() or super().not_ready()
        if problem is None and self._change_since_a(self.guard.pose)[2, 2] < math.cos(MAX_TILT_CHANGE):
            return STAND_UPRIGHT
        return problem

    def at_right_a(self, frame):
        """The core takes the operator's front from the hands, which are anywhere at the second right A.

        A line of shoulders goes before the hands, and this one faces the way that the stretched arms have shown.
        """
        if self._at_a is None:  # these are the stretched arms
            return frame
        return replace(frame, body=body_facing(heading(self._change_since_a(frame.head))))

    def forget(self):
        self._at_a, self._carried_away = None, False
        self.guard.forget_height()


class HeldTorsoCore(TurnableCore):
    """The core with a torso that only moves while BodyControl lets it: torso_source has no effect around the neck.

    And with shoulders that turn with the chest: the core puts them beside the headset as if the operator always faced the
    same way.
    """

    hip_below_m = HIP_BELOW_NECK_HEADSET_M

    def __init__(self, settings: XrTeleopSettings, robot: RobotInfo, turn_of: Callable[[HeadState], float]):
        """`turn_of`: how far the operator has turned since right A (rad, to the left), from the headset."""
        super().__init__(settings, robot)
        self._turn_of = turn_of
        self._torso_may_follow = False

    def let_torso_follow(self, follows: bool) -> None:
        self._torso_may_follow = follows
        if not follows:
            # The average would go on from where the headset was before the pause and pull the torso back there.
            self._neck_driver = None

    def _update_arm_absolute(self, side, frame, *rest):
        if frame.head is not None:  # which counts for nothing else here
            forward, outward, up = self.settings.neck_shoulder_offset
            offset = np.array([forward, outward if side == "left" else -outward, up])
            turned = Rotation.from_euler("z", self._turn_of(frame.head)).apply(offset)
            frame = replace(frame, head=replace(frame.head, position=frame.head.position + turned - offset))
        super()._update_arm_absolute(side, frame, *rest)

    def _update_body_drive(self, raw: XRFrame, snap: RobotState) -> None:
        """The core reads the operator's turns from the shoulders and the steps from the headset.

        Here the headset shows both. It hangs before the axis that the operator turns about, so a turn alone moves it.
        """
        if raw.head is not None:
            turn = self._turn_of(raw.head)
            axis = raw.head.position - HEADSET_BEFORE_AXIS_M * np.array([math.cos(turn), math.sin(turn), 0.0])
            raw = replace(raw, body=body_facing(turn), head=replace(raw.head, position=axis))
        super()._update_body_drive(raw, snap)

    def _operator_turn(self, frame: XRFrame) -> float:
        return self._turn_of(frame.head)

    def _torso_engage_allowed(self) -> bool:
        return self._torso_may_follow

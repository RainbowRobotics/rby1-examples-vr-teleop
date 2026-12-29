"""Teleoperation with the operator's tracked body, for --body_tracking.

The teleoperation core in rby1_xr_teleop/ is a pinned copy and turns the operator's motion into targets. This adapter
gives it the input it expects and adds the rules of this program: nothing moves again after a loss without a new
squeeze or, for a stick, before it was let go of, a part that does not follow keeps the target that was sent last, and
right B never depends on the core.
"""
import argparse
import logging
import math
import re
import sys
import time
from collections import deque
from typing import Optional

import numpy as np
from scipy.spatial.transform import Rotation

from arm_limits import ArmLimits
from arm_watch import ArmWatch
from body_command import (NEAR_COLLISION_M, BodyCommandBuilder, BodyTargets, TargetLimiter, motion_between,
                          pose_towards)
from body_input import SIDES, controller_state, head_state
from command_feedback import arm_report, finished_parts
from control_mode import ControlLoss, ControlMode, RobotState, StartCancelled
from elbow_hint import ElbowHint
from grip_control import T_conv, heading, pose_to_se3
from late_arm import HandStop, TorsoBarrier
from rby1_xr_teleop.retargeters import wrap_pi
from rby1_xr_teleop.settings import XrTeleopSettings
from rby1_xr_teleop.state import RobotInfo
from rby1_xr_teleop.state import RobotState as CoreState
from rby1_xr_teleop.xr_frame import ControllerState, XRFrame
from recovery import WEAR_CHANGED, Recovery
from settings import Settings
from target_posture import TargetPosture
from trunk import STRETCH_ARMS, BodyTrunk, HeadsetTrunk
from vr_control_state import VRControlState
from vr_input import GRIP_PRESSED, STICK_RELEASED, OperatorInput

CALIBRATION_S = 0.6  # the core takes the arm length from the last 0.5 s before right A
# The motion to the ready pose ends after its time, also when an arm that gives way is still far behind.
ARRIVAL_CHECK_S, READY_ATTEMPTS = 0.15, 3
AT_REST_M, AT_REST_TURN = 0.01, math.radians(3)  # of a hand during the check
READY_WITHIN_M = 0.05  # of a hand from its place in front of the chest
TAKE_OVER_TIMEOUT_S = 2.0  # for a fresh state and a visible body after the ready pose
MAX_STATE_AGE_S = 0.2
MAX_COMMAND_STEP_S = 0.1  # a late command must not make up for the time it missed
# The core knows the operator's forward direction from right A. From a body that has turned since, a bow would tilt the
# robot sideways and a hand in front would go to its side. So a squeeze from a body that is turned farther than this
# sets the direction anew. Below it the old one stays, because reaching out with one arm turns the shoulders too.
MAX_HEADING_AT_SQUEEZE = math.radians(30)
# A body that still turns, or is seen badly, does not show where the operator wants to work.
FACING_STEADY_S, FACING_STEADY_TURN = 0.3, math.radians(10)
HEADING_NOTE_STAYS = math.radians(5)  # below that, or an operator at the limit could not read the note
MAX_HEAD_SHIFT_M = 0.10  # of the headset against the neck while the base follows the steps
REACHABILITY_CHECK_S = 0.5
WARNING_PERIOD_S = 1.0
PRESS_X_NOTE_S = 5.0  # after the base has stopped following by itself
BASE_BRAKES_S = 0.5  # the robot limits the acceleration, so the base moves on after the last velocity
BASE_TURN_PER_SPEED = 2.0  # rad/s of turning for each m/s of --base_speed, as in the core's defaults

KEEP_ARMS_STRETCHED = "Keep both arms stretched forward"
NO_ARM_LENGTH = "Arm length not measured. " + STRETCH_ARMS
NO_START = "The robot did not start following. " + STRETCH_ARMS
ARMS_STILL_MOVE = "The arms do not come to rest in the ready pose. Look at the robot. " + STRETCH_ARMS
ARMS_NOT_READY = ("An arm stays away from the ready pose. Look at the robot. To start from where the arms are, "
                  "stretch both arms straight forward and press A again")
ARM_IS_STRAIGHT = ("An arm is held almost straight. From there the robot would stop itself with a fault. Look for what "
                   "holds the arm. " + STRETCH_ARMS)
SQUEEZE_AGAIN = "Not following. Release the grip, then squeeze again"
GRIPS_BEFORE_Y = "Squeeze the grip of each arm once before Y"
STATE_IS_OLD = "No new data from the robot. Release the grips, then squeeze again. If this stays, start the program again"
NO_STATE = "No new data from the robot. Wait a moment, then press A. If this stays, start the program again"
YOU_HAVE_TURNED = ("You have turned. Release both grips, hold still with your hands in front of you, then squeeze "
                   "again")
ARM_IS_CLOSE = "An arm is close to the robot's body and can touch it. Move that hand away"
TORSO_OUT_OF_REACH = "The torso cannot reach this posture"
BASE_FOLLOWS_STEPS = "The base follows your steps. Press X to stop it. Keep the floor around you free"
PRESS_X_AGAIN = "The base has stopped following you. Hold still, then press X again"
ARM_WILL_MOVE = "Squeezing a grip moves that arm to your hand"
NEAR_SINGULAR = "An arm is close to a posture in which the robot stops itself. Move that hand back"
ARM_TURNED_OVER = "An arm has turned over. Press right B, then stretch both arms straight forward and press A"
ARM_IS_STUCK = ("An arm does not get to your hand. Press right B, look at the robot, then stretch both arms straight "
                "forward and press A")
HAND_STAYS_BEHIND = "A hand stays behind: its arm is at the end of its range. Bring your hand lower or closer"

# Links of the dynamics state, by their index.
LINKS = ["base", "link_torso_5", "link_right_arm_6", "link_left_arm_6", "link_right_arm_0", "link_left_arm_0"]
BASE, TORSO = 0, 1
HAND, SHOULDER = {"right": 2, "left": 3}, {"right": 4, "left": 5}


def arm_version(robot_version: str) -> str:
    """The core knows two arms and silently takes 1.3 for a version that it does not know."""
    version = re.fullmatch(r"v?1\.([0-3])(\.\d+)?", robot_version.strip().lower())
    if version is None:
        raise ValueError(f"--body_tracking supports the robot versions 1.0 to 1.3, not {robot_version!r}")
    return "1.3" if version[1] == "3" else "1.2"


def core_settings(args: argparse.Namespace, wear: str = "head") -> XrTeleopSettings:
    drives = args.base_speed > 0
    speed = args.base_speed if drives else 1.0  # the core refuses 0, also for a base that is not used
    everywhere = {"torso_pos_min": [-10.0] * 3, "torso_pos_max": [10.0] * 3,
                  "torso_rpy_min_deg": [-179.0] * 3, "torso_rpy_max_deg": [179.0] * 3}
    trunk = dict(torso_engage="always", torso_source="none",  # step() decides in every tick whether the torso follows
                 shoulder_source="body", body_drive_enabled=can_drive_with_body(args))
    if wear == "neck":
        # The shoulders are a guess here, so an arm length measured from them would be one too. HeldTorsoCore alone
        # decides about the torso: torso_engage would only count if a newer core no longer asked it. The core follows
        # the headset whatever torso_source is, and "none" only keeps it from warning about that.
        trunk = dict(wear_mode="neck", torso_engage="both_arms", torso_source="none", shoulder_source="headset",
                     arm_length_source="config", body_drive_enabled=can_drive_with_body(args))
    return XrTeleopSettings(
        **trunk, use_torso="torso" not in args.disable, use_right_arm="right_arm" not in args.disable,
        use_left_arm="left_arm" not in args.disable, use_gripper=False, use_mobile_base=drives,
        use_head=not args.no_head and "head" not in args.disable,
        # TargetLimiter limits the torso. A box here would make a torso that starts outside it jump to its edge.
        **everywhere,
        arm_posture_hint=False,  # elbow_hint.py does this
        # Taking over the measured pose of a held arm again and again would let a loaded arm sink.
        resync_position_threshold_m=math.inf, resync_rotation_threshold_deg=math.inf,
        base_max_linear=speed, base_max_angular=speed * BASE_TURN_PER_SPEED,
        body_drive_max_linear=speed, body_drive_max_angular=speed * BASE_TURN_PER_SPEED)


def is_old(state: RobotState) -> bool:
    return time.monotonic() - state.received_at > MAX_STATE_AGE_S


def can_drive_with_body(args: argparse.Namespace) -> bool:
    """Not with Model A: its origin moves when it turns on the spot, and it cannot step sideways."""
    return args.rby1_model.lower() == "m" and args.base_speed > 0 and "body_drive" not in args.disable


# What the operator holds: the grips, both grips or left Y for the torso, and left X for the base.
INPUTS = frozenset({"right", "left", "torso"})


class RobotKinematics:
    """Where the parts of the robot are."""

    def __init__(self, dyn_robot, joint_names: list):
        self._dyn_robot, joint_names = dyn_robot, list(joint_names)
        self._state = dyn_robot.make_state(LINKS, joint_names)
        self._head = [joint_names.index(f"head_{i}") for i in range(2)]
        self.joint_positions = np.zeros(len(joint_names))
        self._arms = {side: [joint_names.index(f"{side}_arm_{i}") for i in range(7)] for side in SIDES}

    def update(self, joint_positions: np.ndarray) -> None:
        self.joint_positions = np.array(joint_positions, dtype=float)
        self._state.set_q(self.joint_positions.copy())
        self._dyn_robot.compute_forward_kinematics(self._state)

    def pose(self, link: int, reference: int = BASE) -> np.ndarray:
        return self._dyn_robot.compute_transformation(self._state, reference, link)

    @property
    def head(self) -> np.ndarray:
        return self.joint_positions[self._head]

    def arm(self, side: str) -> np.ndarray:
        return self.joint_positions[self._arms[side]]


class BodyControl(ControlMode):
    """Grips let the arms go to where the hands are; the chest, head, elbows and steps move the rest."""

    tick_s = 1 / 60  # what the core's filters and its measurement of the arms are made for
    send_every = 2
    state_rate_hz = 100.0
    keeps_pace = True
    recovers = True

    def __init__(self, rby, args: argparse.Namespace, dyn_robot, joint_names: list, vr_state: VRControlState,
                 robot_version: str):
        """`rby` is the SDK module: passed in, so that the tests can record what is built with it."""
        self.args, self.vr_state = args, vr_state
        self.robot = RobotKinematics(dyn_robot, joint_names)
        self.arm_limits = {side: ArmLimits(dyn_robot, joint_names, side) for side in SIDES}
        self.watches = {side: ArmWatch(limits) for side, limits in self.arm_limits.items()}
        self.limiter = TargetLimiter(dyn_robot, joint_names, args.rby1_model.lower(), np.deg2rad(args.torso_max_pitch),
                                     self.arm_limits["right"].folded_reach)
        self.period_s = self.tick_s * self.send_every  # between two commands
        self.target_posture = TargetPosture(dyn_robot, joint_names, self.limiter.reach, self.arm_limits)
        self._ready = RobotKinematics(dyn_robot, joint_names)
        self._ready.update(ready_joints(joint_names))
        self.builder = BodyCommandBuilder(rby, dyn_robot, joint_names, self.period_s, self.arm_limits)
        info = RobotInfo(version=arm_version(robot_version), holonomic=args.rby1_model.lower() != "a")
        self.trunks = {trunk.wear: trunk(core_settings(args, trunk.wear), info) for trunk in (BodyTrunk, HeadsetTrunk)}
        self.trunk = self.trunks["head"]  # right A chooses it
        self.arms = [side for side in SIDES if f"{side}_arm" not in args.disable]
        self._elbow_hints = {} if "elbow" in args.disable else {
            side: ElbowHint(dyn_robot, joint_names, side, self.arm_limits[side]) for side in self.arms}
        self.body_drive = can_drive_with_body(args)
        self._base_velocity = np.zeros(3)  # vx, vy, wz
        self._base_moved_at = -math.inf

        self._neck_to_head: Optional[np.ndarray] = None  # when the base began to follow the steps
        self._drives = False
        # Left X switches the base on and off. A press waits here for the next step().
        self._x_held = self._x_pressed_anew = False
        self._base_on = False
        self._base_ended_at = -math.inf  # by itself, not by X
        # The torso must not take up the steps of an operator who has not noticed yet that the base has stopped.
        self._torso_waits_for_base = False

        self._new_stream = False
        self._recovery = Recovery()
        self._state_is_old = False
        self._core_state: Optional[CoreState] = None
        self._target = None  # the core's TeleopCommand of the last step
        # What follows the operator now, out of "right", "left" and "torso".
        self._following = set()
        # Those of INPUTS that count again only after they have been open.
        self._locked = set()
        # Inputs that were open since the last step. A release shorter than a tick must still reach the core.
        self._opened = set()
        self._arm_deadline = {}  # arms that go on for a moment without a body, and until when
        self._gripped_since_start = set()
        self._headings = deque()  # (time, heading) of the last FACING_STEADY_S
        self._sticks_blocked = False
        self._lost_sticks = set()  # "right", "left": sticks of controllers that were lost since they counted last
        self._resets = set()  # collected until the next command, because the core runs faster than the commands
        self._sent = {}  # last targets: "torso" -> pose, "right"/"left" -> (reference, pose), "head" -> joints
        self._held = {}  # "right"/"left" -> (reference, pose) of a hand that does not follow, before the reach limit
        self._postures = {}  # "right"/"left" -> the joints of an arm that does not follow
        self._stops = {side: HandStop() for side in SIDES}
        self._barriers = {side: TorsoBarrier() for side in SIDES}
        self._commanded_at = None
        self._out_of_reach: Optional[str] = None
        self._reach_checked_at = -math.inf
        self._told_arms_not_ready = False
        self._start_broken_off = False
        self._stop_pressed = False  # since right A
        self._wear = "head"  # now; the trunk is that of the last right A
        self._warned_at = {}

    @classmethod
    def check_robot(cls, robot) -> None:
        try:
            arm_version(robot.get_robot_info().robot_model_version)
        except ValueError as error:
            sys.exit(str(error))

    @classmethod
    def create(cls, rby, args, robot, joint_names, vr_state) -> "BodyControl":
        return cls(rby, args, robot.get_dynamics(), joint_names, vr_state, robot.get_robot_info().robot_model_version)

    @property
    def core(self):
        return self.trunk.core

    @property
    def guard(self):
        return self.trunk.guard

    @property
    def elbows(self) -> dict:
        """Without a body the robot chooses the elbows, as with --disable elbow."""
        return self._elbow_hints if self.trunk.sees_body else {}

    @property
    def fault_told(self) -> bool:
        return self._recovery.fault_told

    @property
    def explains_stop(self) -> bool:
        return self._recovery.stopped_itself and self.note == self._recovery.reason

    # Input ------------------------------------------------------------------------

    def observe(self, operator: OperatorInput) -> None:
        self._stop_pressed |= operator.stop_pressed
        self._wear = operator.wear
        # All of them, so that right A finds the chosen one steady.
        lost = [trunk for trunk in self.trunks.values() if trunk.observe(operator, time.monotonic())]
        if self.trunk in lost:
            self._trunk_lost()
        closed = {side for side in SIDES if self._button(operator, side, "grip") > GRIP_PRESSED} - operator.released
        if self._y_pressed(operator) and "torso" not in operator.released:
            closed.add("torso")
        elif self.arms and closed.issuperset(self.arms):
            closed.add("torso")
        x_held = self._x_pressed(operator)
        self._x_pressed_anew |= x_held and not self._x_held
        self._x_held = x_held
        opened = INPUTS - closed
        self._locked -= opened
        self._opened |= opened
        for side in opened & self._arm_deadline.keys():
            del self._arm_deadline[side]
        self._watch_sticks(operator)
        self._watch_lost_controllers(operator)

    def _trunk_lost(self) -> None:
        if self._following or self._drives:
            self._warn("trunk", self.trunk.warning)
        for side in self._following & set(self.arms):
            self._arm_deadline.setdefault(side, self.guard.last_good + self.trunk.arm_grace_s)
        for elbow in self.elbows.values():
            elbow.hold()
        self._locked.add("torso")

    def _watch_sticks(self, operator: OperatorInput) -> None:
        """X takes the base from the sticks. They get it back only once both have been in the centre."""
        sticks = [hand["buttons"]["thumbstickAxis"] for hand in operator.state["hands"].values()]
        if self._base_on:
            self._sticks_blocked = True
        elif sticks and np.abs(sticks).max() <= STICK_RELEASED:
            self._sticks_blocked = False

    def _watch_lost_controllers(self, operator: OperatorInput) -> None:
        """The loss has stopped the base, so a stick that is still pushed must not start it when tracking returns."""
        for side in SIDES:
            if side not in operator.tracked:
                self._lost_sticks.add(side)
            elif (np.abs(self._button(operator, side, "thumbstickAxis")).max() <= STICK_RELEASED
                  or self._button(operator, side, "grip") > GRIP_PRESSED):  # after a loss only a new squeeze gives it
                self._lost_sticks.discard(side)

    @staticmethod
    def _button(operator: OperatorInput, side: str, name: str):
        return operator.state["hands"].get(side, {}).get("buttons", {}).get(name, 0)

    @classmethod
    def _y_pressed(cls, operator: OperatorInput) -> bool:
        return bool(cls._button(operator, "left", "secondaryButton"))

    def _x_pressed(self, operator: OperatorInput) -> bool:
        """X has no other use, so it does nothing where the base cannot follow the operator's steps."""
        return self.body_drive and bool(self._button(operator, "left", "primaryButton"))

    def _frame(self, operator: OperatorInput, grips=frozenset(), start: bool = False, drive: bool = False) -> XRFrame:
        """The core's view of the operator. A device that is not tracked is left out: its last pose is not a pose."""
        def controller(side: str, primary: bool) -> Optional[ControllerState]:
            if side not in operator.tracked or side not in operator.state["hands"]:
                return None
            blocked = self._sticks_blocked or side in self._lost_sticks
            stick = (0.0, 0.0) if blocked else self._button(operator, side, "thumbstickAxis")
            return controller_state(operator.state["hands"][side], grip=side in grips, stick=stick, primary=primary)

        return XRFrame(right=controller("right", start), left=controller("left", drive),
                       **self.trunk.devices(operator, self._arm_deadline))

    # Start and stop ---------------------------------------------------------------

    def idle(self, operator: OperatorInput, state: RobotState) -> None:
        self.note = NO_STATE if is_old(state) else self._recovery.reason or STRETCH_ARMS

    def start(self, operator, read_state, next_operator, move_to_ready_pose) -> bool:
        """The core starts twice: where the operator's arms can be measured, and again from the ready pose.

        A single start would let the first squeeze pull the arms back to where they were before the motion.
        """
        if is_old(read_state()):
            self.note = NO_STATE
            return False
        self._recovery.begin()
        self._stop_pressed = False
        self.trunk = self.trunks[operator.wear]
        self.trunk.forget()
        for side, limits in self.arm_limits.items():
            limits.guide_elbow(shown=side in self.elbows)
        self._stop_following()
        try:
            problem = self._measure_arms(read_state, next_operator)
            if problem is None:
                self.note = None
                problem = (self._reach_ready_pose(move_to_ready_pose, read_state, next_operator)
                           or self._take_over(read_state, next_operator))
        except StartCancelled:
            self.note = self._recovery.reason  # a fault, or None: stopped() knows the rest
            self._start_broken_off = True
            raise
        self.note = problem
        self._recovery.refuse(problem)
        if problem is not None:
            return False
        self._gripped_since_start.clear()
        for elbow in self.elbows.values():
            elbow.reset()
        self._x_pressed_anew, self._base_ended_at = False, -math.inf  # X was not meant for a base that could not follow
        return True

    def _measure_arms(self, read_state, next_operator) -> Optional[str]:
        """Returns what went wrong. The operator holds the arms out for a moment after right A."""
        self.note = KEEP_ARMS_STRETCHED
        self.core.reset(self._measured(read_state()))
        until = time.monotonic() + CALIBRATION_S
        while time.monotonic() < until:
            if not self.guard.usable:
                return self.trunk.not_seen
            self._step_core(self._frame(next_operator()), read_state())
        problem = self._press_a(read_state, next_operator, NO_ARM_LENGTH)
        if problem is None:
            self.trunk.first_right_a_done()
        return problem

    def _reach_ready_pose(self, move_to_ready_pose, read_state, next_operator) -> Optional[str]:
        """Returns why teleoperation may not begin: the first squeeze ties the operator's hand to the pose of the
        robot's, so the arms have to be there.

        Something in the way or in the hand can keep them off for good. Then the operator has to know it, and the next
        right A starts from where they are, unless an arm would be in or near a singular posture.
        """
        told, self._told_arms_not_ready = self._told_arms_not_ready, False
        for _ in range(READY_ATTEMPTS):
            if is_old(read_state()):
                return NO_STATE
            if not move_to_ready_pose():
                self.core.reset(self._measured(read_state()))
                raise StartCancelled
            if self.args.dry_run:  # the robot stays where it is
                return None
            moved_at = time.monotonic()
            while read_state().received_at <= moved_at and time.monotonic() < moved_at + MAX_STATE_AGE_S:
                next_operator()  # a state from the motion says nothing about its end
            if read_state().received_at <= moved_at:
                return NO_STATE
            before, until = self._measured(read_state()), time.monotonic() + ARRIVAL_CHECK_S
            while time.monotonic() < until:
                next_operator()
            after = self._measured(read_state())
            changes = [np.linalg.inv(a) @ b for a, b in ((before.right_ee, after.right_ee),
                                                         (before.left_ee, after.left_ee))]
            at_rest = all(np.linalg.norm(change[:3, 3]) < AT_REST_M and turn_of(change) < AT_REST_TURN
                          for change in changes)
            if at_rest and self._hands_off_ready() < READY_WITHIN_M:
                return None
        if not at_rest:
            return ARMS_STILL_MOVE
        if any(limits.is_straight(self.robot.arm(side)) for side, limits in self.arm_limits.items()):
            return ARM_IS_STRAIGHT
        if not told:
            self._told_arms_not_ready = True
            return ARMS_NOT_READY
        logging.warning("An arm is still away from the ready pose. Teleoperation starts from where the arms are.")
        return None

    def _hands_off_ready(self) -> float:
        """How far a hand is from its place in the ready pose, seen from the chest (m)."""
        return max(np.linalg.norm((self.robot.pose(hand, TORSO) - self._ready.pose(hand, TORSO))[:3, 3])
                   for hand in HAND.values())

    def _take_over(self, read_state, next_operator) -> Optional[str]:
        """Starts the core again from where the ready pose has left the robot, with the arm length it knows."""
        moved_at = time.monotonic()
        self.trunk.robot_has_moved()
        while self.trunk.not_ready() or read_state().received_at <= moved_at:
            if time.monotonic() > moved_at + TAKE_OVER_TIMEOUT_S:
                return self.trunk.not_ready() or NO_STATE
            next_operator()
        self.core.reset(self._measured(read_state()))
        self._step_core(self._frame(next_operator()), read_state())  # the core only sees A after a tick without it
        return self._press_a(read_state, next_operator, NO_START)

    def _press_a(self, read_state, next_operator, refusal: str) -> Optional[str]:
        operator = next_operator()
        if not self.guard.usable:
            return self.trunk.not_seen  # the core would take the headset's direction for the operator's
        frame = self._frame(operator, start=True)
        problem = self.trunk.refuses_start(frame)  # this very frame: a controller may have been lost just now
        if problem is not None:
            return problem
        self._step_core(self.trunk.at_right_a(frame), read_state())
        return None if self.core.started else refusal

    def _step_core(self, frame: XRFrame, state: RobotState) -> None:
        self._target = self.core.step(frame, self._measured(state), time.monotonic())

    def _stop_following(self) -> None:
        self._following.clear()
        self._arm_deadline.clear()
        self._resets.clear()
        self._locked = set(INPUTS)  # a grip that is held now was not meant for what comes next
        self._base_on = self._torso_waits_for_base = False
        self.trunk.followed(False)
        self._base_velocity = np.zeros(3)
        self._neck_to_head, self._drives = None, False
        self.trunk.moves_base = False
        self.trunk.let_torso_follow(False)
        self._publish_following()

    def stopped(self) -> None:
        if self._start_broken_off:
            self._start_broken_off = False
            self._recovery.start_broken_off(by_operator=self._stop_pressed, wear_changed=self._wear != self.trunk.wear)
        self._stop_following()
        self.trunk.forget()
        if self._core_state is not None:
            stop = ControllerState(np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), 0.0, 0.0, np.zeros(2),
                                   primary=False, secondary=True)
            self.core.step(XRFrame(right=stop), self._core_state, time.monotonic())

    def stream_started(self) -> None:
        self._new_stream = True

    def _begin_stream(self) -> None:
        silent_s = math.inf if self._commanded_at is None else time.monotonic() - self._commanded_at
        off_target = {part: self._off_target(part) for part in ("torso", *SIDES) if part in self._sent}
        as_before = self._recovery.parts_that_go_on(off_target, silent_s)
        # step() has gone on meanwhile, so what was lost or let go of in between no longer follows.
        going_on = as_before & self._following - self._locked - self._arm_deadline.keys()
        resting = as_before - self._following
        if as_before:
            logging.warning(f"A new command stream is open. Still following: {', '.join(sorted(going_on)) or 'nothing'}")
        base_on, waits = bool(as_before) and self._base_on, bool(as_before) and self._torso_waits_for_base
        if self._base_on and not base_on:
            self._base_ended_at = time.monotonic()
        self._stop_following()
        self._following, self._locked = going_on, self._locked - going_on
        self._base_on, self._torso_waits_for_base = base_on, waits
        measured = {"torso": self.robot.pose(TORSO), **{side: ("base", self.robot.pose(HAND[side])) for side in SIDES}}
        self._sent = {**{part: self._sent[part] if part in resting else pose for part, pose in measured.items()},
                      "head": self.robot.head}
        for side in SIDES:
            if side not in resting:
                self._held[side], self._postures[side] = measured[side], self.robot.arm(side)
                self._stops[side].forget()
            self.watches[side].forget()
            if side not in going_on:  # an arm that was stopped at the torso stays stopped
                self._barriers[side].forget()
        self.vr_state.base_start_pose = self._sent["torso"]
        self._resets = {"torso", "right", "left"}
        self._commanded_at = None
        self.limiter.reset(self._sent["torso"], self._sent["head"])

    def _off_target(self, part: str) -> tuple:
        """How far a part is from what was sent last (m, rad)."""
        measured = self.robot.pose(TORSO if part == "torso" else HAND[part])
        sent = self._sent["torso"] if part == "torso" else self._hand_in_base(part)
        off = np.linalg.inv(measured) @ sent
        return float(np.linalg.norm(off[:3, 3])), turn_of(off)

    # A tick -------------------------------------------------------------------------

    def step(self, operator: OperatorInput, state: RobotState) -> None:
        now = time.monotonic()
        self._core_state = self._measured(state)
        if self._new_stream or not self._sent:
            self._new_stream = False
            self._begin_stream()
        self._switch_base()  # before the losses, which end it again
        self._state_is_old = is_old(state)
        if self._state_is_old:
            self._state_lost()
        self._recovery.wear_changed |= operator.wear != self.trunk.wear
        if self._recovery.wear_changed:
            self._lock_all()
        self._watch_heading(now)
        if self._begins_turned_away(operator):
            self._face_the_way_of_the_chest()
        drive = self._base_may_follow_steps(operator)
        grips = {side for side in SIDES if self._grip_counts(operator, side, now)}
        torso = self._torso_may_follow(operator, grips) and not self._base_on and not self._torso_waits_for_base
        self.trunk.let_torso_follow(torso)
        self.core.torso_was_sent(self._sent["torso"])
        self._target = self.core.step(self._frame(operator, grips, drive=drive), self._core_state, now)
        self._opened.clear()

        self._drives = self.core.drives_with_operator
        if drive and not self._drives:
            self._end_base()  # the core would begin again by itself
        self.trunk.moves_base = self._drives
        self._note_following(grips)
        self._base_velocity = self._limited_base_velocity()
        if self._base_velocity.any():
            self._base_moved_at = now
        self._publish(operator)
        self.note = self._explain(operator)

    def _measured(self, state: RobotState) -> CoreState:
        self.robot.update(state.joint_positions)
        odometry = np.array(state.odometry, dtype=float)
        usable = odometry.shape == (3, 3) and np.isfinite(odometry).all()
        return CoreState(torso=self.robot.pose(TORSO), right_ee=self.robot.pose(HAND["right"]),
                         left_ee=self.robot.pose(HAND["left"]), head_q=self.robot.head,
                         odometry=odometry if usable else None)

    def _state_lost(self) -> None:
        """The shoulders, the torso and every distance come from the measured joints, so nothing may go on."""
        self._warn("state", STATE_IS_OLD)
        self._lock_all()

    def _lock_all(self) -> None:
        self._locked |= INPUTS
        self._sticks_blocked = True
        self._end_base()

    def _switch_base(self) -> None:
        """Each press of X lets the base follow the operator's steps, or ends that."""
        if "torso" in self._opened:
            self._torso_waits_for_base = False
        if not self._x_pressed_anew:
            return
        self._x_pressed_anew = False
        self._base_on = not self._base_on
        self._base_ended_at, self._torso_waits_for_base = -math.inf, False
        self._sticks_blocked = True

    def _end_base(self) -> None:
        """Without a press of X. Only a new one lets the base follow again."""
        if self._base_on:
            self._base_on, self._torso_waits_for_base = False, True
            self._base_ended_at = time.monotonic()

    def _base_may_follow_steps(self, operator: OperatorInput) -> bool:
        if not self._base_on:
            self._neck_to_head = None
            return False
        # With an arm that follows, the base may begin at any turn: both use the same forward direction.
        may_go_on = self.guard.usable if self._drives or self._following else self._may_start()
        if not may_go_on or self.trunk.sees_body and not self._head_stays_on_the_neck(operator):
            self._end_base()
            return False
        return True

    def _head_stays_on_the_neck(self, operator: OperatorInput) -> bool:
        """The steps are read from the headset, which can be tracked wrong while the body is right."""
        head = head_state(operator.state.get("head"))
        if head is None:
            return False
        neck_to_head = head.position - self.guard.body.neck
        if self._neck_to_head is None:
            self._neck_to_head = neck_to_head
        elif not np.linalg.norm(neck_to_head - self._neck_to_head) <= MAX_HEAD_SHIFT_M:
            self._warn("head", "The headset jumped. Press X again to move the base.")
            return False
        return True

    def _heading(self) -> float:
        """How far the operator is turned against the robot's chest (rad), to the left, or NaN."""
        return wrap_pi(self.trunk.turn() - heading(self.robot.pose(TORSO)[:3, :3]))

    def _watch_heading(self, now: float) -> None:
        self._headings.append((now, self._heading()))
        while self._headings[0][0] < now - FACING_STEADY_S:
            self._headings.popleft()

    def _facing_is_steady(self) -> bool:
        (first, _), (last, latest) = self._headings[0], self._headings[-1]
        changes = [abs(wrap_pi(angle - latest)) for _, angle in self._headings]  # NaN while the body was not seen
        return last - first > FACING_STEADY_S / 2 and all(change <= FACING_STEADY_TURN for change in changes)

    def _begins_turned_away(self, operator: OperatorInput) -> bool:
        """Whether the operator has turned, holds still and begins while nothing follows, so that nothing can jump."""
        if self._following or self._drives or not self.guard.usable or self.trunk.misplaced():
            return False
        blocked = self._opened | self._locked
        squeezed = any(self._button(operator, side, "grip") > GRIP_PRESSED for side in set(self.arms) - blocked)
        y_counts = (self._y_pressed(operator) and "torso" not in blocked
                    and self._gripped_since_start.issuperset(self.arms))
        return ((squeezed or y_counts or self._base_on) and abs(self._heading()) > MAX_HEADING_AT_SQUEEZE
                and self._facing_is_steady() and self.trunk.shows_the_front())

    def _face_the_way_of_the_chest(self) -> None:
        turned = self._heading()
        logging.info(f"The operator has turned by {math.degrees(turned):.0f} deg: this is the new forward direction.")
        self.trunk.core.turn_operator(-turned)
        self._headings.clear()

    def _may_start(self) -> bool:
        return (self.guard.usable and self.trunk.misplaced() is None
                and abs(self._heading()) <= MAX_HEADING_AT_SQUEEZE)

    def _grip_counts(self, operator: OperatorInput, side: str, now: float) -> bool:
        if side in self._opened or side in self._locked or self._button(operator, side, "grip") <= GRIP_PRESSED:
            return False
        if side not in self.arms:
            return True  # still the dead-man switch of the head and the base
        may_go_on = now <= self._arm_deadline.get(side, math.inf) if side in self._following else self._may_start()
        if not may_go_on:
            self._locked.add(side)
        return may_go_on

    def _torso_may_follow(self, operator: OperatorInput, grips: set) -> bool:
        both_grips = bool(self.arms) and grips.issuperset(self.arms)
        wanted = both_grips or (self._y_pressed(operator) and self._gripped_since_start.issuperset(self.arms))
        if not wanted or "torso" in self._opened | self._locked:
            return False
        may_go_on = self.guard.usable if "torso" in self._following else self._may_start()
        if not may_go_on:
            self._locked.add("torso")
        return may_go_on

    def _note_following(self, grips: set) -> None:
        following = {part for part in (*self.arms, "torso") if self.core.arm_engaged(part)}
        started = following - self._following
        self._resets |= started & set(SIDES)  # the torso goes on from its last target, which the robot already holds
        for side in started & set(SIDES):
            self._barriers[side].forget()
        # The core takes its arms up again by itself when tracking returns.
        self._locked |= (grips & set(self.arms)) - following
        self._gripped_since_start |= following & set(self.arms)
        if "torso" not in following:
            self._out_of_reach = None
        self._following = following
        self.trunk.followed(bool(following))

    def _limited_base_velocity(self) -> np.ndarray:
        if self._core_state.odometry is None:
            self._sticks_blocked = True  # a loss too: the base must not start again by itself
            return np.zeros(3)
        if self._target.base is None:
            return np.zeros(3)
        velocity = np.array(self._target.base, dtype=float)
        # Both axes of the stick together would be faster than one.
        velocity[:2] *= min(1.0, self.args.base_speed / max(np.linalg.norm(velocity[:2]), 1e-9))
        return velocity

    def _explain(self, operator: OperatorInput) -> Optional[str]:
        """The most important thing the operator should know, or None."""
        if self._state_is_old:
            return STATE_IS_OLD
        if self._recovery.wear_changed:
            return WEAR_CHANGED
        waiting = operator.waiting_grips & set(self.arms)
        held = waiting | {side for side in self.arms if self._button(operator, side, "grip") > GRIP_PRESSED}
        y_pressed = self._y_pressed(operator)
        locked = waiting or held & self._locked or "torso" in self._locked and y_pressed
        if (self._arm_deadline or locked) and self.trunk.misplaced():
            return self.trunk.misplaced()
        if self._arm_deadline or not self.guard.usable and (held or y_pressed):
            return self.trunk.lost
        if locked:
            told = self.note == YOU_HAVE_TURNED
            turned = abs(self._heading()) > MAX_HEADING_AT_SQUEEZE - told * HEADING_NOTE_STAYS
            return YOU_HAVE_TURNED if turned else SQUEEZE_AGAIN
        now = time.monotonic()
        if self._torso_waits_for_base or now - self._base_ended_at < PRESS_X_NOTE_S:
            return PRESS_X_AGAIN
        watches = [self.watches[side] for side in self._following & set(SIDES)]
        if any(watch.turned_over(now) for watch in watches):
            return ARM_TURNED_OVER
        if any(watch.stuck(now) for watch in watches):
            return ARM_IS_STUCK
        if any(watch.left_behind(now) for watch in watches):  # first, because it says more about the same posture
            return HAND_STAYS_BEHIND
        if any(watch.near_singular(now) for watch in watches):
            return NEAR_SINGULAR
        if y_pressed and not self._gripped_since_start.issuperset(self.arms):
            return GRIPS_BEFORE_Y
        stopped = self.limiter.stopped_hands | {side for side, barrier in self._barriers.items() if barrier.holds}
        if self.limiter.torso_stopped and "torso" in self._following or stopped & self._following:
            return ARM_IS_CLOSE
        if self._out_of_reach:
            return TORSO_OUT_OF_REACH
        if self._drives:
            return BASE_FOLLOWS_STEPS
        if (self._gripped_since_start & set(self.arms)) - held:  # not before the first squeeze: that one moves nothing
            return self.trunk.misplaced() or ARM_WILL_MOVE
        return None

    # A command ----------------------------------------------------------------------

    def command(self):
        """Uses up the reference resets, so each call has to be sent."""
        now = time.monotonic()
        dt = self.period_s if self._commanded_at is None else min(MAX_COMMAND_STEP_S, now - self._commanded_at)
        self._commanded_at = now
        for side, watch in self.watches.items():  # the elbows and the predicted posture use these limits too
            watch.before_command(self.robot.arm(side), side in self._resets, now)
        # First, because every limit below uses the distances.
        self.limiter.near_collision(self.robot.joint_positions, *self.target_posture.on_the_way(
            self.robot.joint_positions, self.robot.pose(TORSO), self._sent["torso"],
            {side: self._sent[side] for side in SIDES},
            {side: elbow.expected_angle(self.robot.joint_positions) for side, elbow in self.elbows.items()}))
        self._stop_arms_at_torso(now)
        for side in SIDES:
            self._sent[side] = self._hand_to_send(side, dt)
        self._sent["torso"] = self._torso_to_send(now, dt)
        self._sent["head"] = self.limiter.limit_head(self._target.head, dt)
        near_arms = self.limiter.near_arms()
        elbows = {side: elbow.update(*self._operator_arm(side), self._hand_in_base(side), self.robot.pose(TORSO),
                                     self.robot.joint_positions, side in self._following, side in near_arms,
                                     self.limiter.nearest, dt)
                  for side, elbow in self.elbows.items()}
        for side in self._postures.keys() - self.elbows.keys():  # the robot would turn a resting arm to its own posture
            elbows[side] = self.arm_limits[side].within(self._postures[side])
        targets = BodyTargets(
            torso=self._sent["torso"], head=None if self.args.no_head else self._sent["head"],
            right_hand=self._sent["right"][1], right_reference=self._sent["right"][0], right_elbow=elbows.get("right"),
            left_hand=self._sent["left"][1], left_reference=self._sent["left"][0], left_elbow=elbows.get("left"),
            base_velocity=tuple(self._base_velocity.tolist()), reset_reference=frozenset(self._resets))
        self._resets.clear()
        self._publish_targets()
        return self.builder.build(targets, no_head=self.args.no_head)

    def _stop_arms_at_torso(self, now: float) -> None:
        """The last barrier. The target of the hand keeps away from the torso, but the soft arm is late, and also the
        way on which the robot moves it there can lead through the torso. An arm that is about to touch it begins anew
        from where it is, as after a squeeze.
        """
        for side, barrier in self._barriers.items():
            if side not in self._following:
                barrier.forget()
            elif side not in self._resets and barrier.stops(self.limiter.nearest_to_torso(side)[0], now):
                self._resets.add(side)
                self.watches[side].before_command(self.robot.arm(side), True, now)

    def _torso_to_send(self, now: float, dt: float) -> np.ndarray:
        """Also asks for a torso that holds: it has to brake, and to draw back when the base moves."""
        target = self._target.torso if "torso" in self._following else None
        on_chest = frozenset(side for side in SIDES if self._sent[side][0] != "base")
        pose = self.limiter.limit_torso_pose(
            target, dt, base_moving=now - self._base_moved_at < BASE_BRAKES_S, hands_on_chest=on_chest,
            hands_following=frozenset(self._following & set(SIDES)))
        if target is not None and now - self._reach_checked_at >= REACHABILITY_CHECK_S:
            self._reach_checked_at = now
            goal = self.limiter.torso_goal  # what the ranges leave of the target is what the robot is asked for
            self._out_of_reach = self.limiter.unreachable(goal)
            if self._out_of_reach:
                self._warn("reach", f"{TORSO_OUT_OF_REACH} ({self._out_of_reach}): {describe_pose(goal)}, "
                                    f"operator {describe_pose(target)}")
        return pose

    def _hand_to_send(self, side: str, dt: float) -> tuple:
        """(reference, pose). A hand that does not follow travels with a torso that does."""
        torso, shoulder = self.robot.pose(TORSO), self.robot.pose(SHOULDER[side])[:3, 3]
        measured, stop = self.robot.pose(HAND[side]), self._stops[side]
        if side in self._following:
            self._postures.pop(side, None)
            if side in self._resets:  # it has begun since the last command
                stop.forget()
                self.limiter.start_hand(side, measured, self._sent["torso"])
            target = self._target.right_ee if side == "right" else self._target.left_ee
            if self._barriers[side].holds:
                target = self._barriers[side].target(target, self.limiter.carried_hand(side, self._sent["torso"]),
                                                     self.limiter.nearest_to_torso(side)[1])
            self._held[side] = "base", self.limiter.follow_hand(
                side, target, self._sent["torso"], shoulder, self.arm_limits[side].stretched_reach, dt,
                lambda hand: self.target_posture.turned_back(side, hand, self.robot.joint_positions, torso))
            stop.follows(measured, self._held[side][1], self._commanded_at)
            return self._held[side]
        stopped = stop.stop(measured)
        if stopped is not None:
            self._held[side] = self._sent[side] = "base", self._off_the_torso(side, measured, stopped)
            planned = self.watches[side].planned
            self._postures[side] = self.robot.arm(side) if planned is None else planned
        reference, pose = self._held[side]
        if "torso" in self._following and reference == "base":
            # The robot resolves the link itself: a target in the base computed here would run ahead of the torso.
            # It starts from what was sent, which may be nearer than the place where the hand was let go.
            reference, pose = self._held[side] = "link_torso_5", np.linalg.inv(torso) @ self._sent[side][1]
            setattr(self.vr_state, f"{side}_T_torso2hand_locked", pose)
        # The torso draws back from a held hand when the base moves, which must not pull the arm straight.
        return reference, (pose if reference != "base" else
                           self.limiter.limit_hand(pose, shoulder, self.arm_limits[side].stretched_reach))

    def _off_the_torso(self, side: str, measured: np.ndarray, stopped: np.ndarray) -> np.ndarray:
        """The pose where a hand stops that no longer follows, nearer if its arm would come close to the torso there."""
        q, torso, elbow = self.robot.joint_positions, self.robot.pose(TORSO), self.elbows.get(side)
        elbow_angles = {side: elbow.expected_angle(q)} if elbow else {}
        enough = min(NEAR_COLLISION_M, self.limiter.nearest_to_torso(side)[0])
        shift, turn = motion_between(measured, stopped)
        for share in (1.0, 0.75, 0.5, 0.25):
            pose = pose_towards(measured, stopped, share * np.linalg.norm(shift), share * np.linalg.norm(turn))
            joints = self.target_posture.joint_positions(q, torso, torso, {side: ("base", pose)}, elbow_angles)
            if self.limiter.to_torso_at(side, joints) >= enough:
                return pose
        return measured

    def _hand_in_base(self, side: str) -> np.ndarray:
        reference, pose = self._sent[side]
        return pose if reference == "base" else self.robot.pose(TORSO) @ pose

    def _operator_arm(self, side: str) -> tuple:
        """Shoulder, elbow, wrist and the direction away from the chest, or None for each without a body."""
        if not self.guard.usable or side in self._arm_deadline:
            return None, None, None, None
        return (*self.guard.body.arm(side), self.guard.body.outward(side))

    def command_sent(self, feedback) -> bool:
        now = time.monotonic()
        for side, watch in self.watches.items():
            sent, hand = self._hand_in_base(side), self.robot.pose(HAND[side])[:3, 3]
            was_near_singular = watch.near_singular(now)
            watch.answered(arm_report(feedback, side), float(np.linalg.norm(sent[:3, 3] - hand)), now)
            if side in self._following:
                watch.follows(hand, sent[:3, 3],
                              lambda: self.target_posture.reaches(side, sent, self.robot.pose(TORSO)), now)
            if watch.near_singular(now) and not was_near_singular:
                logging.warning(f"{side}_arm: {NEAR_SINGULAR}")
        follows = self._recovery.answered(finished_parts(feedback))
        held_back = [f"{side}_arm" for side, watch in self.watches.items() if watch.keeps_brake]
        self.wants_new_stream = follows and bool(held_back)
        if self.wants_new_stream:
            logging.info(f"Opening a new command stream, because the robot would hold back {' and '.join(held_back)}.")
            self._recovery.renew()
        return follows

    def control_lost(self, why: ControlLoss) -> bool:
        now = time.monotonic()
        goes_on = self._recovery.control_lost(why, any(watch.near_singular(now) for watch in self.watches.values()), now)
        if not goes_on:
            self.note = self._recovery.reason
        return goes_on

    # Reports ------------------------------------------------------------------------

    def describe_targets(self) -> str:
        hands = [f"{side} hand {np.round(self._hand_in_base(side)[:3, 3], 2).tolist()}" for side in SIDES]
        elbows = [f"{side} elbow {np.rad2deg(elbow.angle):.0f} deg" for side, elbow in self.elbows.items()
                  if elbow.angle is not None]
        vx, vy, wz = self._base_velocity
        warnings = [f"OUT OF REACH: {self._out_of_reach}"] * bool(self._out_of_reach)
        warnings += [f"CLOSE: {' and '.join(pair)}" for pair in self.limiter.near_links()]
        return " | ".join([
            f"following: {', '.join(sorted(self._following)) or 'nothing'}",
            *["headset around the neck"] * (self.trunk.wear == "neck"),
            f"torso {describe_pose(self._sent['torso'])}", *hands, *elbows,
            f"head {np.rad2deg(self._sent['head']).round().tolist()} deg", f"base {vx:.2f} {vy:.2f} m/s {wz:.2f} rad/s",
            *warnings])

    def _publish_following(self) -> None:
        self.vr_state.is_right_following = "right" in self._following
        self.vr_state.is_left_following = "left" in self._following
        self.vr_state.is_torso_following = "torso" in self._following
        self.vr_state.mobile_linear_velocity = self._base_velocity[:2].copy()
        self.vr_state.mobile_angular_velocity = float(self._base_velocity[2])

    def _publish(self, operator: OperatorInput) -> None:
        """Fills the state that main.py publishes, in the axes and with the meaning that grip_control.py gives it."""
        published = self.vr_state
        started = {part for part in self._following if not getattr(published, f"is_{part}_following")}
        self._publish_following()
        published.base_pose = published.torso_current_pose = self._core_state.torso
        published.right_ee_current_pose = self._core_state.right_ee
        published.left_ee_current_pose = self._core_state.left_ee
        devices = {**{side: operator.state["hands"].get(side) for side in SIDES}, "head": operator.state.get("head")}
        for name, device in devices.items():
            if device is not None:
                pose = T_conv.T @ pose_to_se3(device["position"], device["rotation"]) @ T_conv
                setattr(published, f"{name}_controller_current_pose", pose)
        for side in started & set(SIDES):
            setattr(published, f"{side}_ee_start_pose", getattr(published, f"{side}_ee_current_pose"))
            setattr(published, f"{side}_controller_start_pose", getattr(published, f"{side}_controller_current_pose"))
        if "torso" in started:
            published.torso_start_pose = published.torso_current_pose
            published.head_controller_start_pose = published.head_controller_current_pose

    def _publish_targets(self) -> None:
        self.vr_state.torso_locked_pose = self._sent["torso"]
        self.vr_state.right_hand_locked_pose = self._hand_in_base("right")
        self.vr_state.left_hand_locked_pose = self._hand_in_base("left")

    def _warn(self, topic: str, message: str) -> None:
        """At most once per second and topic."""
        now = time.monotonic()
        if now - self._warned_at.get(topic, -math.inf) >= WARNING_PERIOD_S:
            self._warned_at[topic] = now
            logging.warning(message)


def ready_joints(joint_names: list) -> np.ndarray:
    names = [f"torso_{i}" for i in range(6)] + [f"{side}_arm_{i}" for side in SIDES for i in range(7)]
    degrees = dict(zip(names, Settings.ready_pose_deg))
    return np.deg2rad([degrees.get(name, 0.0) for name in joint_names])


def turn_of(pose: np.ndarray) -> float:
    return float(np.linalg.norm(Rotation.from_matrix(pose[:3, :3]).as_rotvec()))


def pitch_deg(pose: np.ndarray) -> float:
    return math.degrees(math.atan2(-pose[2, 0], math.hypot(pose[0, 0], pose[1, 0])))


def describe_pose(pose: np.ndarray) -> str:
    x, y, z = pose[:3, 3]
    return f"x {x:.2f} y {y:.2f} z {z:.2f} m pitch {pitch_deg(pose):.0f} deg"

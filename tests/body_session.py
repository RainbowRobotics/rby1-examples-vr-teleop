"""python/main.py with --body_tracking, a scripted operator and a robot that follows. In virtual time, no threads.

    def script(s):
        yield from s.start()
        yield from s.move(0.5, right_hand=(0.35, 0.0, -0.25))

    s = BodySession(monkeypatch, script)

The operator's motion goes the whole way: WebXR frame, webxr_packet.py, vr_input.py, main.run(), body_control.py. What
body_command.py and elbow_hint.py do has its own tests: here they are replaced by parts that write down their input,
unless a RobotModel is given. Then everything is real except for the network, and the robot has joints.
"""
import json
import time
import types
from dataclasses import dataclass, field

import numpy as np
import pytest
from scipy.spatial.transform import Rotation, Slerp

import fake_robot
import dry_run  # found through the path that fake_robot adds
import rby1_sdk as rby
from fake_robot import LEFT_ARM, READY_POSES, RIGHT_ARM, TORSO, SentCommand, translation
from rby1_xr_teleop.scripted import HAND_OUT, HAND_REST, SEGMENT, Operator
from rby1_xr_teleop.so3 import quat_from_matrix
from test_command_trace import ScriptEnded, TracedRobot, VirtualTime, load_main
from webxr_packet import (BODY_JOINTS, GRIP, PRIMARY, SECONDARY, STICK_CLICK, STICK_X, STICK_Y, PacketConverter)
import body_control
import loop_watch
import vr_input
from body_command import ELBOW_GAINS, BodyTargets
from body_input import CORE_JOINTS, ROBOT_FROM_WEBXR

FRAME_S = 1 / 72
SIDES = ("right", "left")
LINKS = {"torso": TORSO, "right": RIGHT_ARM, "left": LEFT_ARM}
PARTS = {TORSO: "torso", RIGHT_ARM: "right_arm", LEFT_ARM: "left_arm"}  # as the robot calls them
GRIPS = {"right_squeeze": 1.0, "left_squeeze": 1.0}
NO_GRIPS = {"right_squeeze": 0.0, "left_squeeze": 0.0}


class RecordingLimiter:
    """Limits nothing, and keeps the last target for None as the real one does once it has braked."""

    near, out_of_reach = frozenset(), None  # near: the arms that are close to something
    torso_stopped, stopped_hands, torso_goal = False, frozenset(), np.eye(4)
    nearest = ()
    to_torso = {}  # side -> m, of the measured arm
    reach = None  # only TargetPosture uses it

    def __init__(self, dyn_robot, joint_names, model, torso_max_pitch, folded_reach):
        self.model, self.torso_max_pitch, self.calls = model, torso_max_pitch, []
        self.hands = {}  # side -> last target

    def reset(self, torso_pose, head):
        self.calls.append(("reset", np.array(torso_pose), np.array(head)))
        self.torso, self.head = np.array(torso_pose), np.array(head)

    def limit_torso_pose(self, target, dt, base_moving=False, hands_on_chest=frozenset(), hands_following=frozenset()):
        self.calls.append(("torso", dt, base_moving, hands_on_chest))
        self.torso = self.torso if target is None else target
        return self.torso

    def limit_hand(self, target, shoulder, reach):
        self.calls.append(("hand", np.array(shoulder), reach))
        return target

    def start_hand(self, side, hand, torso_pose):
        self.calls.append(("start", side))
        self.hands[side] = np.array(hand)

    def carried_hand(self, side, torso_pose):  # by a torso that rests
        return self.hands[side]

    def follow_hand(self, side, target, torso_pose, shoulder, reach, dt, turned_back):
        self.hands[side] = turned_back(self.limit_hand(target, shoulder, reach))
        return self.hands[side]

    def limit_head(self, target, dt):
        self.head = self.head if target is None else np.array(target)
        return self.head

    def near_collision(self, joint_positions, at_targets, with_late_torso):
        return bool(self.near)

    def nearest_to_torso(self, side):  # which is behind the hand
        return self.to_torso.get(side, np.inf), np.array([1.0, 0.0, 0.0])

    def to_torso_at(self, side, joint_positions):
        return self.to_torso.get(side, np.inf)

    def near_arms(self):
        return self.near

    def near_links(self):
        return []

    def unreachable(self, torso_pose):
        return self.out_of_reach


class RecordingArmLimits:
    """Limits nothing: the fake dynamics know no joint axes."""

    folded_reach, stretched_reach = 0.2, 0.55
    at_limit = frozenset()  # sides
    straight = frozenset()
    keep_brake = frozenset()

    def __init__(self, dyn_robot, joint_names, side):
        self.side, self.calls, self.elbow_shown = side, [], None

    def guide_elbow(self, shown):
        self.elbow_shown = shown

    def start(self, joints):
        self.calls.append("start")

    def close_behind(self, planned, age_s):
        self.calls.append(("close", np.array(planned), age_s))

    def is_reached(self, planned):
        return self.side in self.at_limit

    def keeps_brake(self, planned, measured):
        return self.side in self.keep_brake

    def is_straight(self, measured):
        return self.side in self.straight

    def within(self, joints):
        return joints


class MeasuredPosture:
    out_of_reach = frozenset()  # sides

    def __init__(self, dyn_robot, joint_names, torso_reach, arm_limits):
        pass

    def on_the_way(self, measured, torso_measured, torso_target, hands, elbow_angles):
        return measured, None

    def joint_positions(self, measured, torso_measured, torso_target, hands, elbow_angles):
        return measured

    def turned_back(self, side, hand, measured, torso_measured):
        return hand

    def reaches(self, side, hand, torso_measured):
        return side not in self.out_of_reach


class RecordingElbow:
    angle = None

    def __init__(self, dyn_robot, joint_names, side, limits):
        self.side, self.calls = side, []

    def reset(self):
        self.calls.append("reset")

    def hold(self):
        self.calls.append("hold")

    def expected_angle(self, joint_positions):
        return 0.0

    def update(self, *arguments):
        names = ("shoulder elbow wrist outward hand_target torso_pose joint_positions engaged near_collision nearest "
                 "dt").split()
        self.calls.append(dict(zip(names, arguments, strict=True)))
        return np.full(7, 0.1) if arguments[7] else None


class PassingBuilder:
    def __init__(self, rby_module, dyn_robot, joint_names, period_s, arm_limits):
        self.period_s = period_s

    def build(self, targets, no_head):
        assert no_head == (targets.head is None)
        return types.SimpleNamespace(real=rby.ComponentBasedCommandBuilder(), targets=targets)


@dataclass
class Sent:
    time: float
    targets: object
    following: frozenset
    measured: dict  # poses of the robot at that moment

    def pose(self, part):
        """The target in the base frame."""
        if part == "torso":
            return self.targets.torso
        pose = getattr(self.targets, f"{part}_hand")
        return pose if getattr(self.targets, f"{part}_reference") == "base" else self.measured[TORSO] @ pose


BODY = "component_based_command.body_command.body_component_based_command"


class FollowingRobot(TracedRobot):
    """Goes to its last target with a lag while a stream is open, and integrates its base velocity."""

    pace = 0.3  # the part of the way to its target that it goes in one period
    restart_s = 0.1  # from the end of a stream until the robot is ready for the next one, as in the simulator
    manipulability = 100.0
    planned = np.full(7, 0.5)  # the joints of both arms in its report
    hangs_m = 0.0  # how far a load pulls the torso and the hands below their targets

    def __init__(self, clock, version="1.3"):
        super().__init__(clock)
        self.poses = {**READY_POSES, TORSO: translation(0.02, 0.0, 1.0), RIGHT_ARM: translation(0.3, -0.3, 0.7),
                      LEFT_ARM: translation(0.3, 0.3, 0.7)}
        self.history = [dict(READY_POSES)]
        self.version, self.following, self.publishes = version, None, True
        self.state_rate = self.state_callback = None
        self.state_ended = False
        self.on_command = lambda targets: None
        self.ended = set()  # parts ("torso", "right_arm", "left_arm") that ignore the rest of this stream
        self.busy_until = 0.0
        self.cancelled = False  # the control, by cancel_control()
        self.unreachable = False

    def end_part(self, *parts):
        """The robot gives them up by itself, as it does when it finds no joint motion in time."""
        self.ended |= set(parts)

    def wait_for_control_ready(self, timeout_ms):
        waits = min(timeout_ms / 1000, max(0.0, self.busy_until - self.clock.now))
        if waits:
            self.clock.sleep(waits)
        return self.ready and not self.fault and self.enabled and self.clock.now >= self.busy_until - 1e-9

    def get_robot_info(self):
        return types.SimpleNamespace(robot_model_version=self.version)

    def note(self, event):
        super().note(event)
        if event == "stream.cancel":
            self.following, self.busy_until = None, self.clock.now + self.restart_s

    def end_state_stream(self):
        """As the robot does it: without a word, and the SDK keeps the dead stream until it is told to stop it."""
        self.state_ended = True

    def stop_state_update(self):
        self.state_callback = None

    def start_state_update(self, callback, rate):
        if self.state_callback is not None:
            return
        first_time, self.state_rate = self.state_rate is None, rate
        self.state_callback, self.state_ended = callback, False
        if first_time:
            self.clock.every(1 / rate, 0.007, self._move_and_publish)
        else:
            self.note("state.again")

    def _move_and_publish(self, _):
        if self.following is not None and not self.fault:
            self._follow(self.following, 1 / self.state_rate)
            self._drive(self.following, 1 / self.state_rate)
        q = self._measure()
        if self.publishes and self.state_callback is not None and not self.state_ended:
            self.state_callback(types.SimpleNamespace(position=q, center_of_mass=np.zeros(3),
                                                      odometry=self.odometry.copy()))

    def create_command_stream(self):
        assert self.wait_for_control_ready(0), "the robot refuses a second stream"
        self.note("stream.create")
        self.ended.clear()
        self.cancelled = False
        return self

    def cancel_control(self):
        self.note("cancel_control")
        if self.unreachable:
            raise RuntimeError("gRPC call failed")
        self.following, self.cancelled = None, True
        return True

    def _measure(self):
        self.history.append({link: translation(0.0, 0.0, -self.hangs_m if link in PARTS else 0.0) @ pose
                             for link, pose in self.poses.items()})
        q = np.zeros(len(self.model().robot_joint_names))
        q[0] = len(self.history) - 1  # how TracedDynamics finds the poses
        return q

    def _targets(self, builder):
        """None for the ready pose."""
        return getattr(builder.child("set_command"), "targets", None)

    def send_command(self, builder, timeout_ms=None):
        targets = self._targets(builder)
        if targets is None:
            self.note("ready.start")
            return fake_robot.FakeReadyMotion(self)
        if self.fault or self.stream_error or self.cancelled:
            raise RuntimeError("This command stream is expired")
        self.following = targets
        self.on_command(targets)
        assert self.send_delay_s <= (timeout_ms or 1000) / 1000, "the SDK hangs for good after this time"
        self.clock.sleep(self.send_delay_s)
        if self.cancelled:
            raise RuntimeError("This command stream is expired")
        return fake_robot.command_feedback(*self.finished_parts, *(f"{BODY}.{part}_command" for part in self.ended),
                                           values=self._report())

    def _report(self):
        """What it says about its arms: path in the feedback -> value."""
        arms = [f"{BODY}.{side}_arm_command.cartesian_impedance_control_command" for side in SIDES]
        return {f"{arm}.{name}": value for arm in arms
                for name, value in (("set_position", self.planned), ("manipulability", self.manipulability))}

    def cancel(self):
        self.note("stream.cancel")

    def _follow(self, targets, dt):
        poses = dict(self.poses)
        goals = {TORSO: targets.torso,
                 **{LINKS[side]: poses[TORSO if getattr(targets, f"{side}_reference") == TORSO else "base"]
                    @ getattr(targets, f"{side}_hand") for side in ("right", "left")}}
        for link, goal in goals.items():
            if PARTS[link] in self.ended:
                continue
            moved = np.eye(4)
            moved_to = Slerp([0, 1], Rotation.from_matrix([poses[link][:3, :3], goal[:3, :3]]))(self.pace)
            moved[:3, :3] = moved_to.as_matrix()
            moved[:3, 3] = (1 - self.pace) * poses[link][:3, 3] + self.pace * goal[:3, 3]
            poses[link] = moved
        self.poses = poses

    def _drive(self, targets, dt):
        vx, vy, wz = np.multiply(targets.base_velocity, dt)
        self.odometry = self.odometry @ [[np.cos(wz), -np.sin(wz), vx], [np.sin(wz), np.cos(wz), vy], [0, 0, 1]]


class JointedRobot(FollowingRobot):
    """Has the kinematics and joint limits of a robot model, and reads its targets from the commands of the SDK.

    It solves for its joints step by step, as the robot does, and independently of the closed forms in python/.
    It has no mass: nothing about forces or balance can be learned from it. The joints that it plans with and the
    measured ones are the same.
    As the robot does, it gives up an arm with a joint outside the limits of the command, and stops with a fault when
    an arm comes close to a singular posture.
    """

    HAND_GAIN, POSTURE_GAIN = 20.0, 4.0  # 1/s
    stuck_deg = {}  # joint -> angle where something in the way keeps it when the arms go to the ready pose
    OUTSIDE = np.deg2rad(0.1)
    SINGULAR = 1e4
    # How late the arms and the torso follow (s). In the MuJoCo simulator, robot software 0.10.6: about 0.5 and 0.25.
    arm_delay_s = torso_delay_s = 0.0

    def __init__(self, clock, model, version):
        super().__init__(clock, version)
        self.robot_model, self.q = model, model.q()
        self.received = []  # (time, targets, the postures of both arms)
        names = model.joint_names
        self.columns = {TORSO: [names.index(f"torso_{i}") for i in range(6)],
                        **{LINKS[side]: [names.index(f"{side}_arm_{i}") for i in range(7)] for side in SIDES}}
        self.head = [names.index(f"head_{i}") for i in range(2)]
        self.links = ["base", TORSO, RIGHT_ARM, LEFT_ARM, "link_right_arm_0", "link_left_arm_0"]
        self.state = model.dynamics.make_state(self.links, names)
        dynamics = model.dynamics
        self.lower, self.upper, self.speed = (np.array(limit(self.state)) for limit in (
            dynamics.get_limit_q_lower, dynamics.get_limit_q_upper, dynamics.get_limit_qdot_upper))
        self.joint_history = []  # (time, joint positions)
        self.arm_reports = []  # (time, side -> the number that is tested for a singular posture)
        self.command_limits = (self.lower.copy(), self.upper.copy())
        self._update_poses()

    def model(self):
        return {"a": rby.Model_A, "m": rby.Model_M}[self.robot_model.name]()

    def get_dynamics(self):
        return self.robot_model.dynamics

    def note(self, event):
        super().note(event)
        if event == "ready.done":
            self.q = self.robot_model.ready(**self.stuck_deg)
            self._update_poses()

    def _update_poses(self):
        self.state.set_q(self.q)
        self.robot_model.dynamics.compute_forward_kinematics(self.state)
        self.robot_model.dynamics.compute_diff_forward_kinematics(self.state)
        self.poses = {link: np.array(self.robot_model.dynamics.compute_transformation(self.state, 0, index))
                      for index, link in enumerate(self.links)}

    def _measure(self):
        self.joint_history.append((self.clock.now, self.q.copy()))
        return self.q.copy()

    def _targets(self, builder):
        component = builder.child("set_command")
        if component.child("set_mobility_command") is None:
            return None
        sent = SentCommand.parse(builder)
        elbows, postures = {}, {}
        for side in SIDES:
            arm = component.child("set_body_command").child(f"set_{side}_arm_command")
            posture, _, *gains = arm.arguments("set_nullspace_joint_target")
            postures[side] = posture
            elbows[f"{side}_elbow"] = posture if tuple(gains) == ELBOW_GAINS else None
        targets = BodyTargets(
            torso=sent.targets[TORSO], right_hand=sent.targets[RIGHT_ARM], left_hand=sent.targets[LEFT_ARM],
            right_reference=sent.references[RIGHT_ARM], left_reference=sent.references[LEFT_ARM],
            head=None if sent.head is None else np.array(sent.head),
            base_velocity=(*sent.base_linear.tolist(), sent.base_angular), **elbows,
            reset_reference=frozenset(part for part, link in LINKS.items() if sent.resets[link]))
        self.received.append((self.clock.now, targets, postures))
        self.command_limits = (self.lower.copy(), self.upper.copy())
        for joint, (lower, upper) in sent.joint_limits.items():
            index = self.robot_model.joint_names.index(joint)
            self.command_limits[0][index], self.command_limits[1][index] = lower, upper
        for link in (RIGHT_ARM, LEFT_ARM):
            q, lower, upper = (values[self.columns[link]] for values in (self.q, *self.command_limits))
            if np.any((q < lower - self.OUTSIDE) | (q > upper + self.OUTSIDE)):
                self.end_part(PARTS[link])
        return targets

    def _report(self):
        report, numbers = {}, {}
        for side in SIDES:
            index = self.links.index(LINKS[side])
            jacobian = np.array(self.robot_model.dynamics.compute_space_jacobian(
                self.state, self.links.index(TORSO), index))[:, self.columns[LINKS[side]]]
            at = np.array(self.robot_model.dynamics.compute_transformation(self.state, self.links.index(TORSO), index))
            jacobian[3:] += np.cross(jacobian[:3], at[:3, 3], axis=0)  # the velocity of the hand, not at the origin
            sizes = np.linalg.svd(jacobian, compute_uv=False)
            numbers[side] = float((sizes[0] / max(sizes[-1], 1e-9)) ** 2)
            arm = f"{BODY}.{side}_arm_command.cartesian_impedance_control_command"
            report[f"{arm}.set_position"] = self.q[self.columns[LINKS[side]]].copy()
            report[f"{arm}.manipulability"] = numbers[side]
        self.arm_reports.append((self.clock.now, numbers))
        if max(numbers.values()) > self.SINGULAR:
            self.fault = "MinorFault"
        return report

    def _received(self, delay_s):
        """What was sent so long ago in this stream, or at its beginning."""
        begin = self.events("stream.create")[-1]
        stream = [entry for entry in self.received[-60:] if entry[0] >= begin]
        return ([entry for entry in stream if entry[0] <= self.clock.now - delay_s] or stream[:1])[-1]

    def _follow(self, targets, dt):
        if "torso" not in self.ended:
            self._reach(TORSO, "base", self._received(self.torso_delay_s)[1].torso, None, dt)
            self._update_poses()
        _, late, postures = self._received(self.arm_delay_s)
        for side in SIDES:
            if PARTS[LINKS[side]] in self.ended:
                continue
            self._reach(LINKS[side], getattr(late, f"{side}_reference"), getattr(late, f"{side}_hand"),
                        postures[side], dt)
        if targets.head is not None:
            self.q[self.head] += 0.3 * (targets.head - self.q[self.head])
        self._update_poses()

    def _reach(self, link, reference, goal, posture, dt):
        """One step of inverse kinematics from the measured pose, with the posture in the nullspace of the hand."""
        columns = self.columns[link]
        pose = np.linalg.inv(self.poses[reference]) @ self.poses[link]
        turn = Rotation.from_matrix(goal[:3, :3] @ pose[:3, :3].T).as_rotvec() * self.HAND_GAIN
        shift = (goal[:3, 3] - pose[:3, 3]) * self.HAND_GAIN
        jacobian = np.array(self.robot_model.dynamics.compute_space_jacobian(
            self.state, self.links.index(reference), self.links.index(link)))[:, columns]
        lower, upper = (np.array(limits[columns]) for limits in self.command_limits)
        free = np.ones(len(columns), dtype=bool)
        for _ in range(3):  # joints that stand at a limit leave the hand to the others
            # A space Jacobian gives the velocity of the point at the origin.
            inverse = (jacobian * free).T @ np.linalg.inv((jacobian * free) @ jacobian.T + 1e-6 * np.eye(6))
            velocity = inverse @ np.r_[turn, shift - np.cross(turn, pose[:3, 3])]
            if posture is not None:
                wanted = (posture - self.q[columns]) * self.POSTURE_GAIN * free
                velocity += wanted - inverse @ (jacobian @ wanted)
            velocity /= max(1.0, np.max(np.abs(velocity) / self.speed[columns]))
            moved = self.q[columns] + velocity * dt
            stuck = free & ((moved < lower) & (velocity < 0) | (moved > upper) & (velocity > 0))
            if not stuck.any():
                break
            free &= ~stuck
        self.q[columns] = np.clip(moved, np.minimum(lower, self.q[columns]), np.maximum(upper, self.q[columns]))


@dataclass
class ScriptedOperator(Operator):
    """The core's scripted operator with the click of the left stick and faults of the tracking."""

    left_click: bool = False
    chest_shift: tuple = (0.0, 0.0, 0.0)  # an error of the chest alone
    shoulder_shift: tuple = (0.0, 0.0, 0.0)
    elbow_lift_deg: float = 0.0  # both elbows away from the chest, the hands stay
    hands_down_deg: float = 0.0  # both hands turned downwards in place
    bone_scale: float = 1.0  # the elbows move away from the shoulders
    chest_pitch_deg: float = 0.0  # bending forwards
    spoil: dict = field(default_factory=dict)  # joint -> pose to send instead
    frozen: bool = False
    malformed: frozenset = frozenset()  # of "head", "right" and "left": devices with a pose that is none
    left_x: bool = False
    wear: str = "head"
    # With "neck": the headset from the middle of the shoulders, and how it hangs (roll, down, yaw in deg).
    hang: tuple = (0.15, 0.0, -0.10)
    mount: tuple = (10.0, 40.0, 8.0)
    bow_deg: float = 0.0  # about the hips; the shoulders, hands and headset come along
    head_frozen: bool = False  # the browser goes on returning the last pose of the headset
    origin: int = 1  # of the poses; the headset may reset it

    def trunk(self):
        return Rotation.from_matrix(self.body_rotation()) * Rotation.from_euler("y", self.bow_deg, degrees=True)

    def on_trunk(self, point):
        hips = np.array([0.0, 0.0, 0.95])
        return self._chest() + hips + self.trunk().apply(np.array(point) - hips)

    def shoulder(self, side):
        return self.on_trunk([0.0, -0.2 if side == "right" else 0.2, 1.40]) if self.bow_deg else super().shoulder(side)

    def head_position(self):
        if self.wear == "head":
            return super().head_position()
        return self.on_trunk(np.array([0.0, 0.0, 1.40]) + self.hang)

    def head_orientation(self):
        if self.wear == "head":
            return super().head_orientation()
        roll, down, yaw = self.mount
        hangs = (Rotation.from_euler("z", yaw, degrees=True) * Rotation.from_euler("y", down, degrees=True)
                 * Rotation.from_euler("x", roll, degrees=True))
        return (self.trunk() * hangs * Rotation.from_matrix(ROBOT_FROM_WEBXR)).as_quat()


class BodySession:
    def __init__(self, monkeypatch, script, version="1.3", model=None, **options):
        """`model` is a RobotModel, for a session with the real limits, commands and elbows."""
        self.clock, self.op, self.link, self.model = VirtualTime(), ScriptedOperator(), True, model
        self.robot = FollowingRobot(self.clock, version) if model is None else JointedRobot(self.clock, model, version)
        self.converter = PacketConverter(body_tracking=True)
        self.tick_seconds = []  # of computing, for each step() with its command()
        self.tick_times = []
        self.sent, self.statuses, self.marks, self.failure = [], [], {}, None
        self._script, self._resume_at, self._frozen_body, self._frames = script(self), 0.4, None, 0
        self._last_head = None
        self.robot.on_command = self._record
        self._run(monkeypatch, options)

    # For the script ---------------------------------------------------------------

    def set(self, **operator):
        for name, value in operator.items():
            if not hasattr(self.op, name):
                raise AttributeError(f"the operator has no {name}")
            setattr(self.op, name, value)

    def hold(self, seconds, **operator):
        self.set(**operator)
        yield seconds

    def move(self, seconds, **targets):
        start = {name: np.asarray(getattr(self.op, name), dtype=float) for name in targets}
        frames = round(seconds / FRAME_S)
        for frame in range(1, frames + 1):
            for name, value in start.items():
                now = value + (np.asarray(targets[name]) - value) * frame / frames
                setattr(self.op, name, float(now) if now.ndim == 0 else tuple(now))
            yield FRAME_S

    def press_a(self, seconds=0.2):
        yield from self.hold(seconds, right_a=True)
        self.op.right_a = False

    def start(self, hands=HAND_OUT):
        """Arms out, right A, and hands back to rest during the ready pose."""
        yield from self.move(0.4, right_hand=hands, left_hand=hands)
        yield from self.press_a()
        yield 0.6
        yield from self.move(0.3, right_hand=HAND_REST, left_hand=HAND_REST)
        yield 0.7

    def mark(self, name):
        self.marks[name] = self.clock.now

    # Results ----------------------------------------------------------------------

    def between(self, first, last=None):
        """What was sent from this mark on, up to another one."""
        start, end = self.marks[first], self.marks[last] if last else np.inf
        return [sent for sent in self.sent if start < sent.time <= end]

    def moved(self, part, first, last=None):
        """The farthest that the target of a part has been from where it was at a mark (m), and the turn (deg)."""
        before = [sent for sent in self.sent if sent.time <= self.marks[first]][-1].pose(part)
        poses = [sent.pose(part) for sent in self.between(first, last)]
        assert poses, "nothing was sent"
        return (max(np.linalg.norm(pose[:3, 3] - before[:3, 3]) for pose in poses),
                max(np.rad2deg(Rotation.from_matrix(pose[:3, :3] @ before[:3, :3].T).magnitude()) for pose in poses))

    def followed(self, first, last=None):
        return set().union(*(sent.following for sent in self.between(first, last)))

    def note_at(self, mark):
        return [status for t, status in self.statuses if t <= self.marks[mark]][-1].get("note")

    # The headset ------------------------------------------------------------------

    def _next_frame(self, _):
        while self.clock.now >= self._resume_at - 1e-9:
            try:
                self._resume_at += next(self._script)
            except StopIteration:
                raise ScriptEnded from None
        self._frames += 1
        if self.link:
            packet = self.converter.convert(self._webxr_frame(), self.clock.now)
            self.vr_input.feed(json.dumps(packet))

    def _webxr_frame(self):
        frame = self.op.xr_frame()
        hands = {}
        for side in ("right", "left"):
            inputs = self.op.controller_inputs(side)
            state = getattr(frame, side)
            pressed = {PRIMARY: inputs["primary"] or side == "left" and self.op.left_x,
                       SECONDARY: inputs["secondary"], GRIP: inputs["squeeze"] > 0.5,
                       STICK_CLICK: side == "left" and self.op.left_click}
            turn = Rotation.from_euler("y", self.op.hands_down_deg, degrees=True)
            axes = [0.0] * 4
            axes[STICK_X], axes[STICK_Y] = inputs["thumb"][0], -inputs["thumb"][1]
            hands[side] = {
                "grip": webxr_values(state.position, (Rotation.from_quat(state.orientation) * turn).as_quat())
                if state else None,
                "tracked": state is not None,
                "axes": axes, "buttons": [[bool(pressed.get(i)), inputs["squeeze"] if i == GRIP else 0.0]
                                          for i in range(7)]}
        if not (self.op.head_frozen and self._last_head):
            noise = 1e-5 * (self._frames % 2)
            self._last_head = webxr_values(frame.head.position + noise, frame.head.orientation) if frame.head else None
        nothing = [float("nan")] * 7
        for side in self.op.malformed & hands.keys():
            hands[side].update(grip=nothing, tracked=True)
        return {"type": "frame", "time": self.clock.now * 1000, "tick": None, "hands": hands, "wear": self.op.wear,
                "origin": self.op.origin, "head": nothing if "head" in self.op.malformed else self._last_head,
                "body": self._webxr_body(frame.body)}

    def _webxr_body(self, body):
        if not self.op.body_tracked:
            return None
        if self.op.frozen and self._frozen_body:
            return self._frozen_body
        noise = 1e-4 * (self._frames % 2)
        joints = {}
        pitch = quat_from_matrix(self.op.body_rotation() @ Rotation.from_euler(
            "y", self.op.chest_pitch_deg, degrees=True).as_matrix())
        for name in BODY_JOINTS:
            index = int(CORE_JOINTS[name])
            position = body.positions[index] + noise
            if name == "spine-upper":
                position = position + self.op.chest_shift
            elif name.endswith("arm-upper"):
                position = position + self.op.shoulder_shift
            elif name.endswith("arm-lower"):
                side = name.split("-")[0]
                shoulder = body.positions[int(CORE_JOINTS[f"{side}-arm-upper"])]
                wrist = body.positions[int(CORE_JOINTS[f"{side}-hand-wrist"])]
                position = rigid_elbow(shoulder, wrist, self.op.bone_scale * SEGMENT,
                                       self.op.elbow_lift_deg * (1 if side == "left" else -1)) + noise
            joints[name] = webxr_values(position, pitch if name == "spine-upper" else body.orientations[index])
        self._frozen_body = {**joints, **self.op.spoil}
        return self._frozen_body

    # main.py ------------------------------------------------------------------------

    def _record(self, targets):
        self.sent.append(Sent(self.clock.now, targets, frozenset(self.mode._following), dict(self.robot.poses)))

    def _measure_time(self, mode):
        step, command = mode.step, mode.command

        def timed_step(*arguments):
            self.tick_times.append(self.clock.now)
            start = time.thread_time()
            step(*arguments)
            self.tick_seconds.append(time.thread_time() - start)

        def timed_command():
            start = time.thread_time()
            result = command()
            self.tick_seconds[-1] += time.thread_time() - start
            return result

        mode.step, mode.command = timed_step, timed_command

    def _run(self, monkeypatch, options):
        session, clock, main = self, self.clock, load_main()

        class ScriptedInput(main.VRInput):
            def open(self, *_):
                session.vr_input = self
                clock.every(FRAME_S, 0.003, session._next_frame)

            def set_status(self, **status):
                if status != self._status:
                    session.statuses.append((clock.now, status))
                super().set_status(**status)

            def set_alarm(self, note):
                before = self._alarm
                super().set_alarm(note)
                if self._alarm != before:
                    session.statuses.append((clock.now, {**self._status, **self._alarm}))

        sdk = types.SimpleNamespace(**{n: getattr(rby, n) for n in dir(rby) if not n.startswith("__")})
        for name in fake_robot.BUILDERS:
            setattr(sdk, name, lambda *a, _name=name: fake_robot.RecordingBuilder(_name, *a))
        sdk.create_robot = lambda *_: self.robot
        main.rby, main.VRInput = sdk, ScriptedInput
        main.open_zmq_pub_socket = main.publish_gv = lambda _: None
        main.start_webxr_bridge = lambda args: types.SimpleNamespace(
            poll=lambda: None, wait=lambda: None, stdin=types.SimpleNamespace(close=lambda: None))
        main.time = types.SimpleNamespace(monotonic=clock.monotonic, sleep=clock.sleep)
        for user in (fake_robot, vr_input, dry_run, body_control):
            monkeypatch.setattr(user, "time", main.time)
        monkeypatch.setattr(loop_watch.LoopWatch, "start",
                            lambda watch: clock.every(loop_watch.PERIOD_S, 0.001, lambda _: watch.check()))
        monkeypatch.setattr(loop_watch, "threading", types.SimpleNamespace(
            Thread=lambda target, args=(), **_: types.SimpleNamespace(start=lambda: target(*args))))
        if self.model is None:
            monkeypatch.setattr(body_control, "ArmLimits", RecordingArmLimits)
            monkeypatch.setattr(body_control, "TargetLimiter", RecordingLimiter)
            monkeypatch.setattr(body_control, "BodyCommandBuilder", PassingBuilder)
            monkeypatch.setattr(body_control, "ElbowHint", RecordingElbow)
            monkeypatch.setattr(body_control, "TargetPosture", MeasuredPosture)
        create = body_control.BodyControl.create.__func__

        def create_and_keep(cls, *args):
            session.mode = create(cls, *args)
            session._measure_time(session.mode)
            return session.mode

        monkeypatch.setattr(body_control.BodyControl, "create", classmethod(create_and_keep))
        args = main.parse_args(["--webxr", "--body_tracking", "--no_gripper"])
        vars(args).update({"rby1_model": self.model.name} if self.model else {}, **options)
        self.vr_state = main.SystemContext.vr_state
        with pytest.raises(ScriptEnded):
            main.main(args)


def rigid_elbow(shoulder, wrist, segment, swivel_deg):
    """The core's operator has an elbow below the middle of the arm, which changes the length of the bones."""
    axis = (wrist - shoulder) / np.linalg.norm(wrist - shoulder)
    down = np.array([0.0, 0.0, -1.0]) - axis * -axis[2]
    half = np.linalg.norm(wrist - shoulder) / 2
    offset = np.sqrt(segment**2 - half**2) * down / np.linalg.norm(down)
    return shoulder + half * axis + Rotation.from_rotvec(axis * np.deg2rad(swivel_deg)).apply(offset)


def webxr_values(position, orientation):
    rotation = Rotation.from_matrix(ROBOT_FROM_WEBXR.T) * Rotation.from_quat(orientation)
    return [*(ROBOT_FROM_WEBXR.T @ position).tolist(), *rotation.as_quat().tolist()]

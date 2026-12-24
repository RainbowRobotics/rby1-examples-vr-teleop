"""python/main.py with --body_tracking, a scripted operator and a robot that follows. In virtual time, no threads.

    def script(s):
        yield from s.start()
        yield from s.move(0.5, right_hand=(0.35, 0.0, -0.25))

    s = BodySession(monkeypatch, script)

The operator's motion goes the whole way: WebXR frame, webxr_packet.py, vr_input.py, main.run(), body_control.py. What
body_command.py and elbow_hint.py do has its own tests: here they are replaced by parts that write down their input.
"""
import json
import sys
import types
from dataclasses import dataclass, field, make_dataclass

import numpy as np
import pytest
from scipy.spatial.transform import Rotation, Slerp

import fake_robot
import dry_run  # found through the path that fake_robot adds
import rby1_sdk as rby
from fake_robot import LEFT_ARM, READY_POSES, RIGHT_ARM, TORSO, translation
from rby1_xr_teleop.scripted import HAND_OUT, HAND_REST, SEGMENT, Operator
from rby1_xr_teleop.so3 import quat_from_matrix
from test_command_trace import ScriptEnded, TracedRobot, VirtualTime, load_main
from webxr_packet import (BODY_JOINTS, GRIP, PRIMARY, SECONDARY, STICK_CLICK, STICK_X, STICK_Y, PacketConverter)

try:
    import body_command, elbow_hint  # noqa: E401, F401
except ImportError:  # the adapter can be tested without them
    names = ("torso right_hand left_hand right_reference left_reference head base_velocity right_elbow left_elbow "
             "reset_reference").split()
    sys.modules.setdefault("body_command", types.SimpleNamespace(
        BodyTargets=make_dataclass("BodyTargets", names), TargetLimiter=None, BodyCommandBuilder=None))
    sys.modules.setdefault("elbow_hint", types.SimpleNamespace(ElbowHint=None))

import body_control  # noqa: E402
import vr_input  # noqa: E402
from body_input import CORE_JOINTS, ROBOT_FROM_WEBXR  # noqa: E402

FRAME_S = 1 / 72
LINKS = {"torso": TORSO, "right": RIGHT_ARM, "left": LEFT_ARM}
GRIPS = {"right_squeeze": 1.0, "left_squeeze": 1.0}
NO_GRIPS = {"right_squeeze": 0.0, "left_squeeze": 0.0}


class RecordingLimiter:
    """Limits nothing, and keeps the last target for None as the real one does once it has braked."""

    near, out_of_reach = False, None

    def __init__(self, dyn_robot, joint_names, model, torso_max_pitch):
        self.model, self.torso_max_pitch, self.calls = model, torso_max_pitch, []

    def reset(self, torso_pose, head):
        self.calls.append(("reset", np.array(torso_pose), np.array(head)))
        self.torso, self.head = np.array(torso_pose), np.array(head)

    def limit_torso_pose(self, target, dt, base_moving=False, hands_on_chest=frozenset()):
        self.calls.append(("torso", dt, base_moving, hands_on_chest))
        self.torso = self.torso if target is None else target
        return self.torso

    def limit_hand(self, target, shoulder, reach):
        self.calls.append(("hand", np.array(shoulder), reach))
        return target

    def limit_head(self, target, dt):
        self.head = self.head if target is None else np.array(target)
        return self.head

    def near_collision(self, joint_positions):
        return self.near

    def unreachable(self, torso_pose):
        return self.out_of_reach


class RecordingElbow:
    def __init__(self, dyn_robot, joint_names, side):
        self.side, self.calls = side, []

    def reset(self):
        self.calls.append("reset")

    def hold(self):
        self.calls.append("hold")

    def update(self, *arguments):
        names = "shoulder elbow wrist outward hand_target torso_pose joint_positions engaged near_collision dt".split()
        self.calls.append(dict(zip(names, arguments, strict=True)))
        return np.full(7, 0.1) if arguments[7] else None


class PassingBuilder:
    def __init__(self, rby_module, dyn_robot, joint_names):
        pass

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


class FollowingRobot(TracedRobot):
    """Goes to its last target with a lag while a stream is open, and integrates its base velocity."""

    def __init__(self, clock, version="1.3"):
        super().__init__(clock)
        self.poses = {**READY_POSES, TORSO: translation(0.02, 0.0, 1.0), RIGHT_ARM: translation(0.3, -0.3, 0.7),
                      LEFT_ARM: translation(0.3, 0.3, 0.7)}
        self.history = [dict(READY_POSES)]
        self.version, self.following, self.publishes = version, None, True
        self.on_command = lambda targets: None

    def get_robot_info(self):
        return types.SimpleNamespace(robot_model_version=self.version)

    def note(self, event):
        super().note(event)
        if event == "stream.cancel":
            self.following = None

    def start_state_update(self, callback, rate):
        self.state_rate = rate
        joints = len(self.model().robot_joint_names)

        def publish(_):
            self._follow(1 / rate)
            self.history.append(dict(self.poses))
            q = np.zeros(joints)
            q[0] = len(self.history) - 1  # how TracedDynamics finds the poses
            if self.publishes:
                callback(types.SimpleNamespace(position=q, center_of_mass=np.zeros(3), odometry=self.odometry.copy()))

        self.clock.every(1 / rate, 0.007, publish)

    def create_command_stream(self):
        self.note("stream.create")
        return self

    def send_command(self, builder, timeout_ms=None):
        targets = getattr(builder.child("set_command"), "targets", None)
        if targets is None:
            self.note("ready.start")
            return fake_robot.FakeReadyMotion(self)
        self.following = targets
        self.on_command(targets)
        self.clock.sleep(self.send_delay_s)
        return fake_robot.command_feedback(*self.finished_parts)

    def cancel(self):
        self.note("stream.cancel")

    def _follow(self, dt):
        targets = self.following
        if targets is None:
            return
        poses = dict(self.poses)
        goals = {TORSO: targets.torso,
                 **{LINKS[side]: poses[TORSO if getattr(targets, f"{side}_reference") == TORSO else "base"]
                    @ getattr(targets, f"{side}_hand") for side in ("right", "left")}}
        for link, goal in goals.items():
            moved = np.eye(4)
            moved[:3, :3] = Slerp([0, 1], Rotation.from_matrix([poses[link][:3, :3], goal[:3, :3]]))(0.3).as_matrix()
            moved[:3, 3] = 0.7 * poses[link][:3, 3] + 0.3 * goal[:3, 3]
            poses[link] = moved
        self.poses = poses
        vx, vy, wz = np.multiply(targets.base_velocity, dt)
        self.odometry = self.odometry @ [[np.cos(wz), -np.sin(wz), vx], [np.sin(wz), np.cos(wz), vy], [0, 0, 1]]


@dataclass
class ScriptedOperator(Operator):
    """The core's scripted operator with the click of the left stick and faults of the tracking."""

    left_click: bool = False
    chest_shift: tuple = (0.0, 0.0, 0.0)  # an error of the chest alone
    shoulder_shift: tuple = (0.0, 0.0, 0.0)
    bone_scale: float = 1.0  # the elbows move away from the shoulders
    chest_pitch_deg: float = 0.0  # bending forwards
    spoil: dict = field(default_factory=dict)  # joint -> pose to send instead
    frozen: bool = False


class BodySession:
    def __init__(self, monkeypatch, script, version="1.3", **options):
        self.clock, self.op, self.link = VirtualTime(), ScriptedOperator(), True
        self.robot, self.converter = FollowingRobot(self.clock, version), PacketConverter()
        self.sent, self.statuses, self.marks, self.failure = [], [], {}, None
        self._script, self._resume_at, self._frozen_body, self._frames = script(self), 0.4, None, 0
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
            pressed = {PRIMARY: inputs["primary"], SECONDARY: inputs["secondary"], GRIP: inputs["squeeze"] > 0.5,
                       STICK_CLICK: side == "left" and self.op.left_click}
            axes = [0.0] * 4
            axes[STICK_X], axes[STICK_Y] = inputs["thumb"][0], -inputs["thumb"][1]
            hands[side] = {
                "grip": webxr_values(state.position, state.orientation) if state else None,
                "tracked": state is not None,
                "axes": axes, "buttons": [[bool(pressed.get(i)), inputs["squeeze"] if i == GRIP else 0.0]
                                          for i in range(7)]}
        return {"type": "frame", "time": self.clock.now * 1000, "tick": None, "hands": hands,
                "head": webxr_values(frame.head.position, frame.head.orientation) if frame.head else None,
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
                position = rigid_elbow(shoulder, wrist, self.op.bone_scale * SEGMENT) + noise
            joints[name] = webxr_values(position, pitch if name == "spine-upper" else body.orientations[index])
        self._frozen_body = {**joints, **self.op.spoil}
        return self._frozen_body

    # main.py ------------------------------------------------------------------------

    def _record(self, targets):
        self.sent.append(Sent(self.clock.now, targets, frozenset(self.mode._following), dict(self.robot.poses)))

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
        monkeypatch.setattr(body_control, "TargetLimiter", RecordingLimiter)
        monkeypatch.setattr(body_control, "BodyCommandBuilder", PassingBuilder)
        monkeypatch.setattr(body_control, "ElbowHint", RecordingElbow)
        create = body_control.BodyControl.create.__func__

        def create_and_keep(cls, *args):
            session.mode = create(cls, *args)
            return session.mode

        monkeypatch.setattr(body_control.BodyControl, "create", classmethod(create_and_keep))
        args = main.parse_args(["--webxr", "--body_tracking", "--no_gripper"])
        vars(args).update(options)
        self.vr_state = main.SystemContext.vr_state
        with pytest.raises(ScriptEnded):
            main.main(args)


def rigid_elbow(shoulder, wrist, segment):
    """The core's operator has an elbow below the middle of the arm, which changes the length of the bones."""
    axis = (wrist - shoulder) / np.linalg.norm(wrist - shoulder)
    down = np.array([0.0, 0.0, -1.0]) - axis * -axis[2]
    half = np.linalg.norm(wrist - shoulder) / 2
    return shoulder + half * axis + np.sqrt(segment**2 - half**2) * down / np.linalg.norm(down)


def webxr_values(position, orientation):
    rotation = Rotation.from_matrix(ROBOT_FROM_WEBXR.T) * Rotation.from_quat(orientation)
    return [*(ROBOT_FROM_WEBXR.T @ position).tolist(), *rotation.as_quat().tolist()]

"""Runs python/main.py against an in-process robot and headset. Loopback UDP only, no gRPC.

The harness touches main.py only at its borders (UDP in, rby1_sdk calls out), so the
same tests run against any version of it. RBY1_MAIN_DIR selects another checkout.
"""
import argparse
import json
import os
import socket
import sys
import threading
import time
import types
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rby1_sdk as rby

PYTHON_DIR = Path(os.environ.get("RBY1_MAIN_DIR", Path(__file__).parents[1] / "python"))
sys.path.insert(0, str(PYTHON_DIR))
import main as teleop  # noqa: E402

BUILDERS = [name for name in dir(rby) if name.endswith("CommandBuilder") or name == "CommandHeaderBuilder"]
SEND_RATE_HZ = 72


def translation(x, y, z):
    T = np.eye(4)
    T[:3, 3] = x, y, z
    return T


TORSO, RIGHT_ARM, LEFT_ARM = "link_torso_5", "link_right_arm_6", "link_left_arm_6"
READY_POSES = {
    "base": np.eye(4),
    TORSO: translation(0.0, 0.0, 1.1),
    RIGHT_ARM: translation(0.4, -0.2, 0.9),
    LEFT_ARM: translation(0.4, 0.2, 0.9),
    "link_right_arm_0": translation(0.0, -0.2, 1.3),
    "link_left_arm_0": translation(0.0, 0.2, 1.3),
}


class RecordingBuilder:
    """Forwards every call to the real SDK builder, so wrong names or types still fail."""

    def __init__(self, name, *args):
        self.real = getattr(rby, name)(*[getattr(a, "real", a) for a in args])
        self.calls = []

    def __getattr__(self, name):
        method = getattr(self.real, name)

        def call(*args, **kwargs):
            method(*[getattr(a, "real", a) for a in args], **kwargs)
            self.calls.append((name, args))
            return self

        return call

    def arguments(self, name):
        return next((args for call, args in self.calls if call == name), None)

    def child(self, name):
        args = self.arguments(name)
        return args[0] if args else None


@dataclass
class SentCommand:
    """What one stream command asks the robot to do."""

    time: float
    base_linear: np.ndarray
    base_angular: float
    base_hold: float
    body_hold: float
    head: list | None
    targets: dict
    references: dict
    resets: dict
    joint_limits: dict

    @classmethod
    def parse(cls, builder):
        component = builder.child("set_command")
        mobility = component.child("set_mobility_command")
        linear, angular = mobility.arguments("set_velocity")
        head = component.child("set_head_command")
        body = component.child("set_body_command")
        parts = [body.child(n) for n in ("set_torso_command", "set_right_arm_command", "set_left_arm_command")]
        parts = [p for p in parts if p is not None] or [body]
        targets, references, resets, joint_limits = {}, {}, {}, {}
        for part in parts:
            for name, args in part.calls:
                if name == "add_target":
                    targets[args[1]] = np.array(args[2])
                    references[args[1]] = args[0]
                    impedance = isinstance(part.real, rby.CartesianImpedanceControlCommandBuilder)
                    resets[args[1]] = part.child("set_reset_reference") if impedance else None
                elif name == "add_joint_limit":
                    joint_limits[args[0]] = args[1:]
        hold = lambda b: b.child("set_command_header").child("set_control_hold_time")
        return cls(time.monotonic(), np.array(linear), float(angular), hold(mobility), hold(parts[0]),
                   head.child("set_position") if head else None, targets, references, resets, joint_limits)


class FakeDynamics:
    def __init__(self, robot):
        self.robot = robot

    def make_state(self, links, joint_names):
        return types.SimpleNamespace(links=links, joint_names=joint_names, set_q=lambda q: None)

    def compute_forward_kinematics(self, state):
        pass

    def get_limit_q_lower(self, state):
        return np.full(len(state.joint_names), -self.robot.joint_range)

    def get_limit_q_upper(self, state):
        return np.full(len(state.joint_names), self.robot.joint_range)

    def compute_transformation(self, state, reference, target):
        poses = self.robot.poses
        return np.linalg.inv(poses[state.links[reference]]) @ poses[state.links[target]]


def command_feedback(*finished, values=None):
    """An rby.RobotCommandFeedback in which the commands at these paths have finished, and with these values by path.
    The SDK's own is read-only.
    """
    values = values or {}

    class Node:
        def __init__(self, real, path=""):
            self.real, self.path = real, path

        def __getattr__(self, name):
            value = getattr(self.real, name)  # a name that the SDK does not have must fail here too
            value = values.get(f"{self.path}.{name}".lstrip("."), value)
            if name == "command_header":
                return types.SimpleNamespace(valid=True, finished=self.path in finished)
            return Node(value, f"{self.path}.{name}".lstrip(".")) if isinstance(value, rby.Feedback) else value

    return Node(rby.RobotCommandFeedback())


class FakeStream:
    def __init__(self, robot):
        self.robot, self.expired = robot, False
        robot.stream = self

    def send_command(self, builder, timeout_ms=1000):
        if self.expired or self.robot.stream_error or self.robot.fault:
            raise RuntimeError("This command stream is expired")
        self.robot.sent.append(SentCommand.parse(builder))
        if self.robot.send_delay_s > timeout_ms / 1000:
            # As in SDK 0.10.2: after the timeout it holds a lock that the end of the call needs.
            while not self.robot.closed:
                time.sleep(0.01)
        time.sleep(self.robot.send_delay_s)
        return command_feedback(*self.robot.finished_parts)

    def cancel(self):
        self.robot.note("stream.cancel")


class FakeReadyMotion:
    """The 2 s ready pose: get() blocks like the SDK, wait_for()/cancel() end it early."""

    def __init__(self, robot):
        self.robot, self.end, self.cancelled = robot, time.monotonic() + robot.ready_s, False

    def wait_for(self, timeout_ms):
        time.sleep(max(0.0, min(timeout_ms / 1000, self.end - time.monotonic())))
        done = self.cancelled or time.monotonic() >= self.end
        if done and not self.cancelled and self.end:
            self.robot.poses = dict(READY_POSES)
            self.robot.note("ready.done")
            self.end = 0.0
        return done

    def cancel(self):
        self.cancelled = True
        self.robot.note("ready.cancel")

    def get(self):
        while not self.wait_for(10):
            pass
        code = rby.RobotCommandFeedback.FinishCode
        return types.SimpleNamespace(finish_code=code.Canceled if self.cancelled else code.Ok)


class FakeRobot:
    def __init__(self):
        self.poses = dict(READY_POSES)
        self.ready_s = 0.4
        self.power_off_s = 0.05
        self.send_delay_s = 0.0
        self.stream_error = False
        self.finished_parts = []  # paths in the feedback, see command_feedback()
        self.odometry = np.eye(3)
        self.joint_range = 10.0
        self.enabled = True
        self.fault = None  # "MinorFault" or "MajorFault"
        self.leaves_fault = True
        self.powered = self.servos_on = False
        self.stream = None
        self.closed = self.state_stopped = False
        self.power_off_error = False
        self.sent, self.log = [], []

    def note(self, event):
        self.log.append((time.monotonic(), event))

    def events(self, name, since=0.0):
        return [t for t, e in self.log if e.startswith(name) and t >= since]

    def model(self):
        return rby.Model_M()

    def get_dynamics(self):
        return FakeDynamics(self)

    def connect(self):
        self.note("connect")
        return True

    def is_power_on(self, pattern):
        return self.powered

    def power_on(self, pattern):
        self.note("power_on")
        self.powered = True
        return True

    def is_servo_on(self, pattern):
        return self.servos_on

    def servo_on(self, pattern):
        self.note(f"servo_on {pattern}")
        self.servos_on = True
        return True

    def get_control_manager_state(self):
        state = rby.ControlManagerState
        name = self.fault or ("Enabled" if self.enabled else "Idle")
        return types.SimpleNamespace(state=getattr(state.State, name), control_state=state.ControlState.Idle)

    def reset_fault_control_manager(self):
        self.note("reset_fault")
        if self.leaves_fault:
            self.fault, self.enabled = None, False
        return self.leaves_fault

    def enable_control_manager(self, unlimited_mode_enabled=False):
        self.note(f"enable unlimited={unlimited_mode_enabled}")
        self.enabled = self.fault is None
        return self.enabled

    def start_state_update(self, callback, rate):
        self.state_rate = rate
        count = len(self.model().robot_joint_names)

        def publish():
            while not (self.closed or self.state_stopped):  # it would write into the state of the next session
                callback(types.SimpleNamespace(position=np.zeros(count), center_of_mass=np.zeros(3),
                                               odometry=self.odometry))
                time.sleep(0.02)

        threading.Thread(target=publish, daemon=True).start()

    def stop_state_update(self):
        self.state_stopped = True

    def wait_for_control_ready(self, timeout_ms):
        return True

    def cancel_control(self):
        self.note("cancel_control")
        if self.stream is not None:
            self.stream.expired = True
        return True

    def create_command_stream(self):
        self.note("stream.create")
        return FakeStream(self)

    def send_command(self, builder):
        self.note("ready.start")
        return FakeReadyMotion(self)

    def set_tool_flange_output_voltage(self, arm, voltage):
        self.note(f"tool_flange {arm} {voltage}")
        return True

    def power_off(self, device):
        self.note(f"power_off {device}")
        time.sleep(self.power_off_s)
        if self.power_off_error:
            raise RuntimeError("gRPC call failed")
        return True


def use_fake_gripper(monkeypatch):
    """The real Gripper without its serial bus: right = 0, left = 1, low encoder = open."""

    class FakeGripper(teleop.Gripper):
        def __init__(self):
            self.min_q, self.max_q = np.array([1.0, 2.0]), np.array([4.0, 6.0])
            self.target_q = None

        initialize = homing = lambda self, **_: True
        start = lambda self: None

        def closed_fraction(self):
            return (self.target_q - self.min_q) / (self.max_q - self.min_q)

    gripper = FakeGripper()
    monkeypatch.setattr(teleop, "Gripper", lambda: gripper)
    return gripper


def pose(x=0.0, y=0.0, z=0.0, rotation=(0.0, 0.0, 0.0, 1.0)):
    """Unity axes: x right, y up, z forward."""
    return {"position": [float(x), float(y), float(z)], "rotation": [float(v) for v in rotation]}


def hand(at=None, primary=False, secondary=False, grip=0.0, trigger=0.0, stick=(0.0, 0.0)):
    return {**(at or pose()), "buttons": {
        "primaryButton": primary, "secondaryButton": secondary, "trigger": trigger, "grip": grip,
        "thumbstickButton": False, "thumbstickAxis": list(stick)}}


class FakeHeadset:
    """Repeats the current packet at the headset frame rate, as the Unity app does."""

    def __init__(self, port):
        self.address = ("127.0.0.1", port)
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.packet, self.streaming, self.closed = None, True, False
        self.start = time.monotonic()
        threading.Thread(target=self._stream, daemon=True).start()

    def _stream(self):
        while not self.closed:
            if self.packet is not None and self.streaming:
                self.send({"timestamp": time.monotonic() - self.start, **self.packet})
            time.sleep(1 / SEND_RATE_HZ)

    def send(self, packet):
        self.send_raw(json.dumps(packet).encode())

    def send_raw(self, data):
        self.socket.sendto(data, self.address)

    def show(self, right=None, left=None, head=None):
        packet = {"hands": {k: v for k, v in (("left", left), ("right", right)) if v is not None}}
        if head is not None:
            packet["head"] = head
        self.packet = packet

    def move(self, right=None, left=None, head=None, seconds=0.2):
        """Like show(), but the devices travel there instead of teleporting."""
        start = {**self.packet["hands"], "head": self.packet.get("head")}
        frames = round(seconds * SEND_RATE_HZ)
        for frame in range(1, frames + 1):
            def between(name, goal):
                if goal is None or start.get(name) is None:
                    return goal
                a, b = np.array(start[name]["position"]), np.array(goal["position"])
                return {**goal, "position": (a + (b - a) * frame / frames).tolist()}

            self.show(between("right", right), between("left", left), between("head", head))
            time.sleep(1 / SEND_RATE_HZ)


class Session:
    """One running main.py with its robot and headset."""

    _next_port = 25000

    def __init__(self, monkeypatch, robot=None, **options):
        self.robot = robot or FakeRobot()
        self.port, self.quest_port, self.zmq_port = (Session._next_port + i for i in range(3))
        Session._next_port += 3
        self.failures, self.stopping = {}, False
        self._patch(monkeypatch)
        self.headset = FakeHeadset(self.port)
        if not options.get("webxr"):
            self.headset.show(hand(), hand())
        parse = getattr(teleop, "parse_args", None)
        defaults = vars(parse(["--local_ip", "127.0.0.1", "--meta_quest_ip", "127.0.0.1"])) if parse else {}
        args = argparse.Namespace(**{
            **defaults, "server": f"tcp://127.0.0.1:{self.zmq_port}", "local_ip": "127.0.0.1",
            "meta_quest_ip": "127.0.0.1", "local_port": self.port, "rby1": "FAKE", "rby1_model": "m",
            "no_gripper": True, "no_head": False, "whole_body": False, **options})
        self.thread = threading.Thread(target=self._run, args=(args,), name="main", daemon=True)
        self.thread.start()
        self.wait(0.5)

    def _patch(self, monkeypatch):
        sdk = types.SimpleNamespace(**{n: getattr(rby, n) for n in dir(rby) if not n.startswith("__")})
        for name in BUILDERS:
            setattr(sdk, name, lambda *a, _name=name: RecordingBuilder(_name, *a))
        sdk.create_robot = lambda *a: self.robot

        def sleep(seconds):
            # A second session in the same test replaces this function, so the first one is known by its thread.
            if self.stopping or getattr(threading.current_thread(), "stopping", False):
                raise SystemExit
            time.sleep(seconds)

        monkeypatch.setattr(teleop, "rby", sdk)
        monkeypatch.setattr(teleop, "time", types.SimpleNamespace(monotonic=time.monotonic, sleep=sleep))
        monkeypatch.setattr(teleop.Settings, "vr_control_local_port", self.port)
        monkeypatch.setattr(teleop.Settings, "vr_control_meta_quest_port", self.quest_port)
        monkeypatch.setattr(teleop.SystemContext, "vr_state", teleop.VRControlState())
        monkeypatch.setattr(teleop.SystemContext, "robot_state", None, raising=False)
        monkeypatch.setattr(threading, "excepthook",
                            lambda a: self.failures.setdefault(a.thread.name, repr(a.exc_value)))

    def _run(self, args):
        try:
            teleop.main(args)
        except BaseException as error:  # noqa: BLE001 - a crash of main is a test result
            if not self.stopping:
                self.failures["main"] = repr(error)

    def close(self):
        self.stopping = self.thread.stopping = True
        self.headset.closed = self.robot.closed = True
        self.thread.join(3)

    @staticmethod
    def wait(seconds):
        time.sleep(seconds)

    @property
    def last(self):
        return self.robot.sent[-1]

    def begin(self, head=None):
        """Right A, then released: teleoperation is active afterwards."""
        self.headset.show(hand(primary=True), hand(), head)
        self.wait(0.25)
        self.headset.show(hand(), hand(), head)
        self.wait(self.robot.ready_s + 0.4)
        assert self.robot.sent, f"teleoperation did not start: {self.failures}"

    def moved(self, link, since):
        return self.last.targets[link][:3, 3] - since.targets[link][:3, 3]

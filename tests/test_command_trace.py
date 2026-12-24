"""Compares every command of a scripted session with a stored recording of an earlier version.

For changes that must not alter the robot's motion. Time is virtual, so a run takes no real time and always
gives the same commands. After an intended change of the commands, record again and review the difference:

    python tests/test_command_trace.py                             # records python/main.py
    RBY1_MAIN_DIR=<other checkout>/python python tests/test_command_trace.py    # ... or another version
"""
import importlib.util
import json
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation, Slerp

import fake_robot
from fake_robot import (LEFT_ARM, PYTHON_DIR, READY_POSES, RIGHT_ARM, TORSO, FakeDynamics, FakeRobot, FakeStream,
                        RecordingBuilder, hand, pose)
import vr_input  # found through the path that fake_robot adds

RECORDINGS = Path(__file__).with_name("command_traces")
FRAME_S = 1 / 72
# Events that fall on the same instant as a control tick would depend on rounding.
FIRST_FRAME_S, FIRST_STATE_S = 0.003, 0.007
DECIMALS, TOLERANCE = 6, 2e-6
SESSIONS = {
    "default": {},
    "torso_all_directions": {"torso_all_directions": True},
    "whole_body": {"whole_body": True},
    "cartesian_position": {"cartesian_position": True},
    "disable_left_arm_torso_base": {"disable": {"left_arm", "torso", "base"}, "base_speed": 0.0},
    "disable_right_arm": {"disable": {"right_arm"}, "base_speed": 0.3},
}


class ScriptEnded(BaseException):
    """Not an Exception: main.py must not handle it."""


class Script:
    """What the operator does, one packet per headset frame. None is a frame without a packet."""

    def __init__(self):
        self.frames, self.events = [], {}
        self.right, self.left, self.head = hand(), hand(), pose(0, 1.6, 0)

    def at_this_point(self, event):
        self.events.setdefault(len(self.frames), []).append(event)

    def hold(self, seconds, **changes):
        self.move(seconds, 1, **changes)

    def move(self, seconds, frames=None, **changes):
        """Devices travel to their new place during `frames` (default: all of them); buttons change at once."""
        start = {name: getattr(self, name) for name in ("right", "left", "head")}
        goal = {**start, **changes}
        count = round(seconds / FRAME_S)
        for frame in range(1, count + 1):
            fraction = min(1.0, frame / (frames or count))
            shown = {name: self._between(start[name], goal[name], fraction) for name in goal}
            packet = {"hands": {side: shown[side] for side in ("right", "left") if shown[side] is not None}}
            if shown["head"] is not None:
                packet["head"] = shown["head"]
            self.frames.append(packet)
        self.right, self.left, self.head = goal["right"], goal["left"], goal["head"]

    def silence(self, seconds):
        self.frames += [None] * round(seconds / FRAME_S)

    @staticmethod
    def _between(start, goal, fraction):
        if start is None or goal is None:
            return goal
        turn = Slerp([0, 1], Rotation.from_quat([start["rotation"], goal["rotation"]]))(fraction)
        position = np.array(start["position"]) + fraction * np.subtract(goal["position"], start["position"])
        return {**goal, "position": position.tolist(), "rotation": turn.as_quat().tolist()}


def turned(x=0.0, y=0.0, z=0.0, axes="x", angles=0.0):
    return pose(x, y, z, Rotation.from_euler(axes, angles, degrees=True).as_quat())


def scripted_session():
    s = Script()
    s.hold(0.3, right=hand(grip=1.0, stick=(0, 1)))  # nothing may move before A
    s.hold(0.2, right=hand(), left=hand())
    s.hold(0.2, right=hand(primary=True))
    s.hold(0.7, right=hand())

    # One arm after the other, then a release with the hand moving on.
    s.hold(0.25, right=hand(grip=1.0))
    s.move(0.4, right=hand(turned(0.05, -0.04, 0.12, "xyz", (20, -10, 15)), grip=1.0))
    s.hold(0.2, right=hand(turned(0.05, -0.04, 0.12), trigger=0.4))
    s.hold(0.25, left=hand(turned(axes="y", angles=30), grip=1.0))
    s.move(0.4, left=hand(turned(-0.06, 0.05, 0.1, "yx", (50, -20)), grip=1.0, trigger=1.0))
    s.move(0.3, left=hand(pose(0.1, 0.2, 0.0), trigger=1.0))

    # Both grips take the torso along; then the head disappears, and the hands one after the other.
    s.hold(0.1, right=hand(), left=hand())
    s.hold(0.25, right=hand(grip=1.0), left=hand(grip=1.0))
    s.move(0.5, right=hand(pose(0, -0.05, 0.05), grip=1.0), head=turned(0.05, 1.45, 0.1, "x", 25))
    s.hold(0.2, head=None)
    s.hold(0.3, head=turned(0.05, 1.45, 0.1, "x", 25))
    s.hold(0.2, left=None)
    s.hold(0.3, left=hand(grip=1.0))  # held through the loss: it must not count
    s.hold(0.2, left=hand())
    s.hold(0.3, left=hand(grip=1.0))
    s.hold(0.2, right={**hand(pose(0, -0.05, 0.05), grip=1.0), "tracked": False})
    s.hold(0.2, right=hand(), left=hand())

    # Left Y: the hands travel with the chest, one of them is then taken off it, and the chest stays.
    s.hold(0.25, left=hand(secondary=True), head=turned(0, 1.6, 0))
    s.move(0.5, left=hand(secondary=True), head=turned(-0.05, 1.45, 0.1, "xy", (20, 30)))
    s.hold(0.25, right=hand(grip=1.0))
    s.move(0.3, right=hand(turned(0.05, 0.05, 0.05, "z", 25), grip=1.0), head=turned(0, 1.5, 0))
    s.hold(0.3, right=hand(), left=hand())

    # Far beyond the range of the torso.
    s.hold(0.25, right=hand(grip=1.0), left=hand(grip=1.0), head=turned(0, 1.6, 0, "y", -40))
    s.move(0.4, right=hand(pose(0, 0, 0.6), grip=1.0), head=turned(0.9, 1.5, 0.9, "yx", (-60, 15)))
    s.hold(0.2, right=hand(), left=hand())

    # Both sticks, and a lost link while they are held.
    s.hold(0.6, right=hand(stick=(0.5, 1)), left=hand(stick=(-0.7, 0.2)), head=turned(0, 1.6, 0))
    s.silence(0.5)
    s.hold(0.3)
    s.hold(0.1, right=hand(), left=hand())
    s.hold(0.3, right=hand(stick=(0, -1)))

    # A slow answer of the robot makes the loop late; it then accepts no new stream for a moment.
    s.hold(0.2, right=hand(grip=1.0), left=hand(secondary=True))
    s.at_this_point(lambda robot: setattr(robot, "send_delay_s", 0.7))
    s.hold(0.4, right=hand(pose(0, 0.03, 0.02), grip=1.0))
    s.at_this_point(lambda robot: (setattr(robot, "send_delay_s", 0.0), setattr(robot, "ready", False)))
    s.hold(0.7)
    s.at_this_point(lambda robot: setattr(robot, "ready", True))
    s.move(0.5, right=hand(pose(0, 0.08, 0.05), grip=1.0), head=turned(0, 1.55, 0))

    # A without a stop first, B, then A cancelled by B, and a last start with a grip held all the way.
    s.hold(0.2, right=hand(pose(0, 0.08, 0.05), primary=True), left=hand(stick=(1, 0)))
    s.hold(0.7, left=hand())
    s.hold(0.25, right=hand(grip=1.0))
    s.move(0.2, right=hand(pose(0, 0, 0.05), grip=1.0))
    s.hold(0.2, right=hand(pose(0, 0, 0.05), secondary=True))
    s.hold(0.2, right=hand(grip=1.0, stick=(1, 1)))
    s.hold(0.15, right=hand(primary=True))
    s.hold(0.15, right=hand(secondary=True))
    s.hold(0.3, right=hand())
    s.hold(0.15, right=hand(primary=True), left=hand(grip=1.0))
    s.hold(0.6, right=hand())
    s.hold(0.1, left=hand())
    s.move(0.3, left=hand(pose(0, 0, 0.05), grip=1.0))
    s.hold(0.2, right=hand(grip=1.0), left=hand(pose(0, 0, 0.05), grip=1.0))
    s.hold(0.2, right=hand(), left=hand())
    return s


class VirtualTime:
    """Stands in for the time module. Everything around the control loop happens while the loop sleeps."""

    def __init__(self):
        self.now, self.loop_thread = 0.0, threading.current_thread()
        self.sources = []  # [next time, period, function of the event's number, number]

    def every(self, period, first, function):
        self.sources.append([self.now + first, period, function, 0])

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        if threading.current_thread() is not self.loop_thread:
            return time.sleep(seconds)  # a leftover of another test
        end = self.now + seconds
        while self.sources and (source := min(self.sources, key=lambda s: s[0]))[0] <= end:
            self.now = source[0]
            source[0] += source[1]
            source[3] += 1
            source[2](source[3] - 1)
        self.now = end


class TracedDynamics(FakeDynamics):
    """The first joint position is the number of the poses the state was measured with."""

    def make_state(self, links, joint_names):
        state = types.SimpleNamespace(links=links, joint_names=joint_names, q=None, poses=None)
        state.set_q = lambda q: setattr(state, "q", np.array(q))
        return state

    def compute_forward_kinematics(self, state):
        state.poses = self.robot.history[round(state.q[0])]

    def compute_transformation(self, state, reference, target):
        return np.linalg.inv(state.poses[state.links[reference]]) @ state.poses[state.links[target]]


class TracedRobot(FakeRobot):
    """Follows its targets with a lag, so that measured and commanded poses never get mixed up unnoticed."""

    def __init__(self, clock):
        super().__init__()
        self.clock, self.ready, self.history, self.trace = clock, True, [dict(READY_POSES)], []

    def note(self, event):
        super().note(event)
        self.trace.append({"time": self.clock.now, "event": event})

    def get_dynamics(self):
        return TracedDynamics(self)

    def wait_for_control_ready(self, timeout_ms):
        return self.ready

    def start_state_update(self, callback, rate):
        self.note(f"state update at {rate:.6g} Hz")
        position = np.zeros(len(self.model().robot_joint_names))

        def publish(_):
            self._follow_the_last_command()
            self.history.append(self.poses)
            q = position.copy()
            q[0] = len(self.history) - 1
            callback(types.SimpleNamespace(position=q, center_of_mass=np.zeros(3), odometry=np.eye(3)))

        self.clock.every(1 / rate, FIRST_STATE_S, publish)

    def send_command(self, builder):
        self.trace.append({"time": self.clock.now, "ready pose": flat(builder)})
        return super().send_command(builder)

    def create_command_stream(self):
        self.note("stream.create")
        return TracedStream(self)

    def _follow_the_last_command(self):
        if not self.sent:
            return
        poses = dict(self.poses)
        for link in (TORSO, RIGHT_ARM, LEFT_ARM):
            goal = poses[self.sent[-1].references[link]] @ self.sent[-1].targets[link]
            turn = Slerp([0, 1], Rotation.from_matrix([poses[link][:3, :3], goal[:3, :3]]))(0.4)
            moved = np.eye(4)
            moved[:3, :3] = turn.as_matrix()
            moved[:3, 3] = 0.6 * poses[link][:3, 3] + 0.4 * goal[:3, 3]
            poses[link] = moved
        self.poses = poses


class TracedStream(FakeStream):
    def send_command(self, builder, timeout_ms=1000):
        self.robot.trace.append({"time": self.robot.clock.now, "command": flat(builder)})
        return super().send_command(builder, timeout_ms)


def flat(builder, prefix=""):
    """Every call made on a command builder, as {path: arguments}."""
    result, seen = {}, {}
    for name, args in builder.calls:
        seen[name] = seen.get(name, 0) + 1
        path = f"{prefix}{name}" + (f"#{seen[name]}" if seen[name] > 1 else "")
        if len(args) == 1 and isinstance(args[0], RecordingBuilder):
            result[path] = type(args[0].real).__name__
            result.update(flat(args[0], f"{path}."))
        else:
            result[path] = [np.asarray(a).tolist() for a in args]
    return result


def load_main():
    """A copy of main.py of its own: threads that other tests left behind still write into theirs."""
    spec = importlib.util.spec_from_file_location("traced_main", PYTHON_DIR / "main.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def record(monkeypatch, **options):
    main, clock, script = load_main(), VirtualTime(), scripted_session()
    robot = TracedRobot(clock)

    class ScriptedInput(main.VRInput):
        def open(self, *_):
            clock.every(FRAME_S, FIRST_FRAME_S, self._next_frame)

        def _next_frame(self, number):
            if number >= len(script.frames):
                raise ScriptEnded
            for event in script.events.get(number, []):
                event(robot)
            if script.frames[number] is not None:
                self.feed(json.dumps({"timestamp": clock.now, **script.frames[number]}))

        def set_status(self, **status):
            if status != self._status:
                robot.trace.append({"time": clock.now, "status": status})
            super().set_status(**status)

    grippers = [None]

    def set_gripper(normalized):
        if normalized.tolist() != grippers[-1]:
            grippers.append(normalized.tolist())
            robot.trace.append({"time": clock.now, "grippers": grippers[-1]})

    sdk = types.SimpleNamespace(**{n: getattr(main.rby, n) for n in dir(main.rby) if not n.startswith("__")})
    for name in fake_robot.BUILDERS:
        setattr(sdk, name, lambda *a, _name=name: RecordingBuilder(_name, *a))
    sdk.create_robot = lambda *a: robot
    main.rby, main.VRInput = sdk, ScriptedInput
    main.Gripper = lambda: types.SimpleNamespace(initialize=lambda verbose: True, homing=lambda: True,
                                                 start=lambda: None, set_normalized_target=set_gripper)
    main.open_zmq_pub_socket = main.publish_gv = lambda _: None
    main.time = types.SimpleNamespace(monotonic=clock.monotonic, sleep=clock.sleep)
    for user in (fake_robot, vr_input):
        monkeypatch.setattr(user, "time", main.time)

    args = main.parse_args(["--local_ip", "127.0.0.1", "--meta_quest_ip", "127.0.0.1"])
    vars(args).update(options)
    with pytest.raises(ScriptEnded):
        main.main(args)
    return json.loads(json.dumps(robot.trace))


def rounded(value):
    if isinstance(value, float):
        return round(value, DECIMALS) + 0.0
    if isinstance(value, dict):
        return {key: rounded(v) for key, v in value.items()}
    return [rounded(v) for v in value] if isinstance(value, list) else value


def save(trace, path):
    """A command holds only what differs from the one before it, None for what it no longer has."""
    before, lines = {}, []
    for entry in trace:
        if "command" in entry:
            command = rounded(entry["command"])
            changes = {key: value for key, value in command.items() if before.get(key) != value}
            changes.update({key: None for key in before if key not in command})
            before, entry = command, {**entry, "command": changes}
        lines.append(json.dumps(rounded(entry), separators=(",", ":")))
    path.write_text("\n".join(lines) + "\n")


def load(path):
    before, trace = {}, []
    for entry in map(json.loads, path.read_text().splitlines()):
        if "command" in entry:
            before = {key: value for key, value in {**before, **entry["command"]}.items() if value is not None}
            entry["command"] = before
        trace.append(entry)
    return trace


def assert_same(actual, expected, where):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), f"{where}: {sorted(actual.keys() ^ expected.keys())}"
        for key in expected:
            assert_same(actual[key], expected[key], f"{where} {key}")
    elif isinstance(expected, list):
        assert len(actual) == len(expected), where
        for a, b in zip(actual, expected):
            assert_same(a, b, where)
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected, abs=TOLERANCE), where
    else:
        assert actual == expected, where


@pytest.mark.parametrize("name", SESSIONS)
def test_the_commands_are_the_recorded_ones(monkeypatch, name):
    actual, expected = record(monkeypatch, **SESSIONS[name]), load(RECORDINGS / f"{name}.jsonl")
    for number, (a, b) in enumerate(zip(actual, expected)):
        assert_same(a, b, f"entry {number} at {b['time']:.2f} s")
    assert len(actual) == len(expected)


def test_the_script_covers_what_can_change_a_command(monkeypatch):
    trace = record(monkeypatch)
    commands = [entry["command"] for entry in trace if "command" in entry]
    events = [entry["event"] for entry in trace if "event" in entry]
    body = "set_command.set_body_command."
    for part, link in (("torso", TORSO), ("right_arm", RIGHT_ARM), ("left_arm", LEFT_ARM)):
        assert any(c[f"{body}set_{part}_command.set_reset_reference"] == [True] for c in commands), part
        references = {c[f"{body}set_{part}_command.add_target"][0] for c in commands}
        assert references == ({"base"} if link == TORSO else {"base", TORSO})
    assert len(commands) > 100
    assert events.count("ready.done") == 3 and events.count("ready.cancel") == 1
    assert events.count("stream.create") >= 4 and events.count("stream.cancel") >= 3


if __name__ == "__main__":
    RECORDINGS.mkdir(exist_ok=True)
    for session_name, session_options in SESSIONS.items():
        with pytest.MonkeyPatch.context() as patch:
            save(record(patch, **session_options), RECORDINGS / f"{session_name}.jsonl")
        print(f"recorded {session_name}", file=sys.stderr)

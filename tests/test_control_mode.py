"""What main.py promises to every control mode, tried with one that is unlike GripControl."""
import numpy as np
import pytest

from fake_robot import FakeRobot, hand, teleop
from control_mode import ControlMode


class Probe(ControlMode):
    """Runs faster than it sends, has its own start sequence, and writes down what main.py tells it."""

    tick_s, send_every, state_rate_hz, keeps_pace = 1 / 60, 2, 100.0, True
    refusal = None

    def __init__(self, rby, args, dyn_robot, joint_names, vr_state):
        self.rby, self.vr_state, self.calls = rby, vr_state, []
        Probe.running = self

    def count(self, name):
        return self.calls.count(name)

    def observe(self, operator):
        self.calls.append("observe")

    def idle(self, operator, state):
        assert len(state.joint_positions)
        self.calls.append("idle")

    def start(self, operator, read_state, move_to_ready_pose):
        assert operator.start_pressed
        self.calls.append("start")
        self.note = self.refusal
        if self.refusal:
            return False
        moved = move_to_ready_pose()
        assert len(read_state().joint_positions)
        self.calls.append("moved" if moved else "not moved")
        return moved

    def stream_started(self):
        self.calls.append("stream_started")

    def step(self, operator, state):
        self.calls.append("step")

    def command(self):
        self.calls.append("command")
        rby = self.rby
        header = rby.CommandHeaderBuilder().set_control_hold_time(0.5)
        torso = rby.CartesianImpedanceControlCommandBuilder().set_command_header(header)
        torso.add_target("base", "link_torso_5", np.eye(4), 1, 1, 1, 1)
        return (rby.ComponentBasedCommandBuilder()
                .set_mobility_command(rby.SE2VelocityCommandBuilder().set_command_header(header)
                                      .set_velocity(np.zeros(2), 0.0))
                .set_body_command(rby.BodyComponentBasedCommandBuilder().set_torso_command(torso)))

    def stopped(self):
        self.calls.append("stopped")


@pytest.fixture
def probe(session, monkeypatch):
    statuses = []
    set_status = teleop.VRInput.set_status
    monkeypatch.setattr(teleop, "select_control_mode", lambda args: Probe)
    monkeypatch.setattr(teleop.VRInput, "set_status",
                        lambda self, **status: (statuses.append(status), set_status(self, **status)))

    def start(**options):
        running = session(**options)
        running.statuses = statuses
        return running, Probe.running

    return start


def press_a(s):
    s.headset.show(hand(primary=True), hand())
    s.wait(0.1)
    s.headset.show(hand(), hand())
    s.wait(s.robot.ready_s + 0.2)


def test_a_mode_sees_the_operator_before_the_start(probe):
    s, mode = probe()
    assert mode.count("idle") > 10 and not mode.count("step") and not s.robot.log[-1][1].startswith("ready")
    assert s.robot.state_rate == 100.0


def test_a_mode_sets_the_rates_of_the_loop_and_of_the_commands(probe):
    s, mode = probe()
    press_a(s)
    steps, commands, sent = mode.count("step"), mode.count("command"), len(s.robot.sent)
    s.wait(2.0)
    assert mode.count("step") - steps == pytest.approx(120, abs=12)
    assert mode.count("command") - commands == pytest.approx(60, abs=6)
    assert len(s.robot.sent) - sent == pytest.approx(60, abs=6)


def test_a_slow_answer_does_not_slow_the_loop_down(probe):
    s, mode = probe()
    s.robot.send_delay_s = 0.025  # longer than a tick, shorter than the two between commands
    press_a(s)
    steps = mode.count("step")
    s.wait(2.0)
    assert mode.count("step") - steps == pytest.approx(120, abs=12)


def test_a_mode_wraps_the_ready_pose_and_hears_of_the_stop(probe):
    s, mode = probe()
    press_a(s)
    order = [call for call in mode.calls if call not in ("observe", "idle", "step", "command")]
    assert order == ["start", "moved", "stream_started"]
    s.headset.show(hand(secondary=True), hand())
    s.wait(0.2)
    assert mode.count("stopped") == 1 and s.robot.events("stream.cancel")
    steps = mode.count("step")
    s.wait(0.2)
    assert mode.count("step") == steps and mode.calls[-1] in ("observe", "idle")


def test_a_cancelled_ready_pose_is_a_stop(probe):
    s, mode = probe()
    s.robot.ready_s = 1.0
    s.headset.show(hand(primary=True), hand())
    s.wait(0.2)
    s.headset.show(hand(secondary=True), hand())
    s.wait(0.3)
    assert mode.count("not moved") == mode.count("stopped") == 1 and not s.robot.sent


def test_a_mode_can_refuse_to_start_and_say_why(probe):
    s, mode = probe()
    mode.refusal = "Stretch both arms forward"
    press_a(s)
    assert not s.robot.events("ready.start") and not s.robot.sent and mode.count("stopped") == 1
    assert (s.statuses[-1]["state"], s.statuses[-1]["note"]) == ("press_a", mode.refusal)
    mode.refusal = None
    press_a(s)
    assert s.robot.sent and "note" not in s.statuses[-1]


def test_a_mode_hears_of_a_new_stream_after_a_late_loop(probe):
    s, mode = probe()
    press_a(s)
    s.robot.send_delay_s = 0.7
    s.wait(0.8)
    s.robot.send_delay_s = 0.0
    s.wait(0.8)
    assert mode.count("stream_started") >= 2 and not s.failures


def test_the_operator_without_other_options_gets_the_grip_control():
    assert teleop.select_control_mode(teleop.parse_args(["--webxr"])) is teleop.GripControl

"""What main.py promises to every control mode, tried with one that is unlike GripControl."""
import logging
import time

import numpy as np
import pytest
import rby1_sdk as rby

from fake_robot import command_feedback, hand, teleop
from command_feedback import ALL_PARTS, BODY_PARTS, finished_parts
from control_mode import ControlMode


BODY = "component_based_command.body_command.body_component_based_command"


class Probe(ControlMode):
    """Runs faster than it sends, has its own start sequence, and writes down what main.py tells it."""

    tick_s, send_every, state_rate_hz, keeps_pace = 1 / 60, 2, 100.0, True
    refusal = None
    ticks_before_motion = ticks_after_motion = 0

    def __init__(self, rby, args, dyn_robot, joint_names, vr_state):
        self.rby, self.vr_state, self.calls = rby, vr_state, []
        self.observed, self.start_inputs = [], []
        Probe.running = self

    def count(self, name):
        return self.calls.count(name)

    def observe(self, operator):
        self.observed.append(operator)
        self.calls.append("observe")

    def idle(self, operator, state):
        assert len(state.joint_positions)
        self.calls.append("idle")

    def start(self, operator, read_state, next_operator, move_to_ready_pose):
        assert operator.start_pressed
        self.calls.append("start")
        self.note = self.refusal
        if self.refusal:
            return False
        self.start_inputs += [next_operator() for _ in range(self.ticks_before_motion)]
        moved = move_to_ready_pose()
        assert len(read_state().joint_positions)
        self.calls.append("moved" if moved else "not moved")
        if moved:
            self.start_inputs += [next_operator() for _ in range(self.ticks_after_motion)]
        return moved

    def stream_started(self):
        self.calls.append("stream_started")

    def step(self, operator, state):
        self.state = state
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

    def command_sent(self, feedback):
        lost = finished_parts(feedback)
        self.note = f"The robot stopped following: {', '.join(sorted(lost))}" if lost else None
        return not lost

    def describe_targets(self):
        return f"torso x {self.state.odometry[0, 2]:.2f}"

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


def test_a_mode_gets_live_input_during_its_start(probe):
    s, mode = probe()
    mode.ticks_before_motion, mode.ticks_after_motion = 30, 30  # 0.5 s each
    s.robot.ready_s = 0.5
    s.headset.show(hand(primary=True), hand())
    s.wait(0.1)
    s.headset.show(hand(), hand())
    s.wait(0.6)
    s.headset.show(hand(trigger=0.7), hand())  # during the ready pose
    s.wait(1.2)
    assert s.robot.sent and not s.failures
    before, after = mode.start_inputs[:30], mode.start_inputs[30:]
    assert len(after) == 30 and all(any(seen is given for seen in mode.observed) for given in before + after)
    assert before[-1].state["hands"]["right"]["buttons"]["trigger"] == 0.0
    assert after[-1].state["hands"]["right"]["buttons"]["trigger"] == 0.7


@pytest.mark.parametrize("cause", ["right B", "lost link"])
def test_a_stop_ends_the_waiting_time_of_a_start(probe, cause):
    s, mode = probe()
    press_a(s)
    motions = len(s.robot.events("ready.start"))
    mode.ticks_before_motion = 120  # 2 s
    s.headset.show(hand(primary=True), hand())
    s.wait(0.2)
    assert mode.count("start") == 2 and len(s.robot.events("stream.cancel")) == 1  # closed while waiting
    if cause == "right B":
        s.headset.show(hand(secondary=True), hand())
        s.wait(0.2)
    else:
        s.headset.streaming = False
        s.wait(0.4)
    assert mode.count("stopped") == 1 and mode.calls[-1] in ("observe", "idle")
    sent = len(s.robot.sent)
    s.headset.streaming = True
    s.wait(2.0)
    assert len(s.robot.events("ready.start")) == motions and len(s.robot.sent) == sent and not s.failures


def test_a_mode_hears_of_a_grip_released_during_the_ready_pose(probe):
    s, mode = probe()
    s.robot.ready_s = 1.0
    s.headset.show(hand(grip=1.0), hand())
    s.wait(0.1)
    s.headset.show(hand(grip=1.0, primary=True), hand())
    s.wait(0.2)
    assert s.robot.events("ready.start")
    seen = len(mode.observed)
    s.headset.show(hand(), hand())
    s.wait(0.2)
    s.headset.show(hand(grip=1.0), hand())
    s.wait(1.0)
    assert s.robot.sent and "right" in mode.observed[seen].released
    assert not any("right" in operator.released for operator in mode.observed[seen + 1:])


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


def test_a_mode_sees_the_odometry_and_the_age_of_the_state(probe):
    s, mode = probe()
    s.robot.odometry = np.array([[0.0, -1.0, 0.5], [1.0, 0.0, -0.2], [0.0, 0.0, 1.0]])
    press_a(s)
    np.testing.assert_array_equal(mode.state.odometry, s.robot.odometry)
    assert 0 <= time.monotonic() - mode.state.received_at < 0.2


def test_a_mode_can_stop_when_the_robot_gives_up_a_part(probe):
    s, mode = probe()
    press_a(s)
    s.robot.finished_parts = [f"{BODY}.right_arm_command.cartesian_impedance_control_command"]
    s.wait(0.2)
    sent = len(s.robot.sent)
    assert s.robot.events("stream.cancel") and mode.count("stopped") == 1
    assert (s.statuses[-1]["state"], s.statuses[-1]["note"]) == ("press_a", "The robot stopped following: right_arm")
    s.wait(0.2)
    assert len(s.robot.sent) == sent and mode.calls[-1] in ("observe", "idle")


def test_grips_ignore_the_feedback(session):
    s = session()
    s.begin()
    s.robot.finished_parts = ["", f"{BODY}.right_arm_command"]
    sent = len(s.robot.sent)
    s.wait(0.5)
    assert len(s.robot.sent) > sent and not s.robot.events("stream.cancel") and not s.failures


@pytest.mark.parametrize("path, parts", [
    ("", ALL_PARTS),
    ("component_based_command", ALL_PARTS),
    ("component_based_command.head_command", {"head"}),
    ("component_based_command.mobility_command.se2_velocity_command", {"mobility"}),
    ("component_based_command.body_command.cartesian_impedance_control_command", BODY_PARTS),
    (BODY, BODY_PARTS),
    (f"{BODY}.torso_command", {"torso"}),
    (f"{BODY}.left_arm_command.cartesian_command", {"left_arm"}),
])
def test_finished_parts_are_read_from_every_level_of_the_feedback(path, parts):
    assert finished_parts(command_feedback(path)) == parts


def test_the_feedback_of_the_sdk_reads_as_unfinished():
    assert finished_parts(rby.RobotCommandFeedback()) == finished_parts(command_feedback()) == set()


@pytest.mark.parametrize("own_text", [True, False])
def test_a_dry_run_prints_targets_only_for_a_mode_that_describes_them(probe, monkeypatch, caplog, own_text):
    if not own_text:
        monkeypatch.setattr(Probe, "describe_targets", ControlMode.describe_targets)
    with caplog.at_level(logging.INFO):
        s, _ = probe(dry_run=True)
        press_a(s)
        s.wait(1.5)
    lines = [r.message for r in caplog.records if "[dry run]" in r.message and "ready" not in r.message]
    assert set(lines) == {f"[dry run] {'torso x 0.00' if own_text else 'streaming targets, nothing is sent to the robot'}"}
    assert 2 <= len(lines) <= 3 and not s.robot.sent and not s.failures

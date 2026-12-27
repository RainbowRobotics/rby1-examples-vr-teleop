"""A control loop that stands still: the operator is told from outside, and right B works all the same."""
import json
import socket
import types

import pytest

from body_session import GRIPS, NO_GRIPS, BodySession, body_control
from fake_robot import hand
import loop_watch
from loop_watch import ENDED, ENDING, NO_ANSWER, SILENT_S, LoopWatch
from test_body_control import ALL


@pytest.fixture
def run(monkeypatch):
    return lambda script, **options: BodySession(monkeypatch, script, **options)


def hold_back_one_answer(s, seconds):
    """The link to the robot, or the program itself, stands still for this long."""
    def once(_):
        s.robot.on_command = record
        s.robot.send_delay_s = 0.0

    record = s.robot.on_command
    s.robot.send_delay_s = seconds
    s.mark("hung")
    s.robot.on_command = lambda targets: (record(targets), s.clock.every(1e9, seconds - 1e-3, once))


def alarms(s, mark="hung"):
    return [(round(t - s.marks[mark], 2), status["note"]) for t, status in s.statuses
            if status["state"] == "stalled" and t > s.marks[mark]]


@pytest.mark.parametrize("seconds", [0.7, 1.5, 30.0])
def test_body_tracking_goes_on_after_an_answer_that_was_held_back(run, seconds):
    """The SDK hangs for good when it has waited for as long as it was allowed to."""
    def script(s):
        yield from s.start()
        yield from s.hold(1.0, **GRIPS)
        hold_back_one_answer(s, seconds)
        yield seconds + 0.5
        s.mark("back")
        yield 0.3
        s.mark("squeeze")
        yield from s.hold(0.1, **NO_GRIPS)
        yield from s.hold(0.5, **GRIPS)

    s = run(script)
    assert len(s.robot.events("stream.create")) == 2 and s.followed("back", "squeeze") == set()
    assert s.note_at("squeeze") == body_control.SQUEEZE_AGAIN and s.followed("squeeze") == ALL
    told = alarms(s)
    assert [note for _, note in told] == [NO_ANSWER] * (seconds > SILENT_S)
    assert all(SILENT_S <= at < SILENT_S + 0.15 for at, _ in told)
    assert not s.robot.events("cancel_control")


def test_right_b_ends_the_control_while_the_loop_stands_still(run):
    def script(s):
        yield from s.start()
        yield from s.hold(1.0, **GRIPS)
        hold_back_one_answer(s, 3.0)
        yield 1.5
        s.mark("b")
        yield from s.hold(0.1, right_b=True)
        s.set(right_b=False)
        yield 0.2
        s.mark("told")
        yield 2.0
        s.mark("back")
        yield 0.5

    s = run(script)
    ends = s.robot.events("cancel_control")
    assert len(ends) == 1 and 0 < ends[0] - s.marks["b"] < 0.1
    assert s.note_at("told") == ENDED and not s.between("back")
    state = s.statuses[-1][1]
    assert state["state"] == "press_a" and state["note"] == body_control.STRETCH_ARMS, "the operator knows who ended it"


def test_a_robot_that_does_not_answer_to_right_b_either_is_told(run):
    def script(s):
        yield from s.start()
        s.robot.unreachable = True
        hold_back_one_answer(s, 3.0)
        yield 1.2
        for _ in range(2):
            yield from s.hold(0.1, right_b=True)
            yield from s.hold(0.1, right_b=False)
        s.mark("told")
        yield 2.0

    s = run(script)
    assert s.note_at("told") == ENDING and len(s.robot.events("cancel_control")) == 2, "every press tries again"


@pytest.mark.parametrize("answers", ["during the next one", "in between"])
def test_an_answer_to_the_b_of_an_earlier_standstill_says_nothing_about_this_one(monkeypatch, answers):
    monkeypatch.setattr(loop_watch, "threading", types.SimpleNamespace(
        Thread=lambda target, args, **_: types.SimpleNamespace(start=lambda: late.append(lambda: target(*args)))))
    late, notes = [], []
    vr = types.SimpleNamespace(silent=True, unread_stops=0, set_alarm=notes.append)
    vr.is_unread_for = lambda _: vr.silent
    watch = LoopWatch(vr, lambda: True)

    def check(silent, stops):
        vr.silent, vr.unread_stops = silent, stops
        watch.check()
        return notes[-1]

    assert [check(True, 0), check(True, 1)] == [NO_ANSWER, ENDING]
    assert check(False, 0) is None
    if answers == "in between":
        late.pop()()
    assert check(True, 0) == NO_ANSWER
    if answers == "during the next one":
        late.pop()()
    assert check(True, 0) == NO_ANSWER, "B has not been pressed since"
    assert check(True, 1) == ENDING
    late.pop()()
    assert check(True, 1) == ENDED


def test_the_page_hears_of_a_grip_control_that_hangs_and_right_b_still_works(session):
    """Its call has the SDK's own timeout, after which it hangs for good."""
    s = session()
    s.begin()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as page:
        page.bind(("127.0.0.1", s.quest_port))
        page.settimeout(2)
        s.robot.send_delay_s = 5.0

        def status_after(seconds):
            s.wait(seconds)
            page.setblocking(False)
            messages = []
            try:
                while True:
                    messages.append(json.loads(page.recv(4096)))
            except BlockingIOError:
                return messages[-1]["status"]

        assert status_after(0.5)["state"] == "teleoperation"
        stalled = status_after(1.0)
        assert (stalled["state"], stalled["note"]) == ("stalled", NO_ANSWER)
        s.headset.show(hand(secondary=True), hand())
        assert status_after(0.4)["note"] == ENDED
    assert len(s.robot.events("cancel_control")) == 1 and not s.failures

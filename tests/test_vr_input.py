"""python/vr_input.py and a pose that is none: what the rest of its packet still does. In virtual time."""
import copy
import json
import math
import random
import threading
import types

import pytest

import fake_robot  # noqa: F401 - adds python/ to the path
import vr_input
from vr_input import STALE_AFTER_S, VRInput

FRAME_S = 1 / 72
MALFORMED = [{"position": None, "rotation": None}, {"position": [math.nan] * 3, "rotation": [0, 0, 0, 1]},
             {"position": [0, 0], "rotation": [0, 0, 0, 1]}, {"position": [0, 0, 0], "rotation": [0, 0, 0, 0]},
             {"position": [0, 0, 0], "rotation": None}, {"position": [10**400] * 3, "rotation": [0, 0, 0, 1]}]


class Headset:
    """Sends packets to a VRInput and reads it like a control loop."""

    def __init__(self, monkeypatch, **options):
        self.now, self.power_offs = 100.0, []
        monkeypatch.setattr(vr_input, "time", types.SimpleNamespace(monotonic=lambda: self.now))
        self.vr = VRInput(on_power_off=lambda: self.power_offs.append(self.now), **options)
        self.position = 0.0

    def packet(self, malformed=None, pose=MALFORMED[0], right=None, left=None, **extra):
        """`malformed`: the device whose pose is replaced with `pose`. `right` and `left`: pressed buttons."""
        self.now += FRAME_S
        self.position += 0.001
        good = {"position": [self.position, 1.0, 0.0], "rotation": [0, 0, 0, 1]}
        packet = {"timestamp": self.now, "head": dict(good),
                  "hands": {"right": {**good, "buttons": right or {}}, "left": {**good, "buttons": left or {}}}}
        if malformed is not None:
            (packet if malformed == "head" else packet["hands"]).setdefault(malformed, {}).update(copy.deepcopy(pose))
        return {**packet, **extra}

    def send(self, *arguments, **options):
        self.vr.feed(json.dumps(self.packet(*arguments, **options)))
        for thread in threading.enumerate():
            if thread.name == "power_off":
                thread.join()
        return self.vr.read()


@pytest.fixture
def headset(monkeypatch):
    return lambda **options: Headset(monkeypatch, **options)


@pytest.mark.parametrize("body_tracking", [False, True])
@pytest.mark.parametrize("pose", MALFORMED, ids=lambda pose: json.dumps(pose)[:40])
@pytest.mark.parametrize("device", ["head", "right", "left"])
def test_right_b_and_left_x_count_with_a_malformed_pose(headset, body_tracking, pose, device):
    s = headset(body_tracking=body_tracking)
    s.send()
    for _ in range(20):  # longer than a packet is good for
        assert not s.send(device, pose).stop_pressed
    assert s.send(device, pose, right={"secondaryButton": True}).stop_pressed
    assert not s.send(device, pose, right={"secondaryButton": True}).stop_pressed, "one press"
    s.send()
    assert s.send(device, pose, right={"secondaryButton": True}).stop_pressed, "it was released in between"
    assert not s.power_offs
    for _ in range(3):
        s.send(device, pose, left={"primaryButton": True})
    assert len(s.power_offs) == 1


@pytest.mark.parametrize("body_tracking", [False, True])
def test_a_left_x_that_was_held_before_does_not_count_with_a_malformed_pose(headset, body_tracking):
    s = headset(body_tracking=body_tracking)
    for device in ("head", None, "left", "left"):
        s.send(device, left={"primaryButton": True})
    s.now += 1.0
    s.send("head", left={"primaryButton": True})
    assert not s.power_offs


COUNTS = {"stops": lambda s, operator: operator.stop_pressed, "power_offs": lambda s, operator: s.power_offs.pop() > 0
          if s.power_offs else False}


@pytest.mark.parametrize("name", COUNTS)
@pytest.mark.parametrize("extra", [{}, {"paused": True}, {"hands": None}], ids=["", "paused", "malformed"])
def test_a_press_counts_once_although_the_packets_with_it_were_lost(headset, name, extra):
    """The program has stood still, and its receive buffer was full."""
    s, happened = headset(), COUNTS[name]

    def send(**more):
        return happened(s, s.send(**more))

    assert not any(send() for _ in range(3))
    s.now += 5.0
    assert send(**extra, **{name: 1})
    assert not send(**extra, **{name: 1}) and not send(**{name: 1})
    assert send(**{name: 3}) and not send(**{name: 3}), "more than one at once"


@pytest.mark.parametrize("name", COUNTS)
def test_presses_from_before_do_not_count(headset, name):
    s, happened = headset(), COUNTS[name]
    assert not happened(s, s.send(**{name: 7})), "before this program was started"
    assert not happened(s, s.send()), "the bridge was started again"
    assert happened(s, s.send(**{name: 1}))
    s.now += 1.0
    s.vr._accept_sender(("127.0.0.1", 1))
    assert not happened(s, s.send(**{name: 5})), "another one"
    assert not happened(s, s.send(**{name: "8"}))


@pytest.mark.parametrize("button, side, name", [("secondaryButton", "right", "stops"), ("primaryButton", "left", "power_offs")])
def test_a_press_that_arrives_with_its_number_counts_once(headset, button, side, name):
    s, happened = headset(), COUNTS[name]
    s.send()
    assert happened(s, s.send(**{side: {button: True}, name: 1}))
    assert not happened(s, s.send(**{side: {button: True}, name: 1})) and not happened(s, s.send(**{name: 1}))


def test_a_grip_that_waits_for_its_release_is_named(headset):
    s, held = headset(), {"right": {"grip": 1.0}}
    s.send()
    assert not s.send(**held).waiting_grips
    s.now += STALE_AFTER_S + 0.1  # the link was lost
    assert not s.vr.read().waiting_grips
    s.send(**held)
    operator = s.send(**held)
    assert operator.waiting_grips == {"right"} and not operator.state["hands"]["right"]["buttons"]["grip"]
    s.send()
    assert not s.send(**held).waiting_grips


def test_without_body_tracking_the_rest_of_the_packet_is_lost(headset, monkeypatch):
    """The same packets, once with the malformed ones and once without them, look the same to the control loop."""
    rng = random.Random(1)

    def buttons(side):
        names = ["thumbstickButton", "secondaryButton" if side == "left" else "primaryButton"]
        return {**{name: rng.random() < 0.3 for name in names}, "grip": float(rng.random() < 0.6),
                "trigger": rng.random(), "thumbstickAxis": [0.0, rng.choice([0.0, 0.8])]}

    s = headset()
    packets, malformed = [], 0
    for _ in range(1500):
        malformed = max(0, malformed - 1) if malformed or rng.random() > 0.1 else rng.choice([1, 2, 5, 25])
        packet = s.packet(rng.choice(["head", "right", "left"]) if malformed else None, rng.choice(MALFORMED),
                          buttons("right"), buttons("left"))
        packets.append((s.now, bool(malformed), json.dumps(packet), rng.random() < 0.3))

    def seen(with_malformed):
        receiver, result = VRInput(), []
        for s.now, is_malformed, data, reads in packets:
            if with_malformed or not is_malformed:
                receiver.feed(data)
            if reads:
                result.append((receiver.must_stop(), receiver.is_connected(), receiver.read()))
        return result

    assert sum(is_malformed for _, is_malformed, _, _ in packets) > 300
    assert seen(True) == seen(False)


GRIP = {"grip": 1.0}


@pytest.mark.parametrize("device, other", [("right", "left"), ("left", "right")])
def test_with_body_tracking_a_malformed_pose_costs_only_its_own_hand(headset, device, other):
    s = headset(body_tracking=True)
    s.send()
    before = s.send(right=GRIP, left=GRIP)
    assert before.tracked == {"right", "left"}
    pressed = {**GRIP, "trigger": 0.7, "thumbstickAxis": [0.0, 0.5], "secondaryButton": device == "left"}
    for _ in range(round(2 * STALE_AFTER_S / FRAME_S)):
        operator = s.send(device, **{device: pressed, other: GRIP})
        hands = operator.state["hands"]
        assert not operator.interrupted and operator.tracked == {other} and device in operator.released
        assert hands[device]["buttons"]["grip"] == 0.0 and hands[other]["buttons"]["grip"] == 1.0
        assert hands[device]["buttons"]["trigger"] == 0.7 and hands[device]["buttons"]["thumbstickAxis"] == [0.0, 0.5]
        assert hands[device]["buttons"]["secondaryButton"] == (device == "left")
        assert hands[device]["position"] == before.state["hands"][device]["position"], "the last known pose"
        assert "head" in operator.state
    assert s.send(right=GRIP, left=GRIP).state["hands"][device]["buttons"]["grip"] == 0.0, "still the old squeeze"
    s.send(**{other: GRIP})
    assert s.send(right=GRIP, left=GRIP).state["hands"][device]["buttons"]["grip"] == 1.0


def test_with_body_tracking_a_malformed_headset_pose_costs_only_the_head(headset):
    s = headset(body_tracking=True)
    s.send()
    s.send(right=GRIP)
    operator = s.send("head", right=GRIP)
    assert "head" not in operator.state and operator.state["hands"]["right"]["buttons"]["grip"] == 1.0
    assert "right" in s.send("head").released
    assert s.send("head", right={"primaryButton": True}).start_pressed


def test_with_body_tracking_a_controller_that_has_never_had_a_pose_keeps_its_buttons(headset):
    s = headset(body_tracking=True)
    s.send("left")
    operator = s.send("left", left={"secondaryButton": True})
    assert operator.state["hands"]["left"]["buttons"]["secondaryButton"] and "left" not in operator.tracked

"""Axes and tracking faults of the input for --body_tracking."""
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from body_session import FRAME_S, ScriptedOperator, webxr_values
from body_input import (BODY_SETTLE_S, CORE_INDICES, BodyGuard, BodyPose, body_pose, body_state, controller_state,
                        grip_pose, head_state)
from vr_input import VRInput
from webxr_packet import BODY_JOINTS, PacketConverter


def packet(operator):
    """What vr_input.py gets for this operator."""
    frame = operator.xr_frame()

    def hand(state):
        return {"grip": webxr_values(state.position, state.orientation), "tracked": True, "axes": [0.0] * 4,
                "buttons": [[False, 0.0]] * 7}

    body = {name: webxr_values(frame.body.positions[i], frame.body.orientations[i])
            for name, i in zip(BODY_JOINTS, CORE_INDICES)}
    return PacketConverter().convert(
        {"type": "frame", "time": 0.0, "tick": None, "head": webxr_values(frame.head.position, frame.head.orientation),
         "hands": {"right": hand(frame.right), "left": hand(frame.left)}, "body": body}, 0.0)


@pytest.mark.parametrize("operator", [
    ScriptedOperator(),
    ScriptedOperator(xy=(0.3, -0.5), body_deg=110, neck_deg=-25, neck_pitch_deg=-40, right_hand=(0.4, -0.2, 0.1)),
])
def test_the_core_gets_the_poses_of_the_headset(operator):
    vr_input = VRInput()
    vr_input.feed(json.dumps(packet(operator)))
    received, expected = vr_input.read(), operator.xr_frame()

    def same(actual, wanted):
        np.testing.assert_allclose(actual.position, wanted.position, atol=1e-6)
        assert abs(np.dot(actual.orientation, wanted.orientation)) == pytest.approx(1.0, abs=1e-9)

    for side in ("right", "left"):
        same(controller_state(received.state["hands"][side], grip=True), getattr(expected, side))
    same(head_state(received.state["head"]), expected.head)
    body = body_state(body_pose(received.body))
    np.testing.assert_allclose(body.positions[CORE_INDICES], expected.body.positions[CORE_INDICES], atol=2e-5)
    assert body.valid.sum() == len(BODY_JOINTS) and received.measured_at == 0.0


@pytest.mark.parametrize("position, rotation", [
    ([0, float("nan"), 0], [0, 0, 0, 1]), ([0, 0, float("inf")], [0, 0, 0, 1]), ([0, 0, 0], [0, 0, 0, 0])])
def test_a_pose_without_a_meaning_is_left_out(position, rotation):
    pose = {"position": position, "rotation": rotation}
    assert grip_pose(pose) is None and head_state(pose) is None and controller_state(pose, grip=True) is None
    good = {"position": [0, 0, 0], "rotation": [0, 0, 0, 1]}
    assert body_pose({**dict.fromkeys(BODY_JOINTS, good), "neck": pose}) is None
    assert body_pose(dict.fromkeys(BODY_JOINTS[1:], good)) is None


class Watch:
    """A guard that sees one body per headset frame."""

    def __init__(self):
        self.guard, self.now, self.operator, self.losses = BodyGuard(), 0.0, ScriptedOperator(), []

    def see(self, seconds=FRAME_S, chest=(0, 0, 0), turn=0.0, bones=1.0, missing=False, frozen=False):
        for _ in range(round(seconds / FRAME_S)):
            self.now += FRAME_S
            state = self.operator.xr_frame().body
            positions = state.positions[CORE_INDICES] + (0 if frozen else 1e-4 * (round(self.now / FRAME_S) % 2))
            orientations = state.orientations[CORE_INDICES].copy()
            positions[BODY_JOINTS.index("spine-upper")] += chest
            orientations[BODY_JOINTS.index("spine-upper")] = Rotation.from_euler("y", turn, degrees=True).as_quat()
            for side in ("left", "right"):
                shoulder, elbow = (BODY_JOINTS.index(f"{side}-arm-{part}") for part in ("upper", "lower"))
                positions[elbow] = positions[shoulder] + bones * (positions[elbow] - positions[shoulder])
            if self.guard.update(None if missing else BodyPose(positions, orientations), self.now, self.now):
                self.losses.append(self.now)
        return self.guard.usable


def test_a_body_counts_once_it_is_steady():
    watch = Watch()
    assert not watch.see(BODY_SETTLE_S - 0.05) and watch.see(0.1) and not watch.losses


def test_a_short_gap_keeps_the_last_body():
    watch = Watch()
    watch.see(0.5)
    assert watch.see(0.15, missing=True) and watch.guard.body is not None
    assert watch.see(chest=(0.04, 0, 0)) and not watch.losses


@pytest.mark.parametrize("gap_s, back", [(0.25, {}), (0.1, {"chest": (0.06, 0, 0)}), (0.1, {"turn": 12.0})])
def test_a_long_gap_or_a_change_during_a_short_one_is_a_loss(gap_s, back):
    watch = Watch()
    watch.see(0.5)
    watch.see(gap_s, missing=True)
    assert not watch.see(**back) and len(watch.losses) == 1
    assert not watch.see(0.2, **back) and watch.see(0.1, **back)


@pytest.mark.parametrize("fault", [{"chest": (0.03, 0, 0)}, {"turn": 4.0}])
def test_a_jump_of_the_chest_is_a_loss(fault):
    watch = Watch()
    watch.see(0.5)
    assert not watch.see(**fault) and len(watch.losses) == 1 and watch.guard.last_good < watch.now


def test_a_repeated_body_is_a_missing_body():
    watch = Watch()
    watch.see(0.5)
    watch.see(0.5, frozen=True)
    assert len(watch.losses) == 1 and not watch.guard.usable


def test_other_bones_are_a_loss_only_after_the_robot_began_to_follow():
    watch = Watch()
    watch.see(1.0)
    watch.see(1.0, bones=1.2)
    assert not watch.losses
    watch.guard.remember_size()
    for step in range(100):  # too slow for a jump
        watch.see(bones=1.2 + 0.003 * step)
    assert len(watch.losses) == 1


def test_a_quick_lean_is_no_jump_even_if_the_body_comes_at_30_hz():
    watch = Watch()
    watch.see(0.5)
    for frame in range(20):
        moved = 1.2 * FRAME_S * (frame // 2 * 2)  # 1.2 m/s, a new body in every second frame
        watch.see(chest=(moved, 0, 0), frozen=True)
    assert not watch.losses and watch.guard.usable

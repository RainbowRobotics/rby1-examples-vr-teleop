"""Judges the headset's body tracking from the frames that `webxr_bridge.py --check --body` labels.

Pure functions on recorded frames: a log gives the same table again, also with changed limits.
Poses stay in WebXR axes (x right, y up, z backward). A frame's label is
    {"run": n, "test": name of the exercise, "repeat": n, "phase": "start" | "move" | "end" | "run"}
where "start" and "end" are poses held still after a press of right A, and "run" is an exercise
that the program times.

The orientation of a joint is only compared with an earlier one of the same joint, never read as
such: the axes of the torso joints differ between the specification and the headset.
"""
import re
from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np
from scipy.spatial.transform import Rotation

from webxr_check import ray_angles, ray_fits
from webxr_packet import (BODY_JOINTS, GRIP, PRIMARY, SECONDARY, STICK_CLICK, STICK_X, STICK_Y, TRIGGER, parse_body,
                          parse_pose)

REPEATS = 3
PRESS_MARGIN_S = 0.5  # pressing the button shakes the controller and the body
SHORTEST_HOLD_S = 0.5
STILL_S = 10.0
DROPOUT_S = 60.0
INPUT_PRESSED = 0.8

# Limits. Proposed values, to be revised after the first measurements.
MIN_BODY_SHARE = 0.99
MAX_BODY_GAP_S = 0.2
MIN_TRACKED_SHARE = 0.99
MAX_BONE_CHANGE = 0.10
MAX_JITTER_M, MAX_JITTER_DEG = 0.005, 1.0
MAX_CHEST_TILT_DEG = 5.0
MAX_CHEST_SHIFT_M = 0.03
MAX_SHOULDER_SHIFT_M = 0.05  # the joint itself travels a little when the arm reaches out
MAX_LEAN_ERROR_DEG = 7.0
MIN_ELBOW_RATIO = 0.6
REACH_RANGE_M = (0.45, 0.85)
MAX_REACH_SPREAD_M = 0.03

# An exercise that was not done as told says nothing about the headset.
MIN_NOD_DEG = 20.0
MIN_LEAN_TRAVEL_M = 0.10
MAX_GAZE_CHANGE_DEG = 15.0
MIN_ARM_TRAVEL_M = 0.15
MAX_ELBOW_HAND_TRAVEL_M = 0.03

SIDES = ("right", "left")
# Exercises that are compared with a phone's inclinometer on the chest or on that upper arm.
REFERENCE_TESTS = ("lean_head_down", "lean_gaze_ahead", "elbow_right", "elbow_left")

PASS, FAIL, BY_HAND, NOT_MEASURED, INFO = "pass", "FAIL", "compare by hand", "not measured", "info"

UP = np.array([0.0, 1.0, 0.0])
BUTTONS = {"trigger": TRIGGER, "grip": GRIP, "stick click": STICK_CLICK, "A/X": PRIMARY, "B/Y": SECONDARY}
ALL_INPUTS = frozenset((side, name) for side in SIDES for name in (*BUTTONS, "stick"))
CHEST = BODY_JOINTS.index("spine-upper")


def _arm(side):
    return [BODY_JOINTS.index(f"{side}-{joint}") for joint in ("arm-upper", "arm-lower", "hand-wrist")]


@dataclass
class Sample:
    """What the analysis needs of one frame. Small: a measurement has more than 10,000 of them."""

    time: float  # s, on the page's clock, which a stalled network does not disturb
    body: Optional[np.ndarray]  # rows as in webxr_packet.parse_body()
    head: Optional[tuple]  # (position, Rotation)
    grips: dict  # side: (position, Rotation) while tracked
    rays: dict
    inputs: frozenset  # of ALL_INPUTS, those pressed
    label: Optional[dict] = None

    @property
    def marked(self):
        """The button that starts and ends an exercise."""
        return ("right", "A/X") in self.inputs


def read_sample(frame):
    """Raises ValueError, TypeError, KeyError or IndexError for a malformed frame."""
    grips, rays, inputs = {}, {}, set()
    for side in SIDES:
        hand = frame["hands"].get(side)
        if hand is None:
            continue
        if hand["tracked"] is True and hand["grip"] is not None:
            grips[side] = parse_pose(hand["grip"])
            if hand.get("ray") is not None:
                rays[side] = parse_pose(hand["ray"])
        inputs |= {(side, name) for name, index in BUTTONS.items()
                   if hand["buttons"][index][0] is True or hand["buttons"][index][1] > INPUT_PRESSED}
        if max(abs(hand["axes"][STICK_X]), abs(hand["axes"][STICK_Y])) > INPUT_PRESSED:
            inputs.add((side, "stick"))
    head = parse_pose(frame["head"]) if frame.get("head") is not None else None
    return Sample(frame["time"] / 1000, parse_body(frame.get("body")), head, grips, rays, frozenset(inputs),
                  frame.get("check"))


@dataclass
class Repeat:
    """One go at an exercise. The phases leave out the time around presses of right A."""

    phases: dict = field(default_factory=dict)
    duration: float = 0.0

    def __getitem__(self, phase):
        return self.phases.get(phase, [])


def split_repeats(samples):
    """{test: [Repeat, ...]} of one run."""
    grouped = {}
    for sample in samples:
        grouped.setdefault(sample.label["test"], {}).setdefault(sample.label["repeat"], []).append(sample)
    return {test: [make_repeat(repeats[n]) for n in sorted(repeats)] for test, repeats in grouped.items()}


def make_repeat(samples):
    presses = [now.time for before, now in zip([None, *samples], samples)
               if now.marked and not (before and before.marked)]
    repeat = Repeat(duration=samples[-1].time - samples[0].time)
    for sample in samples:
        if all(abs(sample.time - press) >= PRESS_MARGIN_S for press in presses):
            repeat.phases.setdefault(sample.label["phase"], []).append(sample)
    return repeat


def without_frozen(samples):
    """The samples, without the bodies that only repeat an old pose for MAX_BODY_GAP_S or longer.

    A browser may go on returning the last pose after the tracking was lost. A tracked body
    is not expected to stay equal to the last digit in all joints. Shorter repeats are normal: the
    page may draw faster than the headset estimates bodies.
    """
    result, seen = list(samples), [i for i, sample in enumerate(samples) if sample.body is not None]
    changed = [n for n, i in enumerate(seen) if n == 0 or not np.array_equal(samples[i].body, samples[seen[n - 1]].body)]
    for first, following in zip(changed, [*changed[1:], len(seen)]):
        same = seen[first:following]
        if samples[same[-1]].time - samples[same[0]].time >= MAX_BODY_GAP_S:
            for i in same[1:]:
                result[i] = replace(samples[i], body=None)
    return result


# Measured quantities. NaN where the body was missing for more than half of the time ----------


def bodies(samples):
    """All bodies as (n, joint, 7), or None."""
    found = [sample.body for sample in samples if sample.body is not None]
    return np.array(found) if found and len(found) >= len(samples) / 2 else None


def median_position(poses):
    """Of (position, Rotation) pairs."""
    return np.median([position for position, _ in poses], axis=0)


def angle_between(a, b):
    """Degrees."""
    cosine = np.sum(a * b, axis=-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def head_pitch(samples):
    """Degrees, positive when looking up."""
    ahead = [rotation.apply([0.0, 0.0, -1.0]) for _, rotation in (s.head for s in samples if s.head is not None)]
    return float(np.degrees(np.arcsin(np.clip(np.median(np.array(ahead)[:, 1]), -1, 1)))) if ahead else np.nan


def travel(repeat, pose_of):
    """How far a device moved between the poses held still, as a vector."""
    ends = [[pose for pose in map(pose_of, repeat[phase]) if pose is not None] for phase in ("start", "end")]
    return median_position(ends[1]) - median_position(ends[0]) if all(ends) else np.full(3, np.nan)


def hand_travel(repeat, side):
    return float(np.linalg.norm(travel(repeat, lambda sample: sample.grips.get(side))))


def deviation(repeat, joint):
    """(metres, degrees) by which a joint left its start pose, 95th percentile while moving and after."""
    start, moved = bodies(repeat["start"]), bodies(repeat["move"] + repeat["end"])
    if start is None or moved is None:
        return np.nan, np.nan
    shift = np.linalg.norm(moved[:, joint, :3] - np.median(start[:, joint, :3], axis=0), axis=1)
    turned = Rotation.from_quat(moved[:, joint, 3:]) * Rotation.from_quat(start[:, joint, 3:]).mean().inv()
    return float(np.percentile(shift, 95)), float(np.percentile(angle_between(turned.apply(UP), UP), 95))


def lean(repeat):
    """Degrees by which the chest turned forward from start to end."""
    start, end = bodies(repeat["start"]), bodies(repeat["end"])
    if start is None or end is None:
        return np.nan
    turned = Rotation.from_quat(end[:, CHEST, 3:]).mean() * Rotation.from_quat(start[:, CHEST, 3:]).mean().inv()
    across = np.median(start[:, _arm("right")[0], :3] - start[:, _arm("left")[0], :3], axis=0)
    ahead = np.cross(UP, across)
    ahead /= np.linalg.norm(ahead)
    up = turned.apply(UP)
    return float(np.degrees(np.arctan2(up @ ahead, up @ UP)))


def elbow_raise(repeat, side):
    """Degrees by which the upper arm moved away from hanging down, as an inclinometer on it shows."""
    shoulder, elbow, _ = _arm(side)
    inclinations = []
    for phase in ("start", "end"):
        found = bodies(repeat[phase])
        if found is None:
            return np.nan
        inclinations.append(np.median(angle_between(found[:, elbow, :3] - found[:, shoulder, :3], -UP)))
    return float(inclinations[1] - inclinations[0])


def reach(repeat, side):
    """Metres from the shoulder to the controller."""
    held = [s for s in repeat["end"] if s.body is not None and side in s.grips]
    if not held or len(held) < len(repeat["end"]) / 2:
        return np.nan
    return float(np.median([np.linalg.norm(s.grips[side][0] - s.body[_arm(side)[0], :3]) for s in held]))


def without_drift(times, values):
    """Values minus their centred moving average over 1 s, without the ends that lack one."""
    sums = np.vstack([np.zeros(values.shape[1]), np.cumsum(values, axis=0)])
    first, last = np.searchsorted(times, times - 0.5), np.searchsorted(times, times + 0.5, side="right")
    average = (sums[last] - sums[first]) / (last - first)[:, None]
    return (values - average)[(times >= times[0] + 0.5) & (times <= times[-1] - 0.5)]


def jitter(samples):
    """(metres, degrees) around the moving average, 95th percentile."""
    found = bodies(samples)
    if found is None or len(found) < 3 or samples[-1].time - samples[0].time < 2:
        return np.nan, np.nan
    times = np.array([sample.time for sample in samples if sample.body is not None])
    rotations = Rotation.from_quat(found[:, CHEST, 3:])
    turns = np.degrees((rotations * rotations.mean().inv()).as_rotvec())
    noise = [np.linalg.norm(without_drift(times, values), axis=1) for values in (found[:, CHEST, :3], turns)]
    return tuple(float(np.percentile(n, 95)) if len(n) else np.nan for n in noise)


def dropouts(samples):
    """(share of frames with a body, longest time without one in s).

    Only frames that arrived without a body count: a gap in the network is not one in the tracking.
    """
    longest, last_seen, lost = 0.0, samples[0].time, False
    for sample in samples:
        if lost:
            longest = max(longest, sample.time - last_seen)
        lost = sample.body is None
        if not lost:
            last_seen = sample.time
    return float(np.mean([sample.body is not None for sample in samples])), longest


def update_rate(samples):
    """Bodies per second that differ from the one before: a browser may repeat an old one."""
    found = bodies(samples)
    span = samples[-1].time - samples[0].time
    return np.nan if found is None or span <= 0 else float((np.diff(found, axis=0) != 0).any(axis=(1, 2)).sum() / span)


def bone_change(found):
    """{bone: (median length in m, 99th percentile of the relative change)}"""
    result = {}
    for side in SIDES:
        joints = _arm(side)
        for name, a, b in (("upper arm", *joints[:2]), ("forearm", *joints[1:])):
            lengths = np.linalg.norm(found[:, a, :3] - found[:, b, :3], axis=1)
            median = float(np.median(lengths))
            result[f"{side} {name}"] = median, float(np.percentile(abs(lengths - median), 99)) / max(median, 1e-6)
    return result


# Was the exercise done as told? ---------------------------------------------------------------


def _exercise_problem(test, repeat):
    pitch = head_pitch(repeat["end"]) - head_pitch(repeat["start"])
    if test == "nod" and not pitch < -MIN_NOD_DEG:
        return "tilt the head further"
    if test.startswith("lean"):
        if not np.linalg.norm(travel(repeat, lambda sample: sample.head)[[0, 2]]) > MIN_LEAN_TRAVEL_M:
            return "lean further"
        if test == "lean_head_down" and not pitch < -MAX_GAZE_CHANGE_DEG:
            return "look down as well"
        if test == "lean_gaze_ahead" and not abs(pitch) < MAX_GAZE_CHANGE_DEG:
            return "keep looking ahead"
    if test in ("arms", "reach") and not min(hand_travel(repeat, side) for side in SIDES) > MIN_ARM_TRAVEL_M:
        return "move both hands further"
    if test.startswith("elbow"):
        moved = hand_travel(repeat, test.removeprefix("elbow_"))
        if np.isnan(moved):
            return "controller out of view"
        if moved > MAX_ELBOW_HAND_TRAVEL_M:
            return f"the hand moved {moved * 100:.0f} cm"
    return None


def repeat_problem(test, repeat):
    """Why this go at an exercise does not count, or None.

    Only what the operator can do better. A missing body is a result: it gives NaN, which fails.
    """
    for phase in ("start", "end"):
        held = repeat[phase]
        if not held or held[-1].time - held[0].time < SHORTEST_HOLD_S:
            return "press A only once"
    return _exercise_problem(test, repeat)


# Results --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Result:
    group: str  # what a failure means is decided per group, see docs/webxr.md
    check: str
    value: str
    limit: str
    verdict: str


def _judged(group, check, value, limit, passed):
    return Result(group, check, value, limit, PASS if passed else FAIL)


def _listed(values, digits=0, unit=""):
    return ", ".join("no body" if np.isnan(v) else f"{round(v, digits) + 0.0:.{digits}f}" for v in values) + unit


def evaluate(samples, references=None):
    """The table for one run. `references`: {test: change shown by the inclinometer, per repeat}."""
    references = references or {}
    samples = without_frozen([sample for sample in samples if sample.label])
    repeats = split_repeats(samples)
    valid = {test: [r for r in found if repeat_problem(test, r) is None][:REPEATS] for test, found in repeats.items()}

    def timed(test, seconds):
        """The last complete one: an interrupted one was started again."""
        complete = [r["run"] for r in repeats.get(test, []) if r.duration >= seconds and r["run"]]
        return complete[-1] if complete else None

    results = []

    def add(group, rows, measured, judge):
        """`rows`: (check, limit) of each. `judge` gives (value, passed) for each, from complete data."""
        if not measured:
            results.extend(Result(group, check, "", limit, NOT_MEASURED) for check, limit in rows)
        else:
            results.extend(_judged(group, check, value, limit, passed)
                           for (check, limit), (value, passed) in zip(rows, judge(measured)))

    def exercise(group, test, rows, judge):
        done = valid.get(test, [])
        add(group, rows, done if len(done) == REPEATS else None, judge)

    operating = timed("dropouts", DROPOUT_S)
    # Right A is one of the buttons to be seen, so here the frames around a press count too.
    inputs = [s for s in samples if s.label["test"] == "controllers"]
    inputs = [s for s in inputs if s.label["repeat"] == inputs[-1].label["repeat"]]

    add("controllers", [("buttons and sticks", "all"), ("pose (ray pitch/yaw)", "as without body tracking")], inputs,
        lambda found: [_judge_inputs(found), _judge_rays(found)])
    add("controllers", [("both tracked", f">= {MIN_TRACKED_SHARE:.0%}")], operating, _judge_tracked)
    add("dropouts", [("frames with a body", f">= {MIN_BODY_SHARE:.0%}"), ("longest gap", f"< {MAX_BODY_GAP_S:.1f} s")],
        operating, _judge_dropouts)
    if operating:
        results.append(Result("dropouts", "new bodies per second", _listed([update_rate(operating)]), "", INFO))

    exercises = [s for s in samples if s.label["test"] != "calibration" and s.body is not None]
    add("bones", [("arm length changes", f"<= {MAX_BONE_CHANGE:.0%}")], exercises, _judge_bones)

    add("chest", [("jitter", f"<= {MAX_JITTER_M * 1000:.0f} mm, {MAX_JITTER_DEG:.0f} deg")], timed("still", STILL_S),
        _judge_jitter)
    exercise("chest", "nod", [("tilt when nodding", f"< {MAX_CHEST_TILT_DEG:.0f} deg")],
             lambda done: [_judge_worst([deviation(r, CHEST)[1] for r in done], MAX_CHEST_TILT_DEG, " deg")])
    exercise("chest", "arms", [("shift when reaching", f"< {MAX_CHEST_SHIFT_M * 100:.0f} cm"),
                               ("tilt when reaching", f"< {MAX_CHEST_TILT_DEG:.0f} deg")],
             lambda done: [_judge_worst([deviation(r, CHEST)[0] * 100 for r in done], MAX_CHEST_SHIFT_M * 100, " cm", 1),
                           _judge_worst([deviation(r, CHEST)[1] for r in done], MAX_CHEST_TILT_DEG, " deg")])
    for test, check in (("lean_head_down", "lean, looking down"), ("lean_gaze_ahead", "lean, looking ahead")):
        _add_compared(results, "chest", test, check, f"+-{MAX_LEAN_ERROR_DEG:.0f} deg of the phone",
                      [lean(r) for r in valid.get(test, [])], references.get(test),
                      lambda measured, real: max(abs(measured - real)) <= MAX_LEAN_ERROR_DEG)

    for side in SIDES:
        joint = _arm(side)[0]
        exercise("shoulder", "arms", [(f"{side} shift when reaching", f"< {MAX_SHOULDER_SHIFT_M * 100:.0f} cm")],
                 lambda done, joint=joint: [_judge_worst([deviation(r, joint)[0] * 100 for r in done],
                                                         MAX_SHOULDER_SHIFT_M * 100, " cm", 1)])
    for side in SIDES:
        exercise("shoulder", "reach", [(f"{side} straight arm", f"{REACH_RANGE_M[0]}-{REACH_RANGE_M[1]} m, "
                                                               f"spread <= {MAX_REACH_SPREAD_M * 100:.0f} cm")],
                 lambda done, side=side: [_judge_reach([reach(r, side) for r in done])])

    for side in SIDES:
        test = f"elbow_{side}"
        _add_compared(results, "elbow", test, f"{side} upper arm raised", f">= {MIN_ELBOW_RATIO:.0%} of the phone",
                      [elbow_raise(r, side) for r in valid.get(test, [])], references.get(test),
                      lambda measured, real: min(measured / real) >= MIN_ELBOW_RATIO)
    return results


def _judge_inputs(samples):
    missing = sorted(" ".join(name) for name in ALL_INPUTS.difference(*(sample.inputs for sample in samples)))
    return ("missing: " + ", ".join(missing) if missing else "all"), not missing


def _judge_rays(samples):
    angles = {side: [ray_angles(s.grips[side], s.rays[side]) for s in samples[::10] if side in s.rays] for side in SIDES}
    if not all(angles.values()):
        return "not seen: " + ", ".join(side for side in SIDES if not angles[side]), False
    medians = [np.median(angles[side], axis=0) for side in SIDES]
    return ", ".join(f"{p:+.0f}/{y:+.0f}" for p, y in medians) + " deg", all(ray_fits(*median) for median in medians)


def _judge_tracked(samples):
    share = float(np.mean([len(sample.grips) == len(SIDES) for sample in samples]))
    return [(f"{share:.1%}", share >= MIN_TRACKED_SHARE)]


def _judge_dropouts(samples):
    share, gap = dropouts(samples)
    return [(f"{share:.1%}", share >= MIN_BODY_SHARE), (f"{gap:.2f} s", gap < MAX_BODY_GAP_S)]


def _judge_bones(samples):
    changes = bone_change(np.array([sample.body for sample in samples]))
    worst = max(changes, key=lambda bone: changes[bone][1])
    length, change = changes[worst]
    return [(f"{change:.0%} ({worst}, {length:.2f} m)", change <= MAX_BONE_CHANGE)]


def _judge_jitter(samples):
    metres, degrees = jitter(samples)
    if np.isnan(metres):
        return [("no body", False)]
    return [(f"{metres * 1000:.1f} mm, {degrees:.2f} deg", metres <= MAX_JITTER_M and degrees <= MAX_JITTER_DEG)]


def _judge_worst(values, limit, unit, digits=0):
    return _listed(values, digits, unit), all(value < limit for value in values)


def _judge_reach(lengths):
    low, high = REACH_RANGE_M
    return _listed(lengths, 2, " m"), (all(low <= length <= high for length in lengths)
                                       and max(lengths) - min(lengths) <= MAX_REACH_SPREAD_M)


def _add_compared(results, group, test, check, limit, measured, reference, fits):
    """An exercise whose true value only the phone knows."""
    if len(measured) < REPEATS:
        results.append(Result(group, check, "", limit, NOT_MEASURED))
        return
    value = _listed(measured, 0, " deg")
    if np.isnan(measured).any():
        results.append(Result(group, check, value, limit, FAIL))
    elif reference is None:
        results.append(Result(group, check, value, limit, BY_HAND))
    else:
        real = np.broadcast_to(np.array(reference, dtype=float), len(measured))
        results.append(_judged(group, check, f"{value} (phone {_listed(real)})", limit, fits(np.array(measured), real)))


# Report ---------------------------------------------------------------------------------------


def browser_version(user_agent):
    found = re.search(r"(OculusBrowser|Chrome|Firefox|Version)/([\d.]+)", user_agent)
    return f"{found[1]} {found[2]}" if found else user_agent or "unknown"


def format_report(results, conditions):
    """`conditions`: {name: value}, printed above the table."""
    rows = [("", "check", "measured", "limit", "result")]
    rows += [(r.group, r.check, r.value, r.limit, r.verdict) for r in results]
    widths = [max(len(row[column]) for row in rows) for column in range(5)]
    lines = [" | ".join(f"{name}: {value}" for name, value in conditions.items())]
    lines += ["  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip() for row in rows]
    return "\n".join([*lines, summary(results)])


def summary(results):
    def groups(*verdicts):
        return ", ".join(dict.fromkeys(r.group for r in results if r.verdict in verdicts))

    parts = [f"{title}: {found}" for title, found in (("FAILED", groups(FAIL)), ("compare by hand", groups(BY_HAND)),
                                                      ("not measured", groups(NOT_MEASURED))) if found]
    return " | ".join(parts) or "All passed"

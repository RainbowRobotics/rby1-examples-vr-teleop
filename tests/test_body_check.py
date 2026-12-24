"""The guided body tracking measurement, done by a scripted operator in front of a good and a poor headset."""
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import body_analysis
import body_check
from body_analysis import BY_HAND, FAIL, INFO, NOT_MEASURED, PASS, evaluate
from body_check import EXERCISES, BodyCheck
from test_webxr_packet import LEVEL, frame, hand
from webxr_check import TOUCH_RAY_PITCH_DEG, TOUCH_RAY_YAW_DEG
from webxr_packet import BODY_JOINTS, GRIP, PRIMARY, SECONDARY, STICK_CLICK, TRIGGER

RATE = 30
UPPER_ARM, FOREARM = 0.30, 0.27
TORSO_AXES = Rotation.from_euler("xyz", [90, -90, 10], degrees=True)  # any: only changes may count
QUEST = "Mozilla/5.0 (X11; Linux x86_64; Quest 3) AppleWebKit/537.36 (KHTML, like Gecko) OculusBrowser/158.0.0.1 Chrome/150.0.0.0 VR"


def bent_elbow(shoulder, wrist, raised, side):
    """Elbow position for a given hand, the arm plane turned from hanging down (0) to sideways (1)."""
    along = wrist - shoulder
    length = np.linalg.norm(along)
    axis = along / length
    foot = (UPPER_ARM**2 - FOREARM**2 + length**2) / (2 * length)
    out = np.array([raised * (1 if side == "right" else -1), raised - 1.0, 0.3])
    out -= axis * (out @ axis)
    return shoulder + axis * foot + out / np.linalg.norm(out) * np.sqrt(max(UPPER_ARM**2 - foot**2, 0))


class Operator:
    """What a person does, and what the headset makes of it. An "estimated" body is guessed from
    head and hands: the chest nods with the head and the elbows hang down all the time."""

    def __init__(self, yaw=0.0, estimated=False, seed=1):
        self.turn = Rotation.from_euler("y", yaw, degrees=True)
        self.estimated = estimated
        self.random = np.random.default_rng(seed)
        self.lean = self.nod = 0.0
        self.raised = {"right": 0.0, "left": 0.0}
        self.hands = {}
        self.rest()

    def rest(self):
        self.lean = self.nod = 0.0
        self.raised = {"right": 0.0, "left": 0.0}
        self.reach(0.0, -0.5)

    def reach(self, ahead, up):
        """Hands relative to the shoulders."""
        self.hands = {side: np.array([0.0, up, -ahead]) for side in ("right", "left")}

    def frame(self, now, pressed=(), body=True, **changes):
        trunk = Rotation.from_euler("x", -self.lean, degrees=True)
        head = Rotation.from_euler("x", -self.lean - self.nod, degrees=True)
        hips = np.array([0.0, 1.0, 0.0])
        neck = hips + trunk.apply([0, 0.5, 0])
        seen_trunk = Rotation.from_euler("x", -0.4 * (self.lean + self.nod), degrees=True) if self.estimated else trunk
        joints = {"hips": hips, "spine-upper": hips + seen_trunk.apply([0, 0.35, 0]), "neck": neck}
        hands = {}
        for side, x in (("right", 0.18), ("left", -0.18)):
            shoulder = hips + trunk.apply([x, 0.45, 0])
            grip = shoulder + self.hands[side]
            wrist = shoulder + (grip - shoulder) * min(1.0, (UPPER_ARM + FOREARM - 1e-3) / np.linalg.norm(grip - shoulder))
            elbow = bent_elbow(shoulder, wrist, 0.0 if self.estimated else self.raised[side], side)
            joints.update({f"{side}-arm-upper": shoulder, f"{side}-arm-lower": elbow, f"{side}-hand-wrist": wrist})
            yaw = TOUCH_RAY_YAW_DEG * (1 if side == "left" else -1)
            ray = LEVEL * Rotation.from_euler("xyz", [TOUCH_RAY_PITCH_DEG, yaw, 0], degrees=True)
            hands[side] = {**hand(self.pose(grip, LEVEL), pressed=pressed if side == "right" else ()),
                           "ray": self.pose(grip, ray)}
        noise = self.random.normal(0, 0.0005, (len(BODY_JOINTS), 3))
        rows = {name: self.pose(joints[name] + noise[i], (seen_trunk if i < 3 else Rotation.identity()) * TORSO_AXES)
                for i, name in enumerate(BODY_JOINTS)}
        message = frame(now, self.pose(hips + trunk.apply([0, 0.7, 0]), head), **hands)
        return {**message, "session": "immersive-ar", "body": rows if body else None, **changes}

    def pose(self, position, rotation):
        return [round(float(v), 4) for v in (*self.turn.apply(position), *(self.turn * rotation).as_quat())]


class Measurement:
    """Runs BodyCheck like the bridge does and keeps the log."""

    def __init__(self, operator, **options):
        self.lines, self.log = [], []
        self.check = BodyCheck(print_line=self.lines.append, **options)
        self.log.append(json.dumps(self.check.describe(QUEST)))
        self.operator, self.now = operator, 0.0
        self.body = lambda now: True

    def show(self, seconds, **options):
        for _ in range(round(seconds * RATE)):
            self.now += 1 / RATE
            message = self.operator.frame(self.now, body=self.body(self.now), **options)
            self.check.add(message, self.now, 0.01)
            label = self.check.label
            self.log.append(json.dumps({"received": self.now, **message, **({"check": label} if label else {})}))

    def interrupt(self):
        self.log.append(json.dumps(self.check.event("headset menu or taken off")))

    def press(self, *buttons):
        self.show(0.2, pressed=buttons or (PRIMARY,))

    @property
    def test(self):
        return EXERCISES[int(self.check.message.split("/")[0]) - 1].test

    def inputs(self):
        for buttons in ((TRIGGER, GRIP, STICK_CLICK), (PRIMARY, SECONDARY)):
            self.show(0.2, **{"hands": {side: hand(self.operator.frame(self.now)["hands"][side]["grip"], pressed=buttons)
                                        | {"ray": self.operator.frame(self.now)["hands"][side]["ray"]}
                                        for side in ("right", "left")}})
        self.show(0.1, hands={side: hand(stick=(0, -1.0)) for side in ("right", "left")})
        self.show(0.2)

    def move(self, change, seconds=0.8):
        """`change(share)` with a share that runs from 0 to 1."""
        for step in range(20):
            change((step + 1) / 20)
            self.show(seconds / 20)

    def repeat(self, change, held=1.6):
        self.operator.rest()
        if self.test in ("nod", "arms") or self.test.startswith("elbow"):
            self.operator.reach(0.25, -0.35)
        self.show(1.0)
        self.press()
        self.show(1.6)
        self.move(change)
        self.show(0.6)
        self.press()
        self.show(held)

    def timed(self, seconds):
        self.operator.reach(0.3, -0.2)
        self.show(1.0)
        self.press()
        self.show(seconds + 0.6)

    def motion(self, test):
        operator = self.operator
        return {
            "nod": lambda share: setattr(operator, "nod", 30 * share),
            "arms": lambda share: operator.reach(0.25 + 0.2 * share, -0.35 + 0.2 * share),
            "lean_head_down": lambda share: setattr(operator, "lean", 30 * share),
            "lean_gaze_ahead": lambda share: (setattr(operator, "lean", 30 * share), setattr(operator, "nod", -30 * share)),
            "reach": lambda share: operator.reach(0.62 * share, -0.5 * (1 - share)),
            "elbow_right": lambda share: operator.raised.update(right=share),
            "elbow_left": lambda share: operator.raised.update(left=share),
        }[test]

    def complete(self):
        self.timed(body_check.CALIBRATION_S)
        self.inputs()
        self.timed(body_analysis.DROPOUT_S)
        self.timed(body_analysis.STILL_S)
        for exercise in EXERCISES[4:]:
            assert self.test == exercise.test, self.lines
            for _ in range(3):
                self.repeat(self.motion(exercise.test))
        assert self.check.label is None and "Table on the PC" in self.check.message
        return self

    def results(self, **references):
        runs, _ = body_check.load_log(self.log)
        return evaluate(runs[max(runs)], references)


def verdicts(results):
    return {(r.group, r.check): r.verdict for r in results}


@pytest.fixture(scope="module")
def good():
    return Measurement(Operator(yaw=130), high_fidelity_flag="on", log="x.jsonl").complete()


@pytest.fixture(scope="module")
def estimated():
    return Measurement(Operator(estimated=True)).complete()


def test_a_good_body_passes_everything_that_needs_no_phone(good):
    results = good.results()
    assert {r.verdict for r in results} == {PASS, BY_HAND, INFO}, results
    assert [r.verdict for r in results].count(BY_HAND) == 4
    text = "\n".join(good.lines)
    assert "browser: OculusBrowser 158.0.0.1 | session: immersive-ar | high-fidelity flag: on" in text
    assert "lean_head_down 2 of 3: read the phone now (end)" in text and "body_check.py x.jsonl --run 1" in text


@pytest.mark.parametrize("real, verdict", [([30], PASS), ([31, 30, 29], PASS), ([40], FAIL), ([-30], FAIL)])
def test_lean_is_compared_with_the_phone(good, real, verdict):
    results = verdicts(good.results(lean_head_down=real, lean_gaze_ahead=real))
    assert results["chest", "lean, looking down"] == results["chest", "lean, looking ahead"] == verdict


def test_an_estimated_body_fails_where_it_must(estimated):
    results = estimated.results(lean_head_down=[30], lean_gaze_ahead=[30], elbow_right=[35], elbow_left=[35])
    failed = {check for check, verdict in verdicts(results).items() if verdict == FAIL}
    assert failed == {("chest", "tilt when nodding"), ("chest", "lean, looking down"), ("chest", "lean, looking ahead"),
                      ("elbow", "right upper arm raised"), ("elbow", "left upper arm raised")}


def test_a_raised_elbow_is_seen(good):
    raised = {r.check: r.value for r in good.results() if r.group == "elbow"}
    degrees = [float(v) for v in raised["right upper arm raised"].removesuffix(" deg").split(",")]
    assert min(degrees) > 25
    assert verdicts(good.results(elbow_right=degrees))["elbow", "right upper arm raised"] == PASS
    assert verdicts(good.results(elbow_right=[-d for d in degrees]))["elbow", "right upper arm raised"] == FAIL


def test_the_log_gives_the_same_table_as_the_live_measurement(good, tmp_path, capsys):
    log = tmp_path / "log.jsonl"
    log.write_text("\n".join(good.log) + '\n{"cut off')
    body_check.main([str(log)])
    table = capsys.readouterr().out.split("\n", 1)[1].strip()
    assert table in "\n".join(good.lines)
    body_check.main([str(log), "--reference", "lean_head_down=30"])
    assert "(phone 30, 30, 30)" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="No measurement 7"):
        body_check.main([str(log), "--run", "7"])


@pytest.mark.parametrize("arguments", ["nod=30", "lean_head_down", "lean_head_down=0", "lean_head_down=1,2", "elbow_left=x"])
def test_wrong_references_are_refused(arguments):
    with pytest.raises(SystemExit):
        body_check.main(["log", "--reference", arguments])


def samples_of(measurement, test, change):
    """Samples of one exercise with changed bodies: change(body rows, seconds since its start)."""
    runs, _ = body_check.load_log(measurement.log)
    chosen = [s for s in runs[1] if s.label["test"] == test]
    for sample in chosen:
        sample.body = change(sample.body.copy(), sample.time - chosen[0].time)
    return chosen


@pytest.mark.parametrize("gap, share, longest", [(0.0, PASS, PASS), (0.1, PASS, PASS), (0.3, PASS, FAIL), (2.0, FAIL, FAIL)])
def test_dropouts(good, gap, share, longest):
    samples = samples_of(good, "dropouts", lambda body, t: None if 20 <= t < 20 + gap else body)
    results = verdicts(evaluate(samples))
    assert (results["dropouts", "frames with a body"], results["dropouts", "longest gap"]) == (share, longest)


@pytest.mark.parametrize("frozen, share, longest", [(0.1, PASS, PASS), (0.4, PASS, FAIL), (5.0, FAIL, FAIL)])
def test_a_frozen_body_is_a_dropout(good, frozen, share, longest):
    held = []

    def freeze(body, t):
        if not 20 <= t < 20 + frozen:
            return body
        held.append(body)
        return held[0].copy()

    results = verdicts(evaluate(samples_of(good, "dropouts", freeze)))
    assert (results["dropouts", "frames with a body"], results["dropouts", "longest gap"]) == (share, longest)


def test_a_body_slower_than_the_page_is_not_frozen(good):
    held = {}
    samples = samples_of(good, "dropouts", lambda body, t: held.setdefault(int(t * 10), body).copy())
    del samples[1000:1100]  # also when the network fails right after a repeated body
    results = verdicts(evaluate(samples))
    assert results["dropouts", "frames with a body"] == results["dropouts", "longest gap"] == PASS


def test_a_frozen_body_passes_no_exercise(good):
    runs, _ = body_check.load_log(good.log)
    for sample in runs[1]:
        sample.body = runs[1][0].body
    results = evaluate(runs[1], {test: [30] for test in body_analysis.REFERENCE_TESTS})
    assert {r.verdict for r in results if r.group in ("dropouts", "chest", "shoulder", "elbow")} == {FAIL, INFO}


def test_a_network_gap_is_not_a_tracking_gap(good):
    samples = samples_of(good, "dropouts", lambda body, t: body)
    del samples[1000:1100]
    assert verdicts(evaluate(samples))["dropouts", "longest gap"] == PASS


def test_jitter_ignores_slow_sway(good):
    chest = BODY_JOINTS.index("spine-upper")

    def moved(amplitude, frequency):
        def change(body, t):
            body[chest, 0] += amplitude * np.sin(2 * np.pi * frequency * t)
            return body

        return verdicts(evaluate(samples_of(good, "still", change)))["chest", "jitter"]

    assert moved(0.03, 0.05) == PASS and moved(0.01, 3.0) == FAIL


def test_changing_bone_lengths_fail(good):
    elbow = BODY_JOINTS.index("left-arm-lower")

    def rescaled(body, t):
        body[elbow, 1] += 0.06 * (t > 30)
        return body

    row = next(r for r in evaluate(samples_of(good, "dropouts", rescaled)) if r.group == "bones")
    assert row.verdict == FAIL and "left" in row.value


def test_a_moving_shoulder_and_an_uneven_reach_fail(good):
    shoulder = BODY_JOINTS.index("right-arm-upper")

    def drift(body, t):
        body[shoulder, 1] += 0.012 * t
        return body

    assert verdicts(evaluate(samples_of(good, "arms", drift)))["shoulder", "right shift when reaching"] == PASS
    fast = samples_of(good, "arms", lambda body, t: drift(body, 3 * t))
    results = verdicts(evaluate(fast))
    assert results["shoulder", "right shift when reaching"] == FAIL and results["shoulder", "left shift when reaching"] == PASS
    grown = samples_of(good, "reach", lambda body, t: body + 0.0)
    for sample in grown:
        sample.body[shoulder, 2] += 0.03 * sample.label["repeat"] * (1 if sample.body[shoulder, 2] > 0 else -1)
    assert verdicts(evaluate(grown))["shoulder", "right straight arm"] == FAIL


def test_a_missing_body_is_a_failure_not_a_repetition(good):
    results = evaluate(samples_of(good, "nod", lambda body, t: None))
    assert verdicts(results)["chest", "tilt when nodding"] == FAIL
    assert verdicts(results)["elbow", "left upper arm raised"] == NOT_MEASURED


def at(test, monkeypatch, **options):
    """A measurement that begins with this exercise."""
    monkeypatch.setattr(body_check, "EXERCISES", tuple(e for e in EXERCISES if e.test == test))
    measurement = Measurement(Operator(), **options)
    monkeypatch.setattr(Measurement, "test", test)
    return measurement


def test_frames_around_a_press_do_not_count(monkeypatch):
    measurement = at("nod", monkeypatch)
    shaking = {"since": None}
    original = measurement.press

    def press():
        # A press jerks the seen chest for its duration.
        shaking["since"] = measurement.now
        original()
        shaking["since"] = None

    monkeypatch.setattr(measurement, "press", press)
    frame_of = measurement.operator.frame

    def frame_with_jerk(*arguments, **options):
        message = frame_of(*arguments, **options)
        if shaking["since"] is not None:
            message["body"]["spine-upper"][3:] = Rotation.from_euler("x", 60, degrees=True).as_quat().tolist()
        return message

    monkeypatch.setattr(measurement.operator, "frame", frame_with_jerk)
    for _ in range(3):
        measurement.repeat(measurement.motion("nod"))
    assert verdicts(measurement.results())["chest", "tilt when nodding"] == PASS


def test_a_repeat_that_was_not_done_as_told_is_repeated(monkeypatch):
    measurement = at("elbow_right", monkeypatch)
    raise_elbow = measurement.motion("elbow_right")
    measurement.repeat(lambda share: (raise_elbow(share), measurement.operator.reach(0.25 + 0.06 * share, -0.35)))
    assert "1/3: again, the hand moved 6 cm" in measurement.check.message
    measurement.repeat(lambda share: None)
    for _ in range(2):
        measurement.repeat(raise_elbow)
    row = next(r for r in measurement.results() if r.check == "right upper arm raised")
    assert row.verdict == BY_HAND and row.value.startswith("0, "), "an elbow that stays must not be hidden"


def test_an_interruption_repeats_the_exercise(monkeypatch):
    measurement = at("still", monkeypatch)
    measurement.show(0.5)
    measurement.press()
    measurement.show(4)
    measurement.interrupt()
    assert measurement.check.label is None and "again, interrupted" in measurement.check.message
    measurement.timed(body_analysis.STILL_S)
    assert verdicts(measurement.results())["chest", "jitter"] == PASS
    measurement.show(0.5)
    measurement.press()
    assert "Lean your back" in measurement.check.message
    measurement.timed(body_analysis.STILL_S)
    assert measurement.log and max(body_check.load_log(measurement.log)[0]) == 2


def test_an_attempt_interrupted_late_does_not_count(monkeypatch):
    measurement = at("lean_head_down", monkeypatch)

    def lean(degrees):
        return lambda share: setattr(measurement.operator, "lean", degrees * share)

    measurement.repeat(lean(30))
    measurement.repeat(lean(20), held=1.1)  # long enough to be judged, but not the whole time
    assert measurement.check.label["phase"] == "end"
    measurement.interrupt()
    assert "2/3: again, interrupted" in measurement.check.message
    measurement.repeat(lean(30))
    measurement.repeat(lean(30))
    row = next(r for r in measurement.results() if r.check == "lean, looking down")
    assert row.value == "30, 30, 30 deg"
    assert any("30, 30, 30 deg" in line for line in measurement.lines), "the live table has to agree with the log"


def test_nothing_starts_without_a_body(monkeypatch):
    measurement = at("calibration", monkeypatch)
    measurement.body = lambda now: False
    measurement.show(0.5)
    measurement.press()
    assert "no body tracking yet" in measurement.check.message and measurement.check.label is None


def test_missing_buttons_are_named(monkeypatch):
    measurement = at("controllers", monkeypatch)
    measurement.show(0.3, pressed=(PRIMARY, SECONDARY, GRIP, TRIGGER))
    assert "Missing: left A/X" in measurement.check.message
    measurement.show(body_check.INPUTS_TIMEOUT_S)
    row = measurement.results()[0]
    assert row.verdict == FAIL and "right stick click" in row.value and "right A/X" not in row.value


def test_malformed_frames_are_ignored():
    check = BodyCheck(print_line=lambda line: None)
    for junk in ({"hands": {"right": {}}, "time": 1}, {"hands": {}, "time": None}, {"hands": {"left": None}}):
        check.add(junk, 0.0, 0.0)


def test_instructions_fit_on_the_panel():
    for exercise in EXERCISES:
        assert len(exercise.title) <= 20 and len(exercise.start) <= 90 and len(exercise.end) <= 90

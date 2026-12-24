"""Guides the operator through the body tracking measurement of `webxr_bridge.py --check --body`.

The table is printed at the end. Print it again from the log, with what the phone's inclinometer
showed (its change from start to end, one value per repeat):
    python body_check.py LOG --reference lean_head_down=31,30,29 --reference elbow_right=42
"""
import argparse
import json
import sys
import time
from dataclasses import dataclass

from body_analysis import (ALL_INPUTS, DROPOUT_S, PRESS_MARGIN_S, REFERENCE_TESTS, REPEATS, STILL_S, browser_version,
                           evaluate, format_report, make_repeat, read_sample, repeat_problem, summary)

HOLD_S = 1.5  # PRESS_MARGIN_S of it does not count
CALIBRATION_S = 10.0  # the headset estimates the wearer's height in this time
INPUTS_TIMEOUT_S = 60.0
MAX_ATTEMPTS = 6


@dataclass(frozen=True)
class Exercise:
    """With `end`: two poses, repeated. Without: `seconds` of the same."""

    test: str
    title: str
    start: str
    end: str = ""
    seconds: float = 0.0


INPUTS = Exercise("controllers", "Controllers", "Press every button and push both sticks. Missing: ")
# The headset shows two lines of about 50 characters each.
EXERCISES = (
    Exercise("calibration", "Upright", "Stand upright 1 m from desks and walls, arms down. A: begin", seconds=CALIBRATION_S),
    INPUTS,
    Exercise("dropouts", "Operating", "Hold both arms in front of you. A: begin, then keep moving the hands", seconds=DROPOUT_S),
    Exercise("still", "Standing still", "Lean your back against a wall. A: begin, then do not move", seconds=STILL_S),
    Exercise("nod", "Nodding", "Away from the wall, look straight ahead. A: next",
             "Tilt only the head down, about 30 deg. The trunk stays. A: next"),
    Exercise("arms", "Reaching", "Hands in front of the chest. A: next",
             "Reach forward, arms not quite straight. The trunk stays. A: next"),
    Exercise("lean_head_down", "Lean, look down", "Phone on the chest. Stand upright, look ahead. A: next",
             "Lean forward about 30 deg and look down with it. A: next"),
    Exercise("lean_gaze_ahead", "Lean, look ahead", "Phone on the chest. Stand upright, look ahead. A: next",
             "Lean forward about 30 deg but keep looking ahead. A: next"),
    Exercise("reach", "Straight arms", "Let both arms hang down. A: next",
             "Stretch both arms straight out in front of you. A: next"),
    Exercise("elbow_right", "Right elbow", "Phone on the right upper arm. Hands at the navel, 30 cm ahead. A: next",
             "Raise the right elbow to the side. The hand stays. A: next"),
    Exercise("elbow_left", "Left elbow", "Phone on the left upper arm. Hands at the navel, 30 cm ahead. A: next",
             "Raise the left elbow to the side. The hand stays. A: next"),
)


class BodyCheck:
    """Same interface as webxr_check.HeadsetCheck. Time is that of the frames."""

    def __init__(self, high_fidelity_flag=None, log=None, print_line=print):
        self._print, self._log = print_line, log
        self._flag = high_fidelity_flag or "unknown"
        self._user_agent, self._session = "", "unknown"
        self._summary = ""
        self._run = 0
        self._begin_run()

    # Interface of the bridge ------------------------------------------------------

    @property
    def label(self):
        """Of the last frame; None between the exercises."""
        if self._phase in ("ready", "finished"):
            return None
        return {"run": self._run, "test": self._exercise.test, "repeat": self._attempt, "phase": self._phase}

    def describe(self, user_agent):
        """What a log needs besides the frames."""
        self._user_agent = user_agent
        return {"type": "measurement", "user_agent": user_agent, "high_fidelity_flag": self._flag,
                "date": time.strftime("%Y-%m-%d %H:%M:%S")}

    def event(self, reason):
        """Returns what a log needs to leave out the attempt that this ended, or None."""
        self._print(f"input paused: {reason}")
        self._was_marked = True  # a button held since before the pause is not a press
        aborted = self.label
        if aborted is None:
            return None
        # Its pose may have been held long enough to look like a valid repeat.
        self._samples = without_attempt(self._samples, aborted)
        self._again("interrupted")
        return {"type": "aborted", "check": aborted}

    def add(self, frame, now, age):
        try:
            sample = read_sample(frame)
        except (ValueError, TypeError, KeyError, IndexError):
            return
        self._session = frame.get("session", "unknown")
        marked, self._was_marked = sample.marked and not self._was_marked, sample.marked
        self._advance(sample, marked)
        sample.label = self.label
        if sample.label:
            self._samples.append(sample)

    @property
    def message(self):
        """The first line says where in the measurement the operator is."""
        if self._phase == "finished":
            return f"{self._summary}\nTable on the PC. A: measure again"
        exercise = self._exercise
        title = f"{self._position + 1}/{len(EXERCISES)} {exercise.title}"
        if exercise.end:
            title += f", {self._done + 1}/{REPEATS}"
        if self._notice:
            title += f": {self._notice}"
        return f"{title}\n{self._instruction()}"

    # Course of the measurement ----------------------------------------------------

    @property
    def _exercise(self):
        return EXERCISES[self._position]

    def _instruction(self):
        exercise, elapsed = self._exercise, self._now - self._since
        if exercise is INPUTS:
            missing = sorted(" ".join(name) for name in ALL_INPUTS - self._inputs)
            return exercise.start + ", ".join(missing[:3]) + (" …" if len(missing) > 3 else "")
        if self._phase == "ready":
            return exercise.start
        if self._phase == "move":
            return exercise.end
        if self._phase == "run":
            return f"Go on for {max(0, exercise.seconds + PRESS_MARGIN_S - elapsed):.0f} s"
        return "Hold still"

    def _begin_run(self):
        self._run += 1
        self._samples = []
        self._position, self._now = 0, 0.0
        self._was_marked = True
        self._begin_exercise()

    def _begin_exercise(self):
        self._done, self._attempt, self._notice = 0, 1, ""
        self._inputs = set()
        self._enter("run" if self._exercise is INPUTS else "ready")

    def _enter(self, phase):
        self._phase, self._since = phase, self._now
        if phase in ("start", "end") and self._exercise.test in REFERENCE_TESTS:
            self._print(f"{self._exercise.test} {self._done + 1} of {REPEATS}: read the phone now ({phase})")

    def _again(self, reason):
        self._attempt += 1
        self._notice = f"again, {reason}"
        self._print(f"{self._exercise.test}: {self._notice}")
        self._inputs = set()
        self._enter("run" if self._exercise is INPUTS else "ready")

    def _advance(self, sample, marked):
        self._now = sample.time
        exercise, elapsed = self._exercise, sample.time - self._since
        if self._phase == "finished":
            if marked:
                self._begin_run()
        elif self._phase == "ready":
            # Only at the start: later a body that is lost all the time has to be recorded as such.
            if marked and exercise.test == "calibration" and sample.body is None:
                self._notice = "no body tracking yet"
            elif marked:
                self._notice = ""
                self._enter("start" if exercise.end else "run")
        elif exercise is INPUTS:
            self._inputs |= sample.inputs
            if self._inputs == ALL_INPUTS and not sample.inputs or elapsed >= INPUTS_TIMEOUT_S:
                self._next_exercise()
        elif self._phase == "run":
            if elapsed >= exercise.seconds + PRESS_MARGIN_S:
                self._next_exercise()
        elif self._phase == "start":
            if elapsed >= HOLD_S:
                self._enter("move")
        elif self._phase == "move":
            if marked:
                self._enter("end")
        elif elapsed >= HOLD_S:
            self._finish_repeat()

    def _finish_repeat(self):
        test = self._exercise.test
        attempt = [s for s in self._samples if s.label["test"] == test and s.label["repeat"] == self._attempt]
        problem = repeat_problem(test, make_repeat(attempt))
        if problem and self._attempt < MAX_ATTEMPTS:
            self._again(problem)
            return
        self._done += not problem
        if self._done == REPEATS or self._attempt >= MAX_ATTEMPTS:
            self._next_exercise()
        else:
            self._attempt += 1
            self._notice = ""
            self._enter("ready")

    def _next_exercise(self):
        if self._position + 1 < len(EXERCISES):
            self._position += 1
            self._begin_exercise()
            return
        results = evaluate(self._samples)
        self._summary = summary(results)
        self._enter("finished")
        self._print(f"\nMeasurement {self._run}\n" + format_report(results, conditions(
            {"user_agent": self._user_agent, "high_fidelity_flag": self._flag}, self._session)) + "\n")
        if self._log:
            self._print("After stopping this program, add the changes that the phone showed:\n"
                        f"  venv/bin/python python/body_check.py {self._log} --run {self._run}"
                        + "".join(f" --reference {test}=DEG,DEG,DEG" for test in REFERENCE_TESTS) + "\n")


# A recorded measurement -------------------------------------------------------------------


def conditions(header, session):
    return {"browser": browser_version(header.get("user_agent", "")), "session": session,
            "high-fidelity flag": header.get("high_fidelity_flag", "unknown")}


def without_attempt(samples, label):
    """The samples of one run without the attempt that this label belongs to."""
    return [s for s in samples if (s.label["test"], s.label["repeat"]) != (label["test"], label["repeat"])]


def load_log(lines):
    """({run: samples}, {run: conditions})"""
    header, runs, run_conditions = {}, {}, {}
    for line in lines:
        try:
            record = json.loads(line)
        except ValueError:  # the last line of a program that was killed
            continue
        if record.get("type") == "measurement":
            header = record
        elif record.get("type") == "aborted":
            run = record["check"]["run"]
            runs[run] = without_attempt(runs.get(run, []), record["check"])
        elif record.get("check"):
            run = record["check"]["run"]
            runs.setdefault(run, []).append(read_sample(record))
            run_conditions[run] = conditions(header, record.get("session", "unknown"))
    return runs, run_conditions


def parse_reference(text):
    test, _, values = text.partition("=")
    if test not in REFERENCE_TESTS:
        raise argparse.ArgumentTypeError(f"choose from {', '.join(REFERENCE_TESTS)}")
    try:
        degrees = [float(value) for value in values.split(",")]
    except ValueError:
        degrees = []
    if len(degrees) not in (1, REPEATS) or not all(0 < abs(value) < 180 for value in degrees):
        raise argparse.ArgumentTypeError(f"give the change in degrees, once or for each of the {REPEATS} repeats")
    return test, degrees


def main(arguments=None):
    parser = argparse.ArgumentParser(description="Print the table of a recorded body tracking measurement")
    parser.add_argument("log", help="file written by webxr_bridge.py --check --body")
    parser.add_argument("--run", type=int, help="which measurement in the file (default: the last)")
    parser.add_argument("--reference", type=parse_reference, action="append", default=[], metavar="TEST=DEG[,DEG,DEG]",
                        help=f"change shown by the inclinometer; TEST is one of {', '.join(REFERENCE_TESTS)}")
    args = parser.parse_args(arguments)
    try:
        with open(args.log) as file:
            runs, run_conditions = load_log(file)
    except OSError as error:
        sys.exit(str(error))
    run = args.run if args.run is not None else max(runs, default=None)
    if run not in runs:
        sys.exit(f"No measurement {'' if run is None else run} in {args.log}".replace("  ", " "))
    print(f"Measurement {run} of {max(runs)}")
    print(format_report(evaluate(runs[run], dict(args.reference)), run_conditions[run]))


if __name__ == "__main__":
    main()

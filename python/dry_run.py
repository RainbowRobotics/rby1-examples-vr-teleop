"""A robot that can be read but not commanded, for `main.py --dry_run`.

Proxy pattern: main.py keeps one code path, and only the calls listed here exist, so a
new motion call added to main.py fails in a dry run instead of reaching the robot.
"""
import logging
import time
import types

import rby1_sdk as rby

READ_ONLY_CALLS = {"connect", "model", "get_robot_info", "get_dynamics", "start_state_update", "stop_state_update",
                   "get_control_manager_state"}
LOG_PERIOD_S = 1.0


class DryRunRobot:
    def __init__(self, robot):
        self._robot = robot
        self.describe_targets = lambda: None

    def __getattr__(self, name):
        if name not in READ_ONLY_CALLS:
            raise AttributeError(f"{name} is not available in a dry run")
        return getattr(self._robot, name)

    def is_power_on(self, pattern):
        return True

    def is_servo_on(self, pattern):
        return True

    def reset_fault_control_manager(self):
        return True

    def enable_control_manager(self, unlimited_mode_enabled=False):
        return True

    def wait_for_control_ready(self, timeout_ms):
        return True

    def cancel_control(self):
        return True

    def power_off(self, device):
        logging.info(f"[dry run] power off {device}")
        return True

    def send_command(self, builder):
        logging.info("[dry run] ready pose")
        finished = types.SimpleNamespace(finish_code=rby.RobotCommandFeedback.FinishCode.Ok)
        return types.SimpleNamespace(wait_for=lambda timeout_ms: True, cancel=lambda: None, get=lambda: finished)

    def create_command_stream(self):
        return DryRunStream(self.describe_targets)


class DryRunStream:
    def __init__(self, describe_targets):
        self._describe_targets = describe_targets
        self._next_log = 0.0

    def send_command(self, builder, timeout_ms=1000):
        if time.monotonic() >= self._next_log:
            self._next_log = time.monotonic() + LOG_PERIOD_S
            logging.info(f"[dry run] {self._describe_targets() or 'streaming targets, nothing is sent to the robot'}")
        return rby.RobotCommandFeedback()

    def cancel(self):
        logging.info("[dry run] stream cancelled")

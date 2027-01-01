import argparse
import logging
import subprocess
import sys
import zmq
import time
import threading
from pathlib import Path
import rby1_sdk as rby
from typing import Callable, Union
import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp
from control_mode import ControlLoss, ControlMode, RobotState, StartCancelled
from dry_run import DryRunRobot
from grip_control import GripControl
# The tests reach these through this module, so that they also run against older versions of it.
from grip_control import T_conv, pose_to_se3, torso_target_in_all_directions  # noqa: F401
from gripper import Gripper
from loop_watch import LoopWatch
from settings import Settings
from vr_control_state import VRControlState
from vr_input import OperatorInput, VRInput
import pickle

# A new command stream is there within 0.12 s of the end of the old one.
STREAM_TIMEOUT_S = 2.0
STATE_TIMEOUT_S = 1.0  # the state comes 100 times per second
START_EXPIRES_AFTER_S = 0.5  # a robot that begins later than this after right A is a surprise
# When the SDK (0.10.2) has waited this long for the answer to a command, it hangs for good. So this has to be longer
# than any wait: the operating system gives up a dead connection after about 15 minutes, which ends the wait too.
ANSWER_TIMEOUT_MS = 3_600_000
ROBOT_IS_OFF = "The robot was powered off or stopped by a fault. Start this program again."

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)-8s - %(message)s"
)

class SystemContext:
    robot: Union[rby.Robot_A, rby.Robot_M, DryRunRobot, None] = None
    robot_model: Union[rby.Model_A, rby.Model_M] = None
    vr_state: VRControlState = VRControlState()
    robot_state: Union[RobotState, None] = None


def open_zmq_pub_socket(bind_address: str) -> zmq.Socket:
    context = zmq.Context()
    socket = context.socket(zmq.PUB)
    socket.bind(bind_address)
    logging.info(f"ZMQ PUB server opened at {bind_address}")
    return socket


def robot_state_callback(robot_state: rby.RobotState_A):
    SystemContext.vr_state.joint_positions = robot_state.position
    SystemContext.vr_state.center_of_mass = robot_state.center_of_mass
    SystemContext.robot_state = RobotState(robot_state.position, robot_state.odometry, time.monotonic())


def measured_state() -> RobotState:
    return SystemContext.robot_state


class StateStreamKeeper:
    """Opens the stream with the robot's state again. The SDK does not tell when it has ended, so its silence has to."""

    def __init__(self, robot, rate_hz: float):
        self._robot, self._rate_hz = robot, rate_hz
        self._opened_at = time.monotonic()

    def check(self) -> None:
        now, state = time.monotonic(), measured_state()
        if now - max(self._opened_at, state.received_at if state else self._opened_at) < STATE_TIMEOUT_S:
            return
        logging.warning("No data from the robot. Opening the stream with its state again.")
        self._robot.stop_state_update()  # the SDK ignores a second start
        self._robot.start_state_update(robot_state_callback, self._rate_hz)
        self._opened_at = now


def used_servos(no_head: bool) -> str:
    return "^(?!head_).*" if no_head else ".*"


def connect_rby1(address: str, model: str = "a", no_head: bool = False, dry_run: bool = False,
                 standard_mode: bool = False, state_rate_hz: float = 1 / Settings.dt,
                 check_robot: Callable = lambda robot: None):
    logging.info(f"Attempting to connect to RB-Y1... (Address: {address}, Model: {model})")
    robot = rby.create_robot(address, model)
    if dry_run:
        robot = DryRunRobot(robot)

    connected = robot.connect()
    if not connected:
        logging.critical("Failed to connect to RB-Y1. Exiting program.")
        exit(1)
    logging.info("Successfully connected to RB-Y1.")
    check_robot(robot)

    servo_pattern = used_servos(no_head)
    if not robot.is_power_on(".*"):
        logging.warning("Robot power is off. Turning it on...")
        if not robot.power_on(".*"):
            logging.critical("Failed to power on. Exiting program.")
            exit(1)
        logging.info("Power turned on successfully.")
    else:
        logging.info("Power is already on.")

    if not robot.is_servo_on(servo_pattern):
        logging.warning("Servo is off. Turning it on...")
        if not robot.servo_on(servo_pattern):
            logging.critical("Failed to turn on the servo. Exiting program.")
            exit(1)
        logging.info("Servo turned on successfully.")
    else:
        logging.info("Servo is already on.")

    cm_state = robot.get_control_manager_state().state
    if cm_state in [
        rby.ControlManagerState.State.MajorFault,
        rby.ControlManagerState.State.MinorFault,
    ]:
        logging.warning(f"Control Manager is in Fault state: {cm_state.name}. Attempting reset...")
        if not robot.reset_fault_control_manager():
            logging.critical("Failed to reset Control Manager. Exiting program.")
            exit(1)
        logging.info("Control Manager reset successfully.")
    if not robot.enable_control_manager(unlimited_mode_enabled=not standard_mode):
        logging.critical("Failed to enable Control Manager. Exiting program.")
        exit(1)
    logging.info(f"Control Manager successfully enabled. (Unlimited Mode: {'disabled' if standard_mode else 'enabled'})")

    SystemContext.robot, SystemContext.robot_model = robot, robot.model()
    robot.start_state_update(robot_state_callback, state_rate_hz)

    return robot


def start_webxr_bridge(args: argparse.Namespace) -> subprocess.Popen:
    """Serves the WebXR page from its own process.

    Some SDK calls hold the Python interpreter lock while they wait for the robot; in this
    process they would freeze the web server, and with it the operator's stop button.
    """
    command = [sys.executable, str(Path(__file__).with_name("webxr_bridge.py")), "--exit_with_parent",
               "--port", str(args.webxr_port), "--handshake_port", str(Settings.vr_control_meta_quest_port)]
    if args.no_pin:
        command.append("--no_pin")
    if args.keep_pin:
        command.append("--keep_pin")
    if args.body_tracking:
        command.append("--body")
    # The bridge stops when this pipe closes, however this program ends.
    return subprocess.Popen(command, stdin=subprocess.PIPE)


class RobotIsBusy(Exception):
    """The robot takes no command."""


def move_to_ready_pose(robot: Union[rby.Robot_A, rby.Robot_M], vr_input: VRInput, no_head: bool,
                       cartesian_position: bool = False) -> bool:
    """Returns False when the operator stopped the motion or the headset link was lost. Raises RobotIsBusy."""
    if robot.get_control_manager_state().control_state != rby.ControlManagerState.ControlState.Idle:
        robot.cancel_control()
    # Short waits: a single long one would block the thread that receives the stop button.
    for _ in range(20):
        if vr_input.must_stop():
            return False
        if robot.wait_for_control_ready(50):
            break
    else:
        raise RobotIsBusy

    ready_pose = np.deg2rad(Settings.ready_pose_deg)
    if cartesian_position:
        body_command = rby.JointPositionCommandBuilder()
    else:
        body_command = (
            rby.JointImpedanceControlCommandBuilder()
            .set_stiffness([500.] * 6 + [60] * 7 + [60] * 7)
            .set_torque_limit([600] * 6 + [30] * 7 + [30] * 7)
        )
    body_command.set_command_header(rby.CommandHeaderBuilder().set_control_hold_time(1))
    body_command.set_position(ready_pose)
    body_command.set_minimum_time(2)
    cbc = rby.ComponentBasedCommandBuilder().set_body_command(body_command)
    if not no_head:
        cbc.set_head_command(
            rby.JointPositionCommandBuilder()
            .set_position([0.] * len(SystemContext.robot_model.head_idx))
            .set_minimum_time(2)
        )
    motion = robot.send_command(rby.RobotCommandBuilder().set_command(cbc))
    while not motion.wait_for(20):
        if vr_input.must_stop():
            motion.cancel()
            return False
    return not vr_input.must_stop()


def has_fault_to_reset(robot) -> bool:
    """A minor fault: power and servos stay on, and right A resets it. Anything worse ends this program, because power,
    servos, faults and grippers are all prepared at its start.
    """
    if isinstance(robot, DryRunRobot):
        return False
    state = robot.get_control_manager_state().state
    if state not in (rby.ControlManagerState.State.Enabled, rby.ControlManagerState.State.MinorFault):
        sys.exit(ROBOT_IS_OFF)
    return state == rby.ControlManagerState.State.MinorFault


def is_ready_to_move(robot: Union[rby.Robot_A, rby.Robot_M], mode: ControlMode, no_head: bool,
                     standard_mode: bool, pressed_after: float) -> bool:
    """Resets a fault that the operator knows of. Ends the program when it cannot be reset."""
    if isinstance(robot, DryRunRobot):
        return True
    is_enabled = robot.get_control_manager_state().state == rby.ControlManagerState.State.Enabled
    # A call to a robot that does not answer stops the whole program, also what receives right A.
    if mode.recovers and time.monotonic() - pressed_after > START_EXPIRES_AFTER_S:
        logging.warning("The robot has answered too late to right A. It has to be pressed again.")
        return False
    if is_enabled:
        return True
    if not (mode.recovers and has_fault_to_reset(robot)
            and robot.is_power_on(".*") and robot.is_servo_on(used_servos(no_head))):
        sys.exit(ROBOT_IS_OFF)
    if not mode.fault_told:  # the operator has to look at the robot before it moves again
        logging.warning("The robot has a minor fault.")
        mode.control_lost(ControlLoss.FAULT)
        return False
    logging.warning("Resetting the minor fault of the robot.")
    if robot.reset_fault_control_manager() and robot.enable_control_manager(unlimited_mode_enabled=not standard_mode):
        return True
    logging.error("The robot does not leave the fault.")
    mode.control_lost(ControlLoss.FAULT)
    return False


def handle_vr_button_event(robot: Union[rby.Robot_A, rby.Robot_M], vr_input: VRInput, mode: ControlMode,
                           operator: OperatorInput, next_operator: Callable[[], OperatorInput], no_head: bool,
                           cartesian_position: bool, standard_mode: bool, pressed_after: float):
    if operator.stop_pressed:
        logging.info("Right B button pressed. Stopping.")
        SystemContext.vr_state.is_stopped = True
        return True

    if operator.start_pressed:
        if not is_ready_to_move(robot, mode, no_head, standard_mode, pressed_after):
            SystemContext.vr_state.is_stopped = True
            return True

        def move() -> bool:
            logging.info("Right A button pressed. Moving robot to ready pose.")
            vr_input.set_status(state="ready_pose")
            loss = None
            try:
                arrived = move_to_ready_pose(robot, vr_input, no_head, cartesian_position)
            except RobotIsBusy:
                logging.warning("The robot did not become ready. Skipping the ready pose.")
                arrived, loss = True, ControlLoss.TAKEN
            if not mode.recovers:
                return arrived
            if has_fault_to_reset(robot):
                loss = ControlLoss.FAULT
            if loss is None:
                return arrived
            mode.control_lost(loss)
            return False

        try:
            started = mode.start(operator, measured_state, next_operator, move)
        except StartCancelled:
            started = False
        if started:
            SystemContext.vr_state.is_initialized = True
            SystemContext.vr_state.is_stopped = False
        else:
            logging.warning(mode.note or "Ready pose cancelled. Press the right A button to try again.")
            SystemContext.vr_state.is_stopped = True
        # Buttons pressed during the motion were meant for it, but a stop is never dropped.
        # Releases are not dropped either: they are reported once, and the mode may hold a part until it hears of one.
        after_motion = vr_input.read()
        mode.observe(after_motion)
        if after_motion.stop_pressed:
            SystemContext.vr_state.is_stopped = True
        return True

    return False


def average_so3_slerp(R1: np.ndarray, R2: np.ndarray) -> np.ndarray:
    # 두 회전을 Rotation 객체로 변환
    rot1 = R.from_matrix(R1)
    rot2 = R.from_matrix(R2)

    # 보간 설정: t=0 => rot1, t=1 => rot2
    slerp = Slerp([0, 1], R.concatenate([rot1, rot2]))

    # 평균값은 중간지점 t=0.5
    rot_avg = slerp(0.5)
    return rot_avg.as_matrix()


def publish_gv(sock: zmq.Socket):
    while True:
        sock.send(pickle.dumps(SystemContext.vr_state))
        time.sleep(0.1)


def main(args: argparse.Namespace):
    bridge = None
    vr_input = VRInput(body_tracking=args.body_tracking)
    try:
        if args.webxr:
            bridge = start_webxr_bridge(args)
        run(args, vr_input, bridge)
    finally:
        vr_input.close()
        if SystemContext.robot is not None:
            # A thread of the SDK that calls Python while the interpreter ends would abort the program.
            SystemContext.robot.stop_state_update()
        if bridge is not None:
            bridge.stdin.close()
            bridge.wait()


def wait_for_operator(vr_input: VRInput, bridge: subprocess.Popen):
    logging.info("Waiting for the operator to start VR before powering the robot...")
    while not vr_input.is_connected():
        if bridge.poll() is not None:
            sys.exit("The WebXR bridge stopped. See its message above.")
        time.sleep(0.1)


def select_control_mode(args: argparse.Namespace) -> type[ControlMode]:
    if args.body_tracking:
        from body_control import BodyControl  # nothing of it runs without the option
        return BodyControl
    return GripControl


def note_of(mode: ControlMode) -> dict:
    return {"note": mode.note, **({"stopped": True} if mode.explains_stop else {})} if mode.note else {}


def base_of(mode: ControlMode) -> dict:
    return {} if mode.base_follows is None else {"base": mode.base_follows, "base_losses": mode.base_losses}


def run(args: argparse.Namespace, vr_input: VRInput, bridge: Union[subprocess.Popen, None] = None):
    logging.info("=== VR Control System Starting ===")
    logging.info(f"Server Address       : {args.server}")
    logging.info(f"Local (UPC) IP       : {args.local_ip}:{args.local_port}")
    logging.info(f"Meta Quest IP        : {args.meta_quest_ip}:{Settings.vr_control_meta_quest_port}")
    logging.info(f"Use Gripper          : {'No' if args.no_gripper else 'Yes'}")
    logging.info(f"RB-Y1 gRPC Address   : {args.rby1}")
    logging.info(f"RB-Y1 Model          : {args.rby1_model}")
    logging.info(f"Use Head             : {'No' if args.no_head else 'Yes'}")
    logging.info(f"Disabled Parts       : {', '.join(sorted(args.disable)) or 'None'}")
    logging.info(f"Base Speed           : {args.base_speed} m/s")
    if args.body_tracking:
        logging.info(f"Body Tracking        : torso leans up to {args.torso_max_pitch} deg")
    if args.dry_run:
        logging.info("Dry Run              : the robot is only read, never powered or moved")

    socket = open_zmq_pub_socket(args.server)
    vr_input.set_status(state="starting")
    vr_input.open(args.local_ip, args.local_port, args.meta_quest_ip, Settings.vr_control_meta_quest_port)
    if bridge is not None:
        wait_for_operator(vr_input, bridge)
    mode_class = select_control_mode(args)
    robot = connect_rby1(args.rby1, args.rby1_model, args.no_head, args.dry_run, args.standard_mode,
                         mode_class.state_rate_hz, mode_class.check_robot)
    state_stream = StateStreamKeeper(robot, mode_class.state_rate_hz)

    gripper = None
    if not args.no_gripper and not args.dry_run:
        for arm in ["left", "right"]:
            if not robot.set_tool_flange_output_voltage(arm, 12):
                logging.error(f"Failed to supply 12V to tool flange. ({arm})")
        time.sleep(0.5)
        gripper = Gripper()
        if gripper.initialize(verbose=True):
            time.sleep(0.3)
            gripper.homing()
            gripper.start()
            gripper.set_normalized_target(np.array([0.0, 0.0]))
        else:
            logging.warning("The grippers do not answer. Continuing without them.")
            gripper = None

    gripper_closed = {"right": 0.0, "left": 0.0}

    pub_thread = threading.Thread(target=publish_gv, args=(socket,), daemon=True)
    pub_thread.start()

    mode = mode_class.create(rby, args, robot, SystemContext.robot_model.robot_joint_names, SystemContext.vr_state)
    if args.dry_run:
        robot.describe_targets = mode.describe_targets

    next_time = time.monotonic()
    stream = None
    last_command_time = 0.0
    stream_awaited_since = None
    tick = 0

    def cancel_stream():
        nonlocal stream, stream_awaited_since
        stream_awaited_since = None
        if stream is not None:
            stream.cancel()
            stream = None

    def is_late(now: float) -> bool:
        """The base part of the stream has expired while the arms still follow."""
        return stream is not None and now - last_command_time > Settings.mobile_control_hold_time

    def answer_to(command):
        """None when the robot has ended the whole stream, which the SDK tells with an exception."""
        try:
            return stream.send_command(command, ANSWER_TIMEOUT_MS) if mode.recovers else stream.send_command(command)
        except RuntimeError as error:
            if not mode.recovers:
                raise
            logging.warning(f"The robot has ended the command stream: {error}")
            return None

    def replaces_stream(why: ControlLoss) -> bool:
        """Whether the mode goes on after the robot has stopped following, with a new stream."""
        if not mode.recovers:
            return False
        fault = has_fault_to_reset(robot)
        if vr_input.unread_stops and not fault:
            return False  # LoopWatch has passed right B on, and the next tick reads it
        wanted = mode.control_lost(ControlLoss.FAULT if fault else why)
        if wanted:
            cancel_stream()  # the robot refuses a second stream next to it
        return wanted

    def end_teleoperation():
        logging.warning(mode.note or "The control mode stopped teleoperation.")
        cancel_stream()
        SystemContext.vr_state.is_stopped = True
        mode.stopped()

    def wait_for_tick() -> float:
        """Returns the time before the wait."""
        nonlocal next_time
        now = time.monotonic()
        if now < next_time:
            time.sleep(next_time - now)
        elif not mode.keeps_pace:
            next_time = now + mode.tick_s
        elif now - next_time > Settings.dt:
            next_time = now  # too late to make up for
        next_time += mode.tick_s
        return now

    def read_operator() -> OperatorInput:
        if bridge is not None and bridge.poll() is not None:
            cancel_stream()
            sys.exit("The WebXR bridge stopped. See its message above.")

        if mode.recovers:
            state_stream.check()
        operator = vr_input.read()
        SystemContext.vr_state.controller_state = operator.state
        mode.observe(operator)

        for side, controller in operator.state["hands"].items():
            gripper_closed[side] = controller["buttons"]["trigger"]
        if gripper is not None and operator.state["hands"]:
            gripper.set_normalized_target(1.0 - np.array([gripper_closed["right"], gripper_closed["left"]]))
        return operator

    def next_operator_during_start() -> OperatorInput:
        cancel_stream()  # nothing is sent to it any more, and a stop must not find it open
        wait_for_tick()
        operator = read_operator()
        if operator.stop_pressed or operator.interrupted:
            raise StartCancelled
        # The loop below, which normally does this, stands still.
        moved = vr_input.status.get("state") == "ready_pose"
        vr_input.set_status(state="ready_pose" if moved else "press_a", dry_run=args.dry_run, **note_of(mode))
        return operator

    LoopWatch(vr_input, robot.cancel_control).start()
    now = time.monotonic()
    while True:
        last_tick, now = now, wait_for_tick()
        operator = read_operator()

        if SystemContext.robot_state is None:
            continue

        if handle_vr_button_event(robot, vr_input, mode, operator, next_operator_during_start, args.no_head,
                                  args.cartesian_position, args.standard_mode, last_tick):
            now = time.monotonic()
            cancel_stream()
            if SystemContext.vr_state.is_stopped:
                mode.stopped()
            continue  # `operator` is as old as the ready pose was long

        vr_input.set_status(
            state="teleoperation" if SystemContext.vr_state.is_initialized and not SystemContext.vr_state.is_stopped
            else "press_a",
            right=SystemContext.vr_state.is_right_following, left=SystemContext.vr_state.is_left_following,
            torso=SystemContext.vr_state.is_torso_following, dry_run=args.dry_run,
            **base_of(mode), **note_of(mode))

        state = measured_state()
        if not SystemContext.vr_state.is_initialized:
            mode.idle(operator, state)
            continue

        if SystemContext.vr_state.is_stopped:
            cancel_stream()
            SystemContext.vr_state.is_initialized = False
            continue

        # logging.info(f"{SystemContext.vr_state.center_of_mass = }")

        if is_late(now):
            logging.warning("The control loop was late. Restarting the command stream.")
            cancel_stream()
        if stream is None:
            stream_awaited_since = stream_awaited_since or now
            if robot.wait_for_control_ready(0):
                stream = robot.create_command_stream()
                last_command_time = time.monotonic()
                stream_awaited_since = None
                mode.stream_started()
            elif mode.recovers and (has_fault_to_reset(robot) or now - stream_awaited_since > STREAM_TIMEOUT_S):
                if not replaces_stream(ControlLoss.TAKEN):
                    end_teleoperation()
                continue

        mode.step(operator, state)
        tick += 1
        if stream is None or tick % mode.send_every:
            continue
        try:
            command = rby.RobotCommandBuilder().set_command(mode.command())
            if mode.recovers and is_late(time.monotonic()):
                continue  # frozen since the last command. The next tick begins again from the measured pose
            last_command_time = time.monotonic()
            answer = answer_to(command)
            if answer is None:
                may_continue = replaces_stream(ControlLoss.TAKEN)
            else:
                may_continue = mode.command_sent(answer) or replaces_stream(ControlLoss.PART)
        except Exception as e:
            logging.error(e)
            exit(1)
        if not may_continue:
            end_teleoperation()
        elif mode.wants_new_stream:
            cancel_stream()


BODY_TRACKING_PARTS = {"head", "body_drive", "elbow"}
TELEOPERATED_PARTS = {"right_arm", "left_arm", "torso", "base"} | BODY_TRACKING_PARTS


def parse_parts(text: str) -> set:
    parts = {part.strip() for part in text.split(",") if part.strip()}
    if not parts <= TELEOPERATED_PARTS:
        raise argparse.ArgumentTypeError(f"choose from {', '.join(sorted(TELEOPERATED_PARTS))}")
    return parts


def parse_base_speed(text: str) -> float:
    speed = float(text)
    if not 0.0 <= speed <= Settings.mobile_full_speed:
        raise argparse.ArgumentTypeError(f"must be between 0 and {Settings.mobile_full_speed} m/s")
    return speed


def parse_torso_pitch(text: str) -> float:
    pitch = float(text)
    if not 0.0 < pitch <= Settings.torso_pitch_limit_deg:
        raise argparse.ArgumentTypeError(f"must be above 0 and at most {Settings.torso_pitch_limit_deg} degrees")
    return pitch


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="RB-Y1 VR Control Launcher")

    parser.add_argument(
        "-s", "--server", type=str, default="tcp://*:5555",
        help="ZMQ server address for the UPC (default: tcp://*:5555)"
    )
    parser.add_argument(
        "--webxr", action="store_true",
        help="Control the robot from the headset's browser. Prints the address to open; no app and no IPs needed"
    )
    parser.add_argument(
        "--webxr_port", type=int, default=8446,
        help="HTTPS port of the WebXR page (default: 8446)"
    )
    parser.add_argument(
        "--keep_pin", action="store_true",
        help="Use the same PIN every time instead of a new one; it is kept in ~/.rby1_webxr/pin"
    )
    parser.add_argument(
        "--no_pin", action="store_true",
        help="Let anyone on the network open the WebXR page and move the robot"
    )
    parser.add_argument(
        "--local_ip", type=str,
        help="Local Wi-Fi (or LAN) IP address of the UPC (required without --webxr)"
    )
    parser.add_argument(
        "--local_port", type=int, default=Settings.vr_control_local_port,
        help="UDP port that receives the headset data (default: 5005)"
    )
    parser.add_argument(
        "--meta_quest_ip", type=str,
        help="Wi-Fi (or LAN) IP address of the Meta Quest (required without --webxr)"
    )
    parser.add_argument(
        "--no_gripper", action="store_true",
        help="Run without gripper support"
    )
    parser.add_argument(
        "--rby1", default="192.168.30.1:50051", type=str,
        help="gRPC address of the RB-Y1 robot (default: 192.168.30.1:50051)"
    )
    parser.add_argument(
        "--rby1_model", default="m", type=str,
        help="Model type of the RB-Y1 robot (default: m)"
    )
    parser.add_argument(
        "--no_head", action="store_true", 
        help="Run without controlling the head"
    )
    parser.add_argument(
        "--whole_body", action="store_true",
        help="Use a whole-body optimization formulation (single control for all joints)"
    )
    parser.add_argument(
        "--cartesian_position", action="store_true",
        help="Control torso and arms by position instead of impedance: more exact, but they do not give way to a contact"
    )

    parser.add_argument(
        "--dry_run", action="store_true",
        help="Connect and read the robot, but never power, enable or move it"
    )
    parser.add_argument(
        "--disable", type=parse_parts, default=set(), metavar="PARTS",
        help="Comma-separated parts that must not follow the operator: right_arm, left_arm, torso, base; "
             "with --body_tracking also head, body_drive, elbow"
    )
    parser.add_argument(
        "--body_tracking", action="store_true",
        help="With --webxr on a Quest 3 or 3S: the arms, torso, elbows and head follow the operator's body, and "
             "left X switches on and off that the base follows the operator's steps (Model M). Stretch both arms "
             "forward and press right A"
    )
    parser.add_argument(
        "--torso_max_pitch", type=parse_torso_pitch, metavar="DEGREES",
        help="With --body_tracking: how far the torso may lean forward, measured from upright "
             f"(default: {Settings.torso_max_pitch_deg:.0f})"
    )
    parser.add_argument(
        # Not True: --body_tracking has to tell a default from a wish that it cannot fulfil.
        "--torso_all_directions", action="store_true", default=None,
        help="The torso follows the head in all directions, within a range for each model that keeps the robot from tipping "
             "over while it stands. This is the default"
    )
    parser.add_argument(
        "--no_torso_all_directions", dest="torso_all_directions", action="store_false", default=None,
        help="The torso follows the head only up and down, not forward, backward or sideways"
    )
    parser.add_argument(
        "--base_speed", type=parse_base_speed,
        help="Base speed in m/s with the stick fully deflected; turning scales with it "
             f"(default: {Settings.mobile_full_speed}, with --webxr {Settings.webxr_base_speed})"
    )
    parser.add_argument(
        "--standard_mode", action="store_true",
        help="Enable the control manager in standard mode, which checks the joint limits, instead of unlimited mode"
    )
    return parser


def check_body_tracking_options(parser: argparse.ArgumentParser, args: argparse.Namespace):
    if not args.webxr:
        parser.error("--body_tracking needs --webxr")
    for option in ("whole_body", "cartesian_position", "torso_all_directions"):
        if getattr(args, option):
            parser.error(f"--body_tracking cannot be combined with --{option}")
    if args.torso_all_directions is False:
        parser.error("--body_tracking cannot be combined with --no_torso_all_directions")
    if args.rby1_model.lower() not in ("a", "m"):
        parser.error("--body_tracking supports the models a and m")


def refuse_body_tracking_options(parser: argparse.ArgumentParser, args: argparse.Namespace):
    """Without --body_tracking they would silently do nothing."""
    if args.disable & BODY_TRACKING_PARTS:
        parser.error(f"--disable {', '.join(sorted(args.disable & BODY_TRACKING_PARTS))} needs --body_tracking")
    if args.torso_max_pitch is not None:
        parser.error("--torso_max_pitch needs --body_tracking")


def parse_args(arguments=None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(arguments)
    # First, because the answer to these mistakes is not an IP address.
    if args.body_tracking:
        check_body_tracking_options(parser, args)
        args.torso_max_pitch = args.torso_max_pitch or Settings.torso_max_pitch_deg
    else:
        refuse_body_tracking_options(parser, args)
        args.torso_all_directions = args.torso_all_directions is not False
    if args.webxr:
        args.local_ip = args.meta_quest_ip = "127.0.0.1"
    elif not (args.local_ip and args.meta_quest_ip):
        parser.error("--local_ip and --meta_quest_ip are required without --webxr")
    if args.cartesian_position and args.whole_body:
        parser.error("--cartesian_position cannot be combined with --whole_body")
    if args.base_speed is None:
        args.base_speed = Settings.webxr_base_speed if args.webxr else Settings.mobile_full_speed
    if "base" in args.disable:
        args.base_speed = 0.0
    return args


if __name__ == "__main__":
    main(parse_args())

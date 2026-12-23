import argparse
import logging
import subprocess
import sys
import zmq
import time
import threading
from dataclasses import dataclass
from pathlib import Path
import rby1_sdk as rby
from typing import ClassVar, Union
import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp
from dry_run import DryRunRobot
from gripper import Gripper
from vr_control_state import VRControlState
from vr_input import VRInput
import pickle

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)-8s - %(message)s"
)

T_conv = np.array([
    [0, -1, 0, 0],
    [0, 0, 1, 0],
    [1, 0, 0, 0],
    [0, 0, 0, 1],
])

# rby1-sdk 0.10.1 corrected the range from -150 deg. Robots with an older core still report the old one.
TORSO_2_LOWER_LIMIT = np.deg2rad(-140)


@dataclass(frozen=True)
class Settings:
    dt: float = 0.1
    hand_offset: ClassVar[np.ndarray] = np.array([0.0, 0.0, 0.0])

    T_hand_offset: ClassVar[np.ndarray] = np.identity(4)
    T_hand_offset[0:3, 3] = hand_offset

    vr_control_local_port: int = 5005
    vr_control_meta_quest_port: int = 6000

    mobile_linear_acceleration_gain: float = 0.3
    mobile_angular_acceleration_gain: float = 0.7
    mobile_linear_damping_gain: float = 0.3
    mobile_angular_damping_gain: float = 0.5
    # Speed at which the gains above settle with the stick fully deflected (m/s, rad/s).
    mobile_full_speed: float = 0.7
    webxr_base_speed: float = 0.3
    # Shorter than the arms': the base must not travel on if this program hangs.
    mobile_control_hold_time: float = 0.5

    # Where link_torso_5 may be sent in the base frame (m). Outside it the center of mass of a Model M
    # with outstretched arms and 3 kg in each hand comes close to the wheels, and the robot can tip over.
    torso_x_range: ClassVar[tuple] = (-0.20, 0.30)
    torso_y_range: ClassVar[tuple] = (-0.20, 0.20)

    # A Cartesian position command takes no joint limits, and the robot stops with a "Singularity" fault
    # when an elbow gets straighter than this (rad).
    stretched_elbow: float = -0.6


class SystemContext:
    robot_model: Union[rby.Model_A, rby.Model_M] = None
    vr_state: VRControlState = VRControlState()


def open_zmq_pub_socket(bind_address: str) -> zmq.Socket:
    context = zmq.Context()
    socket = context.socket(zmq.PUB)
    socket.bind(bind_address)
    logging.info(f"ZMQ PUB server opened at {bind_address}")
    return socket


def robot_state_callback(robot_state: rby.RobotState_A):
    SystemContext.vr_state.joint_positions = robot_state.position
    SystemContext.vr_state.center_of_mass = robot_state.center_of_mass


def connect_rby1(address: str, model: str = "a", no_head: bool = False, dry_run: bool = False,
                 standard_mode: bool = False):
    logging.info(f"Attempting to connect to RB-Y1... (Address: {address}, Model: {model})")
    robot = rby.create_robot(address, model)
    if dry_run:
        robot = DryRunRobot(robot)

    connected = robot.connect()
    if not connected:
        logging.critical("Failed to connect to RB-Y1. Exiting program.")
        exit(1)
    logging.info("Successfully connected to RB-Y1.")

    servo_pattern = "^(?!head_).*" if no_head else ".*"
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

    SystemContext.robot_model = robot.model()
    robot.start_state_update(robot_state_callback, 1 / Settings.dt)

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
    # The bridge stops when this pipe closes, however this program ends.
    return subprocess.Popen(command, stdin=subprocess.PIPE)


def move_to_ready_pose(robot: Union[rby.Robot_A, rby.Robot_M], vr_input: VRInput, no_head: bool,
                       cartesian_position: bool = False) -> bool:
    """Returns False when the operator stopped the motion or the headset link was lost."""
    if robot.get_control_manager_state().control_state != rby.ControlManagerState.ControlState.Idle:
        robot.cancel_control()
    # Short waits: a single long one would block the thread that receives the stop button.
    for _ in range(20):
        if vr_input.must_stop():
            return False
        if robot.wait_for_control_ready(50):
            break
    else:
        logging.warning("The robot did not become ready. Skipping the ready pose.")
        return True

    ready_pose = np.deg2rad(
        [0.0, 45.0, -80.0, 45.0, 0.0, 0.0] +
        [0.0, -15.0, 0.0, -120.0, 0.0, 30.0, 0.0] +
        [0.0, 15.0, 0.0, -120.0, 0.0, 30.0, 0.0])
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


def handle_vr_button_event(robot: Union[rby.Robot_A, rby.Robot_M], vr_input: VRInput, no_head: bool,
                           start_pressed: bool, stop_pressed: bool, cartesian_position: bool = False):
    if stop_pressed:
        logging.info("Right B button pressed. Stopping.")
        SystemContext.vr_state.is_stopped = True
        return True

    if start_pressed:
        if (not isinstance(robot, DryRunRobot)
                and robot.get_control_manager_state().state != rby.ControlManagerState.State.Enabled):
            # Power, servo, faults and grippers are all prepared at the start of the program.
            sys.exit("The robot was powered off or stopped by a fault. Start this program again.")
        logging.info("Right A button pressed. Moving robot to ready pose.")
        vr_input.set_status(state="ready_pose")
        if move_to_ready_pose(robot, vr_input, no_head, cartesian_position):
            SystemContext.vr_state.is_initialized = True
            SystemContext.vr_state.is_stopped = False
        else:
            logging.warning("Ready pose cancelled. Press the right A button to try again.")
            SystemContext.vr_state.is_stopped = True
        # Buttons pressed during the motion were meant for it, but a stop is never dropped.
        if vr_input.read().stop_pressed:
            SystemContext.vr_state.is_stopped = True
        return True

    return False


def cartesian_position_command(reference: str, link: str, target: np.ndarray, linear_velocity: float,
                               angular_velocity: float) -> rby.CartesianCommandBuilder:
    return (
        rby.CartesianCommandBuilder()
        .set_command_header(rby.CommandHeaderBuilder().set_control_hold_time(Settings.dt * 10))
        .set_minimum_time(Settings.dt * 1.02)
        .set_stop_position_tracking_error(0)
        .set_stop_orientation_tracking_error(0)
        .set_stop_joint_position_tracking_error(0)
        .add_target(reference, link, target, linear_velocity, angular_velocity, 1.0)
    )


def within_reach(target: np.ndarray, shoulder: np.ndarray, reach: float) -> np.ndarray:
    """Pulls a hand target that the arm is too short for back towards the shoulder."""
    limited = target.copy()
    distance = np.linalg.norm(target[:3, 3] - shoulder)
    if distance > reach:
        limited[:3, 3] = shoulder + (target[:3, 3] - shoulder) * reach / distance
    return limited


def pose_to_se3(position, rotation_quat):
    T = np.eye(4)
    T[:3, :3] = R.from_quat(rotation_quat).as_matrix()
    T[:3, 3] = position
    return T


def heading(rotation: np.ndarray) -> float:
    """Yaw of a rotation. Unlike the forward axis, it stays defined when the operator looks straight down."""
    return np.arctan2(rotation[1, 0] - rotation[0, 1], rotation[0, 0] + rotation[1, 1])


def torso_target_in_all_directions(head_start: np.ndarray, head: np.ndarray, torso_start: np.ndarray) -> np.ndarray:
    """Torso pose that repeats the head's motion since the grips closed, forward meaning the operator's forward."""
    turn = R.from_euler("z", heading(torso_start[:3, :3]) - heading(head_start[:3, :3])).as_matrix()
    target = np.identity(4)
    target[:3, :3] = torso_start[:3, :3] @ head_start[:3, :3].T @ head[:3, :3]
    target[:3, 3] = torso_start[:3, 3] + turn @ (head[:3, 3] - head_start[:3, 3])
    for axis, (low, high) in enumerate((Settings.torso_x_range, Settings.torso_y_range)):
        # A start outside the range must not make the torso jump back into it.
        start = torso_start[axis, 3]
        target[axis, 3] = np.clip(target[axis, 3], min(low, start), max(high, start))
    return target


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
    vr_input = VRInput()
    try:
        if args.webxr:
            bridge = start_webxr_bridge(args)
        run(args, vr_input, bridge)
    finally:
        vr_input.close()
        if bridge is not None:
            bridge.stdin.close()
            bridge.wait()


def wait_for_operator(vr_input: VRInput, bridge: subprocess.Popen):
    logging.info("Waiting for the operator to start VR before powering the robot...")
    while not vr_input.is_connected():
        if bridge.poll() is not None:
            sys.exit("The WebXR bridge stopped. See its message above.")
        time.sleep(0.1)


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
    if args.dry_run:
        logging.info("Dry Run              : the robot is only read, never powered or moved")

    socket = open_zmq_pub_socket(args.server)
    vr_input.set_status(state="starting")
    vr_input.open(args.local_ip, args.local_port, args.meta_quest_ip, Settings.vr_control_meta_quest_port)
    if bridge is not None:
        wait_for_operator(vr_input, bridge)
    robot = connect_rby1(args.rby1, args.rby1_model, args.no_head, args.dry_run, args.standard_mode)

    def power_off():
        logging.warning("Left X button pressed. Shutting down power.")
        robot.power_off("48v")

    vr_input.on_power_off = power_off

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
    base_scale = args.base_speed / Settings.mobile_full_speed

    pub_thread = threading.Thread(target=publish_gv, args=(socket,), daemon=True)
    pub_thread.start()

    dyn_robot = robot.get_dynamics()
    dyn_state = dyn_robot.make_state(["base", "link_torso_5", "link_right_arm_6", "link_left_arm_6",
                                      "link_right_arm_0", "link_left_arm_0"],
                                     SystemContext.robot_model.robot_joint_names)
    base_link_idx, link_torso_5_idx, link_right_arm_6_idx, link_left_arm_6_idx = 0, 1, 2, 3
    link_right_arm_0_idx, link_left_arm_0_idx = 4, 5
    model_limits = dict(zip(SystemContext.robot_model.robot_joint_names,
                            zip(dyn_robot.get_limit_q_lower(dyn_state), dyn_robot.get_limit_q_upper(dyn_state))))

    def joint_limit(name: str, lower: float, upper: float):
        # A limit in a command replaces the robot's own, so a wider one would drive the joint past it.
        model_lower, model_upper = model_limits[name]
        return name, max(lower, float(model_lower)), min(upper, float(model_upper))

    # The shoulder and wrist axes each meet in one point, so right_arm_3 alone sets the distance between them.
    stretched = np.zeros(len(SystemContext.robot_model.robot_joint_names))
    stretched[SystemContext.robot_model.robot_joint_names.index("right_arm_3")] = Settings.stretched_elbow
    dyn_state.set_q(stretched)
    dyn_robot.compute_forward_kinematics(dyn_state)
    reach = np.linalg.norm(
        dyn_robot.compute_transformation(dyn_state, link_right_arm_0_idx, link_right_arm_6_idx)[:3, 3])

    next_time = time.monotonic()
    stream = None
    torso_reset = False
    right_reset = False
    left_reset = False
    # Hands whose target is relative to the chest, so that they travel with the torso.
    hands_on_chest = set()
    last_command_time = 0.0
    while True:
        now = time.monotonic()
        if now < next_time:
            time.sleep(next_time - now)
        else:
            next_time = now + Settings.dt
        next_time += Settings.dt

        if bridge is not None and bridge.poll() is not None:
            if stream is not None:
                stream.cancel()
            sys.exit("The WebXR bridge stopped. See its message above.")

        operator = vr_input.read()
        SystemContext.vr_state.controller_state = operator.state
        SystemContext.vr_state.is_right_following &= "right" not in operator.released
        SystemContext.vr_state.is_left_following &= "left" not in operator.released
        torso_button = operator.state["hands"].get("left", {}).get("buttons", {}).get("secondaryButton", False)
        # Open grips do not matter while the button alone makes the torso follow.
        torso_released = operator.released & ({"head", "torso"} if torso_button else {"head", "right", "left"})
        SystemContext.vr_state.is_torso_following &= not torso_released
        if operator.interrupted:
            SystemContext.vr_state.mobile_linear_velocity = np.array([0.0, 0.0])
            SystemContext.vr_state.mobile_angular_velocity = 0.0

        for side, controller in operator.state["hands"].items():
            gripper_closed[side] = controller["buttons"]["trigger"]
        if gripper is not None and operator.state["hands"]:
            gripper.set_normalized_target(1.0 - np.array([gripper_closed["right"], gripper_closed["left"]]))

        if SystemContext.vr_state.joint_positions.size == 0:
            continue

        if handle_vr_button_event(robot, vr_input, args.no_head, operator.start_pressed, operator.stop_pressed,
                                  args.cartesian_position):
            if stream is not None:
                stream.cancel()
                stream = None
            continue  # `operator` is as old as the ready pose was long

        vr_input.set_status(
            state="teleoperation" if SystemContext.vr_state.is_initialized and not SystemContext.vr_state.is_stopped
            else "press_a",
            right=SystemContext.vr_state.is_right_following, left=SystemContext.vr_state.is_left_following,
            torso=SystemContext.vr_state.is_torso_following, dry_run=args.dry_run)

        if not SystemContext.vr_state.is_initialized:
            continue

        if SystemContext.vr_state.is_stopped:
            if stream is not None:
                stream.cancel()
                stream = None
            SystemContext.vr_state.is_initialized = False
            continue

        # logging.info(f"{SystemContext.vr_state.center_of_mass = }")

        dyn_state.set_q(SystemContext.vr_state.joint_positions.copy())
        dyn_robot.compute_forward_kinematics(dyn_state)

        SystemContext.vr_state.base_pose = dyn_robot.compute_transformation(dyn_state, base_link_idx, link_torso_5_idx)
        SystemContext.vr_state.torso_current_pose = dyn_robot.compute_transformation(dyn_state, base_link_idx,
                                                                                     link_torso_5_idx)
        SystemContext.vr_state.right_ee_current_pose = dyn_robot.compute_transformation(dyn_state, base_link_idx,
                                                                                        link_right_arm_6_idx) @ Settings.T_hand_offset
        SystemContext.vr_state.left_ee_current_pose = dyn_robot.compute_transformation(dyn_state, base_link_idx,
                                                                                       link_left_arm_6_idx) @ Settings.T_hand_offset

        trans_12 = dyn_robot.compute_transformation(dyn_state, 1, 2)
        trans_13 = dyn_robot.compute_transformation(dyn_state, 1, 3)
        center = (trans_12[:3, 3] + trans_13[:3, 3]) / 2
        yaw = np.atan2(center[1], center[0])
        pitch = np.atan2(-center[2], center[0]) + np.deg2rad(20)
        yaw = np.clip(yaw, -np.deg2rad(29), np.deg2rad(29))
        pitch = np.clip(pitch, -np.deg2rad(19), np.deg2rad(89))

        # Tracking
        if stream is not None and now - last_command_time > Settings.mobile_control_hold_time:
            # The base part of the stream has expired while the arms still follow.
            logging.warning("The control loop was late. Restarting the command stream.")
            stream.cancel()
            stream = None
        if stream is None:
            if robot.wait_for_control_ready(0):
                stream = robot.create_command_stream()
                last_command_time = time.monotonic()
                SystemContext.vr_state.mobile_linear_velocity = np.array([0.0, 0.0])
                SystemContext.vr_state.mobile_angular_velocity = 0.
                SystemContext.vr_state.is_right_following = False
                SystemContext.vr_state.is_left_following = False
                SystemContext.vr_state.is_torso_following = False
                SystemContext.vr_state.base_start_pose = SystemContext.vr_state.base_pose
                SystemContext.vr_state.torso_locked_pose = SystemContext.vr_state.torso_current_pose
                SystemContext.vr_state.right_hand_locked_pose = SystemContext.vr_state.right_ee_current_pose
                SystemContext.vr_state.left_hand_locked_pose = SystemContext.vr_state.left_ee_current_pose
                hands_on_chest.clear()

        if "hands" in SystemContext.vr_state.controller_state:
            if "right" in SystemContext.vr_state.controller_state["hands"]:
                right_controller = SystemContext.vr_state.controller_state["hands"]["right"]
                thumbstick_axis = right_controller["buttons"]["thumbstickAxis"]
                acc = np.array([thumbstick_axis[1], -thumbstick_axis[0]])
                SystemContext.vr_state.mobile_linear_velocity += Settings.mobile_linear_acceleration_gain * acc
                # SystemContext.vr_state.mobile_angular_velocity += Settings.mobile_angular_acceleration_gain * \
                #                                                   thumbstick_axis[0]
                SystemContext.vr_state.right_controller_current_pose = T_conv.T @ pose_to_se3(
                    right_controller["position"],
                    right_controller["rotation"]) @ T_conv

                trigger_pressed = right_controller["buttons"]["grip"] > 0.8 and "right_arm" not in args.disable
                if SystemContext.vr_state.is_right_following and not trigger_pressed:
                    SystemContext.vr_state.is_right_following = False
                if not SystemContext.vr_state.is_right_following and trigger_pressed:
                    SystemContext.vr_state.right_controller_start_pose = SystemContext.vr_state.right_controller_current_pose
                    SystemContext.vr_state.right_ee_start_pose = SystemContext.vr_state.right_ee_current_pose
                    SystemContext.vr_state.is_right_following = True
                    right_reset = True
            else:
                SystemContext.vr_state.is_right_following = False

            if "left" in SystemContext.vr_state.controller_state["hands"]:
                left_controller = SystemContext.vr_state.controller_state["hands"]["left"]
                thumbstick_axis = left_controller["buttons"]["thumbstickAxis"]
                # SystemContext.vr_state.mobile_linear_velocity += Settings.mobile_linear_acceleration_gain * \
                #                                                  thumbstick_axis[1]
                SystemContext.vr_state.mobile_angular_velocity += Settings.mobile_angular_acceleration_gain * \
                                                                  -thumbstick_axis[0]
                SystemContext.vr_state.left_controller_current_pose = T_conv.T @ pose_to_se3(
                    left_controller["position"],
                    left_controller["rotation"]) @ T_conv

                trigger_pressed = left_controller["buttons"]["grip"] > 0.8 and "left_arm" not in args.disable
                if SystemContext.vr_state.is_left_following and not trigger_pressed:
                    SystemContext.vr_state.is_left_following = False
                if not SystemContext.vr_state.is_left_following and trigger_pressed:
                    SystemContext.vr_state.left_controller_start_pose = SystemContext.vr_state.left_controller_current_pose
                    SystemContext.vr_state.left_ee_start_pose = SystemContext.vr_state.left_ee_current_pose
                    SystemContext.vr_state.is_left_following = True
                    left_reset = True
            else:
                SystemContext.vr_state.is_left_following = False

            if "head" in SystemContext.vr_state.controller_state:
                head_controller = SystemContext.vr_state.controller_state["head"]
                SystemContext.vr_state.head_controller_current_pose = T_conv.T @ pose_to_se3(
                    head_controller["position"],
                    head_controller["rotation"]) @ T_conv

                both_grips = SystemContext.vr_state.is_right_following and SystemContext.vr_state.is_left_following
                following = (both_grips or torso_button) and "torso" not in args.disable
                if SystemContext.vr_state.is_torso_following and not following:
                    SystemContext.vr_state.is_torso_following = False
                if not SystemContext.vr_state.is_torso_following and following:
                    SystemContext.vr_state.head_controller_start_pose = SystemContext.vr_state.head_controller_current_pose
                    SystemContext.vr_state.torso_start_pose = SystemContext.vr_state.torso_current_pose
                    SystemContext.vr_state.is_torso_following = True
                    torso_reset = True
            else:
                SystemContext.vr_state.is_torso_following = False

        chest_moves_hands = torso_button and SystemContext.vr_state.is_torso_following
        if SystemContext.vr_state.is_right_following:
            hands_on_chest.discard("right")
        elif chest_moves_hands and "right" not in hands_on_chest:
            SystemContext.vr_state.right_T_torso2hand_locked = (
                np.linalg.inv(SystemContext.vr_state.torso_current_pose) @ SystemContext.vr_state.right_hand_locked_pose)
            hands_on_chest.add("right")
        if SystemContext.vr_state.is_left_following:
            hands_on_chest.discard("left")
        elif chest_moves_hands and "left" not in hands_on_chest:
            SystemContext.vr_state.left_T_torso2hand_locked = (
                np.linalg.inv(SystemContext.vr_state.torso_current_pose) @ SystemContext.vr_state.left_hand_locked_pose)
            hands_on_chest.add("left")
        # The robot resolves these links itself: a base target computed here would run ahead of a torso that lags.
        right_reference = "link_torso_5" if "right" in hands_on_chest else "base"
        left_reference = "link_torso_5" if "left" in hands_on_chest else "base"

        SystemContext.vr_state.mobile_linear_velocity -= Settings.mobile_linear_damping_gain * SystemContext.vr_state.mobile_linear_velocity
        SystemContext.vr_state.mobile_angular_velocity -= Settings.mobile_angular_damping_gain * SystemContext.vr_state.mobile_angular_velocity

        if stream:
            try:
                if SystemContext.vr_state.is_right_following:
                    diff = np.linalg.inv(
                        SystemContext.vr_state.right_controller_start_pose) @ SystemContext.vr_state.right_controller_current_pose

                    # trigger 가 눌린 순간의 EE 6 링크 orientation 의 역행렬(=전치)을 써서
                    # controller-body 단위 diff 를 base(world) frame 으로 올바르게 회전
                    T_global2start = np.identity(4)
                    T_global2start[:3, :3] = SystemContext.vr_state.right_ee_start_pose[:3, :3].T
                    diff_global = T_global2start @ diff @ T_global2start.T

                    right_T = SystemContext.vr_state.right_ee_start_pose @ diff_global
                    SystemContext.vr_state.right_hand_locked_pose = right_T
                elif "right" in hands_on_chest:
                    right_T = SystemContext.vr_state.right_T_torso2hand_locked
                else:
                    right_T = SystemContext.vr_state.right_hand_locked_pose

                if SystemContext.vr_state.is_left_following:
                    diff = np.linalg.inv(
                        SystemContext.vr_state.left_controller_start_pose) @ SystemContext.vr_state.left_controller_current_pose

                    T_global2start = np.identity(4)
                    T_global2start[:3, :3] = SystemContext.vr_state.left_ee_start_pose[:3, :3].T
                    diff_global = T_global2start @ diff @ T_global2start.T

                    left_T = SystemContext.vr_state.left_ee_start_pose @ diff_global
                    SystemContext.vr_state.left_hand_locked_pose = left_T
                elif "left" in hands_on_chest:
                    left_T = SystemContext.vr_state.left_T_torso2hand_locked
                else:
                    left_T = SystemContext.vr_state.left_hand_locked_pose

                if SystemContext.vr_state.is_torso_following:
                    diff = np.linalg.inv(
                        SystemContext.vr_state.head_controller_start_pose) @ SystemContext.vr_state.head_controller_current_pose
                    
                    # yaw = np.atan2(diff[1, 0], diff[0, 0])
                    # pitch = np.atan2(-diff[2, 0], diff[0, 0])
                    
                    diff[0, 3] = 0
                    diff[1, 3] = 0
                    # diff[:3, :3] = np.eye(3)
                    
                    # yaw = np.clip(yaw, -np.deg2rad(29), np.deg2rad(29))
                    # pitch = np.clip(pitch, -np.deg2rad(19), np.deg2rad(89))

                    T = np.identity(4)
                    T[:3, :3] = SystemContext.vr_state.torso_start_pose[:3, :3]
                    torso_T = SystemContext.vr_state.torso_start_pose @ diff
                    if args.torso_all_directions:
                        torso_T = torso_target_in_all_directions(
                            SystemContext.vr_state.head_controller_start_pose,
                            SystemContext.vr_state.head_controller_current_pose,
                            SystemContext.vr_state.torso_start_pose)
                    SystemContext.vr_state.torso_locked_pose = torso_T
                else:
                    torso_T = SystemContext.vr_state.torso_locked_pose

                if args.whole_body:
                    ctrl_builder = (
                        rby.CartesianImpedanceControlCommandBuilder()
                        .set_command_header(rby.CommandHeaderBuilder().set_control_hold_time(Settings.dt * 10))
                        .set_minimum_time(Settings.dt * 1.01)
                        .set_joint_stiffness([400.] * 6 + [60] * 7 + [60] * 7)
                        .set_joint_torque_limit([500] * 6 + [30] * 7 + [30] * 7)
                        .add_joint_limit(*joint_limit("right_arm_3", -2.6, -0.5))
                        .add_joint_limit(*joint_limit("right_arm_5", 0.2, 1.9))
                        .add_joint_limit(*joint_limit("left_arm_3", -2.6, -0.5))
                        .add_joint_limit(*joint_limit("left_arm_5", 0.2, 1.9))
                        .add_joint_limit(*joint_limit("torso_1", -0.523598776, 1.3))
                        .add_joint_limit(*joint_limit("torso_2", TORSO_2_LOWER_LIMIT, -0.2))
                        .set_stop_joint_position_tracking_error(0)
                        .set_stop_orientation_tracking_error(0)
                        .set_stop_joint_position_tracking_error(0)
                        .set_reset_reference(right_reset | left_reset | torso_reset)
                    )
                    ctrl_builder.add_target("base", "link_torso_5", torso_T, 1, np.pi * 0.5, 10, np.pi * 20)
                    ctrl_builder.add_target(right_reference, "link_right_arm_6", right_T @ np.linalg.inv(Settings.T_hand_offset),
                                            2, np.pi * 2, 20, np.pi * 80)
                    ctrl_builder.add_target(left_reference, "link_left_arm_6", left_T @ np.linalg.inv(Settings.T_hand_offset),
                                            2, np.pi * 2, 20, np.pi * 80)

                elif args.cartesian_position:
                    right_shoulder = dyn_robot.compute_transformation(
                        dyn_state, link_torso_5_idx if "right" in hands_on_chest else base_link_idx,
                        link_right_arm_0_idx)[:3, 3]
                    left_shoulder = dyn_robot.compute_transformation(
                        dyn_state, link_torso_5_idx if "left" in hands_on_chest else base_link_idx,
                        link_left_arm_0_idx)[:3, 3]
                    ctrl_builder = (
                        rby.BodyComponentBasedCommandBuilder()
                        .set_torso_command(
                            cartesian_position_command("base", "link_torso_5", torso_T, 1, np.pi * 0.5))
                        .set_right_arm_command(cartesian_position_command(
                            right_reference, "link_right_arm_6",
                            within_reach(right_T @ np.linalg.inv(Settings.T_hand_offset), right_shoulder, reach),
                            2, np.pi * 2))
                        .set_left_arm_command(cartesian_position_command(
                            left_reference, "link_left_arm_6",
                            within_reach(left_T @ np.linalg.inv(Settings.T_hand_offset), left_shoulder, reach),
                            2, np.pi * 2))
                    )

                else:
                    torso_builder = (
                        rby.CartesianImpedanceControlCommandBuilder()
                        .set_command_header(rby.CommandHeaderBuilder().set_control_hold_time(Settings.dt * 10))
                        .set_minimum_time(Settings.dt * 1.02)
                        .set_joint_stiffness([500.] * 6)
                        .set_joint_torque_limit([600] * 6)
                        .add_joint_limit(*joint_limit("torso_1", -0.523598776, 1.6))
                        .add_joint_limit(*joint_limit("torso_2", TORSO_2_LOWER_LIMIT, -0.2))
                        .set_stop_joint_position_tracking_error(0)
                        .set_stop_orientation_tracking_error(0)
                        .set_stop_joint_position_tracking_error(0)
                        .set_joint_damping_ratio(0.7)
                        .set_reset_reference(torso_reset)
                    )
                    right_builder = (
                        rby.CartesianImpedanceControlCommandBuilder()
                        .set_command_header(rby.CommandHeaderBuilder().set_control_hold_time(Settings.dt * 10))
                        .set_minimum_time(Settings.dt * 1.02)
                        .set_joint_stiffness([80, 80, 80, 60, 60, 60, 60])
                        .set_joint_torque_limit([40, 40, 40, 30, 30, 30, 30])
                        .add_joint_limit(*joint_limit("right_arm_3", -2.6, -0.5))
                        # .add_joint_limit("right_arm_5", 0.2, 1.9)
                        .set_nullspace_joint_target(np.deg2rad([0.0, -15.0, 0.0, -120.0, 0.0, 40.0, 0.0]), np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5]) * 2, 0.2, 0.3)
                        .set_stop_joint_position_tracking_error(0)
                        .set_stop_orientation_tracking_error(0)
                        .set_stop_joint_position_tracking_error(0)
                        .set_joint_damping_ratio(0.85)
                        .set_reset_reference(right_reset)
                    )
                    left_builder = (
                        rby.CartesianImpedanceControlCommandBuilder()
                        .set_command_header(rby.CommandHeaderBuilder().set_control_hold_time(Settings.dt * 10))
                        .set_minimum_time(Settings.dt * 1.02)
                        .set_joint_stiffness([80, 80, 80, 60, 60, 60, 60])
                        .set_joint_torque_limit([40, 40, 40, 30, 30, 30, 30])
                        .add_joint_limit(*joint_limit("left_arm_3", -2.6, -0.5))
                        # .add_joint_limit("left_arm_5", 0.2, 1.9)
                        .set_nullspace_joint_target(np.deg2rad([0.0, 15.0, 0.0, -120.0, 0.0, 40.0, 0.0]), np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5]) * 2, 0.2, 0.3)
                        .set_stop_joint_position_tracking_error(0)
                        .set_stop_orientation_tracking_error(0)
                        .set_stop_joint_position_tracking_error(0)
                        .set_joint_damping_ratio(0.85)
                        .set_reset_reference(left_reset)
                    )
                    torso_builder.add_target("base", "link_torso_5", torso_T, 1, np.pi * 0.5, 20, np.pi * 40)
                    right_builder.add_target(right_reference, "link_right_arm_6",
                                             right_T @ np.linalg.inv(Settings.T_hand_offset),
                                             2, np.pi * 2, 100, np.pi * 80)
                    left_builder.add_target(left_reference, "link_left_arm_6", left_T @ np.linalg.inv(Settings.T_hand_offset),
                                            2, np.pi * 2, 100, np.pi * 80)

                    ctrl_builder = (
                        rby.BodyComponentBasedCommandBuilder()
                        .set_torso_command(torso_builder)
                        .set_right_arm_command(right_builder)
                        .set_left_arm_command(left_builder)
                    )

                torso_reset = False
                right_reset = False
                left_reset = False

                last_command_time = time.monotonic()
                stream.send_command(
                    rby.RobotCommandBuilder().set_command(
                        rby.ComponentBasedCommandBuilder()
                        .set_head_command(
                            rby.JointPositionCommandBuilder()
                            .set_command_header(rby.CommandHeaderBuilder().set_control_hold_time(Settings.dt * 10))
                            .set_position([float(yaw), float(pitch)])
                            .set_minimum_time(Settings.dt * 1.01)
                        )
                        .set_mobility_command(
                            rby.SE2VelocityCommandBuilder()
                            .set_command_header(
                                rby.CommandHeaderBuilder().set_control_hold_time(Settings.mobile_control_hold_time))
                            .set_velocity(SystemContext.vr_state.mobile_linear_velocity * base_scale,
                                          SystemContext.vr_state.mobile_angular_velocity * base_scale)
                            .set_minimum_time(Settings.dt * 1.01)
                        )
                        .set_body_command(
                            ctrl_builder
                        )
                    )
                )
            except Exception as e:
                logging.error(e)
                stream = None
                exit(1)

        # ...


TELEOPERATED_PARTS = {"right_arm", "left_arm", "torso", "base"}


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
        help="Comma-separated parts that must not follow the operator: right_arm, left_arm, torso, base"
    )
    parser.add_argument(
        "--torso_all_directions", action="store_true",
        help="The torso also follows the head forward, backward and sideways, not only up and down; "
             "it stops before the robot could tip over"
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


def parse_args(arguments=None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(arguments)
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

"""Teleoperation by grips: a squeeze attaches a part of the robot to the operator, relative to where both are then."""
import argparse

import numpy as np
from scipy.spatial.transform import Rotation as R

from control_mode import ControlMode, RobotState
from settings import TORSO_2_LOWER_LIMIT, Settings
from vr_control_state import VRControlState
from vr_input import OperatorInput

T_conv = np.array([
    [0, -1, 0, 0],
    [0, 0, 1, 0],
    [1, 0, 0, 0],
    [0, 0, 0, 1],
])

# Links of the dynamics state, by their index.
BASE, TORSO, RIGHT_HAND, LEFT_HAND, RIGHT_SHOULDER, LEFT_SHOULDER = range(6)


def cartesian_position_command(rby, reference: str, link: str, target: np.ndarray, linear_velocity: float,
                               angular_velocity: float):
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


def torso_target_in_all_directions(head_start: np.ndarray, head: np.ndarray, torso_start: np.ndarray,
                                   model: str = "m") -> np.ndarray:
    """Torso pose that repeats the head's motion since the grips closed, forward meaning the operator's forward."""
    turn = R.from_euler("z", heading(torso_start[:3, :3]) - heading(head_start[:3, :3])).as_matrix()
    target = np.identity(4)
    target[:3, :3] = torso_start[:3, :3] @ head_start[:3, :3].T @ head[:3, :3]
    target[:3, 3] = torso_start[:3, 3] + turn @ (head[:3, 3] - head_start[:3, 3])
    for axis, ranges in enumerate((Settings.torso_x_range, Settings.torso_y_range)):
        low, high = ranges.get(model.lower(), ranges["m"])
        # A start outside the range must not make the torso jump back into it.
        start = torso_start[axis, 3]
        target[axis, 3] = np.clip(target[axis, 3], min(low, start), max(high, start))
    return target


class GripControl(ControlMode):
    """Squeezing a grip attaches a robot arm to that hand; both grips or left Y also attach the torso to the head."""

    tick_s = Settings.dt
    state_rate_hz = 1 / Settings.dt

    def __init__(self, rby, args: argparse.Namespace, dyn_robot, joint_names: list, vr_state: VRControlState):
        """`rby` is the SDK module: passed in, so that the tests can record what is built with it."""
        self.rby = rby
        self.args = args
        self.dyn_robot = dyn_robot
        self.vr_state = vr_state
        self.base_scale = args.base_speed / Settings.mobile_full_speed
        self.dyn_state = dyn_robot.make_state(["base", "link_torso_5", "link_right_arm_6", "link_left_arm_6",
                                               "link_right_arm_0", "link_left_arm_0"], joint_names)
        self.model_limits = dict(zip(joint_names, zip(dyn_robot.get_limit_q_lower(self.dyn_state),
                                                      dyn_robot.get_limit_q_upper(self.dyn_state))))

        # The shoulder and wrist axes each meet in one point, so right_arm_3 alone sets the distance between them.
        stretched = np.zeros(len(joint_names))
        stretched[joint_names.index("right_arm_3")] = Settings.stretched_elbow
        self.dyn_state.set_q(stretched)
        dyn_robot.compute_forward_kinematics(self.dyn_state)
        self.reach = np.linalg.norm(self.transformation(RIGHT_SHOULDER, RIGHT_HAND)[:3, 3])

        self.new_stream = False
        self.head_target = [0.0, 0.0]
        self.torso_reset = False
        self.right_reset = False
        self.left_reset = False
        # Hands whose target is relative to the chest, so that they travel with the torso.
        self.hands_on_chest = set()

    def transformation(self, reference: int, link: int) -> np.ndarray:
        return self.dyn_robot.compute_transformation(self.dyn_state, reference, link)

    def joint_limit(self, name: str, lower: float, upper: float):
        # A limit in a command replaces the robot's own, so a wider one would drive the joint past it.
        model_lower, model_upper = self.model_limits[name]
        return name, max(lower, float(model_lower)), min(upper, float(model_upper))

    def observe(self, operator: OperatorInput) -> None:
        self.vr_state.is_right_following &= "right" not in operator.released
        self.vr_state.is_left_following &= "left" not in operator.released
        torso_button = operator.state["hands"].get("left", {}).get("buttons", {}).get("secondaryButton", False)
        # Open grips do not matter while the button alone makes the torso follow.
        torso_released = operator.released & ({"head", "torso"} if torso_button else {"head", "right", "left"})
        self.vr_state.is_torso_following &= not torso_released
        if operator.interrupted:
            self.vr_state.mobile_linear_velocity = np.array([0.0, 0.0])
            self.vr_state.mobile_angular_velocity = 0.0

    def stream_started(self) -> None:
        self.new_stream = True

    def step(self, operator: OperatorInput, state: RobotState) -> None:
        self.dyn_state.set_q(state.joint_positions.copy())
        self.dyn_robot.compute_forward_kinematics(self.dyn_state)

        self.vr_state.base_pose = self.transformation(BASE, TORSO)
        self.vr_state.torso_current_pose = self.transformation(BASE, TORSO)
        self.vr_state.right_ee_current_pose = self.transformation(BASE, RIGHT_HAND) @ Settings.T_hand_offset
        self.vr_state.left_ee_current_pose = self.transformation(BASE, LEFT_HAND) @ Settings.T_hand_offset

        trans_12 = self.transformation(TORSO, RIGHT_HAND)
        trans_13 = self.transformation(TORSO, LEFT_HAND)
        center = (trans_12[:3, 3] + trans_13[:3, 3]) / 2
        yaw = np.atan2(center[1], center[0])
        pitch = np.atan2(-center[2], center[0]) + np.deg2rad(20)
        yaw = np.clip(yaw, -np.deg2rad(29), np.deg2rad(29))
        pitch = np.clip(pitch, -np.deg2rad(19), np.deg2rad(89))
        self.head_target = [float(yaw), float(pitch)]

        if self.new_stream:
            self.new_stream = False
            self.vr_state.mobile_linear_velocity = np.array([0.0, 0.0])
            self.vr_state.mobile_angular_velocity = 0.
            self.vr_state.is_right_following = False
            self.vr_state.is_left_following = False
            self.vr_state.is_torso_following = False
            self.vr_state.base_start_pose = self.vr_state.base_pose
            self.vr_state.torso_locked_pose = self.vr_state.torso_current_pose
            self.vr_state.right_hand_locked_pose = self.vr_state.right_ee_current_pose
            self.vr_state.left_hand_locked_pose = self.vr_state.left_ee_current_pose
            self.hands_on_chest.clear()

        torso_button = operator.state["hands"].get("left", {}).get("buttons", {}).get("secondaryButton", False)
        if "hands" in self.vr_state.controller_state:
            if "right" in self.vr_state.controller_state["hands"]:
                right_controller = self.vr_state.controller_state["hands"]["right"]
                thumbstick_axis = right_controller["buttons"]["thumbstickAxis"]
                acc = np.array([thumbstick_axis[1], -thumbstick_axis[0]])
                self.vr_state.mobile_linear_velocity += Settings.mobile_linear_acceleration_gain * acc
                # self.vr_state.mobile_angular_velocity += Settings.mobile_angular_acceleration_gain * \
                #                                                   thumbstick_axis[0]
                self.vr_state.right_controller_current_pose = T_conv.T @ pose_to_se3(
                    right_controller["position"],
                    right_controller["rotation"]) @ T_conv

                trigger_pressed = right_controller["buttons"]["grip"] > 0.8 and "right_arm" not in self.args.disable
                if self.vr_state.is_right_following and not trigger_pressed:
                    self.vr_state.is_right_following = False
                if not self.vr_state.is_right_following and trigger_pressed:
                    self.vr_state.right_controller_start_pose = self.vr_state.right_controller_current_pose
                    self.vr_state.right_ee_start_pose = self.vr_state.right_ee_current_pose
                    self.vr_state.is_right_following = True
                    self.right_reset = True
            else:
                self.vr_state.is_right_following = False

            if "left" in self.vr_state.controller_state["hands"]:
                left_controller = self.vr_state.controller_state["hands"]["left"]
                thumbstick_axis = left_controller["buttons"]["thumbstickAxis"]
                # self.vr_state.mobile_linear_velocity += Settings.mobile_linear_acceleration_gain * \
                #                                                  thumbstick_axis[1]
                self.vr_state.mobile_angular_velocity += Settings.mobile_angular_acceleration_gain * \
                                                                  -thumbstick_axis[0]
                self.vr_state.left_controller_current_pose = T_conv.T @ pose_to_se3(
                    left_controller["position"],
                    left_controller["rotation"]) @ T_conv

                trigger_pressed = left_controller["buttons"]["grip"] > 0.8 and "left_arm" not in self.args.disable
                if self.vr_state.is_left_following and not trigger_pressed:
                    self.vr_state.is_left_following = False
                if not self.vr_state.is_left_following and trigger_pressed:
                    self.vr_state.left_controller_start_pose = self.vr_state.left_controller_current_pose
                    self.vr_state.left_ee_start_pose = self.vr_state.left_ee_current_pose
                    self.vr_state.is_left_following = True
                    self.left_reset = True
            else:
                self.vr_state.is_left_following = False

            if "head" in self.vr_state.controller_state:
                head_controller = self.vr_state.controller_state["head"]
                self.vr_state.head_controller_current_pose = T_conv.T @ pose_to_se3(
                    head_controller["position"],
                    head_controller["rotation"]) @ T_conv

                both_grips = self.vr_state.is_right_following and self.vr_state.is_left_following
                following = (both_grips or torso_button) and "torso" not in self.args.disable
                if self.vr_state.is_torso_following and not following:
                    self.vr_state.is_torso_following = False
                if not self.vr_state.is_torso_following and following:
                    self.vr_state.head_controller_start_pose = self.vr_state.head_controller_current_pose
                    self.vr_state.torso_start_pose = self.vr_state.torso_current_pose
                    self.vr_state.is_torso_following = True
                    self.torso_reset = True
            else:
                self.vr_state.is_torso_following = False

        chest_moves_hands = torso_button and self.vr_state.is_torso_following
        if self.vr_state.is_right_following:
            self.hands_on_chest.discard("right")
        elif chest_moves_hands and "right" not in self.hands_on_chest:
            self.vr_state.right_T_torso2hand_locked = (
                np.linalg.inv(self.vr_state.torso_current_pose) @ self.vr_state.right_hand_locked_pose)
            self.hands_on_chest.add("right")
        if self.vr_state.is_left_following:
            self.hands_on_chest.discard("left")
        elif chest_moves_hands and "left" not in self.hands_on_chest:
            self.vr_state.left_T_torso2hand_locked = (
                np.linalg.inv(self.vr_state.torso_current_pose) @ self.vr_state.left_hand_locked_pose)
            self.hands_on_chest.add("left")
        self.vr_state.mobile_linear_velocity -= Settings.mobile_linear_damping_gain * self.vr_state.mobile_linear_velocity
        self.vr_state.mobile_angular_velocity -= Settings.mobile_angular_damping_gain * self.vr_state.mobile_angular_velocity

    def command(self):
        """Uses up the reference resets, so each call has to be sent."""
        rby = self.rby
        # The robot resolves these links itself: a base target computed here would run ahead of a torso that lags.
        right_reference = "link_torso_5" if "right" in self.hands_on_chest else "base"
        left_reference = "link_torso_5" if "left" in self.hands_on_chest else "base"

        if self.vr_state.is_right_following:
            diff = np.linalg.inv(
                self.vr_state.right_controller_start_pose) @ self.vr_state.right_controller_current_pose

            # trigger 가 눌린 순간의 EE 6 링크 orientation 의 역행렬(=전치)을 써서
            # controller-body 단위 diff 를 base(world) frame 으로 올바르게 회전
            T_global2start = np.identity(4)
            T_global2start[:3, :3] = self.vr_state.right_ee_start_pose[:3, :3].T
            diff_global = T_global2start @ diff @ T_global2start.T

            right_T = self.vr_state.right_ee_start_pose @ diff_global
            self.vr_state.right_hand_locked_pose = right_T
        elif "right" in self.hands_on_chest:
            right_T = self.vr_state.right_T_torso2hand_locked
        else:
            right_T = self.vr_state.right_hand_locked_pose

        if self.vr_state.is_left_following:
            diff = np.linalg.inv(
                self.vr_state.left_controller_start_pose) @ self.vr_state.left_controller_current_pose

            T_global2start = np.identity(4)
            T_global2start[:3, :3] = self.vr_state.left_ee_start_pose[:3, :3].T
            diff_global = T_global2start @ diff @ T_global2start.T

            left_T = self.vr_state.left_ee_start_pose @ diff_global
            self.vr_state.left_hand_locked_pose = left_T
        elif "left" in self.hands_on_chest:
            left_T = self.vr_state.left_T_torso2hand_locked
        else:
            left_T = self.vr_state.left_hand_locked_pose

        if self.vr_state.is_torso_following:
            diff = np.linalg.inv(
                self.vr_state.head_controller_start_pose) @ self.vr_state.head_controller_current_pose
            
            # yaw = np.atan2(diff[1, 0], diff[0, 0])
            # pitch = np.atan2(-diff[2, 0], diff[0, 0])
            
            diff[0, 3] = 0
            diff[1, 3] = 0
            # diff[:3, :3] = np.eye(3)
            
            # yaw = np.clip(yaw, -np.deg2rad(29), np.deg2rad(29))
            # pitch = np.clip(pitch, -np.deg2rad(19), np.deg2rad(89))

            T = np.identity(4)
            T[:3, :3] = self.vr_state.torso_start_pose[:3, :3]
            torso_T = self.vr_state.torso_start_pose @ diff
            if self.args.torso_all_directions:
                torso_T = torso_target_in_all_directions(
                    self.vr_state.head_controller_start_pose,
                    self.vr_state.head_controller_current_pose,
                    self.vr_state.torso_start_pose,
                    self.args.rby1_model)
            self.vr_state.torso_locked_pose = torso_T
        else:
            torso_T = self.vr_state.torso_locked_pose

        if self.args.whole_body:
            ctrl_builder = (
                rby.CartesianImpedanceControlCommandBuilder()
                .set_command_header(rby.CommandHeaderBuilder().set_control_hold_time(Settings.dt * 10))
                .set_minimum_time(Settings.dt * 1.01)
                .set_joint_stiffness([400.] * 6 + [60] * 7 + [60] * 7)
                .set_joint_torque_limit([500] * 6 + [30] * 7 + [30] * 7)
                .add_joint_limit(*self.joint_limit("right_arm_3", -2.6, -0.5))
                .add_joint_limit(*self.joint_limit("right_arm_5", 0.2, 1.9))
                .add_joint_limit(*self.joint_limit("left_arm_3", -2.6, -0.5))
                .add_joint_limit(*self.joint_limit("left_arm_5", 0.2, 1.9))
                .add_joint_limit(*self.joint_limit("torso_1", -0.523598776, 1.3))
                .add_joint_limit(*self.joint_limit("torso_2", TORSO_2_LOWER_LIMIT, -0.2))
                .set_stop_joint_position_tracking_error(0)
                .set_stop_orientation_tracking_error(0)
                .set_stop_joint_position_tracking_error(0)
                .set_reset_reference(self.right_reset | self.left_reset | self.torso_reset)
            )
            ctrl_builder.add_target("base", "link_torso_5", torso_T, 1, np.pi * 0.5, 10, np.pi * 20)
            ctrl_builder.add_target(right_reference, "link_right_arm_6", right_T @ np.linalg.inv(Settings.T_hand_offset),
                                    2, np.pi * 2, 20, np.pi * 80)
            ctrl_builder.add_target(left_reference, "link_left_arm_6", left_T @ np.linalg.inv(Settings.T_hand_offset),
                                    2, np.pi * 2, 20, np.pi * 80)

        elif self.args.cartesian_position:
            right_shoulder = self.transformation(
                TORSO if "right" in self.hands_on_chest else BASE, RIGHT_SHOULDER)[:3, 3]
            left_shoulder = self.transformation(
                TORSO if "left" in self.hands_on_chest else BASE, LEFT_SHOULDER)[:3, 3]
            ctrl_builder = (
                rby.BodyComponentBasedCommandBuilder()
                .set_torso_command(
                    cartesian_position_command(rby, "base", "link_torso_5", torso_T, 1, np.pi * 0.5))
                .set_right_arm_command(cartesian_position_command(
                    rby, right_reference, "link_right_arm_6",
                    within_reach(right_T @ np.linalg.inv(Settings.T_hand_offset), right_shoulder, self.reach),
                    2, np.pi * 2))
                .set_left_arm_command(cartesian_position_command(
                    rby, left_reference, "link_left_arm_6",
                    within_reach(left_T @ np.linalg.inv(Settings.T_hand_offset), left_shoulder, self.reach),
                    2, np.pi * 2))
            )

        else:
            torso_builder = (
                rby.CartesianImpedanceControlCommandBuilder()
                .set_command_header(rby.CommandHeaderBuilder().set_control_hold_time(Settings.dt * 10))
                .set_minimum_time(Settings.dt * 1.02)
                .set_joint_stiffness([500.] * 6)
                .set_joint_torque_limit([600] * 6)
                .add_joint_limit(*self.joint_limit("torso_1", -0.523598776, 1.6))
                .add_joint_limit(*self.joint_limit("torso_2", TORSO_2_LOWER_LIMIT, -0.2))
                .set_stop_joint_position_tracking_error(0)
                .set_stop_orientation_tracking_error(0)
                .set_stop_joint_position_tracking_error(0)
                .set_joint_damping_ratio(0.7)
                .set_reset_reference(self.torso_reset)
            )
            right_builder = (
                rby.CartesianImpedanceControlCommandBuilder()
                .set_command_header(rby.CommandHeaderBuilder().set_control_hold_time(Settings.dt * 10))
                .set_minimum_time(Settings.dt * 1.02)
                .set_joint_stiffness([80, 80, 80, 60, 60, 60, 60])
                .set_joint_torque_limit([40, 40, 40, 30, 30, 30, 30])
                .add_joint_limit(*self.joint_limit("right_arm_3", -2.6, -0.5))
                # .add_joint_limit("right_arm_5", 0.2, 1.9)
                .set_nullspace_joint_target(np.deg2rad([0.0, -15.0, 0.0, -120.0, 0.0, 40.0, 0.0]), np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5]) * 2, 0.2, 0.3)
                .set_stop_joint_position_tracking_error(0)
                .set_stop_orientation_tracking_error(0)
                .set_stop_joint_position_tracking_error(0)
                .set_joint_damping_ratio(0.85)
                .set_reset_reference(self.right_reset)
            )
            left_builder = (
                rby.CartesianImpedanceControlCommandBuilder()
                .set_command_header(rby.CommandHeaderBuilder().set_control_hold_time(Settings.dt * 10))
                .set_minimum_time(Settings.dt * 1.02)
                .set_joint_stiffness([80, 80, 80, 60, 60, 60, 60])
                .set_joint_torque_limit([40, 40, 40, 30, 30, 30, 30])
                .add_joint_limit(*self.joint_limit("left_arm_3", -2.6, -0.5))
                # .add_joint_limit("left_arm_5", 0.2, 1.9)
                .set_nullspace_joint_target(np.deg2rad([0.0, 15.0, 0.0, -120.0, 0.0, 40.0, 0.0]), np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5]) * 2, 0.2, 0.3)
                .set_stop_joint_position_tracking_error(0)
                .set_stop_orientation_tracking_error(0)
                .set_stop_joint_position_tracking_error(0)
                .set_joint_damping_ratio(0.85)
                .set_reset_reference(self.left_reset)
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

        self.torso_reset = False
        self.right_reset = False
        self.left_reset = False

        return (
            rby.ComponentBasedCommandBuilder()
            .set_head_command(
                rby.JointPositionCommandBuilder()
                .set_command_header(rby.CommandHeaderBuilder().set_control_hold_time(Settings.dt * 10))
                .set_position(self.head_target)
                .set_minimum_time(Settings.dt * 1.01)
            )
            .set_mobility_command(
                rby.SE2VelocityCommandBuilder()
                .set_command_header(
                    rby.CommandHeaderBuilder().set_control_hold_time(Settings.mobile_control_hold_time))
                .set_velocity(self.vr_state.mobile_linear_velocity * self.base_scale,
                              self.vr_state.mobile_angular_velocity * self.base_scale)
                .set_minimum_time(Settings.dt * 1.01)
            )
            .set_body_command(ctrl_builder)
        )

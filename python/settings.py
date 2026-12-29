"""Fixed parameters of the teleoperation."""
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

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

    # Where link_torso_5 may be sent in the base frame (m), by model. Outside it the center of mass, with outstretched
    # arms and 3 kg in each hand, comes close to the edge of the support, and the robot can tip over. A Model A is
    # lighter and narrower: in the range of a Model M it would have no margin left at the back.
    torso_x_range: ClassVar[dict] = {"m": (-0.20, 0.30), "a": (0.05, 0.15)}
    torso_y_range: ClassVar[dict] = {"m": (-0.20, 0.20), "a": (-0.05, 0.05)}

    # Where right A takes torso_0 to torso_5, right_arm_0 to right_arm_6 and left_arm_0 to left_arm_6.
    ready_pose_deg: ClassVar[tuple] = (0.0, 45.0, -80.0, 45.0, 0.0, 0.0,
                                       0.0, -15.0, 0.0, -120.0, 0.0, 30.0, 0.0,
                                       0.0, 15.0, 0.0, -120.0, 0.0, 30.0, 0.0)

    torso_max_pitch_deg: float = 25.0  # default of --torso_max_pitch
    # Highest --torso_max_pitch: nobody has tried the robot beyond it.
    torso_pitch_limit_deg: float = 45.0

    # A Cartesian position command takes no joint limits, and the robot stops with a "Singularity" fault
    # when an elbow gets straighter than this (rad).
    stretched_elbow: float = -0.6

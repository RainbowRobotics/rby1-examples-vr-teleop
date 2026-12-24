"""The arms of an RB-Y1 as a model for the SDK's own dynamics, because the SDK package comes without its URDF files.

Only the kinematics and the limits are there. RBY1_SDK_MODELS names the `models` folder of an rby1-sdk checkout, to run
the same tests with the real files.
"""
import os
from pathlib import Path

import numpy as np
import rby1_sdk as rby
import rby1_sdk.dynamics as dynamics

JOINT_NAMES = ["torso_5"] + [f"{side}_arm_{i}" for side in ("right", "left") for i in range(7)] + ["head_0"]
SIGN = {"right": -1, "left": 1}  # of the sideways axis, and of everything mirrored by it

INERTIAL = '<inertial><mass value="1"/><inertia ixx="1" iyy="1" izz="1" ixy="0" ixz="0" iyz="0"/></inertial>'


def joint(name, parent, child, axis, origin=(0, 0, 0), lower=-np.pi, upper=np.pi, speed=np.pi) -> str:
    triple = lambda values: " ".join(map(str, values))
    return (f'<link name="{child}">{INERTIAL}</link><joint name="{name}" type="revolute"><parent link="{parent}"/>'
            f'<child link="{child}"/><origin xyz="{triple(origin)}" rpy="0 0 0"/><axis xyz="{triple(axis)}"/>'
            f'<limit lower="{lower}" upper="{upper}" velocity="{speed}" effort="1"/></joint>')


def arm(side: str, wrist: str) -> str:
    sign, deg = SIGN[side], np.pi / 180
    inward = 1 * deg
    arm_1 = (-np.pi, inward) if side == "right" else (-inward, np.pi)
    forearm, arm_5, axis_6, arm_6 = {
        "1.2": (0.256, (-90 * deg, 110 * deg), (0, 0, 1), 155 * deg),
        "1.3": (0.3095, (-50 * deg, 50 * deg), (1, 0, 0), 90 * deg),
    }[wrist]
    rows = [
        ((0, np.cos(20 * deg), sign * np.sin(20 * deg)), (0, sign * 0.22, 0.08), -np.pi, np.pi, np.pi),
        ((1, 0, 0), (0, 0, 0), *arm_1, np.pi),
        ((0, 0, 1), (0, 0, 0), -np.pi, np.pi, np.pi),
        ((0, 1, 0), (0.031, 0, -0.276), -150 * deg, inward, np.pi),
        ((0, 0, 1), (-0.031, 0, -forearm), -np.pi, np.pi, 2 * np.pi),
        ((0, 1, 0), (0, 0, 0), *arm_5, 2 * np.pi),
        (axis_6, (0, 0, 0), -arm_6, arm_6, 120 * deg),
    ]
    links = ["link_torso_5"] + [f"link_{side}_arm_{i}" for i in range(7)]
    return "".join(joint(f"{side}_arm_{i}", links[i], links[i + 1], *row) for i, row in enumerate(rows))


def load(wrist: str = "1.3"):
    """The SDK's dynamics and the joint names for one wrist version: "1.2" stands for 1.0 to 1.2."""
    models = os.environ.get("RBY1_SDK_MODELS")
    if models:
        urdf = Path(models, "rby1m", "urdf", f"model_v{wrist}.urdf")
        return dynamics.Robot(dynamics.load_robot_from_urdf(str(urdf), "base")), rby.Model_M().robot_joint_names
    parts = [joint("torso_5", "base", "link_torso_5", (0, 0, 1), (0, 0, 1.1)), arm("right", wrist),
             arm("left", wrist), joint("head_0", "link_torso_5", "link_head_1", (0, 0, 1), (0, 0, 0.3))]
    text = f'<robot name="arms"><link name="base">{INERTIAL}</link>{"".join(parts)}</robot>'
    return dynamics.Robot(dynamics.load_robot_from_urdf_data(text, "base")), JOINT_NAMES

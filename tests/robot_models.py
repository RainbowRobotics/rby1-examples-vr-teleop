"""The robot models of rby1-sdk with the SDK's real dynamics. FakeDynamics in fake_robot.py has no kinematics."""
import hashlib
import os
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import rby1_sdk as rby
from rby1_sdk import dynamics

# Pinned like the WebXR emulator. RBY1_URDF_DIR names a local `models` directory of rby1-sdk instead.
URDF_URL = "https://raw.githubusercontent.com/RainbowRobotics/rby1-sdk/v0.10.2/models"
URDF_SHA256 = {
    "rby1a/urdf/model_v1.2.urdf": "de986c29f5614b5ace6cf8da4463afa5de793d588ec206e2cb728c960e46722c",
    "rby1m/urdf/model_v1.3.urdf": "dd86e3548ef4e2e2c57d86f67a3189b69bcef01ce8aa0eab275f9058e4954636",
}
MODELS = {"a": ("rby1a/urdf/model_v1.2.urdf", rby.Model_A), "m": ("rby1m/urdf/model_v1.3.urdf", rby.Model_M)}
READY_DEG = {"torso_1": 45, "torso_2": -80, "torso_3": 45, "right_arm_1": -15, "right_arm_3": -120, "right_arm_5": 30,
             "left_arm_1": 15, "left_arm_3": -120, "left_arm_5": 30}


def _urdf(path):
    if "RBY1_URDF_DIR" in os.environ:
        data = (Path(os.environ["RBY1_URDF_DIR"]) / path).read_bytes()
    else:
        try:
            with urllib.request.urlopen(f"{URDF_URL}/{path}", timeout=30) as response:
                data = response.read()
        except OSError as error:
            if "CI" in os.environ:
                raise
            pytest.skip(f"no robot model: {error}")
    assert hashlib.sha256(data).hexdigest() == URDF_SHA256[path]
    return data.decode()


class RobotModel:
    """Forward kinematics of one robot. Joints are given by name in deg, the others are 0."""

    def __init__(self, name):
        path, model = MODELS[name]
        self.name = name
        self.joint_names = list(model().robot_joint_names)
        self.dynamics = dynamics.Robot(dynamics.load_robot_from_urdf_data(_urdf(path), "base"))

    def q(self, **degrees):
        q = np.zeros(len(self.joint_names))
        for joint, angle in degrees.items():
            q[self.joint_names.index(joint)] = np.deg2rad(angle)
        return q

    def ready(self, **degrees):
        return self.q(**{**READY_DEG, **degrees})

    def pose(self, q, link="link_torso_5", reference="base"):
        state = self.dynamics.make_state([reference, link], self.joint_names)
        state.set_q(q)
        self.dynamics.compute_forward_kinematics(state)
        return np.array(self.dynamics.compute_transformation(state, 0, 1))

# How the robot is commanded

## Cartesian Impedance Control: Key Concepts

This control mode is used to guide the **torso** and **arms** of the RBY1 robot in Cartesian space with compliant motion.

---

### Command Builder Overview

```python
builder = (
    rby.CartesianImpedanceControlCommandBuilder()
    .set_joint_stiffness([...])
    .set_joint_torque_limit([...])
    .add_joint_limit("joint", min, max)
    .add_target(reference_link_name, 
                target_link_name, 
                target_pose, 
                linear_velocity, 
                angular_velocity, 
                linear_acceleration, 
                angular_acceleration)
)
```

- **Stiffness**: Joint impedance gain
- **Torque Limit**: Prevents the robot from exerting excessive force
- **Joint Limit**: Motion boundaries per joint
- **Target**: Pose to reach in Cartesian space 

---

### Example: Right Arm

```python
right_builder = (
    rby.CartesianImpedanceControlCommandBuilder()
    .set_joint_stiffness([80, 80, 80, 60, 60, 60, 60])        # Nm/rad, right_arm_0 to right_arm_6
    .set_joint_torque_limit([40, 40, 40, 30, 30, 30, 30])     # Nm
    .add_joint_limit("right_arm_3", -2.6, -0.5) # Prevent overstretch / singularity
    .add_target("base", "link_right_arm_6", right_T, 2, np.pi*2, 100, np.pi*80)
          # move "link_right_arm_6" link to `right_T` with respect to "base"
          # (linear velocity limit: 2 m/s,
          #  angular velocity limit: 2π rad/s,
          #  linear acceleration limit: 100 m/s²,
          #  angular acceleration limit: 80π rad/s²)
)
```

---

### Composition

```python
ctrl_builder = (
    rby.BodyComponentBasedCommandBuilder()
    .set_torso_command(torso_builder)
    .set_right_arm_command(right_builder)
    .set_left_arm_command(left_builder)
)
```

> Tip: When `--whole_body` is used, the torso, right arm, and left arm targets are added into a **single CartesianImpedanceControlCommandBuilder**, instead of splitting by body part.

This `ctrl_builder` is passed into the robot control stream:

```python
stream.send_command(
    rby.RobotCommandBuilder().set_command(
        rby.ComponentBasedCommandBuilder()
        .set_body_command(ctrl_builder)
        ...
    )
)
```

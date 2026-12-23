# RB-Y1 VR Teleoperation (Meta Quest)

Control the **RB-Y1** robot with a **Meta Quest** headset. Its controllers move the arms, torso, grippers and mobile base through the RB-Y1 SDK.

| | WebXR (recommended) | Unity app |
| --- | --- | --- |
| On the headset | the built-in browser | build and install an app |
| Needs | a PC with Python | Unity Editor, developer mode, USB |
| Start | [Quick start](#quick-start-webxr) | [Unity app](#unity-app) |

> **Safety**: keep the emergency stop within reach and people out of the robot's range. The right **B** button stops the robot. The robot also stops following when the headset is taken off, its menu opens or the network drops.

---

## Requirements

- Meta Quest 3 (other WebXR headsets with two controllers may work, untested)
- RB-Y1 Model A or M, with a PC or the robot's UPC on the headset's network
- Python 3.10 or newer, [RB-Y1 SDK >= v0.9.0](https://github.com/RainbowRobotics/rby1-sdk)

---

## Quick start (WebXR)

```bash
pip install -r python/requirements.txt
python python/main.py --webxr --rby1 192.168.30.1:50051 --rby1_model m --no_gripper
```

1. In the headset's browser, open the `https://...:8446` address that the program prints.
2. The browser warns about the certificate once. Choose **Advanced**, then **Proceed**.
3. Enter the PIN that the program prints, press **Connect**, then **Start VR**. The robot is powered only now.
4. Press **A**. The robot moves to the ready pose, and teleoperation starts.

Leave out `--no_gripper` on the UPC of a robot with grippers. To try it without moving the robot, add `--dry_run`. To test only the headset and the network, run `python python/webxr_bridge.py --check`.

To start it at every boot of the UPC, see [Start at boot](docs/webxr.md#start-at-boot).

More in [docs/webxr.md](docs/webxr.md): headset check, network and firewall, installation without internet, troubleshooting.

---

## Controller Mapping

| Input | Action |
| --- | --- |
| Right A | Move to the ready pose, then start |
| Right B | Stop (also during the ready pose) |
| Right / left grip, held | Move the right / left arm |
| Both grips, held | Also move the torso with your head |
| Left Y, held | Move only the torso with your head; the hands keep their place relative to the chest and travel with it |
| Right / left trigger | Close the right / left gripper |
| Right stick | Drive the mobile base (Model A: forward and backward only) |
| Left stick, sideways | Turn the mobile base |
| Left X | Cut the 48 V motor power. WebXR: hold for 1 second. Unity app: **a single press** |

The robot's head looks at the midpoint between its hands; it does not follow the headset. An arm moves only while its grip is held and starts from where it is, so you can release, reposition your hand and grip again. After any interruption, release a control once before it works again.

## Options

| Option | Description |
| --- | --- |
| `--webxr` | Use the headset's browser instead of the Unity app |
| `--webxr_port` | HTTPS port of the page (default: 8446) |
| `--keep_pin` | Use the same PIN every time; it is kept in `~/.rby1_webxr/pin` |
| `--no_pin` | No PIN: anyone on the network can move the robot |
| `--local_ip`, `--meta_quest_ip` | IP addresses of this PC and of the headset. Unity app only |
| `--local_port` | UDP port for the headset data (default: 5005) |
| `--rby1` | Address of the robot (default: `192.168.30.1:50051`) |
| `--rby1_model` | `a` or `m` (default: `m`) |
| `--no_gripper` | Run without grippers |
| `--no_head` | Do not power the head |
| `--whole_body` | One optimisation for torso and arms together |
| `--dry_run` | Read the robot, but never power or move it |
| `--disable` | Parts that must not follow the controllers, for example `--disable torso,base`. The ready pose still moves torso, arms and head |
| `--cartesian_position` | Controls torso and arms by position instead of impedance. More exact, but they do not give way to a contact: the motors push with all the force they have. Not with `--whole_body` |
| `--torso_all_directions` | The torso follows the head forward, backward and sideways too, not only up and down. It stops 0.3 m forward, 0.2 m backward and 0.2 m sideways of the base center, before the robot could tip over |
| `--base_speed` | Base speed in m/s at full stick (default: 0.7, with `--webxr` 0.3; at most 0.7) |
| `--standard_mode` | Keep the control manager's joint limit checks on |

---

## Trying a camera view

[tools/stereo_view_test](tools/stereo_view_test/README.md) streams a 180° stereo video to the headset without a
robot, to judge sharpness, depth, width and latency before choosing a camera.

---

# Unity App

- Unity Editor (tested on **Unity 6000.1.0f1**) with Android Build Support, installed via Unity Hub
- Meta Quest 2 or 3 in developer mode

## Step 1: Enable Developer Mode on Meta Quest

Follow the official Meta guide here: [Meta Quest - Enable Developer Mode](https://developers.meta.com/horizon/documentation/native/android/mobile-device-setup/)

1. Log in to the **[Meta Developer site](https://developer.oculus.com/manage/organizations/)** and create an organization if needed.
2. On your smartphone:
   - Install the **Meta Quest mobile app**
   - Go to **Devices > Developer Mode** and enable it
3. Connect the headset to your PC via USB and accept USB debugging permission.

---

## Step 2: Unity Setup for Meta Quest

> Unity must be installed with **Android Build Support**. This setup assumes a clean project using the **Universal Render Pipeline (URP)** or **3D (Core)** template.

### 2.1 Create Unity Project

- Open Unity Hub → `New Project`
- Template: **Universal 3D**
- Project name: e.g. `RBY1_Teleoperation`

### 2.2 Import Assets

- Download and import: [MetaQuestPoseReader.unitypackage](./unity/MetaQuestPoseReader.unitypackage)
- Drag it into Unity or use `Assets > Import Package > Custom Package`

### 2.3 Add Required Packages

Go to `Window > Package Manager` and install the following:

- **XR Plug-in Management** (`com.unity.xr.management`)
- **Oculus XR Plugin** (`com.unity.xr.oculus`)
- **XR Interaction Toolkit** (`com.unity.xr.interaction.toolkit`)
- **Newtonsoft Json** (`com.unity.nuget.newtonsoft-json`)

> Tip: Use "Add package by name..." if you can't find them via search.
> - com.unity.xr.management
> - com.unity.xr.oculus
> - com.unity.xr.interaction.toolkit
> - com.unity.nuget.newtonsoft-json

Click `Window > TextMeshPro > Import TMP Essential Resources` to install **TextMesh Pro**

### 2.4 Configure XR Settings

- `Edit > Project Settings > XR Plug-in Management` → enable **Oculus** under **Android**

### 2.5 Scene Setup

- Drag `Scenes/MainScene` into **Hierarchy**
- Remove `SampleScene`

### 2.6 Build Settings

- `File > Build Profiles`
  - `Scene List`
    - Add open scenes 
    - Disable `Scenes/SampleScenes`
  - Platform: `Android` → **Switch Platform**
  - Minimum API Level: `Android 10.0 (API 29)`

### 2.7 Build and Run

- Connect Meta Quest via USB
- Click **Build and Run**
- Save as `.apk` and deploy

## Step 3: Run the Python Teleoperation Script

```bash
pip install -r python/requirements.txt
python python/main.py \
  --local_ip 192.168.***.*** \
  --meta_quest_ip 192.168.***.*** \
  --rby1 192.168.30.1:50051 \
  --rby1_model m \
  --no_gripper
```

- The headset and the PC must be on the **same network**. UDP port 5005 must be open on the PC.
- The app shows the headset's IP address on its screen.
- The app sends its data unencrypted and without a login. Use a network you trust.

---

# Tests

```bash
pip install -r python/requirements.txt pytest playwright && playwright install chromium
pytest tests
```

They need neither a robot nor a headset. Without Playwright the browser tests are skipped.

---

# Code Explanation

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

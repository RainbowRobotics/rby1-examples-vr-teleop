# Unity app

The app needs no PIN and no browser, but it has to be built and installed with Unity. If you have a Meta Quest 3,
[the headset's browser](../README.md#quick-start) is the shorter way. The controls are
[the same](../README.md#controls), with one difference:

- The robot is powered as soon as the Python program starts, not only when you put the headset on.

## What has changed

For those who have used the app with the version before the WebXR page. The app itself stays as it is, and so do all
options of the program.

| | Before | Now |
| --- | --- | --- |
| **Left X** | cut the 48 V supply of the motors | **does not cut anything.** Right B stops the robot; to cut the power use the emergency stop |
| **Both grips**: the torso | followed your head up and down, and as you tilt and turn it | also follows forward, backward and sideways. `--no_torso_all_directions` brings the old way back |
| **Left Y** | did nothing | held, it moves only the torso |
| After an interruption of the headset's data | the robot went on with the last data | the robot stops following. Release the grip or stick once, then use it again |
| RB-Y1 SDK | 0.7.0 or newer | 0.9.0 or newer: `venv/bin/pip install -r python/requirements.txt` |

Try the update with `--dry_run` first, and then with free space around the robot. So far the new version was tested with
the app's data format, but not with the app itself on a robot.

## You need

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

- Download and import: [MetaQuestPoseReader.unitypackage](../unity/MetaQuestPoseReader.unitypackage)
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

[Install the program](../README.md#1-install-once) first, then:

```bash
venv/bin/python python/main.py \
  --local_ip 192.168.***.*** \
  --meta_quest_ip 192.168.***.*** \
  --rby1 192.168.30.1:50051 \
  --rby1_model m \
  --no_gripper
```

- The headset and the PC must be on the **same network**. UDP port 5005 must be open on the PC.
- The app shows the headset's IP address on its screen.
- The app sends its data unencrypted and without a login. Use a network you trust.

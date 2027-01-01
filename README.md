# RB-Y1 VR Teleoperation (Meta Quest)

Drive the **RB-Y1** with a **Meta Quest 3**: your controllers move its arms, torso, grippers and mobile base.
You open a page in the headset's browser. No app to install, no developer mode, no Unity.

> **Safety**: keep the emergency stop in your hand and people out of the robot's range. **Right B stops the
> robot.** It also stops following when you take the headset off, open its menu or lose the network. While the headset's
> sensor is covered for wearing it [around the neck](docs/webxr.md#headset-around-the-neck), taking it off stops nothing.

> **You have used this program before, with the Unity app?** The same command now moves the robot differently, and
> **left X no longer cuts the motor power**. Read [what has changed](docs/unity.md#what-has-changed) before you update.

**Contents**: [Quick start](#quick-start) · [Controls](#controls) · [How to…](#how-to) · [Options](#options) ·
[If something does not work](#if-something-does-not-work) · [More](#more)

---

## Quick start

### 1. Install, once

You need Python 3.10 or newer on the robot's UPC, or on a PC that reaches both the robot and the headset.

```bash
git clone https://github.com/RainbowRobotics/rby1-examples-vr-teleop.git
cd rby1-examples-vr-teleop
python3 -m venv venv
venv/bin/pip install -r python/requirements.txt
```

If `venv` is missing: `sudo apt install python3-venv`. No internet on the UPC? See [Installation without internet](docs/webxr.md#installation-without-internet).

### 2. Start the program

| Where it runs | Command |
| --- | --- |
| UPC, robot with grippers | `venv/bin/python python/main.py --webxr --rby1_model m` |
| PC, or robot without grippers | `venv/bin/python python/main.py --webxr --rby1_model m --no_gripper` |

- Model A: `--rby1_model a`.
- The robot is expected at `192.168.30.1:50051`. For another address add `--rby1 ADDRESS:50051`.
- **First time? Add `--dry_run`.** Everything works as usual, but the robot is only read, never powered or moved.

The program prints an address and a PIN:

```
  Open one of these addresses in the headset's browser:
    https://<address>:8446
  PIN: <6 digits>
```

### 3. Connect the headset

1. Connect the headset to the same network and open the address in its browser. Type it with `https://`.
2. The browser warns about the certificate, once. Choose **Advanced**, then **Proceed**.
3. Enter the PIN and press **Connect**.
4. Clear the robot's surroundings, then press **Start VR**. **The robot is powered now.**

### 4. Move the robot

1. Press **right A**. Torso, arms and head move to the ready pose within a few seconds.
2. Hold the **right grip** and move your hand: the right arm follows. Let go: it stays where it is.
3. Press **right B** to stop. Right A starts again, from the ready pose.

To finish, press right B, leave VR and end the program with `Ctrl+C`.

---

## Controls

| Hold or press | The robot |
| --- | --- |
| **Right A** | moves to the ready pose, then follows you |
| **Right B** | stops, also on the way to the ready pose |
| **Right grip** / **left grip**, held | right / left arm follows that hand |
| **Both grips**, held | both arms follow, and the torso follows your head |
| **Left Y**, held | only the torso follows your head; the hands keep their place in front of the chest |
| **Right trigger** / **left trigger** | closes the right / left gripper |
| **Right stick** | drives (Model A: forward and backward only) |
| **Left stick**, sideways | turns |

Good to know:

- **An arm starts from where it is.** Out of reach? Release the grip, bring your hand back and grip again.
- **The torso follows your head in all directions, and as you tilt and turn it**, so look around with your eyes while it follows.
- **Let go of the grips and left Y before you walk**, or the torso goes with you to the end of its range.
- **After an interruption nothing moves by itself.** Release the grip or stick once, then use it again.
- The robot's head looks at the middle between its hands. It does not follow the headset.
- After a robot fault or a loss of its power, the program ends. Start it again. (With `--body_tracking` it goes on after a minor fault: the page says so, and the next right A resets it.)
- **"NO ANSWER FROM THE ROBOT PROGRAM"** on the page means that the program stands still. Right B still ends the control of the robot ([more](docs/webxr.md#troubleshooting)).

---

## How to…

**…test the headset and the network without a robot**

```bash
venv/bin/python python/webxr_bridge.py --check
```

[What the numbers mean](docs/webxr.md#check-the-headset-first).

**…try one part at a time**: leave the others out with `--disable`. The ready pose still moves torso, arms and head.

```bash
venv/bin/python python/main.py --webxr --rby1_model m --disable left_arm,torso,base   # only the right arm
```

**…move the torso only up and down**: add `--no_torso_all_directions`. By default it also follows you forward, backward
and sideways, within a range chosen so that a robot that stands still does not tip over with up to 3 kg in each hand
(calculated). Drive slowly while the torso is far out. `--whole_body` does not keep this range: far hands pull the torso out.

**…follow the hands more exactly**: add `--cartesian_position`. By default the arms are compliant: they lag a little
and give way to a contact. With this option **they do not give way**; the motors push with all the force they have.

**…let the robot follow your whole body** (trial version: used on a Model M, **on a Model A only in the simulator**): on a Quest 3 or 3S add
`--body_tracking`. The controls change: read [Body tracking](docs/webxr.md#body-tracking) first and begin with `--dry_run`.
You can then also wear the headset [around the neck](docs/webxr.md#headset-around-the-neck) and look at the robot directly.
Taking the headset off does not stop the robot then: press right B first.

```bash
venv/bin/python python/main.py --webxr --rby1_model m --body_tracking --dry_run
```

**…start it at every boot of the UPC**, with the same PIN each time:

```bash
PYTHON=venv/bin/python scripts/install_autostart.sh --rby1_model m   # any options of main.py
```

It prints the PIN and how to read the log and to switch it off. The robot stays unpowered until someone logs in and
presses **Start VR**. [Details](docs/webxr.md#start-at-boot).

**…use the robot's own hotspot instead of an access point**: connect the headset to it and open
`https://192.168.30.2:8446`. [Details](docs/webxr.md#with-the-robots-hotspot).

**…update**

```bash
git pull && venv/bin/pip install -r python/requirements.txt
systemctl --user restart webxr-teleop   # only if it starts at boot; ends a running teleoperation
```

---

## Options

| Robot | |
| --- | --- |
| `--rby1` | address of the robot (default: `192.168.30.1:50051`) |
| `--rby1_model` | `a` or `m` (default: `m`) |
| `--no_gripper` | run without grippers |
| `--no_head` | do not power the head |

| Trying it out | |
| --- | --- |
| `--dry_run` | read the robot, but never power or move it |
| `--disable` | parts that must not follow you: `right_arm`, `left_arm`, `torso`, `base`, separated by commas. With `--body_tracking` also `head`, `elbow`, `body_drive` |
| `--base_speed` | base speed at full stick in m/s (default with `--webxr`: 0.3, otherwise 0.7; at most 0.7) |

| How it moves | |
| --- | --- |
| `--no_torso_all_directions` | the torso follows only up and down. By default it also follows, from the ready pose, about 0.2 m forward, 0.3 m backward and 0.15 m sideways (Model A: 0.05 m each way) |
| `--body_tracking` | arms, elbows, torso, head and base follow your body ([Body tracking](docs/webxr.md#body-tracking)). Needs `--webxr` and a Quest 3 or 3S; not with the other options of this table, except `--standard_mode` |
| `--torso_max_pitch` | with `--body_tracking`: how far the torso leans forward, in degrees from upright (default: 25, at most 45) |
| `--cartesian_position` | position control instead of impedance: more exact, but does not give way to a contact. Not with `--whole_body` |
| `--whole_body` | one optimisation for torso and arms together |
| `--standard_mode` | keep the control manager's joint limit checks on |

| Connection | |
| --- | --- |
| `--webxr` | use the headset's browser. Without it the program waits for the [Unity app](docs/unity.md) |
| `--webxr_port` | HTTPS port of the page (default: 8446) |
| `--keep_pin` | the same PIN every time, kept in `~/.rby1_webxr/pin` |
| `--no_pin` | no PIN: **anyone on the network can move the robot** |
| `--server` | where the program publishes its state over ZMQ (default: `tcp://*:5555`) |
| `--local_ip`, `--meta_quest_ip`, `--local_port` | Unity app only |

---

## If something does not work

| Problem | Try |
| --- | --- |
| The address does not open | Type `https://`. Headset and computer in the same network? Allow the port: `sudo ufw allow 8446/tcp` |
| **Start VR** stays grey | Enter the PIN first |
| "Another operator is connected" | Close the page on the other device |
| An arm does not follow | Release the grip once, keep the controller in the headset's view and grip again |
| The robot stops now and then | Use 5 GHz Wi-Fi close to the access point; measure it with `--check` (above) |

[More problems and solutions](docs/webxr.md#troubleshooting)

---

## More

| | |
| --- | --- |
| [docs/webxr.md](docs/webxr.md) | first run step by step, body tracking, what stops the robot, security, hotspot, offline installation, your own program |
| [docs/unity.md](docs/unity.md) | the Unity app instead of the browser |
| [docs/how-it-works.md](docs/how-it-works.md) | how torso and arms are commanded through the SDK |
| [tools/stereo_view_test](tools/stereo_view_test/README.md) | judge a 180° stereo camera view in the headset, without a robot |

**Compatibility**: RB-Y1 Model A and M, [RB-Y1 SDK](https://github.com/RainbowRobotics/rby1-sdk) 0.9.0 or newer,
Meta Quest 3. Other WebXR headsets with two controllers may work, untested. The Unity app also runs on Quest 2.

**Tests** need neither a robot nor a headset. Without Playwright the browser tests are skipped. Some tests download
the robot model of the RB-Y1 SDK; `RBY1_URDF_DIR` names a local copy of its `models` folder instead.

```bash
venv/bin/pip install pytest playwright && venv/bin/playwright install chromium
venv/bin/pytest tests
```

# WebXR teleoperation

```
headset browser --HTTPS/WSS, port 8446--> webxr_bridge.py --UDP on the same PC--> main.py --gRPC--> robot
```

`main.py --webxr` starts and stops the bridge by itself. The page is served by your PC; the headset needs no internet.

## Check the headset first

This needs no robot and moves nothing.

```bash
venv/bin/python python/webxr_bridge.py --check
```

Open the address in the headset, press **Start VR**, and look at the terminal. A line appears every 5 seconds:

```
 72.0 frames/s | gap ms p50 14 p99 21 max 35 | age ms p50 6 p99 15 | right pose OK (ray -45.0, +7.0 deg) | left pose OK (...)
```

| Value | Good | Otherwise |
| --- | --- | --- |
| `frames/s` | 72 or more | the headset or the network is overloaded |
| `gap ... max` | below 200 ms | the robot stops at longer gaps. Use 5 GHz Wi-Fi close to the access point |
| `pose` | `OK` | `UNEXPECTED`: another controller type or browser. Arms may move at a tilt; do not move a robot, report it |

Then squeeze a grip, move the hand about 30 cm forward and release. The headset shows how the arm would have moved, as `[forward, left, up]`. The arm moves relative to how the controller is held when you squeeze, so a tilted controller gives a tilted motion.

Take the headset off, or open its menu: `input paused` must appear. `input paused: no input` while you wear it means that the network stalled.

`--log FILE` writes every frame as one JSON line, for a closer look.

## Measure body tracking

Body tracking gives the operator's chest, shoulders and elbows. Browsers do not say how good these poses are: they may be seen by the cameras, or only guessed from the head and the hands. This guided measurement finds out. It needs no robot and moves nothing. `main.py` does not use the body yet.

**You need** a Quest 3 or 3S (other models have no cameras for the upper body), its browser in version 40.1 or newer, a phone with an inclinometer app, and best a second person who reads the phone.

**The room**: stand at least 1 m away from desks and walls, in good light. Only one exercise uses a wall to lean on. Stand upright when the measurement begins: the headset estimates your height in the first seconds. If the body looks wrong, press the Meta button twice to reset it.

1. Browser 154.0 added a flag for high-fidelity body tracking. Open `chrome://flags` in the headset's browser, search for "body tracking", set it, and restart the browser.
2. Start the measurement and say how the flag is set. It uses an `ar` session as teleoperation does, unless you add `--session vr`.

   ```bash
   venv/bin/python python/webxr_bridge.py --check --body --high_fidelity_flag on
   ```

3. Open the address, allow body tracking when the browser asks, and press **Start VR**. The panel shows one exercise after the other: take the pose, press **A**, hold still until the next text appears. An exercise that was not done as shown is asked for again.
4. Tie the phone to the chest for "Lean", and to the upper arm for "elbow". The terminal says when to read it. Note the change from start to end for each repeat.
5. The table appears in the terminal, and all frames are in `body_check_<date>.jsonl`. That file records a person's movements: do not publish it. Stop the program and print the table again with the phone's values:

   ```bash
   venv/bin/python python/body_check.py body_check_<date>.jsonl \
     --reference lean_head_down=31,30,29 --reference lean_gaze_ahead=28,30,30 \
     --reference elbow_right=42,40,41 --reference elbow_left=40,41,43
   ```

| Check | Exercise | Limit (proposed) |
| --- | --- | --- |
| controllers | press every button, push both sticks; tracking while operating | all seen, pose as without body tracking, tracked in 99 % of the frames |
| dropouts | operate for 1 minute | body in 99 % of the frames, longest gap below 0.2 s |
| bones | all | upper arm and forearm length change by 10 % at most |
| chest: jitter | lean against a wall for 10 s | 5 mm and 1° around the 1 s average |
| chest: nodding | tilt only the head | chest tilts less than 5° |
| chest: reaching | reach forward, trunk still | chest moves less than 3 cm and tilts less than 5° |
| chest: lean | lean forward by about 30°, looking down and looking ahead | within 7° of the phone |
| shoulder: reaching | the same as chest: reaching | shoulder moves less than 5 cm |
| shoulder: straight arm | stretch both arms forward | 0.45 to 0.85 m from shoulder to controller, at most 3 cm between repeats |
| elbow | raise the elbow, the hand stays | at least 60 % of the phone |

Every exercise is done three times. The 0.5 s before and after a press of A do not count. A body that does not change at all for 0.2 s counts as missing: a browser may repeat the last pose after the tracking was lost.

Then compare:

- the flag `on` and `off`, and `--session ar` and `--session vr`. Only `ar` decides, because in `vr` the operator does not see the robot;
- `ar` three times, each with VR started anew;
- after 20 minutes of use, and after taking the headset off and on. Press **A** on the last panel to measure again in the same session. `--run N` of `body_check.py` chooses one of several measurements in a file.

In developer mode, note this line for each measurement as well. It should show whether the headset uses its cameras (IOBT) for the body. Whether it also does so for the browser is not confirmed.

```bash
adb shell dumpsys activity service com.oculus.bodyapiservice.BodyAPIService | grep IOBT
```

| Panel | Meaning |
| --- | --- |
| "Body not available" | the browser is too old, body tracking was not allowed, or the headset has none |
| "Body lost" | body tracking works, but not at this moment. Move away from desks and walls |

`--body` also works without `--check`: the packets then contain the body for your own program (see [below](#use-the-bridge-with-your-own-program)). `main.py` will use it later.

## First run with a robot

Add one thing at a time, with the emergency stop in your hand:

1. `--dry_run`: the robot is read, but not powered. Check the panel in the headset.
2. `--disable left_arm,torso,base`: only the right arm follows. **A still moves torso, both arms and head to the ready pose**, so keep the whole range clear at every step.
3. `--disable torso,base`: both arms.
4. Everything. `--base_speed` limits the mobile base.
5. `--torso_all_directions`: the torso also follows the head forward, backward and sideways. Let go of a grip before you walk, or the torso goes with you to the end of its range.

## Start at boot

```bash
PYTHON=venv/bin/python scripts/install_autostart.sh --rby1_model m   # any main.py options
```

The page is then ready after every boot of the UPC, with the same PIN each time. The robot stays unpowered until you log in and press **Start VR**. When the robot loses power or faults, the program starts again on its own: log in and press **Start VR** again. Anyone who knows the PIN and reaches the page can move the robot; delete `~/.rby1_webxr/pin` and restart the service for a new one.

## With the robot's hotspot

The robot forwards its hotspot to the UPC, so no access point is needed. Connect the headset to the hotspot (the SSID is on the robot's web page) and open `https://192.168.30.2:8446`. The headset may warn that this Wi-Fi has no internet; stay connected. The hotspot replaces the robot's Wi-Fi connection while it is on. Choose its 5 GHz band where the robot can use it.

## What stops the robot

| Event | Arms and torso | Base |
| --- | --- | --- |
| Right B | control stream ends | stops |
| Headset off or menu open, page closed, no data for 0.2 s | hold their pose | slows to a stop |
| Controller not tracked | that arm and the torso hold their pose and follow again only after a new squeeze | stick still works |
| `main.py` ends or hangs | command expires | command expires after 0.5 s |
| Left X held for 1 s | **48 V motor power is cut** | **cut** |

None of this replaces the emergency stop.

## Security

- The page uses HTTPS with a certificate that is created once per PC in `~/.rby1_webxr`. Browsers do not know it, hence the warning. To use your own, replace `cert.pem` and `key.pem` there.
- A new 6-digit PIN is made at each start. After 5 wrong PINs, logins are blocked for one minute.
- One operator at a time. Another one can connect once the first page is closed.

## Installation without internet

On a PC with internet and the same CPU type, Python version and operating system:

```bash
pip download -r python/requirements.txt -d wheels
```

Copy the repository with `wheels/` to the robot's UPC, then:

```bash
python3 -m venv venv
venv/bin/pip install --no-index --find-links wheels -r python/requirements.txt
```

## Troubleshooting

| Problem | Solution |
| --- | --- |
| The address does not open | Type it with `https://`. Same network? Open the port: `sudo ufw allow 8446/tcp`. Guest networks often block devices from each other. |
| Several addresses are printed | Use the one in the headset's network. |
| "This browser has no WebXR" | Open the page in the headset, with `https://`. |
| Start VR stays grey | Enter the PIN first. |
| "Another operator is connected" | Close the other page. |
| "Robot program is not running" | `webxr_bridge.py` was started alone. Use `main.py --webxr`. |
| "could not start: ... address already in use" | Another copy is running, or choose another `--webxr_port`. |
| "MOTOR POWER IS NOT CUT" | The hold was interrupted. Release X and hold it again. |
| An arm does not follow | Release the grip once, keep the controller in the headset's view and squeeze again. |

## Use the bridge with your own program

`webxr_bridge.py` speaks the Unity app's protocol. Send `{"ip": "127.0.0.1", "port": 5005}` to UDP `127.0.0.1:6000` every 0.5 s, and it sends JSON packets to that port. An optional `"status"` object tells the headset what to show: `{"state": "starting" | "ready_pose" | "press_a" | "teleoperation", "right": bool, "left": bool, "torso": bool, "dry_run": bool}`, and optionally `"note"`, a line of text below them. Without a state it shows teleoperation. With `--body`, a packet also has `"body"`: `[x, y, z, qx, qy, qz, qw]` for each of nine joints. The key is missing while there is no body. See [`vr_input.py`](../python/vr_input.py) for the packet format and the safety rules a receiver should keep.

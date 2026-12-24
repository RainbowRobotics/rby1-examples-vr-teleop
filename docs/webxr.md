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

`webxr_bridge.py` speaks the Unity app's protocol. Send `{"ip": "127.0.0.1", "port": 5005}` to UDP `127.0.0.1:6000` every 0.5 s, and it sends JSON packets to that port. An optional `"status"` object tells the headset what to show: `{"state": "starting" | "ready_pose" | "press_a" | "teleoperation", "right": bool, "left": bool, "torso": bool, "dry_run": bool}`, and optionally `"note"`, a line of text below them. Without a state it shows teleoperation. See [`vr_input.py`](../python/vr_input.py) for the packet format and the safety rules a receiver should keep.

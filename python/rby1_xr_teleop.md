# `rby1_xr_teleop/` is a copy

It is the teleoperation core of [rby1-lerobot](https://github.com/RainbowRobotics/rby1-lerobot), directory `rby1-xr-teleop/rby1_xr_teleop`: controllers, headset and tracked body go in, robot targets come out. It needs only NumPy and SciPy. [`rby1_xr_teleop.json`](rby1_xr_teleop.json) names the commit and the SHA-256 of every file.

**Why a copy.** The core is not on PyPI, and this program installs with one `pip install -r requirements.txt`, also on a robot computer without internet. A fixed commit also means that the robot's behaviour changes only when somebody decides to take a newer core.

**Do not edit it here.** `tests/test_xr_core_copy.py` fails if a file is edited, added or removed. Change the core in rby1-lerobot, then refresh the copy:

```bash
python tools/update_xr_core.py /path/to/rby1-lerobot <commit>
python -m pytest -q tests
```

The core's own tests are copied with it, to `tests/xr_core/`. `tests/test_xr_core_facts.py` checks the behaviour this program relies on. If it fails after a refresh, adapt the program first; do not just change the test.

**Python.** rby1-lerobot declares Python 3.11 or newer for the package. The tests here run it on 3.10 as well, which the robot computer has.

**Licence.** Apache-2.0, as declared in the package's `pyproject.toml`, unmodified. The text is in [`LICENSE`](../LICENSE).

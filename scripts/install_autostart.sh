#!/bin/bash
# Starts the WebXR teleoperation at every boot of this computer, for example the robot's UPC.
# Usage: PYTHON=venv/bin/python scripts/install_autostart.sh --rby1_model m [other main.py options]
# The robot stays unpowered until an operator logs in and presses Start VR. The PIN is the same every time.
set -euo pipefail
name=webxr-teleop
source_dir=$(dirname "$(readlink -f "$0")")/../python
source_dir=$(readlink -f "$source_dir")
python=$(command -v "${PYTHON:-python3}")
[[ $python == /* ]] || python=$PWD/$python
unit_dir=~/.config/systemd/user

for path in "$source_dir" "$python" "$@"; do
  [[ $path != *[[:space:]%\$\"\\]* ]] || { echo "Not supported in a service: $path"; exit 1; }
done
"$python" "$source_dir/main.py" --webxr --keep_pin "$@" --help >/dev/null

mkdir -p "$unit_dir"
cat > "$unit_dir/$name.service" <<UNIT
[Unit]
Description=RB-Y1 WebXR teleoperation
StartLimitIntervalSec=0

[Service]
WorkingDirectory=$source_dir
ExecStart=$python main.py --webxr --keep_pin $*
Environment=PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
KillSignal=SIGINT
TimeoutStopSec=10
# The program ends when the robot loses power or faults. A new start waits for the operator again.
Restart=always
RestartSec=3

[Install]
WantedBy=default.target
UNIT

# Without it the service would wait for a login on this computer.
loginctl enable-linger "$USER" || echo "Run once: sudo loginctl enable-linger $USER"
systemctl --user daemon-reload
systemctl --user enable "$name"
systemctl --user restart "$name"
for _ in $(seq 40); do [ -s ~/.rby1_webxr/pin ] && break; sleep 0.5; done
echo "PIN: $(cat ~/.rby1_webxr/pin)   (kept in ~/.rby1_webxr/pin)"
echo "Log: journalctl --user-unit $name -f"
echo "Off: systemctl --user disable --now $name"

"""A running webxr_bridge.py and a scripted page, for tests without a browser."""
import asyncio
import json
import re
import socket
import subprocess
import sys
import time

from fake_robot import PYTHON_DIR


def free_port(kind=socket.SOCK_STREAM):
    with socket.socket(socket.AF_INET, kind) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class BridgeProcess:
    """HOME points to a temporary directory: the certificate must not touch the user's."""

    def __init__(self, home, *options):
        self.port, self.handshake_port = free_port(), free_port(socket.SOCK_DGRAM)
        self.process = subprocess.Popen(
            [sys.executable, "-u", str(PYTHON_DIR / "webxr_bridge.py"), "--host", "127.0.0.1", "--port", str(self.port),
             "--handshake_port", str(self.handshake_port), "--exit_with_parent", *options],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env={"HOME": str(home), "PATH": ""})
        self.output, self.pin = "", None
        while "PIN" not in self.output:
            line = self.process.stdout.readline()
            assert line, f"the bridge did not start:\n{self.output}"
            self.output += line
        found = re.search(r"PIN: (\d{6})", self.output)
        self.pin = found and found[1]
        self.url = f"https://127.0.0.1:{self.port}"

    def stop(self):
        self.process.stdin.close()
        self.process.wait(5)


class RobotSide:
    """main.py's end of the link: announces itself and collects packets."""

    def __init__(self, handshake_port):
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.bind(("127.0.0.1", 0))
        self.bridge = ("127.0.0.1", handshake_port)

    def announce(self, **status):
        ip, port = self.socket.getsockname()
        self.socket.sendto(json.dumps({"ip": ip, "port": port, "status": status}).encode(), self.bridge)

    def packets(self, seconds):
        """Everything that arrives during this time, after what was still queued."""
        self.socket.settimeout(0)
        try:
            while True:
                self.socket.recv(4096)
        except BlockingIOError:
            pass
        received, end = [], time.monotonic() + seconds
        while (left := end - time.monotonic()) > 0:
            self.socket.settimeout(left)
            try:
                received.append(json.loads(self.socket.recv(4096)))
            except (socket.timeout, BlockingIOError):
                break
        return received


class ScriptedPage:
    def __init__(self, http, url):
        self.http, self.url = http, url
        self.socket, self.tick, self.robot = None, None, None

    async def connect(self, origin=None, **hello):
        self.socket = await self.http.ws_connect(self.url + "/ws", origin=origin or self.url, ssl=False)
        await self.socket.send_json(hello)
        return await self.socket.receive_json(timeout=3)

    async def frame(self, hands, age=0.0, **extra):
        """Reads the ticks so far, then sends one frame that is `age` seconds old."""
        while True:
            try:
                message = await self.socket.receive_json(timeout=0.002)
            except asyncio.TimeoutError:
                break
            if message["type"] == "tick":
                self.tick, self.robot = [message["id"], time.monotonic() * 1000], message["robot"]
        await self.socket.send_json({"type": "frame", "time": (time.monotonic() - age) * 1000, "tick": self.tick,
                                     "head": None, "hands": hands, **extra})

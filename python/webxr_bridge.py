"""Serves the WebXR page and passes the operator's input on to main.py.

    headset browser --HTTPS/WSS--> this program --UDP on this PC--> main.py

`python main.py --webxr` starts it. It also runs on its own:
    python webxr_bridge.py --check      test headset, network and controller pose without a robot
    python webxr_bridge.py --check --body    measure the headset's body tracking
    python webxr_bridge.py              serve any program that speaks the Unity app's protocol
"""
import argparse
import asyncio
import json
import logging
import re
import secrets
import socket
import ssl
import sys
import threading
import time
from pathlib import Path

from aiohttp import WSMsgType, web

from body_check import BodyCheck
from webxr_certificate import ensure_certificate, ensure_pin, new_pin
from webxr_check import HeadsetCheck
from webxr_packet import MALFORMED_FRAME, MAX_FRAME_AGE_S, FrameClock, PacketConverter, device_poses, parse_wear

PAGE = Path(__file__).with_name("webxr_page") / "index.html"
HANDSHAKE_PORT = 6000
TICK_PERIOD_S = 0.05
ROBOT_LOST_AFTER_S = 1.5
LOGIN_TIMEOUT_S = 10.0
REPORT_PERIOD_S = 1.0
ROBOT_STATES = {"starting": "robot is starting", "ready_pose": "moving to the ready pose",
                "press_a": "ready, right A starts", "stalled": "no answer from its program"}
# What the page signals and the robot's state does not say.
SIGNALS = {"lost": "connection or tracking lost", "back": "it is back. Release the grips, then squeeze again",
           "powerOff": "the motor power is being cut",
           "powerOffIgnored": "the motor power is not cut. Release X, then hold it again"}
PAGE_HEADERS = {
    "Cache-Control": "no-store",
    "Content-Security-Policy": "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                               "connect-src 'self'; img-src data:; frame-ancestors 'none'; base-uri 'none'",
}


class Logins:
    """A PIN for the first connection, a token for reconnecting after a Wi-Fi drop."""

    MAX_FAILURES = 5
    LOCKED_FOR_S = 60.0

    def __init__(self, pin):
        self.pin = pin
        self._tokens = set()
        self._failures = 0
        self._locked_until = 0.0

    def login(self, hello, now):
        """Returns (token, None) or (None, reason)."""
        token = hello.get("token")
        if isinstance(token, str) and token in self._tokens:
            return token, None
        if self.pin is not None:
            if now < self._locked_until:
                return None, "locked"
            if "pin" not in hello:  # the page's first try, or its token from before a restart
                return None, "pin"
            if not secrets.compare_digest(str(hello["pin"]).encode(), self.pin.encode()):
                self._failures += 1
                if self._failures >= self.MAX_FAILURES:
                    self._failures, self._locked_until = 0, now + self.LOCKED_FOR_S
                return None, "pin"
            self._failures = 0
        token = secrets.token_urlsafe(24)
        self._tokens.add(token)
        return token, None


class RobotLink(asyncio.DatagramProtocol):
    """The UDP side. main.py announces its address and state every half second."""

    def __init__(self, muted=False):
        self._muted = muted
        self.transport = None
        self._target = None
        self._status = None
        self._heard_at = None

    def connection_made(self, transport):
        self.transport = transport

    def datagram_received(self, data, sender):
        try:
            message = json.loads(data)
            self._target = str(message["ip"]), int(message["port"])
            self._status = message.get("status") or {}
        except (ValueError, KeyError, TypeError, AttributeError):
            return
        self._heard_at = time.monotonic()

    def error_received(self, error):
        logging.debug(f"UDP error: {error}")  # main.py is not running (yet)

    def send(self, packet):
        if self._target is not None and not self._muted:
            self.transport.sendto(json.dumps(packet).encode(), self._target)

    @property
    def status(self):
        """None while no robot program is running."""
        if self._heard_at is None or time.monotonic() - self._heard_at > ROBOT_LOST_AFTER_S:
            return None
        return self._status


class RobotReport:
    """The robot's state and notes in the terminal: a headset around the neck shows its panel to nobody."""

    def __init__(self):
        self._line, self._printed_at = None, float("-inf")

    def update(self, status, now):
        line = self.describe(status)
        # A note may come and go with every movement.
        if line != self._line and now - self._printed_at >= REPORT_PERIOD_S:
            self._line, self._printed_at = line, now
            logging.info(f"Robot: {line}")

    @staticmethod
    def signal(event):
        if event in SIGNALS:
            logging.info(f"Robot: {SIGNALS[event]}")

    @staticmethod
    def describe(status):
        if not isinstance(status, dict):
            return "its program is not running"
        state = "stopped" if status.get("stopped") else ROBOT_STATES.get(status.get("state"), "teleoperation")
        return f"{state}. {status['note']}" if status.get("note") else state


class Operator:
    """One authenticated connection of the page."""

    def __init__(self, socket, token):
        self.socket, self.token = socket, token
        self.clock = FrameClock()
        self.heard = None  # time of the last frame, on the page's clock
        self.wear = "head"


class Bridge:
    def __init__(self, robot, logins, check=None, frame_log=None, page_options=None):
        self.robot, self.logins = robot, logins
        self.page_options = page_options or {}  # sent with the welcome: "body", "neck", "check" and "session"
        self.check, self.frame_log = check, frame_log
        self.converter = PacketConverter(body_tracking=bool(self.page_options.get("body")))
        self.robot_report = RobotReport()
        self.operator = None
        self._fresh_at = None

    async def websocket(self, request):
        # Keeps other web pages from connecting through the operator's browser.
        if request.headers.get("Origin") != f"https://{request.host}":
            raise web.HTTPForbidden(text="cross-origin")
        ws = web.WebSocketResponse(heartbeat=2.0, compress=False, max_msg_size=8192)
        await ws.prepare(request)
        operator = await self._admit(ws)
        if operator is None:
            return ws
        logging.info(f"Operator connected from {request.remote}")
        if self.check:
            self._log(self.check.describe(request.headers.get("User-Agent", "")))
        try:
            async for message in ws:
                if self.operator is not operator:
                    break
                if message.type is WSMsgType.TEXT:
                    self._receive(operator, message.data)
        finally:
            if self.operator is operator:
                self.operator = None
                self._pause("connection closed")
                logging.info("Operator disconnected")
        return ws

    async def _admit(self, ws):
        try:
            hello = await ws.receive_json(timeout=LOGIN_TIMEOUT_S)
            token, refusal = self.logins.login(hello, time.monotonic())
        except (asyncio.TimeoutError, *MALFORMED_FRAME):
            token, refusal = None, "pin"
        current = self.operator
        if token is not None and current is not None and not current.socket.closed and current.token != token:
            token, refusal = None, "busy"
        if token is None:
            await ws.send_json({"type": "refused", "reason": refusal})
            await ws.close()
            return None
        self.operator = Operator(ws, token)
        self._pause("new connection")
        if current is not None:  # the same page reconnected before its old connection timed out
            asyncio.ensure_future(current.socket.close())
        await ws.send_json({"type": "welcome", "token": token, **self.page_options})
        return self.operator

    def _receive(self, operator, text):
        now, message = time.monotonic(), None
        try:
            message = json.loads(text)
            if message["type"] == "paused":
                self._pause(str(message.get("reason"))[:40])
                return
            if message["type"] == "signal":
                if not self.check:
                    self.robot_report.signal(message["event"])
                return
            age = operator.clock.age(message, now)
            fresh = age <= MAX_FRAME_AGE_S and self._offers(parse_wear(message))
            packet = self.converter.convert(message, now) if fresh else self.converter.pause(message)
        except MALFORMED_FRAME as error:
            logging.debug(f"Ignoring a malformed frame: {error!r}")
            # Without body tracking the packets stay as they were: the link is lost 0.2 s after the last good frame.
            if self.page_options.get("body") and isinstance(message, dict) and message.get("type") == "frame":
                self._pause("a frame cannot be read", self.converter.pause_for_unreadable(message))
            return
        if fresh:
            self._fresh_at = now
        self.robot.send(packet)
        operator.heard = message["time"]
        if parse_wear(message) != operator.wear:
            operator.wear = parse_wear(message)
            logging.info(f"The headset is now {'around the neck' if operator.wear == 'neck' else 'on the face'}")
            if not self._offers(operator.wear):
                logging.warning("This needs --body_tracking. The input is ignored, except right B.")
        self._measure(message, now, age)

    def _measure(self, message, now, age):
        """For the check and the log. The robot already has the frame, so what is malformed costs only this."""
        try:
            if None in device_poses(message).values():
                return
            if self.check:
                self.check.add(message, now, age)
        except MALFORMED_FRAME as error:
            logging.debug(f"Not measured: {error!r}")
            return
        label = self.check.label if self.check else None
        self._log({"received": now, "age": age, **message, **({"check": label} if label else {})})

    def _offers(self, wear):
        """A page that outlived a restart of this program may still go on with what the last one offered."""
        return wear == "head" or bool(self.page_options.get("neck"))

    def _log(self, record):
        if self.frame_log and record:
            self.frame_log.write(json.dumps(record) + "\n")

    def _pause(self, reason, packet=None):
        if self._fresh_at is not None:
            self._fresh_at = None
            logging.info(f"Input paused: {reason}")
            if self.check:
                self._log(self.check.event(reason))
        self.robot.send(packet or self.converter.pause())

    async def run(self):
        """Tells the page the robot's state and the robot when the page has gone silent."""
        while True:
            await asyncio.sleep(TICK_PERIOD_S)
            now = time.monotonic()
            if self._fresh_at is None or now - self._fresh_at > MAX_FRAME_AGE_S:
                self._pause("no input")
            operator = self.operator
            if operator is None or operator.socket.closed:
                continue
            status = {"state": "check", "message": self.check.message} if self.check else self.robot.status
            if operator.wear == "neck" and not self.check:
                self.robot_report.update(status, now)
            try:
                # A stalled connection must not stall this loop.
                await asyncio.wait_for(operator.socket.send_json(
                    {"type": "tick", "id": operator.clock.tick(now), "robot": status, "heard": operator.heard,
                     "power_off": self.converter.power_off_progress}), TICK_PERIOD_S)
            except (asyncio.TimeoutError, ConnectionError, RuntimeError):
                pass


class HttpsListener:
    """Serves HTTPS and sends browsers that ask for http:// on the same port to https://.

    An address typed without "https://" would otherwise end in an empty error page.
    """

    TLS_HANDSHAKE = b"\x16"
    FIRST_BYTE_TIMEOUT_S = 10.0
    POLL_PERIOD_S = 0.01

    def __init__(self, host, port, server, tls):
        self._socket = socket.create_server((host, port), backlog=128)
        self._socket.setblocking(False)
        self._server, self._tls = server, tls
        self._connections = set()

    async def run(self):
        loop = asyncio.get_running_loop()
        try:
            while True:
                try:
                    connection, _ = await loop.sock_accept(self._socket)
                except OSError as error:  # aborted by the client, or out of file descriptors
                    logging.debug(f"Connection not accepted: {error}")
                    await asyncio.sleep(0.1)
                    continue
                task = asyncio.ensure_future(self._serve(connection))
                self._connections.add(task)
                task.add_done_callback(self._connections.discard)
        finally:
            self._socket.close()
            for task in self._connections:
                task.cancel()

    async def _serve(self, connection):
        loop = asyncio.get_running_loop()
        connection.setblocking(False)
        handed_over = False
        try:
            first = await asyncio.wait_for(self._peek(connection), self.FIRST_BYTE_TIMEOUT_S)
            if first == self.TLS_HANDSHAKE:
                handed_over = True
                await loop.connect_accepted_socket(self._server, connection, ssl=self._tls)
            elif first:
                request = await loop.sock_recv(connection, 4096)
                await loop.sock_sendall(connection, self._redirect(request))
        except (OSError, asyncio.TimeoutError) as error:  # includes a refused certificate
            logging.debug(f"Connection failed: {error!r}")
        finally:
            if not handed_over:
                connection.close()

    async def _peek(self, connection):
        while True:  # polled: no event loop can wait for data without consuming it on every system
            try:
                return connection.recv(1, socket.MSG_PEEK)
            except BlockingIOError:
                await asyncio.sleep(self.POLL_PERIOD_S)

    @staticmethod
    def _redirect(request):
        host = re.search(rb"\r\nHost: *([\w.:\[\]-]+)\r\n", request, re.IGNORECASE)
        if host is None:
            return b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        return (b"HTTP/1.1 307 Temporary Redirect\r\nLocation: https://" + host[1]
                + b"/\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")


def local_addresses():
    """IPv4 addresses the headset may reach. Containers' virtual networks are left out."""
    addresses = []
    if sys.platform == "linux":
        import fcntl
        import struct

        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            for _, name in socket.if_nameindex():
                if name.startswith(("lo", "docker", "br-", "veth", "virbr")):
                    continue
                try:
                    reply = fcntl.ioctl(probe, 0x8915, struct.pack("256s", name.encode()[:15]))  # SIOCGIFADDR
                    addresses.append(socket.inet_ntoa(reply[20:24]))
                except OSError:
                    pass  # interface without an IPv4 address
    else:
        addresses = [a for a in socket.gethostbyname_ex(socket.gethostname())[2] if not a.startswith("127.")]
    return addresses


def page_options(args):
    """What the page has to ask the operator or the headset for."""
    options = {"body": True} if args.body else {}
    if args.body != args.check:  # the measurement of --check --body needs the headset on the face
        options["neck"] = True
        if args.check:  # the page tells how to drive the robot otherwise
            options["check"] = True
    if args.session:
        options["session"] = args.session
    return options


def print_instructions(addresses, port, pin):
    print("\n  Open one of these addresses in the headset's browser:")
    for address in addresses or ["<IP address of this PC>"]:
        print(f"    https://{address}:{port}")
    print("  The browser warns about the certificate once: choose Advanced, then Proceed.")
    print(f"  PIN: {pin}\n" if pin else "  No PIN: anyone on this network can move the robot.\n", flush=True)


async def serve(args):
    addresses = local_addresses()
    certificate, key = (args.cert, args.key) if args.cert else ensure_certificate(addresses)
    tls = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    tls.load_cert_chain(certificate, key)
    pin = None if args.no_pin else ensure_pin() if args.keep_pin else new_pin()
    stopped = asyncio.Event()
    if args.exit_with_parent:
        loop = asyncio.get_running_loop()
        threading.Thread(target=lambda: (sys.stdin.read(), loop.call_soon_threadsafe(stopped.set)),
                         daemon=True).start()

    _, robot = await asyncio.get_running_loop().create_datagram_endpoint(
        # A headset check must not move a robot whose program happens to be started meanwhile.
        lambda: RobotLink(muted=args.check), local_addr=("127.0.0.1", args.handshake_port))
    frame_log = open(args.log, "w") if args.log else None
    check = None
    if args.check:
        check = BodyCheck(args.high_fidelity_flag, args.log) if args.body else HeadsetCheck()
    bridge = Bridge(robot, Logins(pin), check, frame_log, page_options(args))

    async def page(_):
        return web.FileResponse(PAGE, headers=PAGE_HEADERS)

    app = web.Application()
    app.router.add_get("/", page)
    app.router.add_get("/ws", bridge.websocket)
    runner = web.AppRunner(app, access_log=None, shutdown_timeout=1.0)
    await runner.setup()
    listener = HttpsListener(args.host, args.port, runner.server, tls)
    print_instructions(addresses, args.port, pin)
    work = asyncio.gather(bridge.run(), listener.run())
    try:
        await asyncio.wait([work, asyncio.ensure_future(stopped.wait())], return_when=asyncio.FIRST_COMPLETED)
        if work.done():
            work.result()  # raises what ended it
    finally:
        work.cancel()
        robot.send(bridge.converter.pause())
        await runner.cleanup()
        if frame_log:
            frame_log.close()


def parse_args(arguments=None):
    parser = argparse.ArgumentParser(description="WebXR page and bridge for RB-Y1 teleoperation")
    parser.add_argument("--port", type=int, default=8446, help="HTTPS port (default: 8446)")
    parser.add_argument("--host", default="0.0.0.0", help="address to serve on (default: all)")
    parser.add_argument("--no_pin", action="store_true", help="let anyone on the network move the robot")
    parser.add_argument("--keep_pin", action="store_true", help="use the same PIN every time (~/.rby1_webxr/pin)")
    parser.add_argument("--check", action="store_true", help="report headset, network and pose; no robot needed")
    parser.add_argument("--body", action="store_true",
                        help="ask the headset for body tracking, for main.py --body_tracking; with --check it measures "
                             "the quality of the tracking")
    parser.add_argument("--session", choices=["ar", "vr"],
                        help="WebXR session type, to compare them with --check (default: ar if the headset has it)")
    parser.add_argument("--high_fidelity_flag", choices=["on", "off"],
                        help="with --check --body: the state of the browser's body tracking flag, to be recorded")
    parser.add_argument("--log", metavar="FILE", help="write every received frame as one JSON line")
    parser.add_argument("--cert", metavar="FILE", help="your own certificate instead of the generated one")
    parser.add_argument("--key", metavar="FILE", help="private key for --cert")
    parser.add_argument("--handshake_port", type=int, default=HANDSHAKE_PORT,
                        help="UDP port on which the robot program announces itself (default: 6000)")
    parser.add_argument("--exit_with_parent", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(arguments)
    if bool(args.cert) != bool(args.key):
        parser.error("--cert and --key belong together")
    if args.high_fidelity_flag and not (args.check and args.body):
        parser.error("--high_fidelity_flag needs --check --body")
    if args.check and args.body and not args.log:
        # Ten minutes of the operator's work, and needed again for the inclinometer readings.
        args.log = time.strftime("body_check_%Y%m%d_%H%M%S.jsonl")
    return args


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)-8s - %(message)s")
    if sys.platform == "win32" and sys.version_info < (3, 12):
        # The default loop stops receiving UDP after one packet to a closed port.
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    try:
        asyncio.run(serve(parse_args()))
    except KeyboardInterrupt:
        pass
    except OSError as error:
        sys.exit(f"The WebXR bridge could not start: {error}")


if __name__ == "__main__":
    main()

"""Streams a 180 degree stereo video to the headset's browser and measures how late it is drawn.

    python make_video.py    # once: renders the test scene
    python server.py        # then open the printed address in the headset

It never talks to a robot. Run it on the computer that would hold the camera, over the same Wi-Fi.
"""
import argparse
import asyncio
import csv
import json
import ssl
import struct
import sys
import time
from collections import deque
from pathlib import Path

from aiohttp import WSMsgType, web

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "python"))
from webxr_bridge import HttpsListener, local_addresses  # noqa: E402
from webxr_certificate import ensure_certificate  # noqa: E402

FRAME_HEADER = struct.Struct("<dIB")  # capture time in ms, frame number, keyframe
MAX_BACKLOG_S = 0.15  # an older picture is worth less than waiting for the next keyframe
RESULT_FIELDS = ["time", "client", "video", "drawn_fps", "display_fps", "latency_p50_ms", "latency_p95_ms",
                 "latency_max_ms", "network_ms", "decode_ms", "wait_ms", "missing", "longest_gap_ms", "vr"]


def now_ms():
    return time.monotonic() * 1000


class Video:
    def __init__(self, folder):
        index = json.loads((folder / "index.json").read_text())
        self.frames = index.pop("frames")
        self.description = index
        self.data = (folder / "data.bin").read_bytes()

    def frame(self, number):
        offset, size, keyframe = self.frames[number % len(self.frames)]
        return memoryview(self.data)[offset:offset + size], keyframe


class Viewer:
    """One headset: sends it the chosen video at camera speed and collects its measurements."""

    def __init__(self, videos, ws, name, results):
        self.videos, self.ws, self.name, self.results = videos, ws, name, results
        self.playing = None
        self.next_number = 0
        self.under_way = deque()  # (number, capture time) of frames the page has not confirmed

    async def run(self):
        self.play(next(iter(self.videos)))
        try:
            async for message in self.ws:
                if message.type == WSMsgType.TEXT:
                    await self.handle(json.loads(message.data))
        finally:
            self.playing.cancel()

    async def handle(self, message):
        if message["type"] == "ping":  # lets the page express the capture times in its own clock
            await self.ws.send_json({"type": "pong", "sent": message["sent"], "server": now_ms()})
        elif message["type"] == "received":
            while self.under_way and self.under_way[0][0] <= message["number"]:
                self.under_way.popleft()
        elif message["type"] == "play" and message["name"] in self.videos:
            self.play(message["name"])
        elif message["type"] == "log":
            print(f"{time.strftime('%H:%M:%S')} {self.name} {str(message['text'])[:300]!r}", flush=True)
        elif message["type"] == "stats":
            self.results.add(self.name, message)

    def is_behind(self):
        """Judged by what has arrived: buffers of the kernel and the Wi-Fi hide seconds of late video."""
        return bool(self.under_way) and time.monotonic() - self.under_way[0][1] > MAX_BACKLOG_S

    def play(self, name):
        if self.playing:
            self.playing.cancel()
        self.playing = asyncio.ensure_future(self.stream(self.videos[name]))

    async def stream(self, video):
        try:
            await self.ws.send_json({"type": "video", **video.description, "videos": list(self.videos)})
            # Numbers go on from the last video, so that late confirmations of it cannot match new frames.
            period, start, first = 1 / video.description["fps"], time.monotonic(), self.next_number
            wait_for_keyframe = True
            while True:
                due = start + (self.next_number - first) * period
                await asyncio.sleep(max(0.0, due - time.monotonic()))
                number, self.next_number = self.next_number, self.next_number + 1
                data, keyframe = video.frame(number - first)
                wait_for_keyframe = self.is_behind() or (wait_for_keyframe and not keyframe)
                if not wait_for_keyframe:
                    self.under_way.append((number, due))
                    # The time the camera would have taken the picture, not the time it could be sent.
                    await self.ws.send_bytes(FRAME_HEADER.pack(due * 1000, number, keyframe) + data)
        except ConnectionError:
            pass  # the page is gone; run() ends as well


class Results:
    def __init__(self, path):
        is_new = not path.exists()
        self.file = open(path, "a", newline="")
        self.table = csv.DictWriter(self.file, RESULT_FIELDS, extrasaction="ignore", restval="")
        if is_new:
            self.table.writeheader()

    def add(self, client, stats):
        self.table.writerow({**stats, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "client": client})
        self.file.flush()
        print("{video}: {drawn_fps} fps drawn, latency {latency_p50_ms} ms (95 %: {latency_p95_ms}, max {latency_max_ms}) = "
              "network {network_ms} + decode {decode_ms} + wait {wait_ms}, {missing} missing".format(**stats), flush=True)


def load_videos(folder):
    videos = [Video(index.parent) for index in sorted(folder.glob("*/index.json"))]
    if not videos:
        raise SystemExit("No video yet. Run make_video.py first.")
    videos.sort(key=lambda video: video.description["width"])
    return {video.description["name"]: video for video in videos}


def create_app(videos, results, secure=True):
    async def page(_):
        return web.FileResponse(HERE / "page" / "index.html", headers={"Cache-Control": "no-store"})

    async def websocket(request):
        if request.headers.get("Origin") != f"{'https' if secure else 'http'}://{request.host}":
            raise web.HTTPForbidden()
        ws = web.WebSocketResponse(heartbeat=5.0, compress=False, max_msg_size=8192)
        await ws.prepare(request)
        await Viewer(videos, ws, request.remote, results).run()
        return ws

    app = web.Application()
    app.router.add_get("/", page)
    app.router.add_get("/ws", websocket)
    return app


async def serve(args):
    app = create_app(load_videos(args.videos), Results(args.results), secure=not args.http)
    runner = web.AppRunner(app, access_log=None, shutdown_timeout=1.0)
    await runner.setup()
    try:
        if args.http:
            await web.TCPSite(runner, "127.0.0.1", args.port).start()
            print(f"http://127.0.0.1:{args.port}", flush=True)
            await asyncio.Event().wait()
        addresses = local_addresses()
        tls = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
        tls.load_cert_chain(*ensure_certificate(addresses))
        listener = HttpsListener("0.0.0.0", args.port, runner.server, tls)
        print("Open in the headset's browser:", *(f"  https://{a}:{args.port}" for a in addresses), sep="\n", flush=True)
        await listener.run()
    finally:
        await runner.cleanup()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8447)
    parser.add_argument("--videos", type=Path, default=HERE / "videos", help="folder written by make_video.py")
    parser.add_argument("--results", type=Path, default=HERE / "results.csv", help="measurements are appended here")
    parser.add_argument("--http", action="store_true", help="only for a browser on this computer, without certificate")
    try:
        asyncio.run(serve(parser.parse_args()))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

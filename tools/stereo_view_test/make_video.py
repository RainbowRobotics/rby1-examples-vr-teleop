"""Makes the 180 degree stereo test videos. Without arguments: a scene with known distances and an acuity chart.

    python make_video.py                                              the built-in scene
    python make_video.py --input my.mp4 --projection equirectangular  your own side-by-side recording

Needs: pip install av opencv-python-headless numpy
"""
import argparse
import json
from itertools import islice
from pathlib import Path

import av
import cv2
import numpy as np

HERE = Path(__file__).parent
FPS = 60
SECONDS = 5
KEYFRAME_EVERY = 30  # a receiver that had to skip frames waits at most half a second for a new start
QUALITIES = {"960": (960, 8), "1440": (1440, 18), "1920": (1920, 30)}  # pixels per eye, Mbit/s
LENS_DISTANCE = 0.06
WHITE, DARK = (235, 235, 235), (30, 30, 30)
# (label, distance in m). All look equally large, so only stereo tells which one is nearer.
DISCS = [("1", 0.70), ("2", 0.62), ("3", 0.74), ("4", 0.66), ("5", 0.58)]
ACUITIES = [0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.4]


class Quad:
    """A textured rectangle. x right, y up, -z forward, metres from the middle between the lenses."""

    def __init__(self, centre, right, up, texture):
        self.centre, self.right, self.up = (np.array(v, np.float32) for v in (centre, right, up))
        self.texture = texture


def text(size, lines, foreground=DARK, background=WHITE, scale=2.0):
    image = np.full((*size[::-1], 3), background, np.uint8)
    for number, line in enumerate(lines):
        (width, height), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, scale, int(scale * 3))
        y = int(size[1] * (number + 0.5) / len(lines) + height / 2)
        cv2.putText(image, line, ((size[0] - width) // 2, y), cv2.FONT_HERSHEY_SIMPLEX, scale, foreground,
                    int(scale * 3), cv2.LINE_AA)
    return image


def checker(cells, light, dark, cell=48):
    rows, columns = np.indices((cells[1] * cell, cells[0] * cell)) // cell
    return np.where(((rows + columns) % 2)[..., None], np.uint8(light), np.uint8(dark))


def acuity_chart(distance, width, height, pixels_per_metre=3000):
    """Rows of E in four directions. Acuity 1.0 resolves strokes of one arc minute."""
    image = np.full((int(height * pixels_per_metre), int(width * pixels_per_metre), 3), 245, np.uint8)
    rng, y = np.random.default_rng(1), 60
    for acuity in ACUITIES:
        size = np.radians(5 / 60 / acuity) * distance * pixels_per_metre
        cells = np.zeros((5, 5), np.uint8)
        cells[1::2, 1:] = 1  # the two gaps of the E
        cv2.putText(image, f"{acuity}", (30, int(y + size / 2 + 25)), cv2.FONT_HERSHEY_SIMPLEX, 2.4, DARK, 6, cv2.LINE_AA)
        for column in range(5):
            letter = cv2.resize(np.rot90(cells, rng.integers(4)) * 255, (int(size), int(size)), interpolation=cv2.INTER_NEAREST)
            x = int(330 + column * (size * 1.6 if size > 100 else 160))
            if x + letter.shape[1] < image.shape[1] and y + letter.shape[0] < image.shape[0]:
                image[y:y + letter.shape[0], x:x + letter.shape[1]] = np.where(letter[..., None], 245, 20)
        y += int(size + 70)
    return image


def build_scene():
    wall, floor = checker((10, 5), (196, 190, 178), (178, 172, 160)), checker((12, 12), (120, 126, 134), (92, 98, 106))
    scene = [
        Quad((0, -0.2, -3), (3, 0, 0), (0, 1.3, 0), wall),
        Quad((-3, -0.2, 0), (0, 0, -3), (0, 1.3, 0), checker((10, 5), (170, 188, 196), (152, 170, 178))),
        Quad((3, -0.2, 0), (0, 0, 3), (0, 1.3, 0), checker((10, 5), (196, 176, 170), (178, 158, 152))),
        Quad((0, -1.5, 0), (3, 0, 0), (0, 0, -3), floor),
        Quad((0, 1.1, 0), (3, 0, 0), (0, 0, 3), np.full((8, 8, 3), 225, np.uint8)),
        Quad((0, -0.45, -0.75), (0.7, 0, 0), (0, 0, -0.35), checker((14, 7), (150, 116, 84), (134, 102, 72))),
        Quad((0, 0.42, -2), (0.62, 0, 0), (0, 0.42, 0), acuity_chart(2, 1.24, 0.84)),
    ]
    for label, x, z in (("0.5 m", -0.30, -0.5), ("0.7 m", 0.30, -0.7), ("1.0 m", 0.0, -1.0)):
        half = 0.05
        scene.append(Quad((x, -0.45 + half, z), (half, 0, 0), (0, half, 0), text((256, 256), [label], WHITE, (40, 90, 150), 2.2)))
        scene.append(Quad((x, -0.45 + 2 * half, z - half), (half, 0, 0), (0, 0, -half), np.full((8, 8, 3), (70, 130, 200), np.uint8)))
    for number, (label, distance) in enumerate(DISCS):
        angle = np.radians((number - 2) * 11)
        centre = np.array([np.sin(angle), -0.22, -np.cos(angle)]) * distance
        size = 0.055 * distance
        disc = text((256, 256), [label], DARK, (240, 200, 60), 4)
        mask = np.hypot(*(np.indices((256, 256)) - 127.5)) < 127
        disc = np.dstack([disc, mask.astype(np.uint8) * 255])
        scene.append(Quad(centre, (size, 0, 0), (0, size, 0), disc))
    for angle in (-80, -60, -40, 40, 60, 80):  # how far to the side can it still be read, and in depth?
        a = np.radians(angle)
        scene.append(Quad((1.5 * np.sin(a), 0.1, -1.5 * np.cos(a)), (0.14 * np.cos(a), 0, 0.14 * np.sin(a)), (0, 0.1, 0),
                          text((360, 256), [f"{abs(angle)} deg"], WHITE, (50, 120, 80), 2.2)))
    return scene


def fisheye_rays(size, jitter=(0.0, 0.0)):
    """Equidistant 180 degree lens: the distance from the image centre is proportional to the angle."""
    y, x = np.indices((size, size), dtype=np.float32)
    x, y = (x + 0.5 + jitter[0]) / size * 2 - 1, 1 - (y + 0.5 + jitter[1]) / size * 2
    radius = np.hypot(x, y)
    theta = radius * np.pi / 2
    ratio = np.where(radius > 1e-6, np.sin(theta) / np.maximum(radius, 1e-6), np.pi / 2)
    return np.dstack([x * ratio, y * ratio, -np.cos(theta)]).astype(np.float32), radius


def render(scene, lens_x, size):
    image = np.zeros((size, size, 3), np.float32)
    for jitter in ((-0.25, -0.25), (0.25, -0.25), (-0.25, 0.25), (0.25, 0.25)):
        rays, radius = fisheye_rays(size, jitter)
        nearest = np.full((size, size), np.inf, np.float32)
        colour = np.zeros((size, size, 3), np.uint8)
        for quad in scene:
            offset = quad.centre - np.array([lens_x, 0, 0], np.float32)
            normal = np.cross(quad.right, quad.up)
            with np.errstate(divide="ignore", invalid="ignore"):
                distance = (offset @ normal) / (rays @ normal)
                hit = (distance > 0) & (distance < nearest)
            rows, columns = np.nonzero(hit)
            points = rays[rows, columns] * distance[rows, columns, None] - offset
            u, v = points @ quad.right / (quad.right @ quad.right), points @ quad.up / (quad.up @ quad.up)
            inside = (np.abs(u) < 1) & (np.abs(v) < 1)
            rows, columns, u, v = rows[inside], columns[inside], u[inside], v[inside]
            height, width = quad.texture.shape[:2]
            texel = quad.texture[np.minimum((1 - v) / 2 * height, height - 1).astype(int),
                                 np.minimum((1 + u) / 2 * width, width - 1).astype(int)]
            if texel.shape[1] == 4:
                opaque = texel[:, 3] > 0
                rows, columns, texel = rows[opaque], columns[opaque], texel[opaque, :3]
            nearest[rows, columns] = distance[rows, columns]
            colour[rows, columns] = texel
        colour[radius > 1] = 0
        image += colour
    return (image / 4).astype(np.uint8)


def draw_ball(image, rays, lens_x, centre, radius=0.035):
    """The nearest object of the scene, moving at hand speed: shows judder and lost frames."""
    offset = np.array(centre, np.float32) - np.array([lens_x, 0, 0], np.float32)
    along = rays @ offset
    miss = offset @ offset - along ** 2
    hit = (miss < radius ** 2) & (along > 0)
    points = rays[hit] * (along[hit] - np.sqrt(radius ** 2 - miss[hit]))[:, None] - offset
    light = np.clip(points @ np.array([0.4, 0.8, 0.45], np.float32) / radius, 0, 1) * 0.75 + 0.25
    stripes = np.where((np.arctan2(points[:, 0], points[:, 2]) * 6 / np.pi).astype(int) % 2, 1.0, 0.75)
    image[hit] = (np.array([230, 70, 50]) * (light * stripes)[:, None]).astype(np.uint8)


def scene_frames():
    size = max(pixels for pixels, _ in QUALITIES.values())
    scene, (rays, _) = build_scene(), fisheye_rays(size)
    eyes = [(x, render(scene, x, size)) for x in (-LENS_DISTANCE / 2, LENS_DISTANCE / 2)]
    for number in range(FPS * SECONDS):
        phase = 2 * np.pi * 2 * number / (FPS * SECONDS)
        centre = (0.2 * np.cos(phase), 0.05 + 0.1 * np.sin(phase), -0.42)
        images = []
        for lens_x, background in eyes:
            image = background.copy()
            draw_ball(image, rays, lens_x, centre)
            images.append(image)
        yield np.hstack(images)


def file_frames(path):
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            yield frame.to_ndarray(format="rgb24")


class Encoder:
    """Settings of a live stream: no B-frames, no look-ahead, frames of similar size."""

    def __init__(self, name, width, height, fps, megabits, projection, codec):
        self.folder = HERE / "videos" / name
        self.context = av.CodecContext.create(codec, "w")
        self.context.width, self.context.height, self.context.pix_fmt = width, height, "yuv420p"
        self.context.framerate = fps
        self.context.time_base = 1 / self.context.framerate
        self.context.bit_rate = int(megabits * 1e6)
        self.context.gop_size = KEYFRAME_EVERY
        self.context.max_b_frames = 0
        if codec == "libx264":
            self.context.options = {"preset": "veryfast", "tune": "zerolatency", "profile": "high", "sc_threshold": "0",
                                    "x264-params": f"vbv-maxrate={int(megabits * 1000)}:vbv-bufsize={int(megabits * 1000 / 8)}:repeat-headers=1"}
        else:  # VP8, for browsers without H.264
            self.context.options = {"deadline": "realtime", "cpu-used": "8", "lag-in-frames": "0"}
        self.description = {"name": name, "width": width, "height": height, "fps": float(fps), "megabits": megabits,
                            "projection": projection, "codec": "vp8"}
        self.data, self.frames = bytearray(), []

    def add(self, image):
        size = self.context.width, self.context.height
        if image.shape[1::-1] != size:
            image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        frame = av.VideoFrame.from_ndarray(image, format="rgb24")
        frame.pts = self._number = getattr(self, "_number", -1) + 1
        self._store(self.context.encode(frame))

    def _store(self, packets):
        for packet in packets:
            data = bytes(packet)
            if not self.frames and self.context.name == "libx264":
                start = data.index(b"\x00\x00\x01\x67") + 4  # profile and level of the sequence header
                self.description["codec"] = "avc1." + data[start:start + 3].hex()
            self.frames.append([len(self.data), len(data), bool(packet.is_keyframe)])
            self.data += data

    def close(self):
        self._store(self.context.encode(None))
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / "data.bin").write_bytes(self.data)
        (self.folder / "index.json").write_text(json.dumps({**self.description, "frames": self.frames}))
        seconds = len(self.frames) / self.description["fps"]
        print(f"{self.folder}: {self.description['width']}x{self.description['height']}, {len(self.frames)} frames, "
              f"{len(self.data) * 8 / seconds / 1e6:.1f} Mbit/s, {self.description['codec']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, help="side-by-side 180 degree stereo video, left eye on the left")
    parser.add_argument("--projection", choices=["fisheye", "equirectangular"], default="fisheye",
                        help="of --input; fisheye means an equidistant 180 degree circle that fills each half")
    parser.add_argument("--seconds", type=float, default=10, help="how much of --input to use (default: 10)")
    parser.add_argument("--vp8", action="store_true", help="for a browser without H.264")
    args = parser.parse_args()
    fps, frames, prefix = FPS, scene_frames(), "scene"
    if args.input:
        with av.open(str(args.input)) as container:
            fps = container.streams.video[0].average_rate
        frames, prefix = islice(file_frames(args.input), int(args.seconds * fps)), args.input.stem
    encoders = [Encoder(f"{prefix}_{name}", 2 * pixels, pixels, fps, megabits, args.projection,
                        "libvpx" if args.vp8 else "libx264") for name, (pixels, megabits) in QUALITIES.items()]
    for image in frames:
        for encoder in encoders:
            encoder.add(image)
    for encoder in encoders:
        encoder.close()


if __name__ == "__main__":
    main()

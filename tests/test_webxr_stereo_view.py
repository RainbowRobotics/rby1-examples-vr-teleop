"""tools/stereo_view_test in the emulated headset, with a small video whose halves differ in colour.

Needs Chromium as test_webxr_browser.py does, and `pip install av opencv-python-headless`.
"""
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from test_webxr_browser import Headset
from webxr_client import free_port

pytest.importorskip("av")
pytest.importorskip("cv2")
TOOL = Path(__file__).parents[1] / "tools" / "stereo_view_test"
SIZE = 256
LEFT_EYE, RIGHT_EYE = (200, 40, 40), (40, 40, 200)


@pytest.fixture(scope="module")
def videos(tmp_path_factory):
    sys.path.insert(0, str(TOOL))
    import make_video

    folder = tmp_path_factory.mktemp("stereo")
    make_video.HERE = folder
    for name, size in (("small", SIZE), ("large", 2 * SIZE)):
        encoder = make_video.Encoder(name, 2 * size, size, 60, 2, "fisheye", "libvpx")
        for number in range(60):
            image = np.zeros((size, 2 * size, 3), np.uint8)
            image[:, :size], image[:, size:] = LEFT_EYE, RIGHT_EYE
            image[:size // 4] = 255  # the top of the picture
            encoder.add(image)
        encoder.close()
    return folder / "videos"


@pytest.fixture
def viewer(videos, chromium, iwer, tmp_path):
    port = free_port()
    server = subprocess.Popen(
        [sys.executable, TOOL / "server.py", "--http", "--port", str(port), "--videos", videos,
         "--results", tmp_path / "results.csv"], stdout=subprocess.PIPE, text=True)
    assert server.stdout.readline().startswith("http://")
    headset = Headset(chromium, iwer, f"http://127.0.0.1:{port}/")
    headset.page.evaluate("""() => {
      window.drawn = {};  // middle pixel of what each eye sees, before the panel covers anything
      const draw = WebGL2RenderingContext.prototype.drawArrays;
      WebGL2RenderingContext.prototype.drawArrays = function (...args) {
        draw.apply(this, args);
        if (!this.getUniformLocation(this.getParameter(this.CURRENT_PROGRAM), "fisheye")) return;
        const [x, y, width, height] = this.getParameter(this.VIEWPORT), pixel = new Uint8Array(4);
        this.readPixels(x + width / 2, y + height / 2, 1, 1, this.RGBA, this.UNSIGNED_BYTE, pixel);
        window.drawn[x > 0 ? "right" : "left"] = [...pixel];
      };
    }""")
    yield headset, tmp_path / "results.csv"
    headset.context.close()
    server.terminate()
    server.wait(5)


def middle(headset, eye):
    return headset.page.evaluate("eye => drawn[eye]", eye)


def start(headset):
    headset.page.locator("#message", has_text="latency").wait_for(timeout=10000)
    headset.run("device.stereoEnabled = true; device.quaternion.set(0, 0, 0, 1)", wait=0)
    headset.start_vr()
    headset.page.wait_for_timeout(1500)


def test_each_eye_sees_its_own_half(viewer):
    headset, _ = viewer
    start(headset)
    np.testing.assert_allclose(middle(headset, "left")[:3], LEFT_EYE, atol=25)
    np.testing.assert_allclose(middle(headset, "right")[:3], RIGHT_EYE, atol=25)
    headset.press("right", "b-button")
    headset.press("right", "b-button", 0)
    np.testing.assert_allclose(middle(headset, "right")[:3], LEFT_EYE, atol=25)
    headset.page.locator("#message", has_text="Mono").wait_for(timeout=2000)
    assert not headset.errors


def test_looking_around(viewer):
    headset, _ = viewer
    start(headset)
    up, half = np.radians(60) / 2, np.radians(100) / 2
    headset.run(f"device.quaternion.set({np.sin(up)}, 0, 0, {np.cos(up)})")
    np.testing.assert_allclose(middle(headset, "left")[:3], 255, atol=25)
    headset.run(f"device.quaternion.set(0, {np.sin(half)}, 0, {np.cos(half)})")
    assert middle(headset, "left") == [0, 0, 0, 0], "behind the camera the room must stay visible"
    headset.press("right", "trigger")
    headset.press("right", "trigger", 0)
    np.testing.assert_allclose(middle(headset, "left")[:3], LEFT_EYE, atol=25)


def test_lost_video_gives_way_to_the_room_and_comes_back(viewer):
    headset, _ = viewer
    start(headset)
    headset.press("left", "y-button", wait=1.2)
    assert middle(headset, "left") == [0, 0, 0, 0]
    headset.press("left", "y-button", 0, wait=1.2)
    np.testing.assert_allclose(middle(headset, "left")[:3], LEFT_EYE, atol=25)


def test_quality_changes_and_results_are_kept(viewer):
    headset, results = viewer
    start(headset)
    headset.press("right", "a-button")
    headset.press("right", "a-button", 0, wait=3)
    rows = list(csv.DictReader(results.open()))
    assert {row["video"] for row in rows} == {"small", "large"}
    assert rows[-1]["vr"] == "True" and 0 <= int(rows[-1]["latency_p50_ms"]) < 500

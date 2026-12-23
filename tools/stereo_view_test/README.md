# Stereo view test

Shows a 180° stereo video in the headset and measures how sharp and how late it is, before a camera
is bought. No robot is connected and nothing moves.

```bash
pip install aiohttp cryptography            # server; already there where the teleoperation runs
pip install av numpy opencv-python-headless # only for make_video.py
python make_video.py                        # once, about a minute
python server.py                            # prints the address for the headset's browser
```

Run `server.py` on the computer that would hold the camera, over the Wi-Fi of the real setup. That
computer needs only the finished `videos/` folder, not `make_video.py`.

| Button | |
|---|---|
| Right A | next quality: 960, 1440, 1920 pixels per eye |
| Right B | stereo / the same picture for both eyes |
| Left X | width of the view: 180°, 150°, 120°, 90° |
| Left Y | hold to cut the video, as a lost connection would; the room appears |
| Trigger | turn the view to where you look |

What to look for:

- **Sharpness:** the smallest row of the chart whose E directions you can tell. Its number is the visual acuity.
- **Depth:** which yellow disc is nearest? They look equally large, so only stereo tells: it is 5, then 2, 4, 1, 3.
- **Width:** the narrowest view with which you still find your hands and the table without searching. The view
  is fixed in the room, as with a camera that does not follow the head.
- **Smoothness:** the red ball moves at hand speed.
- **Latency:** the panel shows *network + decode + wait* from the moment the server had the frame to the
  moment the page draws it. A real camera adds its exposure and encoding, and the display one or two frames.

Measurements are appended to `results.csv` every second.

Your own recording, side by side with the left eye on the left:

```bash
python make_video.py --input recording.mp4 --projection equirectangular   # or fisheye
```

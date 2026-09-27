# Cuisenaire Rod Math Game

A computer-vision prototype for a tangible math game. Rod recognition is
implemented in `rod_vision.py` independently of the Make 5 game loop.

## Requirements

- Linux with access to the USB document camera at `/dev/video0`
- Python 3.10 or newer
- A graphical desktop session for OpenCV's trackbar and preview windows

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Tune HSV bounds

The optional tuner currently supports red and light-green rods. Run it with
those rods on the gray sheet:

```bash
python calibrate_hsv.py
```

Adjust the low and high H, S, and V sliders, then click the camera preview and
press `p` to print the bounds. Press `q` or `Esc` to close the calibration
window. The ten-color profiles are in `rod_vision.py` and are tuned for the
gray sheet and USB document camera.

## Play

Place the rods on the gray sheet, then run:

```bash
python calibrate.py
```

The preview labels detected rods with their values. Standard Cuisenaire values
are white 1, red 2, light green 3, purple 4, yellow 5, dark green 6, black 7,
brown 8, blue 9, and orange 10. The challenge is “Make 5.” Arrange rods so
their detected values add up to 5, then hold them steady for three seconds to
trigger the terminal success message. The live preview shows the current total
and hold timer. Press `q` or `Esc` to quit.

If the camera is not available at `/dev/video0`, change `CAMERA_DEVICE` near
the top of `calibrate.py` to the correct device index or path.
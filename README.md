# Cuisenaire Rod Math Game

A phased computer-vision prototype for a tangible math game. The current
implementation is Phase 1 only: live camera preview and interactive HSV color
calibration for a red rod (value 2) and a light-green rod (value 3).

## Requirements

- Linux with access to the document camera at `/dev/video2`
- Python 3.10 or newer
- A graphical desktop session for OpenCV's trackbar and preview windows

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Calibrate

Place the red and light-green rods on the dark mat, then run:

```bash
python calibrate.py
```

Adjust the lower and upper H, S, and V trackbars for each color. Hue uses
OpenCV's 0-179 range; saturation and value use 0-255. Red hue bounds may wrap
around zero (for example, lower H 170 and upper H 10). The preview shows the
camera image and each color mask. Press `p` in the preview to print the current
HSV bounds as Python arrays, or press `q` or `Esc` to quit.

If the camera is not available at `/dev/video2`, change `CAMERA_DEVICE` near
the top of `calibrate.py` to the correct device index or path.
# Cuisenaire Rod Math Game

A phased computer-vision prototype for a tangible math game. The current
implementation detects red rods (value 2) and light-green rods (value 3), then
prompts the player to make 5 and checks that the detected total stays correct
for three seconds.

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

Put the red and light-green rods on the background and run:

```bash
python calibrate_hsv.py
```

Adjust the low and high H, S, and V sliders until each rod is white in its mask
and the background is black. Click the camera preview and press `p` to print
the current bounds, then copy them to the matching constants in
`calibrate.py`. Press `q` or `Esc` to close the calibration window.

## Play

Place the rods on the dark mat, then run:

```bash
python calibrate.py
```

The preview shows the camera image with bounding boxes labeled `2` or `3`, plus
the red and light-green masks. The challenge is “Make 5.” Arrange the rods so
their detected values add up to 5, then hold them steady for three seconds to
trigger the terminal success message. The live preview shows the current total
and hold timer. The default HSV bounds are:

- Red: lower `[165, 80, 50]`, upper `[10, 255, 255]` (hue wraps through 0)
- Light green: lower `[35, 40, 40]`, upper `[95, 255, 255]`

The masks are cleaned with erosion and dilation; contours smaller than 300
pixels are ignored. Press `q` or `Esc` to quit.

If the camera is not available at `/dev/video0`, change `CAMERA_DEVICE` near
the top of `calibrate.py` to the correct device index or path.
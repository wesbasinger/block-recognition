"""Camera opening at the resolution the HSV profiles were tuned for."""

from __future__ import annotations

import cv2

_SETTLE_FRAMES = 30


def open_camera(device: str | int) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if not capture.isOpened():
        raise SystemExit(f"Could not open camera {device!r}.")

    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 960)
    # Camera controls persist across sessions, so always reset to auto.
    capture.set(cv2.CAP_PROP_AUTO_WB, 1)
    capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3)
    for _ in range(_SETTLE_FRAMES):
        capture.read()
    return capture

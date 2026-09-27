"""Tune HSV thresholds for red and light-green Cuisenaire rods."""

from __future__ import annotations

import cv2
import numpy as np


CAMERA_DEVICE = "/dev/video0"
CONTROL_WINDOW = "HSV calibration controls"
PREVIEW_WINDOW = "Camera and color masks"


def _mask_for_bounds(
    hsv_frame: np.ndarray,
    lower: tuple[int, int, int],
    upper: tuple[int, int, int],
) -> np.ndarray:
    if lower[0] <= upper[0]:
        return cv2.inRange(hsv_frame, np.array(lower), np.array(upper))

    high_hue_mask = cv2.inRange(
        hsv_frame,
        np.array((lower[0], lower[1], lower[2])),
        np.array((179, upper[1], upper[2])),
    )
    low_hue_mask = cv2.inRange(
        hsv_frame,
        np.array((0, lower[1], lower[2])),
        np.array(upper),
    )
    return cv2.bitwise_or(high_hue_mask, low_hue_mask)


def _trackbar_value(name: str) -> int:
    return cv2.getTrackbarPos(name, CONTROL_WINDOW)


def _bounds_for_color(color: str) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    lower = tuple(_trackbar_value(f"{color} low {channel}") for channel in "HSV")
    upper = tuple(_trackbar_value(f"{color} high {channel}") for channel in "HSV")
    return lower, upper


def _add_color_trackbars(
    color: str,
    lower: tuple[int, int, int],
    upper: tuple[int, int, int],
) -> None:
    for channel, initial, maximum in zip("HSV", lower, (179, 255, 255)):
        cv2.createTrackbar(f"{color} low {channel}", CONTROL_WINDOW, initial, maximum, lambda _: None)
    for channel, initial, maximum in zip("HSV", upper, (179, 255, 255)):
        cv2.createTrackbar(f"{color} high {channel}", CONTROL_WINDOW, initial, maximum, lambda _: None)


def _print_bounds() -> None:
    for color in ("Red", "Light green"):
        lower, upper = _bounds_for_color(color)
        print(f"{color}: lower = np.array({list(lower)}), upper = np.array({list(upper)})", flush=True)


def main() -> None:
    capture = cv2.VideoCapture(CAMERA_DEVICE)
    if not capture.isOpened():
        raise SystemExit(f"Could not open camera {CAMERA_DEVICE!r}.")

    cv2.namedWindow(CONTROL_WINDOW, cv2.WINDOW_NORMAL)
    cv2.namedWindow(PREVIEW_WINDOW, cv2.WINDOW_NORMAL)
    _add_color_trackbars("Red", (170, 140, 80), (12, 255, 255))
    _add_color_trackbars("Light green", (35, 40, 40), (95, 255, 255))
    print("Tune until each rod is white in its mask and the mat is black.")
    print("Click the camera preview and press p to print bounds; press q or Esc to quit.")

    try:
        while True:
            success, frame = capture.read()
            if not success:
                print("Camera frame could not be read; retrying.")
                if cv2.waitKey(100) & 0xFF == ord("q"):
                    break
                continue

            hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            red_lower, red_upper = _bounds_for_color("Red")
            green_lower, green_upper = _bounds_for_color("Light green")
            red_mask = _mask_for_bounds(hsv_frame, red_lower, red_upper)
            green_mask = _mask_for_bounds(hsv_frame, green_lower, green_upper)
            preview = np.hstack(
                (
                    frame,
                    cv2.cvtColor(red_mask, cv2.COLOR_GRAY2BGR),
                    cv2.cvtColor(green_mask, cv2.COLOR_GRAY2BGR),
                )
            )
            cv2.imshow(PREVIEW_WINDOW, preview)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("p"):
                _print_bounds()
            elif key in (ord("q"), 27):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
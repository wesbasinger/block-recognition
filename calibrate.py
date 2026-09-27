"""Detect red and light-green Cuisenaire rods in the camera feed."""

from __future__ import annotations

import time

import cv2
import numpy as np


CAMERA_DEVICE = "/dev/video0"
PREVIEW_WINDOW = "Camera and color masks"
RED_LOWER = np.array([165, 80, 50], dtype=np.uint8)
RED_UPPER = np.array([10, 255, 255], dtype=np.uint8)
GREEN_LOWER = np.array([35, 40, 40], dtype=np.uint8)
GREEN_UPPER = np.array([95, 255, 255], dtype=np.uint8)
MORPH_KERNEL = np.ones((5, 5), dtype=np.uint8)
MIN_CONTOUR_AREA = 300
TARGET_SUM = 5
SUCCESS_HOLD_SECONDS = 3.0


def _clean_mask(mask: np.ndarray) -> np.ndarray:
    eroded = cv2.erode(mask, MORPH_KERNEL, iterations=1)
    return cv2.dilate(eroded, MORPH_KERNEL, iterations=1)


def _mask_for_bounds(
    hsv_frame: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> np.ndarray:
    if lower[0] <= upper[0]:
        return cv2.inRange(hsv_frame, lower, upper)

    high_hue_mask = cv2.inRange(
        hsv_frame,
        lower,
        np.array([179, upper[1], upper[2]], dtype=np.uint8),
    )
    low_hue_mask = cv2.inRange(
        hsv_frame,
        np.array([0, lower[1], lower[2]], dtype=np.uint8),
        upper,
    )
    return cv2.bitwise_or(high_hue_mask, low_hue_mask)


def _draw_detections(
    frame: np.ndarray,
    mask: np.ndarray,
    color: tuple[int, int, int],
    value: int,
) -> int:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detected_count = 0
    for contour in contours:
        if cv2.contourArea(contour) < MIN_CONTOUR_AREA:
            continue

        detected_count += 1
        x, y, width, height = cv2.boundingRect(contour)
        cv2.rectangle(frame, (x, y), (x + width, y + height), color, 2)
        label_y = y - 10 if y >= 30 else y + 25
        cv2.putText(
            frame,
            str(value),
            (x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2,
            cv2.LINE_AA,
        )
    return detected_count


def _update_game_state(
    detected_total: int,
    now: float,
    hold_started: float | None,
    success_announced: bool,
) -> tuple[float | None, bool, bool]:
    if success_announced:
        return hold_started, True, False

    if detected_total != TARGET_SUM:
        return None, False, False

    if hold_started is None:
        hold_started = now

    success_now = not success_announced and now - hold_started >= SUCCESS_HOLD_SECONDS
    return hold_started, success_announced or success_now, success_now


def main() -> None:
    capture = cv2.VideoCapture(CAMERA_DEVICE)
    if not capture.isOpened():
        raise SystemExit(f"Could not open camera {CAMERA_DEVICE!r}.")

    cv2.namedWindow(PREVIEW_WINDOW, cv2.WINDOW_NORMAL)
    print(f"Make {TARGET_SUM}! Hold the matching rods steady for three seconds.")
    print("Press q or Esc in the preview to quit.")
    hold_started = None
    success_announced = False

    try:
        while True:
            success, frame = capture.read()
            if not success:
                print("Camera frame could not be read; retrying.")
                if not success_announced:
                    hold_started = None
                if cv2.waitKey(100) & 0xFF == ord("q"):
                    break
                continue

            hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            red_mask = _clean_mask(_mask_for_bounds(hsv_frame, RED_LOWER, RED_UPPER))
            green_mask = _clean_mask(cv2.inRange(hsv_frame, GREEN_LOWER, GREEN_UPPER))
            red_count = _draw_detections(frame, red_mask, (0, 0, 255), 2)
            green_count = _draw_detections(frame, green_mask, (0, 255, 0), 3)
            detected_total = red_count * 2 + green_count * 3

            now = time.monotonic()
            hold_started, success_announced, success_now = _update_game_state(
                detected_total,
                now,
                hold_started,
                success_announced,
            )
            if success_now:
                print(f"Success! You made {TARGET_SUM}.", flush=True)

            if detected_total != TARGET_SUM:
                status = f"Make {TARGET_SUM} | Detected total: {detected_total}"
                status_color = (255, 255, 255)
            elif success_announced:
                status = f"Success! You made {TARGET_SUM}."
                status_color = (0, 255, 0)
            else:
                held_for = now - hold_started if hold_started is not None else 0.0
                status = f"Make {TARGET_SUM} | Hold steady: {held_for:.1f}/{SUCCESS_HOLD_SECONDS:.0f}s"
                status_color = (0, 255, 255)
            cv2.putText(
                frame,
                status,
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                status_color,
                2,
                cv2.LINE_AA,
            )

            red_view = cv2.cvtColor(red_mask, cv2.COLOR_GRAY2BGR)
            green_view = cv2.cvtColor(green_mask, cv2.COLOR_GRAY2BGR)
            preview = np.hstack((frame, red_view, green_view))
            cv2.imshow(PREVIEW_WINDOW, preview)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
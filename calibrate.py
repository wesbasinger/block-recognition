"""Detect red and light-green Cuisenaire rods in the camera feed."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
from camera import open_camera
from rod_vision import RodDetection, detect_rods


CAMERA_DEVICE = "/dev/video2"
PREVIEW_WINDOW = "Cuisenaire rod detection"
TARGET_SUM = 5
SUCCESS_HOLD_SECONDS = 3.0
CAPTURE_DIR = Path(__file__).parent / "captures"


DISPLAY_COLORS = {
    "orange": (0, 140, 255),
    "blue": (255, 0, 0),
    "brown": (42, 42, 165),
    "black": (230, 230, 230),
    "dark_green": (0, 100, 0),
    "yellow": (0, 255, 255),
    "purple": (255, 0, 255),
    "light_green": (0, 255, 0),
    "red": (0, 0, 255),
    "white": (255, 255, 255),
}


def _draw_detections(frame: np.ndarray, detections: list[RodDetection]) -> None:
    for detection in detections:
        x, y, width, height = detection.bbox
        color = DISPLAY_COLORS[detection.color_name]
        cv2.rectangle(frame, (x, y), (x + width, y + height), (0, 0, 0), 3)
        cv2.rectangle(frame, (x, y), (x + width, y + height), color, 1)
        label_y = y - 8 if y >= 24 else y + 20
        cv2.putText(
            frame,
            str(detection.value),
            (x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            str(detection.value),
            (x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            1,
            cv2.LINE_AA,
        )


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
    capture = open_camera(CAMERA_DEVICE, fmt="MJPG")

    cv2.namedWindow(PREVIEW_WINDOW, cv2.WINDOW_NORMAL)
    print(f"Make {TARGET_SUM}! Hold the matching rods steady for three seconds.")
    print("Press s to save the raw frame, q or Esc to quit.")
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

            detections = detect_rods(frame)
            raw_frame = frame.copy()
            _draw_detections(frame, detections)
            detected_total = sum(detection.value for detection in detections)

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

            cv2.imshow(PREVIEW_WINDOW, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                CAPTURE_DIR.mkdir(exist_ok=True)
                path = CAPTURE_DIR / f"frame_{time.strftime('%H%M%S')}.png"
                cv2.imwrite(str(path), raw_frame)
                print(f"Saved {path}", flush=True)
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
"""Color-based Cuisenaire rod detection independent of game logic."""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, degrees

import cv2
import numpy as np


@dataclass(frozen=True)
class RodColorProfile:
    name: str
    value: int
    lower_hsv: tuple[int, int, int]
    upper_hsv: tuple[int, int, int]
    min_aspect_ratio: float = 0.0
    max_aspect_ratio: float = 0.0


@dataclass(frozen=True)
class RodDetection:
    color_name: str
    value: int
    bbox: tuple[int, int, int, int]
    orientation_degrees: float
    area: float


ROD_PROFILES = (
    RodColorProfile("orange", 10, (12, 80, 110), (27, 255, 255)),
    RodColorProfile("blue", 9, (98, 120, 60), (120, 255, 255)),
    RodColorProfile("brown", 8, (0, 45, 90), (12, 139, 245)),
    RodColorProfile("black", 7, (98, 40, 75), (107, 100, 170), 4.5),
    RodColorProfile("dark_green", 6, (90, 55, 130), (98, 220, 255)),
    RodColorProfile("yellow", 5, (25, 25, 170), (36, 150, 255)),
    RodColorProfile("purple", 4, (140, 55, 150), (160, 180, 255)),
    RodColorProfile("light_green", 3, (44, 55, 130), (62, 180, 255)),
    RodColorProfile("red", 2, (170, 40, 80), (5, 255, 255)),
    RodColorProfile("white", 1, (0, 0, 230), (179, 40, 255), 1.0, 2.5),
)

_OPEN_KERNEL = np.ones((3, 3), dtype=np.uint8)
_CLOSE_KERNEL = np.ones((7, 7), dtype=np.uint8)
_MIN_CONTOUR_AREA_AT_640X480 = 250


def _mask_for_bounds(
    hsv_frame: np.ndarray,
    lower: tuple[int, int, int],
    upper: tuple[int, int, int],
) -> np.ndarray:
    lower_array = np.array(lower, dtype=np.uint8)
    upper_array = np.array(upper, dtype=np.uint8)
    if lower[0] <= upper[0]:
        return cv2.inRange(hsv_frame, lower_array, upper_array)

    high_hue_mask = cv2.inRange(
        hsv_frame,
        lower_array,
        np.array((179, upper[1], upper[2]), dtype=np.uint8),
    )
    low_hue_mask = cv2.inRange(
        hsv_frame,
        np.array((0, lower[1], lower[2]), dtype=np.uint8),
        upper_array,
    )
    return cv2.bitwise_or(high_hue_mask, low_hue_mask)


def _orientation_degrees(contour: np.ndarray) -> float:
    points = contour.reshape(-1, 2).astype(np.float32)
    _, eigenvectors = cv2.PCACompute(points, mean=None, maxComponents=2)
    direction_x, direction_y = eigenvectors[0]
    return degrees(atan2(float(direction_y), float(direction_x))) % 180


def detect_rods(frame: np.ndarray) -> list[RodDetection]:
    """Detect rods and return color, value, bounding box, and orientation.

    Orientation is measured clockwise from the image's horizontal axis in the
    range [0, 180), since a rod has no direction from one end to the other.
    HSV profiles are tuned for the project's gray sheet and document camera.
    """
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("frame must be a three-channel BGR image")

    hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    frame_area = frame.shape[0] * frame.shape[1]
    min_contour_area = max(
        80,
        round(_MIN_CONTOUR_AREA_AT_640X480 * frame_area / (640 * 480)),
    )
    detections = []

    for profile in ROD_PROFILES:
        mask = _mask_for_bounds(hsv_frame, profile.lower_hsv, profile.upper_hsv)
        if profile.name == "black":
            dark_neutral_mask = cv2.inRange(
                hsv_frame,
                np.array((0, 0, 45), dtype=np.uint8),
                np.array((179, 55, 110), dtype=np.uint8),
            )
            mask = cv2.bitwise_or(mask, dark_neutral_mask)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _OPEN_KERNEL)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _CLOSE_KERNEL)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_contour_area:
                continue

            rectangle_sides = cv2.minAreaRect(contour)[1]
            short_side = max(min(rectangle_sides), 1.0)
            aspect_ratio = max(rectangle_sides) / short_side
            minimum_aspect_ratio = profile.min_aspect_ratio or max(1.0, profile.value * 0.4)
            maximum_aspect_ratio = profile.max_aspect_ratio or max(2.5, profile.value * 1.6)
            if not minimum_aspect_ratio <= aspect_ratio <= maximum_aspect_ratio:
                continue

            x, y, width, height = cv2.boundingRect(contour)
            detections.append(
                RodDetection(
                    color_name=profile.name,
                    value=profile.value,
                    bbox=(x, y, width, height),
                    orientation_degrees=_orientation_degrees(contour),
                    area=area,
                )
            )

    detections.sort(key=lambda detection: (detection.bbox[1], detection.bbox[0]))
    return detections
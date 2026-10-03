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
    RodColorProfile("brown", 8, (0, 20, 90), (12, 139, 245)),
    RodColorProfile("black", 7, (90, 25, 60), (110, 120, 142), 4.5),
    RodColorProfile("dark_green", 6, (75, 60, 50), (96, 255, 255)),
    RodColorProfile("yellow", 5, (25, 25, 170), (36, 150, 255)),
    RodColorProfile("purple", 4, (135, 22, 150), (165, 180, 255)),
    RodColorProfile("light_green", 3, (44, 55, 130), (62, 180, 255)),
    RodColorProfile("red", 2, (170, 80, 80), (5, 255, 255)),
    RodColorProfile("white", 1, (0, 0, 220), (179, 40, 255), 1.0, 2.5),
)

_MIN_CONTOUR_AREA_AT_640X480 = 250
# Rod cross-section and plausible blob fill, as measured on real frames.
_ROD_WIDTH_RANGE_AT_640 = (10.0, 60.0)
_MIN_RECTANGULARITY = 0.7
_ROD_WIDTH_AT_640 = 26.0
_BLACK_NEUTRAL = ((0, 0, 5), (179, 255, 110))
# Glossy black rods vary in brightness; a rod is any pixel clearly darker than its wide-area background.
_BLACK_CONTRAST_KERNEL_AT_640 = 75
_BLACK_CONTRAST_THRESHOLD = 25
_BLACK_CONTRAST_MAX_SATURATION = 120
_BLACK_CONTRAST_MAX_VALUE = 157
_BLACK_MAX_MEDIAN_SATURATION = 100
_MAX_SPLIT_RODS = 4
_SPLIT_ANGLE_STEP = 10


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


def _split_contour_bounds(
    contour: np.ndarray,
    part_count: int,
) -> list[tuple[tuple[int, int, int, int], float]]:
    points = contour.reshape(-1, 2).astype(np.float32)
    center = points.mean(axis=0)
    centered_points = points - center
    _, eigenvectors = cv2.PCACompute(centered_points, mean=np.zeros((1, 2), dtype=np.float32), maxComponents=2)
    direction = eigenvectors[0]
    normal = np.array((-direction[1], direction[0]), dtype=np.float32)
    along = centered_points @ direction
    across = centered_points @ normal
    along_min = float(along.min())
    along_max = float(along.max())
    across_min = float(across.min())
    across_max = float(across.max())
    angle = degrees(atan2(float(direction[1]), float(direction[0]))) % 180
    bounds = []

    for index in range(part_count):
        start = along_min + (along_max - along_min) * index / part_count
        end = along_min + (along_max - along_min) * (index + 1) / part_count
        corners = np.array(
            (
                center + direction * start + normal * across_min,
                center + direction * end + normal * across_min,
                center + direction * end + normal * across_max,
                center + direction * start + normal * across_max,
            )
        )
        x_min, y_min = np.floor(corners.min(axis=0)).astype(int)
        x_max, y_max = np.ceil(corners.max(axis=0)).astype(int)
        bounds.append(
            (
                (
                    int(x_min),
                    int(y_min),
                    int(x_max - x_min + 1),
                    int(y_max - y_min + 1),
                ),
                angle,
            )
        )

    return bounds


def _overlap_over_smaller(a: RodDetection, b: RodDetection) -> float:
    ax, ay, aw, ah = a.bbox
    bx, by, bw, bh = b.bbox
    width = min(ax + aw, bx + bw) - max(ax, bx)
    height = min(ay + ah, by + bh) - max(ay, by)
    if width <= 0 or height <= 0:
        return 0.0
    return width * height / min(aw * ah, bw * bh)


def _drop_overlapping(detections: list[RodDetection]) -> list[RodDetection]:
    # Different colors claiming the same rod: keep the larger-area one.
    kept: list[RodDetection] = []
    for detection in sorted(detections, key=lambda d: d.area, reverse=True):
        if any(
            other.color_name != detection.color_name
            and _overlap_over_smaller(detection, other) > 0.5
            for other in kept
        ):
            continue
        kept.append(detection)
    return kept


def _locally_dark_mask(hsv_frame: np.ndarray, scale: float) -> np.ndarray:
    # Median background tracks the mat; unlike a max filter, bright rods don't lift it.
    value = hsv_frame[..., 2]
    shrink = 4
    small = cv2.resize(value, None, fx=1 / shrink, fy=1 / shrink, interpolation=cv2.INTER_AREA)
    window = (round(_BLACK_CONTRAST_KERNEL_AT_640 * scale / shrink) | 1)
    background = cv2.resize(cv2.medianBlur(small, window), (value.shape[1], value.shape[0]))
    darker = background.astype(np.int16) - value.astype(np.int16)
    dark = (
        (darker > _BLACK_CONTRAST_THRESHOLD)
        & (hsv_frame[..., 1] < _BLACK_CONTRAST_MAX_SATURATION)
        & (value < _BLACK_CONTRAST_MAX_VALUE)
    )
    return dark.astype(np.uint8) * 255


def _median_saturation(hsv_frame: np.ndarray, contour: np.ndarray) -> float:
    x, y, w, h = cv2.boundingRect(contour)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(mask, [contour - (x, y)], -1, 255, -1)
    return float(np.median(hsv_frame[y : y + h, x : x + w, 1][mask > 0]))


def _rods_from_contour(
    contour: np.ndarray,
    profile: RodColorProfile,
    min_width: float,
    max_width: float,
) -> list[RodDetection]:
    area = cv2.contourArea(contour)
    rectangle_sides = cv2.minAreaRect(contour)[1]
    short_side = max(min(rectangle_sides), 1.0)
    if not min_width <= short_side <= max_width:
        return []
    if area / (rectangle_sides[0] * rectangle_sides[1]) < _MIN_RECTANGULARITY:
        return []
    aspect_ratio = max(rectangle_sides) / short_side
    part_count = 1 if profile.value == 1 else max(1, round(aspect_ratio / profile.value))
    part_aspect_ratio = aspect_ratio / part_count
    minimum_aspect_ratio = profile.min_aspect_ratio or max(1.0, profile.value * 0.4)
    maximum_aspect_ratio = profile.max_aspect_ratio or max(2.5, profile.value * 1.6)
    if not minimum_aspect_ratio <= part_aspect_ratio <= maximum_aspect_ratio:
        return []

    if part_count == 1:
        segment_bounds = [(cv2.boundingRect(contour), _orientation_degrees(contour))]
    else:
        segment_bounds = _split_contour_bounds(contour, part_count)
    return [
        RodDetection(
            color_name=profile.name,
            value=profile.value,
            bbox=bbox,
            orientation_degrees=orientation,
            area=area / part_count,
        )
        for bbox, orientation in segment_bounds
    ]


def _line_kernel(length: int, angle_degrees: float) -> np.ndarray:
    size = length | 1
    center = size // 2
    kernel = np.zeros((size, size), dtype=np.uint8)
    dx = np.cos(np.radians(angle_degrees)) * center
    dy = np.sin(np.radians(angle_degrees)) * center
    cv2.line(
        kernel,
        (round(center - dx), round(center - dy)),
        (round(center + dx), round(center + dy)),
        1,
        1,
    )
    return kernel


def _split_by_line_opening(
    contour: np.ndarray,
    profile: RodColorProfile,
    scale: float,
) -> list[np.ndarray]:
    """Separate rods that touch at junctions by keeping only long straight runs."""
    x, y, w, h = cv2.boundingRect(contour)
    pad = 2
    offset = np.array((x - pad, y - pad))
    blob = np.zeros((h + 2 * pad, w + 2 * pad), dtype=np.uint8)
    cv2.drawContours(blob, [contour - offset], -1, 255, -1)

    rod_width = _ROD_WIDTH_AT_640 * scale
    length = int(max(1.5 * rod_width, 0.85 * profile.value * rod_width))
    candidates = []
    for angle in range(0, 180, _SPLIT_ANGLE_STEP):
        opened = cv2.morphologyEx(blob, cv2.MORPH_OPEN, _line_kernel(length, angle))
        found, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates.extend((cv2.contourArea(c), c) for c in found)

    kept: list[tuple[int, np.ndarray, np.ndarray]] = []
    for area, candidate in sorted(candidates, key=lambda item: -item[0]):
        if area <= 0:
            continue
        mask = np.zeros(blob.shape, dtype=np.uint8)
        cv2.drawContours(mask, [candidate], -1, 1, -1)
        pixels = int(mask.sum())
        if any(
            np.count_nonzero(mask & other_mask) > 0.5 * min(pixels, other_pixels)
            for other_pixels, other_mask, _ in kept
        ):
            continue
        kept.append((pixels, mask, candidate))
    return [candidate + offset for _, _, candidate in kept]


def detect_rods(frame: np.ndarray) -> list[RodDetection]:
    """Detect rods and return color, value, bounding box, and orientation.

    Orientation is measured clockwise from the image's horizontal axis in the
    range [0, 180), since a rod has no direction from one end to the other.
    Long components are split according to each color's expected length-to-width
    ratio, allowing same-color rods touching end-to-end to remain distinct.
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
    scale = frame.shape[1] / 640
    open_kernel = np.ones((3, 3), dtype=np.uint8)
    close_size = 7
    close_kernel = np.ones((close_size, close_size), dtype=np.uint8)
    min_width = _ROD_WIDTH_RANGE_AT_640[0] * scale
    max_width = _ROD_WIDTH_RANGE_AT_640[1] * scale

    passes = []
    for profile in ROD_PROFILES:
        mask = _mask_for_bounds(hsv_frame, profile.lower_hsv, profile.upper_hsv)
        if profile.name == "black":
            dark_neutral_mask = cv2.inRange(
                hsv_frame,
                np.array(_BLACK_NEUTRAL[0], dtype=np.uint8),
                np.array(_BLACK_NEUTRAL[1], dtype=np.uint8),
            )
            passes.append((profile, cv2.bitwise_or(mask, dark_neutral_mask), False))
            # Separate pass: merging with the rule above fuses adjacent dark rods.
            passes.append((profile, _locally_dark_mask(hsv_frame, scale), True))
        else:
            passes.append((profile, mask, False))

    for profile, mask, only_new in passes:
        first_pass_count = len(detections)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_contour_area:
                continue

            if profile.name == "black" and _median_saturation(hsv_frame, contour) > _BLACK_MAX_MEDIAN_SATURATION:
                continue
            found = _rods_from_contour(contour, profile, min_width, max_width)
            if not found and area <= _MAX_SPLIT_RODS * profile.value * (_ROD_WIDTH_AT_640 * scale) ** 2:
                for piece in _split_by_line_opening(contour, profile, scale):
                    found.extend(_rods_from_contour(piece, profile, min_width, max_width))
            if only_new:
                found = [
                    rod for rod in found
                    if not any(
                        other.color_name == rod.color_name and _overlap_over_smaller(rod, other) > 0.5
                        for other in detections[:first_pass_count]
                    )
                ]
            detections.extend(found)

    detections = _drop_overlapping(detections)
    detections.sort(key=lambda detection: (detection.bbox[1], detection.bbox[0]))
    return detections
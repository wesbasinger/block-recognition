"""Robustness tests using HSV values sampled from the real document camera."""

import unittest
from pathlib import Path

import cv2
import numpy as np

from rod_vision import RodDetection, _drop_overlapping, detect_rods

FIXTURES = Path(__file__).parent / "fixtures"
MAT_HSV = (15, 6, 175)
UNIT = 45
WIDTH = 48

# Sampled from the parchment-lit document camera frame.
SAMPLED = {
    "white": (1, (68, 26, 247)),
    "red": (2, (5, 159, 236)),
    "light_green": (3, (52, 96, 222)),
    "purple": (4, (157, 76, 219)),
    "yellow": (5, (30, 80, 255)),
    "dark_green": (6, (95, 122, 186)),
    "black": (7, (97, 40, 140)),
    "brown": (8, (11, 112, 207)),
    "blue": (9, (106, 188, 239)),
    "orange": (10, (22, 114, 255)),
}


def _mat(width: int = 1280, height: int = 960) -> np.ndarray:
    return np.full((height, width, 3), MAT_HSV, dtype=np.uint8)


def _draw_rod(
    hsv: np.ndarray,
    center: tuple[float, float],
    value: int,
    color: tuple[int, int, int],
    angle: float = 90.0,
) -> None:
    length = UNIT * value if value > 1 else WIDTH
    box = cv2.boxPoints(((center[0], center[1]), (length, WIDTH), angle))
    cv2.fillPoly(hsv, [box.astype(np.int32)], color)


def _to_bgr(hsv: np.ndarray, noise: float = 0.0, seed: int = 0) -> np.ndarray:
    frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    if noise:
        rng = np.random.default_rng(seed)
        frame = np.clip(frame + rng.normal(0, noise, frame.shape), 0, 255).astype(np.uint8)
        frame = cv2.GaussianBlur(frame, (3, 3), 0)
    return frame


def _all_ten(angle: float = 90.0, brightness: float = 1.0) -> np.ndarray:
    hsv = _mat()
    hsv[..., 2] = np.clip(hsv[..., 2] * brightness, 0, 255)
    for index, (value, color) in enumerate(SAMPLED.values()):
        h, s, v = color
        _draw_rod(hsv, (110 + index * 115, 480), value, (h, s, int(min(255, v * brightness))), angle)
    return hsv


def _counts(detections: list[RodDetection]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for detection in detections:
        counts[detection.color_name] = counts.get(detection.color_name, 0) + 1
    return counts


class SampledColorTests(unittest.TestCase):
    EXPECTED = {name: 1 for name in SAMPLED}

    def test_all_ten_rods_vertical(self) -> None:
        detections = detect_rods(_to_bgr(_all_ten()))
        self.assertEqual(_counts(detections), self.EXPECTED)
        self.assertEqual(sum(d.value for d in detections), 55)

    def test_all_ten_rods_at_many_angles(self) -> None:
        for angle in (0, 15, 30, 45, 60, 75, 90, 105, 135, 165):
            with self.subTest(angle=angle):
                hsv = _mat()
                # Keep rotated rods apart so the arrangement stays unambiguous.
                for index, (value, color) in enumerate(SAMPLED.values()):
                    cx = 160 + (index % 5) * 250
                    cy = 250 + (index // 5) * 450
                    _draw_rod(hsv, (cx, cy), value, color, angle)
                detections = detect_rods(_to_bgr(hsv))
                self.assertEqual(sum(d.value for d in detections), 55, _counts(detections))

    def test_brightness_drift(self) -> None:
        for brightness in (0.9, 1.0):
            with self.subTest(brightness=brightness):
                detections = detect_rods(_to_bgr(_all_ten(brightness=brightness)))
                self.assertEqual(sum(d.value for d in detections), 55, _counts(detections))

    def test_sensor_noise(self) -> None:
        for noise in (3.0, 6.0):
            with self.subTest(noise=noise):
                detections = detect_rods(_to_bgr(_all_ten(), noise=noise))
                self.assertEqual(sum(d.value for d in detections), 55, _counts(detections))

    def test_resolution_independence(self) -> None:
        frame = _to_bgr(_all_ten())
        half = cv2.resize(frame, (640, 480), interpolation=cv2.INTER_AREA)
        self.assertEqual(sum(d.value for d in detect_rods(half)), 55)

    def test_each_rod_alone(self) -> None:
        for name, (value, color) in SAMPLED.items():
            with self.subTest(rod=name):
                hsv = _mat()
                _draw_rod(hsv, (640, 480), value, color)
                detections = detect_rods(_to_bgr(hsv))
                self.assertEqual(_counts(detections), {name: 1})
                self.assertEqual(detections[0].value, value)


class NegativeTests(unittest.TestCase):
    def test_empty_mat_has_no_detections(self) -> None:
        self.assertEqual(detect_rods(_to_bgr(_mat())), [])

    def test_noisy_empty_mat_has_no_detections(self) -> None:
        self.assertEqual(detect_rods(_to_bgr(_mat(), noise=6.0)), [])

    def test_soft_shadow_is_not_a_rod(self) -> None:
        hsv = _mat()
        cv2.ellipse(hsv, (400, 600), (160, 220), 0, 0, 360, (114, 26, 168), -1)
        self.assertEqual(detect_rods(_to_bgr(hsv)), [])

    def test_rod_shadow_does_not_add_detections(self) -> None:
        hsv = _mat()
        cv2.rectangle(hsv, (590, 300), (660, 700), (114, 26, 150), -1)
        value, color = SAMPLED["red"]
        _draw_rod(hsv, (620, 480), value, color)
        self.assertEqual(_counts(detect_rods(_to_bgr(hsv))), {"red": 1})

    def test_hand_like_skin_tone_is_not_a_rod_total(self) -> None:
        hsv = _mat()
        cv2.rectangle(hsv, (100, 700), (500, 950), (10, 90, 190), -1)
        detections = detect_rods(_to_bgr(hsv))
        self.assertLessEqual(sum(d.value for d in detections), 8, _counts(detections))

    def test_rejects_bad_frame_shapes(self) -> None:
        with self.assertRaises(ValueError):
            detect_rods(np.zeros((10, 10), dtype=np.uint8))
        with self.assertRaises(ValueError):
            detect_rods(np.zeros((10, 10, 4), dtype=np.uint8))

    def test_tiny_frame_does_not_crash(self) -> None:
        detect_rods(np.zeros((8, 8, 3), dtype=np.uint8))


class ArrangementTests(unittest.TestCase):
    def test_make_five_combinations(self) -> None:
        combos = [("yellow",), ("light_green", "red"), ("purple", "white"), ("red", "red", "white")]
        for combo in combos:
            with self.subTest(combo=combo):
                hsv = _mat()
                for index, name in enumerate(combo):
                    value, color = SAMPLED[name]
                    _draw_rod(hsv, (300 + index * 150, 480), value, color)
                detections = detect_rods(_to_bgr(hsv))
                self.assertEqual(sum(d.value for d in detections), 5, _counts(detections))

    def test_two_same_color_rods_end_to_end_are_split(self) -> None:
        value, color = SAMPLED["red"]
        hsv = _mat()
        _draw_rod(hsv, (500, 480), value, color, angle=0)
        _draw_rod(hsv, (500 + UNIT * 2, 480), value, color, angle=0)
        detections = detect_rods(_to_bgr(hsv))
        self.assertEqual(sum(d.value for d in detections), 4, _counts(detections))

    def test_adjacent_different_colors_side_by_side(self) -> None:
        hsv = _mat()
        for index, name in enumerate(("red", "light_green", "purple", "yellow")):
            value, color = SAMPLED[name]
            _draw_rod(hsv, (400 + index * WIDTH, 480), value, color)
        detections = detect_rods(_to_bgr(hsv))
        self.assertEqual(_counts(detections), {"red": 1, "light_green": 1, "purple": 1, "yellow": 1})

    def test_rods_near_frame_edge(self) -> None:
        value, color = SAMPLED["blue"]
        hsv = _mat()
        _draw_rod(hsv, (30, 480), value, color)
        detections = detect_rods(_to_bgr(hsv))
        self.assertEqual(sum(d.value for d in detections), 9, _counts(detections))


class DedupeTests(unittest.TestCase):
    def test_overlapping_different_colors_keep_largest(self) -> None:
        big = RodDetection("brown", 8, (0, 0, 50, 300), 90.0, 10000.0)
        small = RodDetection("red", 2, (5, 100, 40, 100), 90.0, 1000.0)
        self.assertEqual(_drop_overlapping([small, big]), [big])

    def test_same_color_overlap_is_kept(self) -> None:
        a = RodDetection("red", 2, (0, 0, 50, 100), 90.0, 4000.0)
        b = RodDetection("red", 2, (0, 0, 50, 100), 90.0, 4000.0)
        self.assertEqual(len(_drop_overlapping([a, b])), 2)

    def test_disjoint_detections_are_kept(self) -> None:
        a = RodDetection("red", 2, (0, 0, 50, 100), 90.0, 4000.0)
        b = RodDetection("blue", 9, (200, 0, 50, 400), 90.0, 16000.0)
        self.assertEqual(len(_drop_overlapping([a, b])), 2)


class RealFrameRegressionTests(unittest.TestCase):
    def test_parchment_frame_with_all_ten_rods(self) -> None:
        frame = cv2.imread(str(FIXTURES / "parchment_all_ten.png"))
        self.assertIsNotNone(frame)
        detections = detect_rods(frame)
        self.assertEqual(_counts(detections), {name: 1 for name in SAMPLED})
        self.assertEqual(sum(d.value for d in detections), 55)

    def test_parchment_empty_mat_has_no_detections(self) -> None:
        for name in ("parchment_empty_mat.png", "parchment_empty_mat_2.png"):
            with self.subTest(frame=name):
                frame = cv2.imread(str(FIXTURES / name))
                self.assertIsNotNone(frame)
                self.assertEqual(detect_rods(frame), [])

    def test_touching_blue_rods_are_separated(self) -> None:
        for name in ("blue_touching_L.png", "blue_touching_T.png", "blue_touching_V.png"):
            with self.subTest(frame=name):
                frame = cv2.imread(str(FIXTURES / name))
                self.assertIsNotNone(frame)
                self.assertEqual(_counts(detect_rods(frame)), {"blue": 3})

    def test_three_black_rods_on_real_frames(self) -> None:
        for name in ("black_three_a.png", "black_three_b.png", "black_three_c.png"):
            with self.subTest(frame=name):
                frame = cv2.imread(str(FIXTURES / name))
                self.assertIsNotNone(frame)
                self.assertEqual(_counts(detect_rods(frame)), {"black": 3})

    def test_four_dark_green_rods_on_real_frames(self) -> None:
        for name in ("dark_green_four_a.png", "dark_green_four_b.png", "dark_green_four_c.png"):
            with self.subTest(frame=name):
                frame = cv2.imread(str(FIXTURES / name))
                self.assertIsNotNone(frame)
                self.assertEqual(_counts(detect_rods(frame)), {"dark_green": 4})

    def test_parchment_single_purple_rod(self) -> None:
        frame = cv2.imread(str(FIXTURES / "parchment_single_purple.png"))
        self.assertIsNotNone(frame)
        self.assertEqual(_counts(detect_rods(frame)), {"purple": 1})


if __name__ == "__main__":
    unittest.main()

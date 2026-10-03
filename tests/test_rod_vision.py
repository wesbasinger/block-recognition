import unittest

import cv2
import numpy as np

from rod_vision import detect_rods


class DetectRodsTests(unittest.TestCase):
    def test_detects_all_ten_colors_with_values_and_orientation(self) -> None:
        hsv_frame = np.full((480, 640, 3), (110, 15, 130), dtype=np.uint8)
        rods = (
            ("orange", 10, (19, 160, 220)),
            ("blue", 9, (108, 210, 210)),
            ("brown", 8, (7, 115, 210)),
            ("black", 7, (102, 70, 130)),
            ("dark_green", 6, (96, 105, 210)),
            ("yellow", 5, (30, 55, 240)),
            ("purple", 4, (149, 82, 225)),
            ("light_green", 3, (52, 95, 220)),
            ("red", 2, (3, 175, 240)),
            ("white", 1, (75, 20, 250)),
        )
        for index, (_, value, hsv_color) in enumerate(rods):
            x = 25 + index * 58
            rod_height = 20 * value
            cv2.rectangle(hsv_frame, (x, 200 - rod_height), (x + 21, 199), hsv_color, -1)

        frame = cv2.cvtColor(hsv_frame, cv2.COLOR_HSV2BGR)
        detections = detect_rods(frame)
        found = {detection.color_name: detection for detection in detections}

        self.assertEqual(set(found), {name for name, _, _ in rods})
        self.assertEqual(len(detections), 10)
        for name, value, _ in rods:
            detection = found[name]
            self.assertEqual(detection.value, value)
            self.assertGreaterEqual(detection.bbox[2], 20)
            self.assertGreaterEqual(detection.bbox[3], 20 * value - 2)
            if value > 1:
                self.assertAlmostEqual(detection.orientation_degrees, 90, delta=5)

    def test_black_profile_rejects_a_squat_shadow(self) -> None:
        hsv_frame = np.full((240, 320, 3), (110, 15, 130), dtype=np.uint8)
        black_hsv = (102, 70, 130)
        cv2.rectangle(hsv_frame, (40, 40), (61, 109), (13, 20, 105), -1)
        cv2.rectangle(hsv_frame, (40, 110), (61, 179), black_hsv, -1)
        cv2.rectangle(hsv_frame, (150, 45), (181, 175), black_hsv, -1)
        frame = cv2.cvtColor(hsv_frame, cv2.COLOR_HSV2BGR)

        black_detections = [detection for detection in detect_rods(frame) if detection.color_name == "black"]

        self.assertEqual(len(black_detections), 1)
        self.assertGreater(black_detections[0].bbox[3], black_detections[0].bbox[2] * 5)
        self.assertGreaterEqual(black_detections[0].bbox[3], 135)

    def test_shape_limits_reject_brown_as_red_and_sheet_edge_as_white(self) -> None:
        hsv_frame = np.full((320, 400, 3), (30, 8, 150), dtype=np.uint8)
        cv2.rectangle(hsv_frame, (40, 80), (59, 239), (8, 125, 195), -1)
        cv2.rectangle(hsv_frame, (120, 110), (144, 159), (3, 90, 235), -1)
        cv2.rectangle(hsv_frame, (300, 15), (389, 32), (20, 20, 245), -1)
        cv2.rectangle(hsv_frame, (230, 140), (254, 164), (75, 20, 250), -1)
        frame = cv2.cvtColor(hsv_frame, cv2.COLOR_HSV2BGR)

        detections = detect_rods(frame)
        by_color: dict[str, list] = {}
        for detection in detections:
            by_color.setdefault(detection.color_name, []).append(detection)

        self.assertEqual(len(by_color.get("brown", [])), 1)
        self.assertEqual(len(by_color.get("red", [])), 1)
        self.assertEqual(len(by_color.get("white", [])), 1)
        self.assertEqual(by_color["white"][0].bbox[0], 230)

    def test_splits_three_touching_light_green_rods_by_expected_length(self) -> None:
        hsv_frame = np.full((240, 360, 3), (110, 15, 130), dtype=np.uint8)
        for start_x in (40, 110, 180):
            cv2.rectangle(hsv_frame, (start_x, 100), (start_x + 69, 121), (52, 95, 220), -1)
        frame = cv2.cvtColor(hsv_frame, cv2.COLOR_HSV2BGR)

        detections = [detection for detection in detect_rods(frame) if detection.color_name == "light_green"]

        self.assertEqual(len(detections), 3)
        self.assertEqual(sum(detection.value for detection in detections), 9)
        self.assertTrue(all(detection.orientation_degrees == 0 for detection in detections))
        self.assertTrue(all(detection.bbox[2] >= 65 for detection in detections))
        self.assertTrue(all(type(coordinate) is int for detection in detections for coordinate in detection.bbox))

    def test_red_profile_wraps_across_hue_zero(self) -> None:
        hsv_frame = np.full((480, 640, 3), (110, 15, 130), dtype=np.uint8)
        cv2.rectangle(hsv_frame, (80, 140), (101, 189), (179, 180, 230), -1)
        cv2.rectangle(hsv_frame, (380, 140), (401, 189), (2, 180, 230), -1)
        frame = cv2.cvtColor(hsv_frame, cv2.COLOR_HSV2BGR)

        red_detections = [detection for detection in detect_rods(frame) if detection.color_name == "red"]

        self.assertEqual(len(red_detections), 2)


if __name__ == "__main__":
    unittest.main()
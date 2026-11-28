import unittest

import cv2
import numpy as np

from grid_sheet import (
    MARGIN_MM,
    MARKER_GAP_MM,
    MARKER_IDS,
    MARKER_MM,
    PITCH_MM,
    grid_sheet_svg,
    marker_origins,
    render_for_check,
)


def _detect(image):
    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    )
    _, ids, _ = detector.detectMarkers(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    return [] if ids is None else sorted(int(marker) for marker in ids.ravel())


class SheetGeometryTests(unittest.TestCase):
    def test_sheet_is_declared_in_real_millimetres(self) -> None:
        svg = grid_sheet_svg(10, 10)

        self.assertIn('width="144.0mm"', svg)
        self.assertIn('height="162.0mm"', svg)

    def test_sheet_fits_a4_and_us_letter(self) -> None:
        # A4 is 210 x 297, US Letter 216 x 279; both need the smaller margin.
        width = 10 * PITCH_MM + 2 * MARGIN_MM
        height = 10 * PITCH_MM + 2 * MARGIN_MM + 18.0

        self.assertLess(width, 210)
        self.assertLess(height, 279)

    def test_markers_sit_outside_the_active_area(self) -> None:
        active_left = active_top = MARGIN_MM
        active_right = active_bottom = MARGIN_MM + 10 * PITCH_MM

        for _, x, y in marker_origins(10, 10):
            clear = (
                x + MARKER_MM <= active_left - MARKER_GAP_MM + 0.001
                or x >= active_right + MARKER_GAP_MM - 0.001
                or y + MARKER_MM <= active_top - MARKER_GAP_MM + 0.001
                or y >= active_bottom + MARKER_GAP_MM - 0.001
            )
            self.assertTrue(clear, msg=f"marker at ({x}, {y}) overlaps the grid")

    def test_one_marker_per_corner_with_distinct_ids(self) -> None:
        origins = marker_origins(10, 10)

        self.assertEqual(len(origins), 4)
        self.assertEqual(sorted(marker for marker, _, _ in origins), sorted(MARKER_IDS))


class MarkerDetectionTests(unittest.TestCase):
    def test_all_four_markers_read_at_the_current_camera_resolution(self) -> None:
        # 1280 px across the 144 mm sheet.
        self.assertEqual(_detect(render_for_check(10, 10, 8.9)), sorted(MARKER_IDS))

    def test_markers_still_read_at_full_board_scale(self) -> None:
        # A 63 x 63 cm board in one 1080p frame is the tightest case the spec
        # has to reach, so the marker size is chosen to survive it.
        self.assertEqual(_detect(render_for_check(10, 10, 2.5)), sorted(MARKER_IDS))

    def test_markers_survive_camera_blur_and_noise(self) -> None:
        image = render_for_check(10, 10, 8.9)
        blurred = cv2.GaussianBlur(image, (5, 5), 1.2).astype(np.int16)
        blurred += np.random.default_rng(0).normal(0, 6, blurred.shape).astype(np.int16)

        self.assertEqual(
            _detect(np.clip(blurred, 0, 255).astype(np.uint8)), sorted(MARKER_IDS)
        )


if __name__ == "__main__":
    unittest.main()

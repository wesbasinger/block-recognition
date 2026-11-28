import unittest

import cv2
import numpy as np

import grid_sheet
from grid import sheet_homography
from rig_check import (
    Reading,
    ladder_readings,
    lighting_map,
    neutral_cast,
    quad_in_frame,
    relative_reflectance,
    report,
    sheet_corners_in_frame,
)

PX_PER_MM = 8.0


def _photographed(corners, size=(960, 1280), mat_gray=grid_sheet.MAT_GRAY,
                  exposure=1.0):
    """The printed sheet as seen by a camera at some angle.

    `exposure` below 1.0 is what an honestly exposed capture looks like: the
    renderer draws bare paper at a flat 255, which a real sensor only produces
    when it is saturated, so tests about clipping have to back it off.
    """
    sheet = grid_sheet.render_for_check(10, 10, PX_PER_MM, mat_gray)
    height, width = sheet.shape[:2]
    source = np.array(((0, 0), (width, 0), (width, height), (0, height)), np.float32)
    transform = cv2.getPerspectiveTransform(source, np.array(corners, np.float32))
    frame = cv2.warpPerspective(sheet, transform, (size[1], size[0]),
                                borderValue=(255, 255, 255))
    if exposure == 1.0:
        return frame
    return np.clip(frame.astype(np.float32) * exposure, 0, 255).astype(np.uint8)


WHOLE = ((180, 40), (1120, 60), (1105, 915), (195, 900))
# Pushed down the frame until the ladder along the bottom falls off the edge.
CROPPED = ((180, 120), (1120, 140), (1105, 1120), (195, 1105))


class QuadInFrameTests(unittest.TestCase):
    def test_a_rectangle_inside_the_image_is_in_frame(self) -> None:
        self.assertTrue(quad_in_frame(np.array([(10, 10), (90, 10), (90, 90), (10, 90)]),
                                      (100, 100)))

    def test_one_corner_outside_is_enough_to_fail(self) -> None:
        for bad in ((-5, 10), (98, 10), (10, -5), (10, 98)):
            points = np.array([bad, (50, 10), (50, 50), (10, 50)])
            self.assertFalse(quad_in_frame(points, (100, 100)), msg=f"{bad}")

    def test_the_edge_itself_does_not_count_as_seen(self) -> None:
        points = np.array([(0, 0), (50, 0), (50, 50), (0, 50)])
        self.assertFalse(quad_in_frame(points, (100, 100)))


class FramingTests(unittest.TestCase):
    def test_a_fully_visible_sheet_reports_every_corner(self) -> None:
        frame = _photographed(WHOLE)
        corners = sheet_corners_in_frame(frame, sheet_homography(frame))

        self.assertTrue(all(corners.values()), msg=str(corners))

    def test_a_sheet_running_off_the_bottom_is_caught(self) -> None:
        frame = _photographed(CROPPED)
        corners = sheet_corners_in_frame(frame, sheet_homography(frame))

        self.assertFalse(corners["bottom-left"])
        self.assertFalse(corners["bottom-right"])
        self.assertTrue(corners["top-left"])


class LadderReadingTests(unittest.TestCase):
    """The defect this module exists for: a cut-off patch must not read as a number."""

    def test_every_patch_reads_when_the_sheet_is_in_frame(self) -> None:
        frame = _photographed(WHOLE)
        readings = ladder_readings(frame, sheet_homography(frame))

        self.assertEqual(len(readings), len(grid_sheet.LADDER_GRAYS))
        self.assertTrue(all(r.seen for r in readings),
                        msg=str([r.ink for r in readings if not r.seen]))

    def test_a_patch_off_the_edge_reads_as_unseen_not_as_black(self) -> None:
        frame = _photographed(CROPPED)
        readings = ladder_readings(frame, sheet_homography(frame))

        self.assertTrue(any(not r.seen for r in readings),
                        "a cut-off ladder was reported as if it had been measured")
        for reading in readings:
            if not reading.seen:
                self.assertIsNone(reading.lab)
                self.assertIsNone(reading.lightness)

    def test_readings_recover_the_tints_that_were_printed(self) -> None:
        frame = _photographed(WHOLE)
        readings = ladder_readings(frame, sheet_homography(frame))

        for reading in readings:
            # float() first: the uint8 that comes back overflows on * 100.
            printed = float(cv2.cvtColor(
                np.full((1, 1, 3), round(reading.gray * 255), np.uint8),
                cv2.COLOR_BGR2LAB)[0, 0, 0]) * 100 / 255
            self.assertAlmostEqual(reading.lightness, printed, delta=4,
                                   msg=f"{reading.ink}% ink")

    def test_reflectance_is_exposure_independent(self) -> None:
        # The same sheet photographed darker must give the same ratios, which
        # is what makes two captures comparable at all.
        bright = _photographed(WHOLE, exposure=0.85)
        dim = (bright.astype(np.float32) * 0.55).astype(np.uint8)

        a = relative_reflectance(ladder_readings(bright, sheet_homography(bright)))
        b = relative_reflectance(ladder_readings(dim, sheet_homography(dim)))

        for one, two, reading in zip(a, b, ladder_readings(bright, sheet_homography(bright))):
            self.assertIsNotNone(one, msg=f"{reading.ink}% ink unusable when bright")
            self.assertIsNotNone(two, msg=f"{reading.ink}% ink unusable when dim")
            self.assertAlmostEqual(one, two, delta=0.06, msg=f"{reading.ink}% ink")

    def test_reflectance_needs_the_paper_patch(self) -> None:
        readings = [Reading(ink=0, gray=1.0, lab=None),
                    Reading(ink=50, gray=0.5, lab=(128.0, 128.0, 128.0))]
        self.assertEqual(relative_reflectance(readings), [None, None])


class ClippingTests(unittest.TestCase):
    """A blown patch returns a number, and the number is a lie.

    Bare paper reading L* 100.0 with a* and b* exactly zero is a saturated
    sensor, not a measurement. Anchoring the reflectance column on it pulls
    every darker patch up towards the middle, which is how an overexposed
    capture quietly reports a flatter printer than the one in the room.
    """

    def _overexposed(self, factor=2.4):
        frame = _photographed(WHOLE).astype(np.float32) * factor
        return np.clip(frame, 0, 255).astype(np.uint8)

    def test_a_clipped_patch_is_seen_but_not_usable(self) -> None:
        frame = self._overexposed()
        paper = ladder_readings(frame, sheet_homography(frame))[0]

        self.assertEqual(paper.ink, 0)
        self.assertTrue(paper.seen, "it is in frame, just blown")
        self.assertFalse(paper.usable)
        self.assertGreater(paper.clipped, 0.5)

    def test_an_honest_capture_leaves_every_patch_usable(self) -> None:
        frame = _photographed(WHOLE, exposure=0.85)
        readings = ladder_readings(frame, sheet_homography(frame))

        self.assertTrue(all(r.usable for r in readings),
                        msg=str([r.ink for r in readings if not r.usable]))

    def test_reflectance_refuses_a_clipped_paper_reference(self) -> None:
        frame = self._overexposed()
        readings = ladder_readings(frame, sheet_homography(frame))

        self.assertTrue(all(value is None for value in relative_reflectance(readings)),
                        "reflectance was computed against a blown white point")

    def test_white_balance_ignores_clipped_patches(self) -> None:
        # A saturated patch reads a* 0, b* 0 whatever the real cast is, so
        # including it would always drag the measured cast towards neutral.
        frame = self._overexposed().astype(np.float32)
        frame[:, :, 0] *= 1.3
        frame = np.clip(frame, 0, 255).astype(np.uint8)

        readings = ladder_readings(frame, sheet_homography(frame))
        self.assertTrue(any(not r.usable for r in readings), "nothing got clipped")
        cast = neutral_cast(readings)
        if cast is not None:
            self.assertLess(cast[1], -1.0)

    def test_the_report_names_the_clipped_patches(self) -> None:
        text = report(self._overexposed())

        self.assertIn("clipped", text)
        self.assertIn("cannot be anchored", text)


class CastAndLightingTests(unittest.TestCase):
    def test_a_neutral_print_reports_no_cast(self) -> None:
        frame = _photographed(WHOLE)
        a, b = neutral_cast(ladder_readings(frame, sheet_homography(frame)))

        self.assertAlmostEqual(a, 0.0, delta=1.5)
        self.assertAlmostEqual(b, 0.0, delta=1.5)

    def test_a_blue_cast_shows_up_as_negative_b(self) -> None:
        frame = _photographed(WHOLE).astype(np.float32)
        frame[:, :, 0] *= 1.25  # lift the blue channel
        frame = np.clip(frame, 0, 255).astype(np.uint8)

        _, b = neutral_cast(ladder_readings(frame, sheet_homography(frame)))
        self.assertLess(b, -3.0)

    def test_even_light_gives_a_flat_map(self) -> None:
        grid = lighting_map(_photographed(WHOLE))

        self.assertEqual(grid.shape, (10, 10))
        self.assertLess(float(grid.max() - grid.min()), 4.0)

    def test_a_gradient_shows_up_in_the_map(self) -> None:
        frame = _photographed(WHOLE).astype(np.float32)
        ramp = np.linspace(1.3, 0.6, frame.shape[0])[:, None, None]
        frame = np.clip(frame * ramp, 0, 255).astype(np.uint8)

        grid = lighting_map(frame)
        self.assertGreater(float(grid[0].mean() - grid[-1].mean()), 10.0)


class ReportTests(unittest.TestCase):
    def test_the_report_says_so_when_the_sheet_runs_off(self) -> None:
        text = report(_photographed(CROPPED))

        self.assertIn("runs off the image", text)
        self.assertIn("off the edge", text)
        self.assertIn("nothing usable", text)

    def test_the_report_is_clean_for_a_good_capture(self) -> None:
        text = report(_photographed(WHOLE, exposure=0.85))

        self.assertIn("the whole sheet is in the image", text)
        self.assertNotIn("not in frame", text)
        self.assertNotIn("clipped, so not a measurement", text)

    def test_the_report_gives_up_politely_with_no_markers(self) -> None:
        text = report(np.full((480, 640, 3), 200, np.uint8))

        self.assertIn("fewer than two ArUco markers", text)


if __name__ == "__main__":
    unittest.main()

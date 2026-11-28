import unittest

import cv2
import numpy as np

from grid_sheet import (
    LADDER_GRAYS,
    LADDER_MM,
    MARGIN_MM,
    MARKER_GAP_MM,
    MARKER_IDS,
    MARKER_MM,
    MAT_GRAY,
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


class MatTintTests(unittest.TestCase):
    """The active area is printed grey so white paper stops setting exposure."""

    def _rendered(self, mat_gray=MAT_GRAY, px_per_mm=8.0):
        return render_for_check(10, 10, px_per_mm, mat_gray), px_per_mm

    def test_cell_centres_carry_the_requested_tint(self) -> None:
        image, px_per_mm = self._rendered()

        for row, col in ((0, 0), (4, 6), (9, 9)):
            x = round((MARGIN_MM + (col + 0.5) * PITCH_MM) * px_per_mm)
            y = round((MARGIN_MM + (row + 0.5) * PITCH_MM) * px_per_mm)
            self.assertAlmostEqual(float(image[y, x].mean()),
                                   MAT_GRAY * 255, delta=2,
                                   msg=f"cell ({row}, {col}) is not the mat tint")

    def test_the_tint_follows_the_requested_ink(self) -> None:
        centre = lambda img, p: float(img[round(27 * p), round(27 * p)].mean())

        for ink in (0, 25, 50, 70):
            image, px_per_mm = self._rendered(1.0 - ink / 100)
            self.assertAlmostEqual(centre(image, px_per_mm),
                                   (1.0 - ink / 100) * 255, delta=2,
                                   msg=f"{ink}% ink did not reach the mat")

    def test_grid_lines_stay_darker_than_the_mat_at_every_tint(self) -> None:
        # If a line ever came out lighter than the mat it would read as a
        # bright stripe, and anything downstream looking for dark cell edges
        # would quietly invert.
        for ink in (0, 25, 50, 70):
            image, px_per_mm = self._rendered(1.0 - ink / 100)
            line_x = round((MARGIN_MM + 3 * PITCH_MM) * px_per_mm)
            y = round((MARGIN_MM + 3.5 * PITCH_MM) * px_per_mm)
            line = float(image[y, line_x - 1 : line_x + 2].min())
            mat = float(image[y, line_x + 12].mean())
            self.assertLess(line, mat - 8, msg=f"line vanished at {ink}% ink")

    def test_the_tint_keeps_clear_of_the_markers_quiet_zones(self) -> None:
        image, px_per_mm = self._rendered()

        for _, x, y in marker_origins(10, 10):
            # A ring just outside the marker has to stay bare paper, or the
            # contour ArUco looks for loses its light surround.
            ring = round((MARKER_GAP_MM - 1.0) * px_per_mm)
            x0 = round(x * px_per_mm) - ring
            y0 = round(y * px_per_mm) - ring
            side = round(MARKER_MM * px_per_mm) + 2 * ring
            crop = image[y0 : y0 + side, x0 : x0 + side].copy()
            crop[ring:-ring, ring:-ring] = 255  # blank the marker itself
            self.assertEqual(int(crop.min()), 255,
                             msg=f"the mat reaches the marker at ({x}, {y})")

    def test_the_margins_carry_the_tint_too(self) -> None:
        # Bare paper beside the active area blows out at the exposure the mat
        # wants, and the glare off it costs contrast where the dark rods are.
        image, px_per_mm = self._rendered()
        active = (round(MARGIN_MM * px_per_mm),
                  round((MARGIN_MM + 10 * PITCH_MM) * px_per_mm))

        for x_mm, y_mm in ((72.0, 10.0), (72.0, 128.0), (8.0, 72.0), (136.0, 72.0)):
            x, y = round(x_mm * px_per_mm), round(y_mm * px_per_mm)
            self.assertFalse(active[0] <= x < active[1] and active[0] <= y < active[1],
                             "that sample is inside the active area, not the margin")
            self.assertAlmostEqual(float(image[y, x].mean()), MAT_GRAY * 255, delta=2,
                                   msg=f"margin at ({x_mm}, {y_mm}) is bare paper")

    def test_markers_still_read_with_the_mat_printed(self) -> None:
        image, _ = self._rendered(px_per_mm=8.9)
        self.assertEqual(_detect(image), sorted(MARKER_IDS))


class PrintedPdfTests(unittest.TestCase):
    """Rasterise the real PDF, since that is the thing that gets printed.

    Marker detection once passed on hand-drawn geometry while failing on the
    actual PDF: abutting rectangles leave a hairline seam when a real renderer
    antialiases them, and a seam in a marker's black border hides it. Only
    rendering the shipped file catches that.
    """

    DPI = 300

    @classmethod
    def setUpClass(cls) -> None:
        import shutil
        import subprocess
        import tempfile
        from pathlib import Path

        from grid_sheet import grid_sheet_pdf

        if not shutil.which("pdftoppm"):
            raise unittest.SkipTest("pdftoppm not installed")
        cls._directory = tempfile.TemporaryDirectory()
        base = Path(cls._directory.name)
        (base / "sheet.pdf").write_bytes(grid_sheet_pdf(10, 10))
        subprocess.run(
            ["pdftoppm", "-r", str(cls.DPI), "-png",
             str(base / "sheet.pdf"), str(base / "page")],
            check=True, capture_output=True,
        )
        rendered = sorted(base.glob("page*.png"))
        cls.image = cv2.imread(str(rendered[0]), cv2.IMREAD_GRAYSCALE)

    @classmethod
    def tearDownClass(cls) -> None:
        if hasattr(cls, "_directory"):
            cls._directory.cleanup()

    @property
    def px_per_mm(self) -> float:
        return self.DPI / 25.4

    def test_the_page_is_the_size_it_claims(self) -> None:
        height, width = self.image.shape
        self.assertAlmostEqual(width / self.px_per_mm, 144.0, delta=0.1)
        self.assertAlmostEqual(height / self.px_per_mm, 162.0, delta=0.1)

    def test_the_ruler_bar_really_is_100_mm(self) -> None:
        # Everything else on the sheet is only as right as this is. The end
        # ticks are drawn centred on the bar's ends, so rows below the bar's
        # top edge read 0.2 mm long at each end; the narrowest row across the
        # bar's thickness is the bar itself.
        lengths = []
        for offset_mm in np.arange(-0.15, 0.2, 0.02):
            row = self.image[round((133 + offset_mm) * self.px_per_mm)]
            dark = np.nonzero(row < 128)[0]
            if len(dark) < 2:
                continue
            runs = np.split(dark, np.nonzero(np.diff(dark) > 2)[0] + 1)
            longest = max(runs, key=len)
            if (longest[-1] - longest[0]) / self.px_per_mm > 50:
                lengths.append((longest[-1] - longest[0] + 1) / self.px_per_mm)

        self.assertTrue(lengths, "no ruler bar found on the page")
        self.assertAlmostEqual(min(lengths), 100.0, delta=0.05)

    def test_every_marker_reads_off_the_printed_page(self) -> None:
        self.assertEqual(_detect(cv2.cvtColor(self.image, cv2.COLOR_GRAY2BGR)),
                         sorted(MARKER_IDS))

    def test_every_marker_still_reads_at_camera_resolutions(self) -> None:
        height, width = self.image.shape
        for across in (1920, 1280, 900, 640):
            small = cv2.resize(self.image, (across, round(height * across / width)),
                               interpolation=cv2.INTER_AREA)
            self.assertEqual(
                _detect(cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)), sorted(MARKER_IDS),
                msg=f"markers lost at {across} px across the sheet",
            )

    def test_the_mat_really_is_grey_on_the_printed_page(self) -> None:
        for row, col in ((0, 0), (4, 6), (9, 9)):
            x = round((MARGIN_MM + (col + 0.5) * PITCH_MM) * self.px_per_mm)
            y = round((MARGIN_MM + (row + 0.5) * PITCH_MM) * self.px_per_mm)
            patch = self.image[y - 8 : y + 8, x - 8 : x + 8]
            self.assertAlmostEqual(float(patch.mean()), MAT_GRAY * 255, delta=3,
                                   msg=f"cell ({row}, {col}) on the printed page")

    def test_the_ladder_steps_down_in_order_and_hits_its_ends(self) -> None:
        # The ladder is only worth photographing if each patch is the value it
        # is labelled with, so a measurement off the print means something.
        bar_y = MARGIN_MM + 10 * PITCH_MM + MARGIN_MM * 0.5
        ladder_y = bar_y + 13.0
        patch_w = 100.0 / len(LADDER_GRAYS)
        y = round((ladder_y + LADDER_MM / 2) * self.px_per_mm)

        read = []
        for index, gray in enumerate(LADDER_GRAYS):
            x = round((MARGIN_MM + (index + 0.5) * patch_w) * self.px_per_mm)
            patch = self.image[y - 6 : y + 6, x - 6 : x + 6]
            read.append(float(patch.mean()))
            self.assertAlmostEqual(read[-1], gray * 255, delta=3,
                                   msg=f"ladder patch {index} ({gray})")

        self.assertEqual(read, sorted(read, reverse=True))
        self.assertGreater(read[0] - read[-1], 200, "the ladder has no range")

    def test_no_text_or_line_runs_off_the_top_or_bottom_edge(self) -> None:
        # The header line once had its ascenders cut off by the page edge. The
        # tint now runs to the edge on purpose, so the check is that nothing
        # DARKER than the tint -- a glyph, a rule, a marker -- reaches it.
        edge = round(1.0 * self.px_per_mm)
        floor = MAT_GRAY * 255 - 4
        self.assertGreater(int(self.image[:edge].min()), floor, "a mark off the top")
        self.assertGreater(int(self.image[-edge:].min()), floor, "a mark off the bottom")

    def test_the_ladder_fits_on_the_page_under_its_labels(self) -> None:
        from grid_sheet import sheet_size

        bar_y = MARGIN_MM + 10 * PITCH_MM + MARGIN_MM * 0.5
        label_baseline = bar_y + 13.0 + LADDER_MM + 3.6
        self.assertLess(label_baseline + 1.0, sheet_size(10, 10)[1])

    def test_the_marker_borders_have_no_seams_in_them(self) -> None:
        # The specific defect: one pale pixel inside a black border ring.
        from grid_sheet import MARKER_MM, marker_origins

        module = MARKER_MM / 6 * self.px_per_mm
        for marker_id, x, y in marker_origins(10, 10):
            x0, y0 = round(x * self.px_per_mm), round(y * self.px_per_mm)
            side = round(MARKER_MM * self.px_per_mm)
            crop = self.image[y0 : y0 + side, x0 : x0 + side]
            inset = round(module * 0.25)
            top = crop[inset : round(module) - inset, :]
            left = crop[:, inset : round(module) - inset]
            self.assertEqual((top > 128).sum(), 0, msg=f"seam in marker {marker_id} top")
            self.assertEqual((left > 128).sum(), 0,
                             msg=f"seam in marker {marker_id} left border")


if __name__ == "__main__":
    unittest.main()

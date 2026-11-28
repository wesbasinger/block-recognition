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

"""Flat-field correction: divide the hood's light out of a warped board."""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

import flat_field
from cell_classifier import patch_lab
from grid import DEFAULT_SPEC, cell_patch, order_corners, warp_to_grid

SIZE = (480, 640)  # height, width
CORNERS = order_corners(((150, 70), (480, 90), (460, 400), (130, 380)))
MAT_BGR = (120, 118, 122)
BROWN_BGR = (40, 60, 140)
RED_BGR = (50, 50, 200)


def _grid_image(rods=()):
    """A warped-size board: grey mat, darker grid lines, rods as (row, col, bgr)."""
    spec = DEFAULT_SPEC
    image = np.full((spec.rows * spec.cell_pixels, spec.cols * spec.cell_pixels, 3),
                    MAT_BGR, dtype=np.uint8)
    for k in range(spec.rows + 1):
        image[min(k * spec.cell_pixels, image.shape[0] - 1), :] = (95, 95, 95)
        image[:, min(k * spec.cell_pixels, image.shape[1] - 1)] = (95, 95, 95)
    for row, col, bgr in rods:
        top, left = row * spec.cell_pixels, col * spec.cell_pixels
        image[top + 1:top + spec.cell_pixels, left + 1:left + spec.cell_pixels] = bgr
    return image


def _light():
    """A camera-fixed light field falling from 100% to 50% across the grid.

    Steeper than the rig's measured 58-100%, so a pass here has margin.
    """
    ys, xs = np.mgrid[0:SIZE[0], 0:SIZE[1]].astype(np.float32)
    across = np.clip((xs - 130) / 350, 0, 1) * 0.6 + np.clip((ys - 70) / 330, 0, 1) * 0.4
    falloff = 1.0 - 0.5 * across
    return np.repeat(falloff[..., None], 3, axis=2)


def _photograph(grid_image, corners=CORNERS, lit=True):
    """The board seen by the camera through `corners`, under the uneven light."""
    height, width = grid_image.shape[:2]
    source = np.array(((0, 0), (width, 0), (width, height), (0, height)), np.float32)
    transform = cv2.getPerspectiveTransform(source, np.asarray(corners, np.float32))
    frame = cv2.warpPerspective(grid_image, transform, (SIZE[1], SIZE[0]),
                                borderValue=MAT_BGR)
    if not lit:
        return frame
    return flat_field.to_encoded(flat_field.to_linear(frame) * _light())


def _cell_lab(warped, row, col):
    return patch_lab(cell_patch(warped, row, col))[0]


class EncodingTests(unittest.TestCase):
    def test_linear_round_trip_is_lossless_on_8_bit_values(self) -> None:
        values = np.arange(256, dtype=np.uint8)
        np.testing.assert_array_equal(
            flat_field.to_encoded(flat_field.to_linear(values)), values)


class CorrectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.flat = flat_field.measure(_photograph(_grid_image()), CORNERS, ordered=False)

    def _mat_spread(self, warped, rods=()):
        occupied = {(row, col) for row, col, _ in rods}
        lightness = [_cell_lab(warped, row, col)[0]
                     for row in range(10) for col in range(10)
                     if (row, col) not in occupied]
        return (max(lightness) - min(lightness)) * 100 / 255

    def test_the_uneven_light_really_is_uneven(self) -> None:
        warped = warp_to_grid(_photograph(_grid_image()), CORNERS)
        self.assertGreater(self._mat_spread(warped), 10)

    def test_bare_mat_comes_out_level(self) -> None:
        frame = _photograph(_grid_image())
        warped = flat_field.correct(warp_to_grid(frame, CORNERS), self.flat, CORNERS,
                                    ordered=False)
        self.assertLess(self._mat_spread(warped), 2.0)

    def test_a_rod_reads_the_same_wherever_the_light_put_it(self) -> None:
        """The brown that drifted towards red along its run on the real rig."""
        rods = [(0, 0, BROWN_BGR), (9, 9, BROWN_BGR)]
        frame = _photograph(_grid_image(rods))
        raw = warp_to_grid(frame, CORNERS)
        fixed = flat_field.correct(raw, self.flat, CORNERS, ordered=False)
        before = np.linalg.norm(_cell_lab(raw, 0, 0) - _cell_lab(raw, 9, 9))
        after = np.linalg.norm(_cell_lab(fixed, 0, 0) - _cell_lab(fixed, 9, 9))
        self.assertGreater(before, 15)
        self.assertLess(after, 3)

    def test_the_field_follows_the_camera_when_the_sheet_moves(self) -> None:
        moved = CORNERS + np.array((14, -9), np.float32)
        frame = _photograph(_grid_image(), moved)
        warped = flat_field.correct(warp_to_grid(frame, moved), self.flat, moved,
                                    ordered=False)
        self.assertLess(self._mat_spread(warped), 2.5)

    def test_colors_stay_apart_after_correction(self) -> None:
        rods = [(2, 3, BROWN_BGR), (7, 8, RED_BGR)]
        frame = _photograph(_grid_image(rods))
        fixed = flat_field.correct(warp_to_grid(frame, CORNERS), self.flat, CORNERS,
                                   ordered=False)
        unlit = warp_to_grid(_photograph(_grid_image(rods), lit=False), CORNERS)
        for row, col, _ in rods:
            # Brought to the mat's median light level, not to the unlit frame's,
            # so compare hue and saturation rather than absolute lightness.
            self.assertLess(np.linalg.norm(_cell_lab(fixed, row, col)[1:] -
                                           _cell_lab(unlit, row, col)[1:]), 6)


class GuardTests(unittest.TestCase):
    def test_refuses_a_board_with_a_rod_on_it(self) -> None:
        frame = _photograph(_grid_image([(4, 4, BROWN_BGR)]))
        with self.assertRaises(ValueError) as caught:
            flat_field.measure(frame, CORNERS, ordered=False)
        self.assertIn("(4, 4)", str(caught.exception))

    def test_refuses_a_board_with_a_black_rod_on_it(self) -> None:
        frame = _photograph(_grid_image([(5, 1, (25, 22, 24))]))
        with self.assertRaises(ValueError):
            flat_field.measure(frame, CORNERS, ordered=False)

    def test_accepts_bare_mat_under_uneven_light(self) -> None:
        flat_field.measure(_photograph(_grid_image()), CORNERS, ordered=False)


class StorageTests(unittest.TestCase):
    def test_field_survives_a_save_and_load(self) -> None:
        flat = flat_field.measure(_photograph(_grid_image()), CORNERS, ordered=False)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "flat.npz"
            flat_field.save(path, flat, exposure=167)
            loaded = flat_field.load(path)
        np.testing.assert_allclose(loaded["field"], flat["field"])
        np.testing.assert_allclose(loaded["level"], flat["level"])
        self.assertEqual(loaded["exposure"], 167)


if __name__ == "__main__":
    unittest.main()

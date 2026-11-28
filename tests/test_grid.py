import unittest

import cv2
import numpy as np

from grid import (
    DEFAULT_SPEC,
    GridSpec,
    cell_patch,
    load_corners,
    order_corners,
    save_corners,
    warp_to_grid,
)

SQUARE = ((100, 50), (420, 50), (420, 370), (100, 370))
# A camera off to one side: the far edge of the grid is shorter than the near one.
SKEWED = ((140, 60), (470, 95), (430, 360), (95, 320))


def _board(corners, spec=DEFAULT_SPEC, size=(480, 640)):
    """A frame with a checkerboard painted inside the given quad."""
    grid = np.zeros((spec.rows * spec.cell_pixels, spec.cols * spec.cell_pixels, 3),
                    dtype=np.uint8)
    for row in range(spec.rows):
        for col in range(spec.cols):
            color = (40, 40, 40) if (row + col) % 2 else (230, 230, 230)
            top, left = row * spec.cell_pixels, col * spec.cell_pixels
            grid[top : top + spec.cell_pixels, left : left + spec.cell_pixels] = color

    frame = np.zeros((*size, 3), dtype=np.uint8)
    height, width = grid.shape[:2]
    source = np.array(((0, 0), (width, 0), (width, height), (0, height)), dtype=np.float32)
    transform = cv2.getPerspectiveTransform(source, order_corners(corners))
    return cv2.warpPerspective(grid, transform, (size[1], size[0]))


class OrderCornersTests(unittest.TestCase):
    def test_orders_any_clicking_sequence_the_same_way(self) -> None:
        expected = order_corners(SQUARE)
        for shuffled in ((2, 0, 3, 1), (3, 2, 1, 0), (1, 3, 0, 2)):
            points = [SQUARE[index] for index in shuffled]
            np.testing.assert_allclose(order_corners(points), expected)

    def test_top_left_comes_first_on_a_skewed_quad(self) -> None:
        ordered = order_corners(SKEWED)
        self.assertEqual(tuple(ordered[0]), (140, 60))
        self.assertEqual(tuple(ordered[2]), (430, 360))

    def test_rejects_repeated_corners(self) -> None:
        with self.assertRaises(ValueError):
            order_corners(((10, 10), (10, 10), (90, 10), (90, 90)))


class WarpTests(unittest.TestCase):
    def test_warped_image_is_one_cell_block_per_cell(self) -> None:
        warped = warp_to_grid(_board(SQUARE), SQUARE)

        self.assertEqual(warped.shape[:2], (DEFAULT_SPEC.rows * DEFAULT_SPEC.cell_pixels,
                                            DEFAULT_SPEC.cols * DEFAULT_SPEC.cell_pixels))
        for row in range(DEFAULT_SPEC.rows):
            for col in range(DEFAULT_SPEC.cols):
                patch = cell_patch(warped, row, col)
                expected = 40 if (row + col) % 2 else 230
                self.assertAlmostEqual(float(patch.mean()), expected, delta=12,
                                       msg=f"cell ({row}, {col})")

    def test_perspective_is_removed_from_a_skewed_view(self) -> None:
        warped = warp_to_grid(_board(SKEWED), SKEWED)

        for row in range(DEFAULT_SPEC.rows):
            for col in range(DEFAULT_SPEC.cols):
                patch = cell_patch(warped, row, col)
                expected = 40 if (row + col) % 2 else 230
                self.assertAlmostEqual(float(patch.mean()), expected, delta=25,
                                       msg=f"cell ({row}, {col})")

    def test_grid_size_follows_the_spec(self) -> None:
        spec = GridSpec(rows=30, cols=30, cell_pixels=16)
        warped = warp_to_grid(_board(SQUARE, spec), SQUARE, spec)

        self.assertEqual(warped.shape[:2], (480, 480))
        self.assertEqual(cell_patch(warped, 29, 29, spec).shape[:2], (6, 6))

    def test_rejects_a_single_channel_frame(self) -> None:
        with self.assertRaises(ValueError):
            warp_to_grid(np.zeros((480, 640), dtype=np.uint8), SQUARE)


class CellPatchTests(unittest.TestCase):
    def test_patch_sits_inside_its_own_cell(self) -> None:
        warped = np.zeros((320, 320, 3), dtype=np.uint8)
        warped[32:64, 64:96] = 200  # exactly cell (1, 2)

        self.assertEqual(float(cell_patch(warped, 1, 2).mean()), 200)
        for row, col in ((0, 2), (2, 2), (1, 1), (1, 3)):
            self.assertEqual(float(cell_patch(warped, row, col).mean()), 0)

    def test_rejects_cells_outside_the_grid(self) -> None:
        warped = np.zeros((320, 320, 3), dtype=np.uint8)
        for row, col in ((-1, 0), (0, -1), (10, 0), (0, 10)):
            with self.assertRaises(IndexError):
                cell_patch(warped, row, col)


class CornerFileTests(unittest.TestCase):
    def test_corners_survive_a_save_and_load(self) -> None:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corners.json"
            save_corners(path, SKEWED)
            np.testing.assert_allclose(load_corners(path), order_corners(SKEWED))


if __name__ == "__main__":
    unittest.main()

import json
import unittest

from block_list import (
    CUISENAIRE,
    HORIZONTAL,
    VERTICAL,
    block_list,
    coverings,
    group_rods,
    to_json_line,
)
from cell_classifier import MAT, ROD_VALUES, UNKNOWN, CellLabel

TIMESTAMP = "2026-11-28T09:30:00"


def _label(name):
    return CellLabel(name, ROD_VALUES.get(name), 0.0, 99.0, 0.0)


def _labels(layout):
    """Build a grid of CellLabels from a table of names."""
    return [[_label(name) for name in row] for row in layout]


def _bare(rows=10, cols=10):
    return [[MAT] * cols for _ in range(rows)]


def _placed(layout, row, col, name, orientation):
    """Lay one rod of `name` on a layout table, the way the board would hold it."""
    for step in range(ROD_VALUES[name]):
        if orientation == HORIZONTAL:
            layout[row][col + step] = name
        else:
            layout[row + step][col] = name
    return layout


class CoveringsTests(unittest.TestCase):
    def test_a_run_of_one_rod_length_covers_exactly_one_way(self) -> None:
        cells = [(0, col) for col in range(3)]

        self.assertEqual(coverings(cells, 3), [[(HORIZONTAL, 0, 0)]])

    def test_a_double_length_run_splits_into_two_rods(self) -> None:
        covers = coverings([(4, col) for col in range(6)], 3)

        self.assertEqual(covers, [[(HORIZONTAL, 4, 0), (HORIZONTAL, 4, 3)]])

    def test_a_run_that_does_not_divide_cannot_be_covered(self) -> None:
        self.assertEqual(coverings([(0, col) for col in range(4)], 3), [])

    def test_a_square_of_side_equal_to_the_length_is_ambiguous(self) -> None:
        # Two purple rods side by side read either way; nothing says which.
        cells = [(row, col) for row in range(2) for col in range(2)]

        self.assertEqual(len(coverings(cells, 2)), 2)

    def test_single_cell_rods_are_never_ambiguous(self) -> None:
        # White is one cell, so horizontal and vertical are the same placement
        # and must not be counted as two readings of the same square.
        cells = [(row, col) for row in range(2) for col in range(2)]

        self.assertEqual(len(coverings(cells, 1)), 1)


class GroupRodsTests(unittest.TestCase):
    def test_reads_a_single_horizontal_rod(self) -> None:
        blocks, unassigned = group_rods(
            _labels(_placed(_bare(), 2, 0, "light_green", HORIZONTAL))
        )

        self.assertEqual(unassigned, [])
        self.assertEqual(len(blocks), 1)
        self.assertEqual(
            (blocks[0].color, blocks[0].value, blocks[0].row, blocks[0].col,
             blocks[0].orientation),
            ("light_green", 3, 2, 0, HORIZONTAL),
        )

    def test_reads_a_vertical_rod(self) -> None:
        blocks, _ = group_rods(_labels(_placed(_bare(), 1, 4, "yellow", VERTICAL)))

        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0].orientation, VERTICAL)
        self.assertEqual((blocks[0].row, blocks[0].col), (1, 4))

    def test_two_rods_of_one_color_touching_end_to_end_stay_separate(self) -> None:
        layout = _placed(_bare(), 0, 0, "red", HORIZONTAL)
        layout = _placed(layout, 0, 2, "red", HORIZONTAL)

        blocks, unassigned = group_rods(_labels(layout))

        self.assertEqual(unassigned, [])
        self.assertEqual([(block.row, block.col) for block in blocks],
                         [(0, 0), (0, 2)])

    def test_rods_of_different_colors_touching_do_not_merge(self) -> None:
        layout = _placed(_bare(), 5, 0, "orange", HORIZONTAL)
        layout = _placed(layout, 6, 0, "blue", HORIZONTAL)

        blocks, unassigned = group_rods(_labels(layout))

        self.assertEqual(unassigned, [])
        self.assertEqual({block.color for block in blocks}, {"orange", "blue"})

    def test_a_patch_that_cannot_be_rods_is_unassigned_not_guessed(self) -> None:
        layout = _bare()
        for col in range(4):  # four light green cells; the rod is three long
            layout[0][col] = "light_green"

        blocks, unassigned = group_rods(_labels(layout))

        self.assertEqual(blocks, [])
        self.assertEqual(unassigned, [(0, 0), (0, 1), (0, 2), (0, 3)])

    def test_an_ambiguous_square_is_unassigned_rather_than_picked(self) -> None:
        layout = _placed(_bare(), 0, 0, "red", HORIZONTAL)
        layout = _placed(layout, 1, 0, "red", HORIZONTAL)

        blocks, unassigned = group_rods(_labels(layout))

        self.assertEqual(blocks, [])
        self.assertEqual(len(unassigned), 4)

    def test_unknown_cells_are_reported_as_unassigned(self) -> None:
        layout = _placed(_bare(), 0, 0, "red", HORIZONTAL)
        layout[5][5] = UNKNOWN

        blocks, unassigned = group_rods(_labels(layout))

        self.assertEqual(len(blocks), 1)
        self.assertEqual(unassigned, [(5, 5)])

    def test_bare_mat_reads_as_nothing_at_all(self) -> None:
        self.assertEqual(group_rods(_labels(_bare())), ([], []))

    def test_white_cubes_are_one_rod_each(self) -> None:
        layout = _bare()
        layout[0][0] = layout[0][1] = "white"

        blocks, unassigned = group_rods(_labels(layout))

        self.assertEqual(unassigned, [])
        self.assertEqual(len(blocks), 2)
        self.assertTrue(all(block.value == 1 for block in blocks))

    def test_rejects_a_ragged_grid(self) -> None:
        with self.assertRaises(ValueError):
            group_rods([[_label(MAT)], [_label(MAT), _label(MAT)]])


class BlockListTests(unittest.TestCase):
    def test_matches_the_published_shape(self) -> None:
        layout = _placed(_bare(), 2, 0, "light_green", HORIZONTAL)
        layout = _placed(layout, 5, 0, "orange", HORIZONTAL)

        payload = block_list(_labels(layout), timestamp=TIMESTAMP)

        self.assertEqual(payload["timestamp"], TIMESTAMP)
        self.assertEqual(payload["grid"], {"rows": 10, "cols": 10})
        self.assertEqual(payload["unassigned_cells"], [])
        self.assertEqual(payload["blocks"][0], {
            "type": CUISENAIRE, "value": 3, "color": "light_green",
            "row": 2, "col": 0, "orientation": HORIZONTAL,
        })
        self.assertEqual(payload["blocks"][1]["color"], "orange")

    def test_unassigned_cells_are_published_as_row_and_col(self) -> None:
        layout = _bare()
        layout[7][3] = UNKNOWN

        payload = block_list(_labels(layout), timestamp=TIMESTAMP)

        self.assertEqual(payload["unassigned_cells"], [{"row": 7, "col": 3}])

    def test_grid_size_follows_the_cells_given(self) -> None:
        payload = block_list(_labels(_bare(rows=30, cols=30)), timestamp=TIMESTAMP)

        self.assertEqual(payload["grid"], {"rows": 30, "cols": 30})

    def test_timestamp_is_filled_in_when_not_supplied(self) -> None:
        payload = block_list(_labels(_bare()))

        self.assertRegex(payload["timestamp"], r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}$")

    def test_serializes_to_one_line_a_consumer_can_read(self) -> None:
        layout = _placed(_bare(), 0, 0, "blue", VERTICAL)
        line = to_json_line(block_list(_labels(layout), timestamp=TIMESTAMP))

        self.assertNotIn("\n", line)
        restored = json.loads(line)
        self.assertEqual(restored["blocks"][0]["value"], 9)
        self.assertEqual(restored["blocks"][0]["orientation"], VERTICAL)


class EndToEndTests(unittest.TestCase):
    """A painted board, through the skewed camera view, back to a block list."""

    def _read_board(self, layout):
        import cv2
        import numpy as np

        from cell_classifier import REFERENCE_HSV, classify_grid
        from grid import DEFAULT_SPEC, order_corners, warp_to_grid

        corners = ((140, 60), (470, 95), (430, 360), (95, 320))
        spec = DEFAULT_SPEC
        flat = np.zeros((spec.rows * spec.cell_pixels, spec.cols * spec.cell_pixels, 3),
                        dtype=np.uint8)
        for row, names in enumerate(layout):
            for col, name in enumerate(names):
                bgr = cv2.cvtColor(
                    np.array([[REFERENCE_HSV[name]]], dtype=np.uint8), cv2.COLOR_HSV2BGR
                )[0, 0]
                top, left = row * spec.cell_pixels, col * spec.cell_pixels
                flat[top : top + spec.cell_pixels, left : left + spec.cell_pixels] = bgr

        height, width = flat.shape[:2]
        source = np.array(((0, 0), (width, 0), (width, height), (0, height)),
                          dtype=np.float32)
        transform = cv2.getPerspectiveTransform(source, order_corners(corners))
        frame = cv2.warpPerspective(flat, transform, (640, 480))

        warped = warp_to_grid(frame, corners, spec)
        return block_list(classify_grid(warped, spec), timestamp=TIMESTAMP)

    def test_a_painted_board_comes_back_as_the_rods_laid_on_it(self) -> None:
        layout = _placed(_bare(), 2, 0, "light_green", HORIZONTAL)
        layout = _placed(layout, 7, 0, "orange", HORIZONTAL)
        layout = _placed(layout, 0, 9, "dark_green", VERTICAL)
        layout[9][0] = "white"

        payload = self._read_board(layout)

        self.assertEqual(payload["unassigned_cells"], [])
        self.assertEqual(
            [(b["color"], b["row"], b["col"], b["orientation"])
             for b in payload["blocks"]],
            [("dark_green", 0, 9, VERTICAL), ("light_green", 2, 0, HORIZONTAL),
             ("orange", 7, 0, HORIZONTAL), ("white", 9, 0, HORIZONTAL)],
        )

    def test_an_empty_board_publishes_an_empty_block_list(self) -> None:
        payload = self._read_board(_bare())

        self.assertEqual(payload["blocks"], [])
        self.assertEqual(payload["unassigned_cells"], [])


if __name__ == "__main__":
    unittest.main()

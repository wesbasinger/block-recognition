import unittest

import cv2
import numpy as np

from cell_classifier import (
    MAT,
    REFERENCE_HSV,
    ROD_VALUES,
    UNKNOWN,
    _bgr_to_lab,
    classify_grid,
    classify_patch,
    label_grid,
    load_references,
    sample_references,
    save_references,
)
from grid import DEFAULT_SPEC, order_corners, warp_to_grid
from rod_vision import ROD_PROFILES

SKEWED = ((140, 60), (470, 95), (430, 360), (95, 320))


def _bgr(hsv):
    return tuple(int(channel) for channel in
                 cv2.cvtColor(np.array([[hsv]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0])


def _patch(hsv, side=16):
    return np.full((side, side, 3), _bgr(hsv), dtype=np.uint8)


def _as_lab(table):
    return {name: _bgr_to_lab(bgr) for name, bgr in table.items()}


def _grid_image(layout, spec=DEFAULT_SPEC):
    """Paint a warped-size grid image from a rows x cols table of color names."""
    image = np.zeros((spec.rows * spec.cell_pixels, spec.cols * spec.cell_pixels, 3),
                     dtype=np.uint8)
    image[:] = _bgr(REFERENCE_HSV[MAT])
    for row, names in enumerate(layout):
        for col, name in enumerate(names):
            top, left = row * spec.cell_pixels, col * spec.cell_pixels
            image[top : top + spec.cell_pixels, left : left + spec.cell_pixels] = _bgr(
                REFERENCE_HSV[name]
            )
    return image


def _as_seen_by_the_camera(grid_image, corners=SKEWED, size=(480, 640)):
    """Project a flat grid image into a skewed camera view."""
    height, width = grid_image.shape[:2]
    source = np.array(((0, 0), (width, 0), (width, height), (0, height)), dtype=np.float32)
    transform = cv2.getPerspectiveTransform(source, order_corners(corners))
    frame = cv2.warpPerspective(grid_image, transform, (size[1], size[0]))
    return frame


class ReferenceTableTests(unittest.TestCase):
    def test_every_rod_color_matches_the_detector_profiles(self) -> None:
        self.assertEqual(
            {profile.name: profile.value for profile in ROD_PROFILES}, ROD_VALUES
        )

    def test_reference_table_covers_every_rod_plus_the_mat(self) -> None:
        self.assertEqual(set(REFERENCE_HSV), set(ROD_VALUES) | {MAT})


class ClassifyPatchTests(unittest.TestCase):
    def test_every_reference_color_classifies_as_itself(self) -> None:
        for name, hsv in REFERENCE_HSV.items():
            label = classify_patch(_patch(hsv))
            self.assertEqual(label.name, name)
            self.assertEqual(label.value, ROD_VALUES.get(name))

    def test_rod_values_come_back_with_the_color(self) -> None:
        self.assertEqual(classify_patch(_patch(REFERENCE_HSV["orange"])).value, 10)
        self.assertEqual(classify_patch(_patch(REFERENCE_HSV["white"])).value, 1)
        self.assertIsNone(classify_patch(_patch(REFERENCE_HSV[MAT])).value)

    def test_survives_sensor_noise(self) -> None:
        rng = np.random.default_rng(7)
        for name, hsv in REFERENCE_HSV.items():
            patch = _patch(hsv).astype(np.int16)
            patch += rng.normal(0, 4, patch.shape).astype(np.int16)
            label = classify_patch(np.clip(patch, 0, 255).astype(np.uint8))
            self.assertEqual(label.name, name, msg=f"{name} under noise")

    def test_a_color_outside_the_table_is_unknown_not_the_nearest_rod(self) -> None:
        for hsv in ((160, 255, 255), (90, 255, 90)):  # hot magenta, deep cyan
            self.assertEqual(classify_patch(_patch(hsv)).name, UNKNOWN)

    def test_skin_reads_as_brown_because_the_two_colors_coincide(self) -> None:
        # Pins a known limit rather than a wanted behavior: skin sits about 10
        # Lab units from the brown reference, closer than most rods sit to each
        # other, so no color rule here can separate them. Hands have to be kept
        # out of the frame upstream, by only reading a still board.
        label = classify_patch(_patch((8, 90, 200)))

        self.assertEqual(label.name, "brown")
        self.assertLess(label.distance, 15)

    def test_a_color_between_two_rods_is_unknown(self) -> None:
        midpoint = np.mean(
            [_bgr(REFERENCE_HSV["yellow"]), _bgr(REFERENCE_HSV["white"])], axis=0
        )
        patch = np.full((16, 16, 3), midpoint.round(), dtype=np.uint8)

        self.assertEqual(classify_patch(patch).name, UNKNOWN)

    def test_a_cell_split_across_a_rod_edge_is_unknown(self) -> None:
        patch = _patch(REFERENCE_HSV["blue"])
        patch[:, 8:] = _bgr(REFERENCE_HSV["orange"])

        label = classify_patch(patch)
        self.assertEqual(label.name, UNKNOWN)
        self.assertGreater(label.spread, 0)

    def test_rejects_an_empty_patch(self) -> None:
        with self.assertRaises(ValueError):
            classify_patch(np.zeros((0, 0, 3), dtype=np.uint8))


class ClassifyGridTests(unittest.TestCase):
    def test_labels_a_bare_mat_as_all_mat(self) -> None:
        warped = _grid_image([])

        labels = classify_grid(warped)
        self.assertEqual(len(labels), DEFAULT_SPEC.rows)
        self.assertTrue(all(label.name == MAT for row in labels for label in row))

    def test_reads_rods_back_through_a_skewed_camera_view(self) -> None:
        layout = [[MAT] * 10 for _ in range(10)]
        for col in range(2):
            layout[1][col] = "red"
        for col in range(3):
            layout[3][2 + col] = "light_green"
        for row in range(5):
            layout[5 + row][7] = "yellow"  # vertical rod
        layout[9][0] = "white"

        frame = _as_seen_by_the_camera(_grid_image(layout))
        found = label_grid(warp_to_grid(frame, SKEWED))

        self.assertEqual(found, layout)

    def test_a_rod_laid_off_the_grid_lines_reads_as_unknown_not_as_rods(self) -> None:
        # Half a cell out of true, which is what the fence is there to prevent.
        grid_image = _grid_image([])
        top = 2 * DEFAULT_SPEC.cell_pixels + DEFAULT_SPEC.cell_pixels // 2
        grid_image[top : top + DEFAULT_SPEC.cell_pixels,
                   0 : 4 * DEFAULT_SPEC.cell_pixels] = _bgr(REFERENCE_HSV["purple"])

        labels = classify_grid(grid_image)
        touched = [labels[row][col] for row in (2, 3) for col in range(4)]
        self.assertTrue(all(label.name == UNKNOWN for label in touched),
                        msg=[label.name for label in touched])


class CalibrationTests(unittest.TestCase):
    def _shifted(self, grid_image, gain, offset):
        """The same board under different light: everything scaled and lifted."""
        return np.clip(grid_image.astype(np.float64) * gain + offset, 0, 255).astype(
            np.uint8
        )

    def test_sampling_a_known_layout_recovers_the_colors_on_it(self) -> None:
        layout = [[MAT] * 10 for _ in range(10)]
        for index, name in enumerate(ROD_VALUES):
            layout[index][0] = name

        table = sample_references(_grid_image(layout), layout)

        self.assertEqual(set(table), set(ROD_VALUES) | {MAT})
        for name, bgr in table.items():
            np.testing.assert_allclose(bgr, _bgr(REFERENCE_HSV[name]), atol=3)

    def test_calibrating_rescues_a_board_the_shipped_table_cannot_read(self) -> None:
        layout = [[MAT] * 10 for _ in range(10)]
        for index, name in enumerate(ROD_VALUES):
            layout[index][0] = name
        # Dimmer and warmer than the table was sampled under, the way a real
        # rig differs from whichever session the shipped numbers came from.
        shifted = self._shifted(_grid_image(layout), 0.82, (16, 4, -6))

        with_shipped = label_grid(shifted)
        wrong = sum(found != want
                    for found_row, want_row in zip(with_shipped, layout)
                    for found, want in zip(found_row, want_row))
        self.assertGreater(wrong, 0, "shifted board should defeat the shipped table")

        calibrated = sample_references(shifted, layout)
        self.assertEqual(label_grid(shifted, references=_as_lab(calibrated)), layout)

    def test_references_survive_a_save_and_load(self) -> None:
        import tempfile
        from pathlib import Path

        layout = [[MAT] * 10 for _ in range(10)]
        layout[0][0] = "red"
        table = sample_references(_grid_image(layout), layout)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "refs.json"
            save_references(path, table)
            loaded = load_references(path)

        self.assertEqual(set(loaded), {"red", MAT})
        np.testing.assert_allclose(loaded["red"], _as_lab(table)["red"], atol=1)


if __name__ == "__main__":
    unittest.main()

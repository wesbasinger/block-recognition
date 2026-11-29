"""Divide the light out of a warped board, using a capture of the empty mat.

The mat is one uniform printed tint, so a photograph of the bare board is a
picture of the light alone. Under the LED hood that picture still runs from
58% to 100% across the grid, and a rod's color drifts with it: on the first
staircase under the small loop, brown read a* +29 at one end of its run and
+37 at the other, close enough to red that two of its cells came back
unknown. Dividing by the empty-board capture took the brown/red gap from 16
to 37 Lab units and the bare mat's own spread from 15 to 4.

The light belongs to the camera and the hood, not to the sheet, so the field
is stored in *camera* pixels and re-warped with each frame's own corners. A
sheet nudged a few millimetres between the flat capture and the reading is
then still corrected for the light that actually falls where it now lies.

The correction is done in linear light, where a shadow really is a
multiplication; dividing gamma-encoded values would over-correct the dark
rods, which are exactly the ones this exists to protect.

    python rig_check.py /dev/video2 --flat     capture the empty board and save
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from grid import DEFAULT_SPEC, GridSpec, grid_homography

FLAT_FIELD_FILE = "flat_field.npz"

# The stored field is smooth, so a quarter-resolution copy loses nothing and
# keeps the file small.
STORE_SCALE = 4

# Grid lines and halftone dots are print, not light. A median over a few
# pixels removes the lines, and a blur wider than a cell removes what's left
# while keeping the gradient, which varies over several cells.
LINE_MEDIAN_PX = 9
BLUR_CELLS = 0.4

# A rod left on the board poisons the field: dividing by it would paint its
# negative onto every later reading. On a bare mat under this hood cells sit
# within ~7 L* of their median and within ~2 of its a*b*, so a cell well past
# either is something lying on the mat. White rod against mat is ~21 L*.
MAX_CELL_L_DEVIATION = 15.0  # L*, 0-100 scale
MAX_CELL_AB_DEVIATION = 8.0


def to_linear(encoded: np.ndarray) -> np.ndarray:
    """8-bit sRGB-encoded values to linear light, 0-1."""
    value = encoded.astype(np.float32) / 255
    return np.where(value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055) ** 2.4)


def to_encoded(linear: np.ndarray) -> np.ndarray:
    """Linear light, 0-1, back to 8-bit sRGB-encoded values."""
    value = np.clip(linear, 0, 1)
    encoded = np.where(value <= 0.0031308, value * 12.92,
                       1.055 * np.power(value, 1 / 2.4) - 0.055)
    return np.clip(np.rint(encoded * 255), 0, 255).astype(np.uint8)


def foreign_cells(warped_empty: np.ndarray, spec: GridSpec = DEFAULT_SPEC):
    """Cells of a supposedly bare board that are not bare mat, as (row, col)."""
    from cell_classifier import patch_lab
    from grid import cell_patch

    labs = np.array([[patch_lab(cell_patch(warped_empty, row, col, spec))[0]
                      for col in range(spec.cols)] for row in range(spec.rows)])
    median = np.median(labs.reshape(-1, 3), axis=0)
    lightness = np.abs(labs[..., 0] - median[0]) * 100 / 255
    chroma = np.linalg.norm(labs[..., 1:] - median[1:], axis=-1)
    bad = (lightness > MAX_CELL_L_DEVIATION) | (chroma > MAX_CELL_AB_DEVIATION)
    return [(int(row), int(col)) for row, col in zip(*np.nonzero(bad))]


def measure(frame: np.ndarray, corners, spec: GridSpec = DEFAULT_SPEC,
            ordered: bool = True) -> dict:
    """The light field from a frame of the empty board, ready to save.

    Raises ValueError if anything but mat is on the board.
    """
    transform = grid_homography(corners, spec, ordered)
    warped = cv2.warpPerspective(frame, transform, spec.size, flags=cv2.INTER_AREA)
    intruders = foreign_cells(warped, spec)
    if intruders:
        cells = ", ".join(f"({row}, {col})" for row, col in intruders[:8])
        raise ValueError(f"the board is not empty: {len(intruders)} cell(s) are not "
                         f"bare mat, e.g. {cells}. Clear it and capture again.")

    smoothed = cv2.medianBlur(warped, LINE_MEDIAN_PX)
    sigma = spec.cell_pixels * BLUR_CELLS
    light = cv2.GaussianBlur(to_linear(smoothed), (0, 0), sigma)
    level = np.median(light.reshape(-1, 3), axis=0)

    # Back into camera pixels. BORDER_REPLICATE carries the grid's edge outward,
    # which is the best guess for a sheet that has since moved a little.
    height, width = frame.shape[:2]
    in_camera = cv2.warpPerspective(
        light, np.linalg.inv(transform), (width, height),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    small = cv2.resize(in_camera, (width // STORE_SCALE, height // STORE_SCALE),
                       interpolation=cv2.INTER_AREA)
    return {"field": small.astype(np.float32), "level": level.astype(np.float32),
            "frame_size": np.array([width, height])}


def save(path: str | Path, flat: dict, exposure: int | None = None) -> None:
    np.savez_compressed(path, exposure=np.array(-1 if exposure is None else exposure),
                        **flat)


def load(path: str | Path) -> dict:
    data = np.load(path)
    flat = {name: data[name] for name in ("field", "level", "frame_size")}
    exposure = int(data["exposure"])
    flat["exposure"] = None if exposure < 0 else exposure
    return flat


def correct(warped: np.ndarray, flat: dict, corners, spec: GridSpec = DEFAULT_SPEC,
            ordered: bool = True) -> np.ndarray:
    """A warped board with the light divided out, bare mat brought to one level.

    `corners` and `ordered` must be the ones the board was warped with, so the
    field lands on the same cells.
    """
    width, height = (int(v) for v in flat["frame_size"])
    field = cv2.resize(flat["field"], (width, height), interpolation=cv2.INTER_LINEAR)
    transform = grid_homography(corners, spec, ordered)
    light = cv2.warpPerspective(field, transform, spec.size, flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REPLICATE)
    gain = flat["level"] / np.maximum(light, 1e-4)
    return to_encoded(to_linear(warped) * gain)

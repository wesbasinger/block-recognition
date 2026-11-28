"""Label each cell of a warped grid as bare mat, a rod color, or unknown.

Nearest reference color in Lab. Lab is used rather than the HSV ranges in
rod_vision because a reference point plus a distance degrades gracefully when
the light shifts, where a hand-tuned box either contains a pixel or doesn't.

A cell is only labeled when one reference clearly wins. Far from every
reference, or caught between two, it comes back unknown and the caller reports
it as an unassigned cell. Guessing a color here would invent a rod.

REFERENCE_HSV was sampled from real frames taken under room light with the
camera on auto, which is the lighting the next rig is meant to replace. Two
pairs are uncomfortably close in it -- dark green against the bare mat, and
yellow against white -- so re-sample the table under the LED hood (Phase 0)
before any accuracy number from this module means anything.

Skin sits about 10 Lab units from the brown reference, nearer than most rods
sit to each other. A hand in the frame therefore reads as brown rods and no
threshold here can prevent it; frames with hands have to be dropped before
they reach this module, by only reading a board that has been still.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from grid import DEFAULT_SPEC, GridSpec, cell_patch

MAT = "mat"
UNKNOWN = "unknown"
REFERENCES_FILE = "cell_references.json"

# Sampled from real frames; the rod entries are the colors the unit tests paint
# with, so both paths describe the same physical set of rods.
REFERENCE_HSV: dict[str, tuple[int, int, int]] = {
    "orange": (19, 160, 220),
    "blue": (108, 210, 210),
    "brown": (7, 115, 210),
    "black": (102, 70, 130),
    "dark_green": (96, 105, 210),
    "yellow": (30, 55, 240),
    "purple": (149, 82, 225),
    "light_green": (52, 95, 220),
    "red": (3, 175, 240),
    "white": (75, 20, 250),
    MAT: (15, 6, 175),
}

# Each Cuisenaire color has exactly one length, which is what lets a run of
# same-colored cells be read back as a specific rod.
ROD_VALUES: dict[str, int] = {
    "white": 1, "red": 2, "light_green": 3, "purple": 4, "yellow": 5,
    "dark_green": 6, "black": 7, "brown": 8, "blue": 9, "orange": 10,
}

# Lab distances, on OpenCV's 8-bit scale where all three channels span 0-255.
# The closest reference pair in the sampled table is 23 apart, so a cell more
# than MAX_DISTANCE from everything is something the table doesn't describe,
# and one within MIN_MARGIN of two references is not worth guessing at.
MAX_DISTANCE = 34.0
MIN_MARGIN = 8.0
# Spread of the patch around its own median. A cell split across a rod edge
# holds two colors whose median is some third color that may sit right on a
# reference, so spread is the only thing that catches it.
MAX_SPREAD = 12.0


def _to_lab(hsv: tuple[int, int, int]) -> np.ndarray:
    pixel = np.array([[hsv]], dtype=np.uint8)
    bgr = cv2.cvtColor(pixel, cv2.COLOR_HSV2BGR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[0, 0].astype(np.float64)


def _bgr_to_lab(bgr) -> np.ndarray:
    pixel = np.array([[bgr]], dtype=np.uint8)
    return cv2.cvtColor(pixel, cv2.COLOR_BGR2LAB)[0, 0].astype(np.float64)


def _lab_to_bgr(lab: np.ndarray) -> tuple[int, int, int]:
    pixel = np.clip(lab, 0, 255).round().astype(np.uint8).reshape(1, 1, 3)
    return tuple(int(c) for c in cv2.cvtColor(pixel, cv2.COLOR_LAB2BGR)[0, 0])


REFERENCE_LAB: dict[str, np.ndarray] = {
    name: _to_lab(hsv) for name, hsv in REFERENCE_HSV.items()
}


def sample_references(
    warped: np.ndarray, layout: list[list[str]], spec: GridSpec = DEFAULT_SPEC
) -> dict[str, tuple[int, int, int]]:
    """Measure a reference color per name from a grid whose contents are known.

    Lay out one rod of each color plus some bare mat, say what is where, and
    this returns the table to save. Medians are taken over every pixel of every
    cell carrying a name, so one badly seated rod can't drag a color far.
    """
    pixels: dict[str, list[np.ndarray]] = {}
    for row, names in enumerate(layout):
        for col, name in enumerate(names):
            if name in (UNKNOWN, ""):
                continue
            patch = cell_patch(warped, row, col, spec)
            pixels.setdefault(name, []).append(
                cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float64)
            )
    if not pixels:
        raise ValueError("layout names no cells to sample")
    return {
        name: _lab_to_bgr(np.median(np.concatenate(samples), axis=0))
        for name, samples in pixels.items()
    }


def save_references(path: str | Path, table: dict[str, tuple[int, int, int]]) -> None:
    text = json.dumps({"bgr": {name: list(bgr) for name, bgr in table.items()}}, indent=2)
    Path(path).write_text(f"{text}\n")


def load_references(path: str | Path) -> dict[str, np.ndarray]:
    """Read a saved table into the Lab form classify_patch expects."""
    data = json.loads(Path(path).read_text())["bgr"]
    missing = (set(ROD_VALUES) | {MAT}) - set(data)
    if missing:
        print(f"cell_classifier: WARNING {path} has no reference for "
              f"{', '.join(sorted(missing))}")
    return {name: _bgr_to_lab(bgr) for name, bgr in data.items()}


@dataclass(frozen=True)
class CellLabel:
    """One classified cell. `name` is a rod color, MAT, or UNKNOWN."""

    name: str
    value: int | None
    distance: float
    margin: float
    spread: float

    @property
    def is_rod(self) -> bool:
        return self.name in ROD_VALUES


def patch_lab(patch: np.ndarray) -> tuple[np.ndarray, float]:
    """The patch's median Lab color, and how far its pixels scatter from it."""
    if patch.ndim != 3 or patch.shape[2] != 3:
        raise ValueError("patch must be a three-channel BGR image")
    if patch.size == 0:
        raise ValueError("patch is empty")
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float64)
    median = np.median(lab, axis=0)
    # Median of the per-pixel distances, not the mean: a few edge pixels
    # shouldn't condemn an otherwise uniform cell.
    spread = float(np.median(np.linalg.norm(lab - median, axis=1)))
    return median, spread


def classify_patch(
    patch: np.ndarray, references: dict[str, np.ndarray] | None = None
) -> CellLabel:
    """Label one cell's patch against the reference colors."""
    median, spread = patch_lab(patch)
    ranked = sorted(
        ((float(np.linalg.norm(median - lab)), name)
         for name, lab in (references or REFERENCE_LAB).items())
    )
    distance, name = ranked[0]
    margin = ranked[1][0] - distance

    if spread > MAX_SPREAD or distance > MAX_DISTANCE or margin < MIN_MARGIN:
        return CellLabel(UNKNOWN, None, distance, margin, spread)
    return CellLabel(name, ROD_VALUES.get(name), distance, margin, spread)


def classify_grid(
    warped: np.ndarray,
    spec: GridSpec = DEFAULT_SPEC,
    references: dict[str, np.ndarray] | None = None,
) -> list[list[CellLabel]]:
    """Label every cell of a warped grid image, row by row."""
    return [
        [classify_patch(cell_patch(warped, row, col, spec), references)
         for col in range(spec.cols)]
        for row in range(spec.rows)
    ]


def label_grid(
    warped: np.ndarray,
    spec: GridSpec = DEFAULT_SPEC,
    references: dict[str, np.ndarray] | None = None,
) -> list[list[str]]:
    """classify_grid reduced to plain color names, for debug printing."""
    return [[label.name for label in row]
            for row in classify_grid(warped, spec, references)]

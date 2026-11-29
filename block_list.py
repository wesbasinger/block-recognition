"""Turn classified cells into the block list, the system's actual output.

Each Cuisenaire color has exactly one length, which is what makes a grid of
colored cells readable: a run of light green cells can only be whole 3-cell
rods. So a patch of one color is not reported as rods unless it can be covered
by rods of that color exactly, and in exactly one way. Four purple cells in a
square can be two rods lying either way, and there is no evidence in the image
to say which, so they are reported as unassigned rather than guessed at.

Cells the classifier could not name, and cells in a patch that will not resolve,
both end up in unassigned_cells. The system reports what it cannot explain.

Print a block list for a saved frame:
    python block_list.py frame.png                  grid found from the markers
    python block_list.py frame.png --corners grid_corners.json

The light is divided out with flat_field.npz when it exists, and references
come from cell_references.json; both are measured on the rig (rig_check.py
--flat, then a known layout through cell_classifier.sample_references).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime

from cell_classifier import ROD_VALUES, UNKNOWN, CellLabel

HORIZONTAL = "H"
VERTICAL = "V"
CUISENAIRE = "cuisenaire"

# A patch that resists covering can take exponential work to prove impossible.
# Giving up and calling it unassigned is the right answer for this project
# anyway, so the search is capped rather than left to run.
_SEARCH_LIMIT = 20_000


@dataclass(frozen=True)
class Block:
    """One block on the board, at the cell it starts in."""

    type: str
    value: int
    color: str
    row: int
    col: int
    orientation: str


def _grid_size(labels: list[list[CellLabel]]) -> tuple[int, int]:
    if not labels or not labels[0]:
        raise ValueError("labels must be a non-empty grid of cells")
    if len({len(row) for row in labels}) != 1:
        raise ValueError("every row of labels must be the same length")
    return len(labels), len(labels[0])


def _components(labels: list[list[CellLabel]]) -> list[tuple[str, list[tuple[int, int]]]]:
    """Patches of touching cells that share one rod color."""
    rows, cols = _grid_size(labels)
    seen = [[False] * cols for _ in range(rows)]
    found = []

    for row in range(rows):
        for col in range(cols):
            if seen[row][col] or not labels[row][col].is_rod:
                continue
            name = labels[row][col].name
            stack = [(row, col)]
            seen[row][col] = True
            cells = []
            while stack:
                at_row, at_col = stack.pop()
                cells.append((at_row, at_col))
                for next_row, next_col in (
                    (at_row - 1, at_col), (at_row + 1, at_col),
                    (at_row, at_col - 1), (at_row, at_col + 1),
                ):
                    if (
                        0 <= next_row < rows
                        and 0 <= next_col < cols
                        and not seen[next_row][next_col]
                        and labels[next_row][next_col].name == name
                    ):
                        seen[next_row][next_col] = True
                        stack.append((next_row, next_col))
            found.append((name, sorted(cells)))
    return found


def coverings(
    cells: list[tuple[int, int]], value: int, limit: int = 2
) -> list[list[tuple[str, int, int]]]:
    """Ways to cover `cells` exactly with rods `value` cells long.

    Returns at most `limit` of them, which is all the caller needs: one means
    the patch reads unambiguously, two or more means it does not.
    """
    remaining = set(cells)
    results: list[list[tuple[str, int, int]]] = []
    placed: list[tuple[str, int, int]] = []
    budget = [_SEARCH_LIMIT]

    def search() -> None:
        if len(results) >= limit or budget[0] <= 0:
            return
        budget[0] -= 1
        if not remaining:
            results.append(list(placed))
            return
        # The first uncovered cell in row-major order can only be the top-left
        # end of whichever rod covers it, so each cell is tried once.
        row, col = min(remaining)
        spans = [(HORIZONTAL, [(row, col + step) for step in range(value)])]
        if value > 1:  # a one-cell rod has no orientation to choose
            spans.append((VERTICAL, [(row + step, col) for step in range(value)]))
        for orientation, span in spans:
            if not remaining.issuperset(span):
                continue
            remaining.difference_update(span)
            placed.append((orientation, row, col))
            search()
            placed.pop()
            remaining.update(span)
            if len(results) >= limit or budget[0] <= 0:
                return

    search()
    return results


def group_rods(
    labels: list[list[CellLabel]],
) -> tuple[list[Block], list[tuple[int, int]]]:
    """Read cells back as rods, with everything unexplained listed separately."""
    rows, cols = _grid_size(labels)
    blocks: list[Block] = []
    unassigned = [
        (row, col)
        for row in range(rows)
        for col in range(cols)
        if labels[row][col].name == UNKNOWN
    ]

    for name, cells in _components(labels):
        value = ROD_VALUES[name]
        if len(cells) % value:
            unassigned.extend(cells)
            continue
        covers = coverings(cells, value)
        if len(covers) != 1:
            unassigned.extend(cells)
            continue
        blocks.extend(
            Block(CUISENAIRE, value, name, row, col, orientation)
            for orientation, row, col in covers[0]
        )

    blocks.sort(key=lambda block: (block.row, block.col))
    return blocks, sorted(set(unassigned))


def block_list(
    labels: list[list[CellLabel]], timestamp: str | None = None
) -> dict:
    """The published reading of the board: what is on it, and what is unclear."""
    rows, cols = _grid_size(labels)
    blocks, unassigned = group_rods(labels)
    return {
        "timestamp": timestamp or datetime.now().isoformat(timespec="seconds"),
        "grid": {"rows": rows, "cols": cols},
        "blocks": [asdict(block) for block in blocks],
        "unassigned_cells": [{"row": row, "col": col} for row, col in unassigned],
    }


def to_json_line(payload: dict) -> str:
    """One block list as a single line, the form consumers read off stdout."""
    return json.dumps(payload)


def read_board(frame, spec, references=None, flat=None, corners=None, ordered=True):
    """Classified cells of a frame: warp, divide out the light, classify.

    `corners` defaults to the ones the sheet's markers give, which come back in
    the sheet's own order. `flat` is a flat_field.load() result, or None to
    read the frame as the light left it.
    """
    import flat_field
    from cell_classifier import classify_grid
    from grid import corners_from_markers, warp_to_grid

    if corners is None:
        corners, ordered = corners_from_markers(frame, spec), True
        if corners is None:
            raise ValueError("fewer than two ArUco markers found")
    warped = warp_to_grid(frame, corners, spec, ordered=ordered)
    if flat is not None:
        warped = flat_field.correct(warped, flat, corners, spec, ordered=ordered)
    return classify_grid(warped, spec, references)


def _print_block_list(image_path: str, corners_path: str | None, rows: int,
                      cols: int) -> int:
    import sys
    from pathlib import Path

    import cv2

    import flat_field
    from cell_classifier import REFERENCES_FILE, load_references
    from grid import GridSpec, load_corners

    frame = cv2.imread(image_path)
    if frame is None:
        print(f"FAIL: could not read {image_path}")
        return 1
    spec = GridSpec(rows=rows, cols=cols)
    references = None
    if Path(REFERENCES_FILE).exists():
        references = load_references(REFERENCES_FILE)
    else:
        print(f"block_list: WARNING no {REFERENCES_FILE}; using the room-light "
              "placeholder table, which misreads a real mat", file=sys.stderr)
    flat = None
    if Path(flat_field.FLAT_FIELD_FILE).exists():
        flat = flat_field.load(flat_field.FLAT_FIELD_FILE)
    else:
        print(f"block_list: WARNING no {flat_field.FLAT_FIELD_FILE}; reading without "
              "dividing out the light (rig_check.py --flat makes one)", file=sys.stderr)
    corners = load_corners(corners_path) if corners_path else None
    try:
        labels = read_board(frame, spec, references, flat, corners, ordered=False)
    except ValueError as error:
        print(f"FAIL: {error}; pass --corners to place the grid by hand")
        return 1
    print(to_json_line(block_list(labels)))
    return 0


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("image", help="a saved frame to read")
    parser.add_argument("--corners", default=None,
                        help="a saved corners file; default: find the sheet's markers")
    parser.add_argument("--rows", type=int, default=10)
    parser.add_argument("--cols", type=int, default=10)
    args = parser.parse_args()
    raise SystemExit(
        _print_block_list(args.image, args.corners, args.rows, args.cols)
    )

"""Draw the printable grid sheet the tray is built around.

Emits SVG in real millimetres, so printing it at 100% (no "fit to page",
no "shrink oversized") gives a 1 cm grid the rods sit on. The sheet carries a
ruler bar for checking that, because every printer scales something.

Four ArUco markers sit outside the active area, one per corner, each with its
inner corner a known offset from the grid corner. Nothing reads them yet --
grid.py still takes corners by click -- but printing them now means the tray
doesn't have to be rebuilt when corner finding is automated.

    python grid_sheet.py --out grid_sheet.svg

Then print at 100%, measure the ruler bar, and only trust the sheet if it
reads exactly what it says it does.
"""

from __future__ import annotations

import cv2
import numpy as np

# Cuisenaire rods are 1 cm square in section, so the grid pitch is 10 mm and
# the active area is simply the grid.
PITCH_MM = 10.0
MARGIN_MM = 22.0  # room for the markers and the fence
MARKER_MM = 14.0
MARKER_GAP_MM = 3.0  # quiet zone between a marker and the active area
MARKER_IDS = (0, 1, 2, 3)  # top-left, top-right, bottom-right, bottom-left
MARKER_DICT = cv2.aruco.DICT_4X4_50
MARKER_MODULES = 6  # 4 data modules plus the one-module border ArUco requires

# A grid line only has to guide a hand. Keep it thin and pale so that if the
# warp drifts a little the line still cannot darken a sampled cell patch.
LINE_MM = 0.2
LINE_COLOR = "#b4b4b4"
EDGE_COLOR = "#646464"


def _marker_modules(marker_id: int) -> np.ndarray:
    dictionary = cv2.aruco.getPredefinedDictionary(MARKER_DICT)
    image = cv2.aruco.generateImageMarker(dictionary, marker_id, MARKER_MODULES)
    return (image == 0).astype(np.uint8)  # 1 where a module is black


def marker_origins(rows: int, cols: int) -> list[tuple[int, float, float]]:
    """Each marker's id and top-left corner, in mm from the sheet's top-left."""
    width, height = cols * PITCH_MM, rows * PITCH_MM
    outside = MARKER_MM + MARKER_GAP_MM
    left, top = MARGIN_MM, MARGIN_MM
    return [
        (MARKER_IDS[0], left - outside, top - outside),
        (MARKER_IDS[1], left + width + MARKER_GAP_MM, top - outside),
        (MARKER_IDS[2], left + width + MARKER_GAP_MM, top + height + MARKER_GAP_MM),
        (MARKER_IDS[3], left - outside, top + height + MARKER_GAP_MM),
    ]


def _marker_svg(marker_id: int, origin_x: float, origin_y: float) -> list[str]:
    modules = _marker_modules(marker_id)
    step = MARKER_MM / MARKER_MODULES
    parts = [
        f'<rect x="{origin_x:.3f}" y="{origin_y:.3f}" '
        f'width="{MARKER_MM}" height="{MARKER_MM}" fill="#ffffff"/>'
    ]
    for row, col in zip(*np.nonzero(modules)):
        parts.append(
            f'<rect x="{origin_x + col * step:.3f}" y="{origin_y + row * step:.3f}" '
            f'width="{step:.3f}" height="{step:.3f}" fill="#000000"/>'
        )
    return parts


def grid_sheet_svg(rows: int = 10, cols: int = 10) -> str:
    """The whole sheet as SVG, sized in millimetres."""
    width, height = cols * PITCH_MM, rows * PITCH_MM
    sheet_w = width + 2 * MARGIN_MM
    sheet_h = height + 2 * MARGIN_MM + 18.0  # strip along the bottom for the ruler
    left, top = MARGIN_MM, MARGIN_MM

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{sheet_w}mm" '
        f'height="{sheet_h}mm" viewBox="0 0 {sheet_w} {sheet_h}">',
        f'<rect width="{sheet_w}" height="{sheet_h}" fill="#ffffff"/>',
    ]

    # Interior grid lines first, so the heavier border draws over their ends.
    for col in range(1, cols):
        x = left + col * PITCH_MM
        parts.append(f'<line x1="{x:.3f}" y1="{top:.3f}" x2="{x:.3f}" '
                     f'y2="{top + height:.3f}" stroke="{LINE_COLOR}" '
                     f'stroke-width="{LINE_MM}"/>')
    for row in range(1, rows):
        y = top + row * PITCH_MM
        parts.append(f'<line x1="{left:.3f}" y1="{y:.3f}" x2="{left + width:.3f}" '
                     f'y2="{y:.3f}" stroke="{LINE_COLOR}" stroke-width="{LINE_MM}"/>')
    parts.append(
        f'<rect x="{left:.3f}" y="{top:.3f}" width="{width}" height="{height}" '
        f'fill="none" stroke="{EDGE_COLOR}" stroke-width="{LINE_MM * 2}"/>'
    )

    for marker_id, origin_x, origin_y in marker_origins(rows, cols):
        parts.extend(_marker_svg(marker_id, origin_x, origin_y))

    # The ruler: if this does not measure 100 mm, the print is scaled and every
    # other dimension on the sheet is wrong too.
    bar_y = top + height + MARGIN_MM * 0.5
    parts.append(f'<line x1="{left:.3f}" y1="{bar_y:.3f}" x2="{left + 100:.3f}" '
                 f'y2="{bar_y:.3f}" stroke="#000000" stroke-width="0.4"/>')
    for step in range(11):
        x = left + step * 10
        tick = 3.0 if step % 5 == 0 else 1.8
        parts.append(f'<line x1="{x:.3f}" y1="{bar_y:.3f}" x2="{x:.3f}" '
                     f'y2="{bar_y + tick:.3f}" stroke="#000000" stroke-width="0.4"/>')
    parts.append(
        f'<text x="{left:.3f}" y="{bar_y + 9:.3f}" font-family="sans-serif" '
        f'font-size="3.5" fill="#000000">'
        f'This bar is exactly 100 mm. Print at 100% and measure it.</text>'
    )
    parts.append(
        f'<text x="{left:.3f}" y="{top - MARKER_GAP_MM - MARKER_MM - 3:.3f}" '
        f'font-family="sans-serif" font-size="3.5" fill="#000000">'
        f'{rows} x {cols} cells at {PITCH_MM:g} mm. Fence goes against the top '
        f'and left edges of the box.</text>'
    )

    parts.append("</svg>")
    return "\n".join(parts)


def render_for_check(rows: int, cols: int, px_per_mm: float) -> np.ndarray:
    """Raster the same geometry, to verify the markers survive being printed."""
    width, height = cols * PITCH_MM, rows * PITCH_MM
    sheet_w = round((width + 2 * MARGIN_MM) * px_per_mm)
    sheet_h = round((height + 2 * MARGIN_MM) * px_per_mm)
    image = np.full((sheet_h, sheet_w, 3), 255, dtype=np.uint8)

    for marker_id, origin_x, origin_y in marker_origins(rows, cols):
        modules = _marker_modules(marker_id)
        step = MARKER_MM / MARKER_MODULES
        for row, col in zip(*np.nonzero(modules)):
            x0 = round((origin_x + col * step) * px_per_mm)
            y0 = round((origin_y + row * step) * px_per_mm)
            x1 = round((origin_x + (col + 1) * step) * px_per_mm)
            y1 = round((origin_y + (row + 1) * step) * px_per_mm)
            image[y0:y1, x0:x1] = 0
    return image


def _write(path: str, rows: int, cols: int) -> int:
    from pathlib import Path

    Path(path).write_text(grid_sheet_svg(rows, cols))
    sheet_w = cols * PITCH_MM + 2 * MARGIN_MM
    sheet_h = rows * PITCH_MM + 2 * MARGIN_MM + 18.0
    print(f"wrote {path}")
    print(f"sheet      {sheet_w:.0f} x {sheet_h:.0f} mm (fits A4 and US Letter)")
    print(f"active     {cols * PITCH_MM:.0f} x {rows * PITCH_MM:.0f} mm, "
          f"{rows} x {cols} cells at {PITCH_MM:g} mm")
    print("print at 100%, then measure the ruler bar before building anything")
    return 0


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="grid_sheet.svg")
    parser.add_argument("--rows", type=int, default=10)
    parser.add_argument("--cols", type=int, default=10)
    args = parser.parse_args()
    raise SystemExit(_write(args.out, args.rows, args.cols))

"""Draw the printable grid sheet the tray is built around.

Emits SVG in real millimetres, so printing it at 100% (no "fit to page",
no "shrink oversized") gives a 1 cm grid the rods sit on. The sheet carries a
ruler bar for checking that, because every printer scales something.

Four ArUco markers sit outside the active area, one per corner, each with its
inner corner a known offset from the grid corner. grid.py reads them to find
the grid without anyone clicking anything.

The active area is printed as a grey tint rather than left as paper white.
White paper is the brightest thing on the board by a wide margin, so it sets
the exposure, and the dark rods -- black, blue, dark green, the ones already
hardest to tell apart -- land in the bottom of the sensor's range. Printing the
mat grey hands that range back. A tint ladder along the bottom says what the
printer actually laid down, since a request for 50% black ink is not a promise.

    python grid_sheet.py --out grid_sheet.svg --mat-ink 50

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

# How much black ink the active area carries, as a reflectance: 1.0 is bare
# paper, 0.0 is solid black. 0.5 buys back roughly a stop and a quarter of
# exposure headroom over white paper while staying well clear of the black and
# brown rods. Measure the tint ladder on a real print before trusting it.
MAT_GRAY = 0.5

# A grid line only has to guide a hand. Keep it thin, and keep it a fixed
# fraction of the mat so that whatever tint is printed the line stays the same
# small step darker -- too small to shift a sampled cell patch if the warp
# drifts, and never so light that it inverts and reads as a bright line.
LINE_MM = 0.2
LINE_GRAY = 0.706  # of the mat: pale enough that a line cannot darken a patch
EDGE_GRAY = 0.392  # of the mat
MM_TO_PT = 72.0 / 25.4  # PDF measures in points

# The step wedge printed below the ruler, as reflectances. Bare paper and solid
# black are both in it on purpose: they bracket what this printer and paper can
# actually do, which is what any later illumination correction measures against.
LADDER_GRAYS = (1.0, 0.75, 0.65, 0.55, 0.45, 0.35, 0.25, 0.0)
LADDER_MM = 9.0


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


def _marker_shapes(marker_id: int, origin_x: float, origin_y: float) -> list[tuple]:
    """One marker as a solid black square with its white modules laid over it.

    Drawing each black module as its own rectangle looks identical but is not:
    renderers leave a hairline seam where two rectangles abut, and a seam
    anywhere in the black border ring breaks the contour ArUco looks for. It
    showed up as two of four markers going undetected at 300 dpi and only at
    some positions on the page, since whether a seam appears depends on where
    the edge lands between pixels. One black square has no seams in it, and
    the white runs drawn on top only ever break up white.
    """
    modules = _marker_modules(marker_id)
    step = MARKER_MM / MARKER_MODULES
    shapes = [("fill", origin_x, origin_y, MARKER_MM, MARKER_MM, 0.0)]
    for row in range(MARKER_MODULES):
        col = 0
        while col < MARKER_MODULES:
            if modules[row][col]:
                col += 1
                continue
            start = col
            while col < MARKER_MODULES and not modules[row][col]:
                col += 1
            shapes.append(("fill", origin_x + start * step, origin_y + row * step,
                           (col - start) * step, step, 1.0))
    return shapes


def ruler_y(rows: int) -> float:
    """The ruler bar's baseline, in mm down from the sheet's top-left."""
    return MARGIN_MM + rows * PITCH_MM + MARGIN_MM * 0.5


def ladder_patches(rows: int, cols: int) -> list[tuple[float, float, float, float, float]]:
    """Each tint patch as (gray, x, y, width, height) in mm.

    The sheet draws from this and a camera measuring the print finds the
    patches with it, so a measurement can never be taken from the wrong place
    because the layout moved.
    """
    top = ruler_y(rows) + 13.0
    width = 100.0 / len(LADDER_GRAYS)
    return [(gray, MARGIN_MM + index * width, top, width, LADDER_MM)
            for index, gray in enumerate(LADDER_GRAYS)]


def sheet_size(rows: int, cols: int) -> tuple[float, float]:
    """The whole sheet in mm, including the margin and the ruler strip."""
    return (cols * PITCH_MM + 2 * MARGIN_MM, rows * PITCH_MM + 2 * MARGIN_MM + 18.0)


def _shapes(rows: int, cols: int, mat_gray: float = MAT_GRAY) -> list[tuple]:
    """The sheet as drawing primitives in mm, y measured down from the top-left.

    SVG and PDF both render from this, so the file that gets printed and the
    file that gets sent to a cutter cannot drift apart.
    """
    width, height = cols * PITCH_MM, rows * PITCH_MM
    left, top = MARGIN_MM, MARGIN_MM
    shapes: list[tuple] = []

    # The tint covers the whole page, not just the active area. Bare paper
    # margins are the brightest thing in frame once the mat is grey, and they
    # blow out at the exposure the mat wants: measured 47% of the margins
    # clipped at exposure 750 and 78% at 1000, while the active area stayed
    # under 1%. A blown area next to the subject scatters light inside the
    # lens, and the paper-to-black contrast on the ladder fell from 30:1 to
    # 21:1 between those two exposures. The dark rods pay for that.
    sheet_w, sheet_h = sheet_size(rows, cols)
    shapes.append(("fill", 0.0, 0.0, sheet_w, sheet_h, mat_gray))

    # Each marker keeps a ring of bare paper. ArUco wants a light surround for
    # the contour it looks for, and the rings are 3% of the page, far too
    # little to put the glare back.
    for _, marker_x, marker_y in marker_origins(rows, cols):
        pad = MARKER_GAP_MM
        shapes.append(("fill", marker_x - pad, marker_y - pad,
                       MARKER_MM + 2 * pad, MARKER_MM + 2 * pad, 1.0))

    # Interior grid lines next, so the heavier border draws over their ends.
    for col in range(1, cols):
        x = left + col * PITCH_MM
        shapes.append(("line", x, top, x, top + height, LINE_MM,
                       LINE_GRAY * mat_gray))
    for row in range(1, rows):
        y = top + row * PITCH_MM
        shapes.append(("line", left, y, left + width, y, LINE_MM,
                       LINE_GRAY * mat_gray))
    shapes.append(("stroke_rect", left, top, width, height, LINE_MM * 2,
                   EDGE_GRAY * mat_gray))

    for marker_id, origin_x, origin_y in marker_origins(rows, cols):
        shapes.extend(_marker_shapes(marker_id, origin_x, origin_y))

    # The ruler: if this does not measure 100 mm, the print is scaled and every
    # other dimension on the sheet is wrong too.
    bar_y = ruler_y(rows)
    shapes.append(("line", left, bar_y, left + 100, bar_y, 0.4, 0.0))
    for step_index in range(11):
        x = left + step_index * 10
        tick = 3.0 if step_index % 5 == 0 else 1.8
        shapes.append(("line", x, bar_y, x, bar_y + tick, 0.4, 0.0))
    shapes.append(("text", left, bar_y + 8, 3.5, 0.0,
                   "This bar is exactly 100 mm. Print at 100% and measure it."))

    # The tint ladder, on a black backing so every patch is fenced off from its
    # neighbour and from the page. Photograph it with the board: it says what
    # the print really is, and it is the reference a flat-field correction or a
    # check for a drifting lamp measures against.
    patches = ladder_patches(rows, cols)
    ladder_y = patches[0][2]
    shapes.append(("fill", left - 0.3, ladder_y - 0.3, 100.6, LADDER_MM + 0.6, 0.0))
    for gray, x, y, w, h in patches:
        shapes.append(("fill", x, y, w, h, gray))
        shapes.append(("text", x + 0.8, y + h + 3.6, 2.8, 0.0,
                       f"{round((1.0 - gray) * 100)}"))
    shapes.append(("text", left, ladder_y - 1.2, 2.8, 0.0,
                   f"Tint ladder, % black ink. The mat above is printed at "
                   f"{round((1.0 - mat_gray) * 100)}%."))
    # Above the markers there is 5 mm of page, so this line has to be small
    # enough to sit inside it. At 3.5 mm its ascenders ran off the top edge.
    shapes.append(("text", left, 3.4, 2.8, 0.0,
                   f"{rows} x {cols} cells at {PITCH_MM:g} mm. "
                   f"Fence goes against the top and left edges of the box."))
    return shapes


def _hex(gray: float) -> str:
    value = round(gray * 255)
    return f"#{value:02x}{value:02x}{value:02x}"


def grid_sheet_svg(rows: int = 10, cols: int = 10,
                   mat_gray: float = MAT_GRAY) -> str:
    """The whole sheet as SVG, sized in millimetres."""
    sheet_w, sheet_h = sheet_size(rows, cols)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{sheet_w}mm" '
        f'height="{sheet_h}mm" viewBox="0 0 {sheet_w} {sheet_h}">',
        f'<rect width="{sheet_w}" height="{sheet_h}" fill="#ffffff"/>',
    ]
    for shape in _shapes(rows, cols, mat_gray):
        kind = shape[0]
        if kind == "fill":
            _, x, y, w, h, gray = shape
            parts.append(f'<rect x="{x:.3f}" y="{y:.3f}" width="{w:.3f}" '
                         f'height="{h:.3f}" fill="{_hex(gray)}"/>')
        elif kind == "stroke_rect":
            _, x, y, w, h, line_w, gray = shape
            parts.append(f'<rect x="{x:.3f}" y="{y:.3f}" width="{w:.3f}" '
                         f'height="{h:.3f}" fill="none" stroke="{_hex(gray)}" '
                         f'stroke-width="{line_w}"/>')
        elif kind == "line":
            _, x1, y1, x2, y2, line_w, gray = shape
            parts.append(f'<line x1="{x1:.3f}" y1="{y1:.3f}" x2="{x2:.3f}" '
                         f'y2="{y2:.3f}" stroke="{_hex(gray)}" '
                         f'stroke-width="{line_w}"/>')
        else:
            _, x, y, size, gray, text = shape
            parts.append(f'<text x="{x:.3f}" y="{y:.3f}" font-family="sans-serif" '
                         f'font-size="{size}" fill="{_hex(gray)}">{text}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def grid_sheet_pdf(rows: int = 10, cols: int = 10,
                   mat_gray: float = MAT_GRAY) -> bytes:
    """The same sheet as PDF.

    PDF carries its page size in points, so printing it without scaling needs
    no setting to be got right in a dialog, which SVG through a browser does.
    """
    sheet_w, sheet_h = sheet_size(rows, cols)
    page_w, page_h = sheet_w * MM_TO_PT, sheet_h * MM_TO_PT

    def point(x: float, y: float) -> tuple[float, float]:
        return x * MM_TO_PT, (sheet_h - y) * MM_TO_PT  # PDF counts y upward

    ops: list[str] = []
    for shape in _shapes(rows, cols, mat_gray):
        kind = shape[0]
        if kind == "fill":
            _, x, y, w, h, gray = shape
            px, py = point(x, y + h)
            ops.append(f"{gray:.3f} g {px:.3f} {py:.3f} {w * MM_TO_PT:.3f} "
                       f"{h * MM_TO_PT:.3f} re f")
        elif kind == "stroke_rect":
            _, x, y, w, h, line_w, gray = shape
            px, py = point(x, y + h)
            ops.append(f"{gray:.3f} G {line_w * MM_TO_PT:.3f} w {px:.3f} {py:.3f} "
                       f"{w * MM_TO_PT:.3f} {h * MM_TO_PT:.3f} re S")
        elif kind == "line":
            _, x1, y1, x2, y2, line_w, gray = shape
            ax, ay = point(x1, y1)
            bx, by = point(x2, y2)
            ops.append(f"{gray:.3f} G {line_w * MM_TO_PT:.3f} w {ax:.3f} {ay:.3f} m "
                       f"{bx:.3f} {by:.3f} l S")
        else:
            _, x, y, size, gray, text = shape
            px, py = point(x, y)
            escaped = text.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")
            ops.append(f"BT /F1 {size * MM_TO_PT:.3f} Tf {gray:.3f} g "
                       f"{px:.3f} {py:.3f} Td ({escaped}) Tj ET")

    stream = "\n".join(ops).encode("ascii")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {page_w:.3f} {page_h:.3f}] "
        f"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>".encode("ascii"),
        b"<< /Length " + str(len(stream)).encode("ascii") + b" >>\nstream\n"
        + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode("ascii") + body + b"\nendobj\n"

    xref_at = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode("ascii")
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode("ascii")
    out += (f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_at}\n%%EOF\n").encode("ascii")
    return bytes(out)


def render_for_check(rows: int, cols: int, px_per_mm: float,
                     mat_gray: float = MAT_GRAY) -> np.ndarray:
    """Raster the sheet's own shapes, to check it at a given camera resolution.

    Renders from _shapes like the real outputs do, so a geometry change cannot
    pass here while breaking the file that actually gets printed. It does not
    replace rasterising the PDF: this draws hard-edged pixels, and the seam
    artefacts that once broke marker detection only appear when a real
    renderer antialiases abutting shapes.
    """
    sheet_w, sheet_h = sheet_size(rows, cols)
    image = np.full((round(sheet_h * px_per_mm), round(sheet_w * px_per_mm), 3),
                    255, dtype=np.uint8)

    def pixel(x: float, y: float) -> tuple[int, int]:
        return round(x * px_per_mm), round(y * px_per_mm)

    for shape in _shapes(rows, cols, mat_gray):
        if shape[0] == "fill":
            _, x, y, w, h, gray = shape
            x0, y0 = pixel(x, y)
            x1, y1 = pixel(x + w, y + h)
            image[y0:y1, x0:x1] = round(gray * 255)
        elif shape[0] == "line":
            _, x1, y1, x2, y2, line_w, gray = shape
            cv2.line(image, pixel(x1, y1), pixel(x2, y2),
                     (round(gray * 255),) * 3, max(1, round(line_w * px_per_mm)))
        elif shape[0] == "stroke_rect":
            _, x, y, w, h, line_w, gray = shape
            cv2.rectangle(image, pixel(x, y), pixel(x + w, y + h),
                          (round(gray * 255),) * 3, max(1, round(line_w * px_per_mm)))
    return image


def _write(stem: str, rows: int, cols: int, mat_gray: float = MAT_GRAY) -> int:
    from pathlib import Path

    Path(f"{stem}.svg").write_text(grid_sheet_svg(rows, cols, mat_gray))
    Path(f"{stem}.pdf").write_bytes(grid_sheet_pdf(rows, cols, mat_gray))
    sheet_w, sheet_h = sheet_size(rows, cols)
    print(f"wrote      {stem}.pdf  (print this one)")
    print(f"           {stem}.svg  (for editing or a cutter)")
    print(f"sheet      {sheet_w:.0f} x {sheet_h:.0f} mm, fits A4 and US Letter")
    print(f"active     {cols * PITCH_MM:.0f} x {rows * PITCH_MM:.0f} mm, "
          f"{rows} x {cols} cells at {PITCH_MM:g} mm")
    print(f"mat        {round((1.0 - mat_gray) * 100)}% black ink")
    print()
    print(f"  lp -o media=Letter -o fit-to-page=false -o ColorModel=Gray "
          f"{stem}.pdf")
    print()
    print("Print it in greyscale, not colour: a grey mixed from cyan, magenta")
    print("and yellow carries a colour cast, and the cast lands in the same")
    print("a*b* space the rods are told apart in. Then, before building")
    print("anything on the print: measure the ruler bar, and check the mat for")
    print("sheen -- heavy toner is glossy, and a reflection of the lamp in the")
    print("mat is worse than the white paper was.")
    return 0


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="grid_sheet",
                        help="filename stem; .pdf and .svg are both written")
    parser.add_argument("--rows", type=int, default=10)
    parser.add_argument("--cols", type=int, default=10)
    parser.add_argument("--mat-ink", type=float,
                        default=round((1.0 - MAT_GRAY) * 100),
                        help="percent black ink under the grid, 0 for bare "
                             "paper; read the printed tint ladder to choose")
    args = parser.parse_args()
    if not 0 <= args.mat_ink <= 90:
        parser.error("--mat-ink must be between 0 and 90; past that the grid "
                     "lines and the dark rods stop being distinguishable")
    raise SystemExit(_write(args.out.removesuffix(".svg").removesuffix(".pdf"),
                            args.rows, args.cols, 1.0 - args.mat_ink / 100))

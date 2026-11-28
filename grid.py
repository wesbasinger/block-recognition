"""Warp a camera frame onto the printed grid and cut it into cells.

Blocks sit on a 1 cm grid against a corner fence, so the geometry is fixed:
the four grid corners in the frame map to a square top-down image in which
every cell is the same size, whatever angle the camera sits at. Rods then
become runs of same-colored cells instead of blobs at arbitrary angles.

Reading the corners from printed fiducial marks comes with the tray. Until
then they are picked once by hand and stored in a JSON file, which is also
what a fiducial detector would hand to warp_to_grid.

Pick the corners:  python grid.py /dev/video2
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

CORNERS_FILE = "grid_corners.json"

# Trimmed off every side of a cell before its color is sampled, as a fraction
# of the cell. Keeps printed grid lines, the fence shadow and a neighbouring
# rod's edge out of the patch even when the warp is a little off.
CELL_INSET = 0.3


@dataclass(frozen=True)
class GridSpec:
    """The grid being warped to, in cells and in warped pixels per cell."""

    rows: int = 10
    cols: int = 10
    cell_pixels: int = 32

    @property
    def size(self) -> tuple[int, int]:
        return self.cols * self.cell_pixels, self.rows * self.cell_pixels


DEFAULT_SPEC = GridSpec()


def order_corners(points) -> np.ndarray:
    """Return the four corners as top-left, top-right, bottom-right, bottom-left."""
    corners = np.asarray(points, dtype=np.float32).reshape(4, 2)
    # x+y is smallest at the top-left and largest at the bottom-right; y-x
    # splits the other two. No angles needed, and clicking order doesn't matter.
    total = corners.sum(axis=1)
    difference = corners[:, 1] - corners[:, 0]
    ordered = np.array(
        (
            corners[total.argmin()],
            corners[difference.argmin()],
            corners[total.argmax()],
            corners[difference.argmax()],
        ),
        dtype=np.float32,
    )
    if len({tuple(corner) for corner in ordered}) != 4:
        raise ValueError(f"corners are degenerate, got {corners.tolist()}")
    return ordered


def grid_homography(
    points, spec: GridSpec = DEFAULT_SPEC, ordered: bool = False
) -> np.ndarray:
    width, height = spec.size
    target = np.array(
        ((0, 0), (width, 0), (width, height), (0, height)), dtype=np.float32
    )
    source = (np.asarray(points, dtype=np.float32).reshape(4, 2) if ordered
              else order_corners(points))
    return cv2.getPerspectiveTransform(source, target)


def warp_to_grid(
    frame: np.ndarray, points, spec: GridSpec = DEFAULT_SPEC, ordered: bool = False
) -> np.ndarray:
    """Warp the quad named by `points` to a top-down image of the whole grid.

    Set `ordered` when the points are already top-left, top-right, bottom-right,
    bottom-left of the *grid*, as corners_from_markers returns them. Sorting
    those by where they fall in the image would pin the warp to the camera's
    idea of up and silently rotate the board when the sheet is turned around.
    """
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("frame must be a three-channel BGR image")
    # INTER_AREA averages the many camera pixels that fall in one warped pixel,
    # which costs nothing here and quiets sensor noise before classification.
    return cv2.warpPerspective(
        frame, grid_homography(points, spec, ordered), spec.size, flags=cv2.INTER_AREA
    )


def cell_patch(
    warped: np.ndarray,
    row: int,
    col: int,
    spec: GridSpec = DEFAULT_SPEC,
    inset: float = CELL_INSET,
) -> np.ndarray:
    """The center of one cell of a warped grid image."""
    if not 0 <= row < spec.rows or not 0 <= col < spec.cols:
        raise IndexError(f"cell ({row}, {col}) is outside {spec.rows}x{spec.cols}")
    margin = round(spec.cell_pixels * inset)
    side = spec.cell_pixels - 2 * margin
    if side < 1:
        raise ValueError(f"inset {inset} leaves no pixels of a {spec.cell_pixels} px cell")
    top = row * spec.cell_pixels + margin
    left = col * spec.cell_pixels + margin
    return warped[top : top + side, left : left + side]


def sheet_homography(frame: np.ndarray, spec: GridSpec = DEFAULT_SPEC):
    """The transform from sheet millimetres to image pixels, or None.

    Every detected marker corner is a point whose position on the sheet is
    known in millimetres, so two markers already over-determine the mapping.
    Using the corners rather than the marker centres means a marker's own
    orientation carries information too.

    Anything printed on the sheet can be found with this, not only the grid:
    the ruler bar and the tint ladder are at known millimetre positions too,
    which is how a capture gets measured against what was printed.
    """
    import grid_sheet

    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(grid_sheet.MARKER_DICT)
    )
    found, ids, _ = detector.detectMarkers(
        cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    )
    if ids is None:
        return None

    origins = {
        marker_id: (x, y)
        for marker_id, x, y in grid_sheet.marker_origins(spec.rows, spec.cols)
    }
    size = grid_sheet.MARKER_MM
    sheet_points, image_points = [], []
    for quad, marker_id in zip(found, ids.ravel()):
        if int(marker_id) not in origins:
            continue
        x, y = origins[int(marker_id)]
        # detectMarkers returns the corners in the marker's own order, so this
        # pairing holds however the sheet is turned under the camera.
        sheet_points.extend(
            ((x, y), (x + size, y), (x + size, y + size), (x, y + size))
        )
        image_points.extend(quad.reshape(4, 2))

    if len(sheet_points) < 8:  # fewer than two markers is not worth trusting
        return None

    transform, _ = cv2.findHomography(
        np.array(sheet_points, dtype=np.float32),
        np.array(image_points, dtype=np.float32),
    )
    return transform


def corners_from_markers(frame: np.ndarray, spec: GridSpec = DEFAULT_SPEC):
    """Find the grid corners from the sheet's ArUco markers, or None."""
    import grid_sheet

    transform = sheet_homography(frame, spec)
    if transform is None:
        return None

    left = top = grid_sheet.MARGIN_MM
    right = left + spec.cols * grid_sheet.PITCH_MM
    bottom = top + spec.rows * grid_sheet.PITCH_MM
    grid_corners = np.array(
        [[(left, top), (right, top), (right, bottom), (left, bottom)]],
        dtype=np.float32,
    )
    return cv2.perspectiveTransform(grid_corners, transform).reshape(4, 2)


def save_corners(path: str | Path, points) -> None:
    ordered = order_corners(points)
    text = json.dumps({"corners": ordered.tolist()}, indent=2)
    Path(path).write_text(f"{text}\n")


def load_corners(path: str | Path) -> np.ndarray:
    data = json.loads(Path(path).read_text())
    return order_corners(data["corners"])


def _pick_corners(device: str, fmt: str, path: str) -> int:
    """Click the four grid corners on a live preview, then save them."""
    from camera import open_camera

    window = "grid corners"
    picked: list[tuple[int, int]] = []

    def on_mouse(event, x, y, _flags, _param) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(picked) < 4:
            picked.append((x, y))

    capture = open_camera(device, fmt)
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, on_mouse)
    print("Click the four outer corners of the grid in any order.")
    print("Backspace undoes the last one, Enter saves, Esc quits.")

    while True:
        ok, frame = capture.read()
        if not ok:
            print("FAIL: no frames read")
            capture.release()
            cv2.destroyAllWindows()
            return 1
        preview = frame.copy()
        for index, point in enumerate(picked):
            cv2.circle(preview, point, 6, (0, 255, 255), -1)
            cv2.putText(preview, str(index + 1), (point[0] + 9, point[1] - 9),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        if len(picked) == 4:
            ordered = order_corners(picked).astype(int)
            cv2.polylines(preview, [ordered], True, (0, 255, 255), 2)
        cv2.imshow(window, preview)

        key = cv2.waitKey(30) & 0xFF
        if key == 27:
            capture.release()
            cv2.destroyAllWindows()
            return 1
        if key == 8 and picked:
            picked.pop()
        if key in (13, 10) and len(picked) == 4:
            break

    capture.release()
    cv2.destroyAllWindows()
    save_corners(path, picked)
    print(f"saved {path}")
    return 0


if __name__ == "__main__":
    import argparse

    from camera import FORMATS

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("device", nargs="?", default="/dev/video2")
    parser.add_argument("--format", choices=FORMATS, default="MJPG")
    parser.add_argument("--out", default=CORNERS_FILE, help="where to save the corners")
    args = parser.parse_args()
    raise SystemExit(_pick_corners(args.device, args.format, args.out))

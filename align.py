"""Aim the camera at the grid sheet, and watch what the classifier would see.

Shows the live frame with any ArUco markers outlined, the grid outline the
markers imply, and beside it the warped grid and the per-cell reading. Point
the camera until all four markers are found and the warp looks square, then
press s to save the corners.

    python align.py /dev/video2

    s  save the corners found this frame      e  exposure down / E up
    c  capture the raw frame to a file        q  quit
"""

from __future__ import annotations

import subprocess
import sys
from datetime import datetime

import cv2
import numpy as np

from camera import EXPOSURE_TIME, FORMATS, open_camera
from cell_classifier import MAT, UNKNOWN, classify_grid
from grid import CORNERS_FILE, DEFAULT_SPEC, corners_from_markers, save_corners, warp_to_grid

WINDOW = "align"
# Anything brighter is blown out and carries no color; anything darker is noise.
GOOD_MEAN = (60, 200)


def _set_exposure(device: str, value: int) -> None:
    subprocess.run(
        ["v4l2-ctl", "-d", device, f"--set-ctrl=exposure_time_absolute={value}"],
        capture_output=True, text=True,
    )


def _overlay(frame, corners, markers, exposure, mean, clipped):
    view = frame.copy()
    if markers is not None:
        cv2.aruco.drawDetectedMarkers(view, markers[0], markers[1])
    if corners is not None:
        cv2.polylines(view, [corners.round().astype(int)], True, (0, 255, 0), 2)
        for label, (x, y) in zip("1234", corners):
            cv2.putText(view, label, (int(x) + 6, int(y) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    found = 0 if markers is None or markers[1] is None else len(markers[1])
    exposure_note = "ok" if GOOD_MEAN[0] <= mean <= GOOD_MEAN[1] else "ADJUST"
    for index, line in enumerate((
        f"markers {found}/4" + ("" if found >= 2 else "  - need 2 to warp"),
        f"exposure {exposure} ({exposure / 10:.1f} ms)  mean {mean:.0f} "
        f"clipped {clipped:.1f}%  {exposure_note}",
    )):
        cv2.putText(view, line, (12, 30 + index * 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 0, 0), 4)
        cv2.putText(view, line, (12, 30 + index * 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 255), 2)
    return view


def _cell_panel(warped, spec=DEFAULT_SPEC, scale=3):
    """The warped grid, with each cell's reading written over it."""
    panel = cv2.resize(warped, None, fx=scale, fy=scale,
                       interpolation=cv2.INTER_NEAREST)
    labels = classify_grid(warped, spec)
    step = spec.cell_pixels * scale
    for row in range(spec.rows):
        for col in range(spec.cols):
            label = labels[row][col]
            if label.name == MAT:
                continue
            colour = (0, 0, 255) if label.name == UNKNOWN else (0, 160, 0)
            text = "?" if label.name == UNKNOWN else str(label.value)
            cv2.putText(panel, text, (col * step + step // 3, row * step + 2 * step // 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 2)
    for index in range(1, spec.cols):
        cv2.line(panel, (index * step, 0), (index * step, panel.shape[0]),
                 (0, 0, 0), 1)
    for index in range(1, spec.rows):
        cv2.line(panel, (0, index * step), (panel.shape[1], index * step),
                 (0, 0, 0), 1)
    return panel


def main(device: str, fmt: str, out: str) -> int:
    capture = open_camera(device, fmt)
    exposure = EXPOSURE_TIME
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    print(__doc__.split("    python")[0].strip())
    print(f"\nsaving corners to {out} when you press s")

    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    )
    last_report = -1

    while True:
        ok, frame = capture.read()
        if not ok:
            print("FAIL: no frames read", file=sys.stderr)
            break

        quads, ids, _ = detector.detectMarkers(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        corners = corners_from_markers(frame)
        mean = float(frame.mean())
        clipped = float((frame.max(axis=2) >= 250).mean() * 100)
        view = _overlay(frame, corners, (quads, ids), exposure, mean, clipped)

        found = 0 if ids is None else len(ids)
        if found != last_report:
            print(f"markers {found}/4"
                  + ("" if corners is None else "   grid located"))
            last_report = found

        if corners is not None:
            warped = warp_to_grid(frame, corners, DEFAULT_SPEC, ordered=True)
            panel = _cell_panel(warped)
            height = max(view.shape[0], panel.shape[0])
            canvas = np.zeros((height, view.shape[1] + panel.shape[1], 3), np.uint8)
            canvas[: view.shape[0], : view.shape[1]] = view
            canvas[: panel.shape[0], view.shape[1] :] = panel
            view = canvas
        cv2.imshow(WINDOW, view)

        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("s"):
            if corners is None:
                print("no grid located; need at least two markers in frame")
            else:
                save_corners(out, corners)
                print(f"saved {out}")
        if key == ord("c"):
            stamp = datetime.now().strftime("%H%M%S")
            cv2.imwrite(f"capture_{stamp}.png", frame)
            print(f"wrote capture_{stamp}.png")
        if key in (ord("e"), ord("E")):
            exposure = max(1, min(5000, round(exposure * (1.3 if key == ord("E")
                                                          else 1 / 1.3))))
            _set_exposure(device, exposure)

    capture.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("device", nargs="?", default="/dev/video2")
    parser.add_argument("--format", choices=FORMATS, default="MJPG")
    parser.add_argument("--out", default=CORNERS_FILE)
    args = parser.parse_args()
    raise SystemExit(main(args.device, args.format, args.out))

"""Check what the camera is really seeing, before trusting a measurement off it.

Every number this project takes off a print -- the tint the printer actually
laid down, how even the light is, whether white balance is set -- comes from
finding something at a known millimetre position on the sheet and reading it.
That only means anything if the thing is in the frame. A homography happily
projects a point past the edge of the image and `warpPerspective` fills the
gap with black, so a cut-off tint ladder does not fail: it returns confident,
wrong numbers. That happened, which is why the framing check is first and why
nothing reports a reading it could not actually see.

    python rig_check.py /dev/video2          capture and report
    python rig_check.py --frame capture.png  report on a saved frame
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

import grid_sheet
from cell_classifier import patch_lab
from grid import DEFAULT_SPEC, GridSpec, corners_from_markers, sheet_homography, warp_to_grid

# A patch touching the very edge is already being clipped by the lens barrel
# and the sensor's own border, so leave a little room before calling it seen.
EDGE_MARGIN_PX = 3
PATCH_INSET = 0.30  # trimmed off each side before a printed patch is sampled
SAMPLE_PIXELS = 48

# A saturated patch is the same trap as one off the edge: it returns a number,
# and the number is a lie. Bare paper reading L* 100.0 with a* and b* exactly
# zero is a blown highlight, not a measurement, and anchoring the reflectance
# column on it compresses every other patch towards the middle.
CLIPPED_VALUE = 250
CLIPPED_LIMIT = 0.02  # fraction of a patch's pixels allowed to be saturated


@dataclass(frozen=True)
class Reading:
    """One printed patch: what was asked for, and what came back."""

    ink: int  # percent black ink the sheet asked the printer for
    gray: float  # the reflectance that asks for, 1.0 being bare paper
    lab: tuple[float, float, float] | None  # None when it was not in frame
    clipped: float = 0.0  # fraction of the patch's pixels that are saturated

    @property
    def seen(self) -> bool:
        """Whether the patch was inside the image at all."""
        return self.lab is not None

    @property
    def usable(self) -> bool:
        """Seen, and not so blown out that the reading means nothing."""
        return self.seen and self.clipped <= CLIPPED_LIMIT

    @property
    def lightness(self) -> float | None:
        """L*, on the usual 0-100 scale rather than OpenCV's 0-255."""
        return None if self.lab is None else self.lab[0] * 100 / 255


def _quad(transform: np.ndarray, x: float, y: float, w: float, h: float,
          inset: float = 0.0) -> np.ndarray:
    dx, dy = w * inset, h * inset
    corners = np.array(
        [[(x + dx, y + dy), (x + w - dx, y + dy),
          (x + w - dx, y + h - dy), (x + dx, y + h - dy)]], dtype=np.float32
    )
    return cv2.perspectiveTransform(corners, transform).reshape(4, 2)


def quad_in_frame(points: np.ndarray, shape, margin: int = EDGE_MARGIN_PX) -> bool:
    """Whether all four corners of a projected rectangle fall inside the image."""
    height, width = shape[:2]
    x, y = np.asarray(points)[:, 0], np.asarray(points)[:, 1]
    return bool((x >= margin).all() and (x < width - margin).all()
                and (y >= margin).all() and (y < height - margin).all())


def sample_mm(frame: np.ndarray, transform: np.ndarray, x: float, y: float,
              w: float, h: float, inset: float = PATCH_INSET):
    """A millimetre rectangle of the sheet as (Lab, clipped fraction), or None.

    Returning None rather than a number is the whole point of this module: the
    caller cannot accidentally use a reading of a patch that was off the edge.
    The clipped fraction covers the other way the same mistake happens.
    """
    if not quad_in_frame(_quad(transform, x, y, w, h, inset), frame.shape):
        return None
    side = SAMPLE_PIXELS
    target = np.array(((0, 0), (side, 0), (side, side), (0, side)), dtype=np.float32)
    patch = cv2.warpPerspective(
        frame,
        cv2.getPerspectiveTransform(_quad(transform, x, y, w, h, inset), target),
        (side, side), flags=cv2.INTER_AREA,
    )
    clipped = float((patch.max(axis=2) >= CLIPPED_VALUE).mean())
    return patch_lab(patch)[0], clipped


def sheet_corners_in_frame(frame: np.ndarray, transform: np.ndarray,
                           spec: GridSpec = DEFAULT_SPEC) -> dict[str, bool]:
    """Which corners of the whole printed sheet are inside the image."""
    width, height = grid_sheet.sheet_size(spec.rows, spec.cols)
    points = _quad(transform, 0.0, 0.0, width, height)
    names = ("top-left", "top-right", "bottom-right", "bottom-left")
    return {
        name: quad_in_frame(np.array([point] * 4), frame.shape)
        for name, point in zip(names, points)
    }


def ladder_readings(frame: np.ndarray, transform: np.ndarray,
                    spec: GridSpec = DEFAULT_SPEC) -> list[Reading]:
    """Read every tint-ladder patch, flagging the ones that were not in frame."""
    readings = []
    for gray, x, y, w, h in grid_sheet.ladder_patches(spec.rows, spec.cols):
        sample = sample_mm(frame, transform, x, y, w, h)
        readings.append(Reading(
            ink=round((1.0 - gray) * 100), gray=gray,
            lab=None if sample is None else tuple(sample[0]),
            clipped=0.0 if sample is None else sample[1],
        ))
    return readings


def relative_reflectance(readings: list[Reading]) -> list[float | None]:
    """Each seen patch's reflectance against the bare-paper patch.

    Exposure-independent, so two captures can be compared. It needs the
    paper patch, and says so by returning all None when that one was missed.
    """
    paper = next((r for r in readings if r.ink == 0 and r.usable), None)
    if paper is None:
        return [None] * len(readings)

    def luminance(lightness: float) -> float:
        f = (lightness + 16) / 116
        return f ** 3 if lightness > 8 else lightness / 903.3

    reference = luminance(paper.lightness)
    return [None if not r.usable else luminance(r.lightness) / reference
            for r in readings]


def lighting_map(frame: np.ndarray, spec: GridSpec = DEFAULT_SPEC):
    """Per-cell L* of the active area, or None if the grid is not located.

    The mat is one uniform printed tint, so on a bare board this is a picture
    of the light alone: whatever structure shows up is the lamp, not the sheet.
    """
    corners = corners_from_markers(frame, spec)
    if corners is None:
        return None
    from grid import cell_patch

    warped = warp_to_grid(frame, corners, spec, ordered=True)
    return np.array([[patch_lab(cell_patch(warped, row, col, spec))[0][0] * 100 / 255
                      for col in range(spec.cols)] for row in range(spec.rows)])


def neutral_cast(readings: list[Reading]) -> tuple[float, float] | None:
    """Mean a* and b* of the grey patches, which should both be zero.

    The ladder is printed in black ink on white paper, so every patch is a
    neutral. Whatever these come back as is the white balance being wrong.
    """
    usable = [r for r in readings if r.usable]
    if not usable:
        return None
    return (float(np.mean([r.lab[1] for r in usable]) - 128),
            float(np.mean([r.lab[2] for r in usable]) - 128))


def report(frame: np.ndarray, spec: GridSpec = DEFAULT_SPEC) -> str:
    lines: list[str] = []
    height, width = frame.shape[:2]
    hot = float((frame.max(axis=2) >= 250).mean() * 100)
    lines.append(f"frame        {width} x {height}   mean {frame.mean():.1f}   "
                 f"clipped {hot:.2f}%")

    transform = sheet_homography(frame, spec)
    if transform is None:
        lines.append("\nFAIL: fewer than two ArUco markers found. Nothing else "
                     "can be measured until the sheet is in view.")
        return "\n".join(lines)

    corners = sheet_corners_in_frame(frame, transform, spec)
    missing = [name for name, ok in corners.items() if not ok]
    if missing:
        lines.append(f"\nFRAMING      the sheet runs off the image at: "
                     f"{', '.join(missing)}")
        lines.append("             back the camera off until the whole sheet, "
                     "ladder included, is in view")
    else:
        lines.append("\nFRAMING      the whole sheet is in the image")

    readings = ladder_readings(frame, transform, spec)
    unseen = [r.ink for r in readings if not r.seen]
    blown = [r.ink for r in readings if r.seen and not r.usable]
    lines.append("\nTINT LADDER")
    if unseen:
        lines.append(f"             off the edge: "
                     f"{', '.join(f'{i}%' for i in unseen)}")
    if blown:
        lines.append(f"             clipped, so not a measurement: "
                     f"{', '.join(f'{i}%' for i in blown)}")
    if not any(r.usable for r in readings):
        lines.append("             nothing usable -- reframe or lower the exposure")
    else:
        paper = next((r for r in readings if r.ink == 0 and r.usable), None)
        if paper is None:
            lines.append("             the bare-paper patch is unusable, so the "
                         "reflectance column cannot be anchored")
        lines.append("             ink%    L*      a*      b*    reflectance")
        for reading, fraction in zip(readings, relative_reflectance(readings)):
            if not reading.seen:
                lines.append(f"             {reading.ink:4d}    -- not in frame --")
                continue
            if not reading.usable:
                lines.append(f"             {reading.ink:4d}  {reading.lightness:5.1f}"
                             f"   -- clipped, {reading.clipped * 100:.0f}% of pixels --")
                continue
            share = "    --" if fraction is None else f"{fraction:6.3f}"
            lines.append(f"             {reading.ink:4d}  {reading.lightness:5.1f}  "
                         f"{reading.lab[1] - 128:+6.1f}  {reading.lab[2] - 128:+6.1f}"
                         f"   {share}")
        cast = neutral_cast(readings)
        lines.append(f"\nWHITE BALANCE  every ladder patch is a neutral, so these "
                     f"should be 0.0, 0.0")
        lines.append(f"             measured a* {cast[0]:+.1f}   b* {cast[1]:+.1f}")

    grid = lighting_map(frame, spec)
    lines.append("\nLIGHTING     the mat is one uniform tint, so this is the light alone")
    if grid is None:
        lines.append("             the grid could not be located")
    else:
        for row in grid:
            lines.append("             " + " ".join(f"{value:5.1f}" for value in row))
        low = np.unravel_index(grid.argmin(), grid.shape)
        high = np.unravel_index(grid.argmax(), grid.shape)
        lines.append(f"\n             median {np.median(grid):.1f}    "
                     f"min {grid.min():.1f} at {tuple(int(v) for v in low)}    "
                     f"max {grid.max():.1f} at {tuple(int(v) for v in high)}    "
                     f"spread {grid.max() - grid.min():.1f}")
    return "\n".join(lines)


def _still_frame(device: str, fmt: str, quiet_frames: int = 25):
    """A frame from after the scene stopped moving, so no hand is in it."""
    from camera import open_camera

    capture = open_camera(device, fmt)
    previous, still = None, 0
    try:
        for _ in range(400):
            ok, frame = capture.read()
            if not ok:
                continue
            small = cv2.cvtColor(cv2.resize(frame, (160, 120)),
                                 cv2.COLOR_BGR2GRAY).astype(np.float32)
            still = 0 if previous is None or float(np.abs(small - previous).mean()) >= 1.0 \
                else still + 1
            previous = small
            if still >= quiet_frames:
                return frame
    finally:
        capture.release()
    return None


def main(device: str, fmt: str, saved: str | None) -> int:
    if saved:
        frame = cv2.imread(saved)
        if frame is None:
            print(f"FAIL: could not read {saved}")
            return 1
    else:
        frame = _still_frame(device, fmt)
        if frame is None:
            print("FAIL: the scene never held still; is something moving in view?")
            return 1
    print(report(frame))
    return 0


if __name__ == "__main__":
    import argparse

    from camera import FORMATS

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("device", nargs="?", default="/dev/video2")
    parser.add_argument("--format", choices=FORMATS, default="MJPG")
    parser.add_argument("--frame", help="report on a saved image instead of the camera")
    args = parser.parse_args()
    raise SystemExit(main(args.device, args.format, args.frame))

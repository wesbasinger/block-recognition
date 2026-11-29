"""Open the document camera with every image control locked.

Auto exposure, auto white balance and the camera's other "helpful" adjustments
make fixed color thresholds drift, so every open applies the same manual
settings through v4l2-ctl, reads them back, and warns if the camera didn't take
them. UVC controls persist across opens, so this also undoes anything another
program changed.

Check the camera:  python camera.py /dev/video2
Tune the exposure: python camera.py /dev/video2 --sweep
"""

from __future__ import annotations

import subprocess
import sys
import time

import cv2

# EXPOSURE_TIME is still a placeholder; tune it under the LEDs (Phase 0 rig checks).
EXPOSURE_TIME = 167  # 100 us units -> 16.7 ms, two 120 Hz flicker periods under room light
# The hood's strip is 6500 K, and this camera's scale runs warm: even at its
# maximum the bare paper reads b* -18, against -30 at 4600. 6500 is as close
# to neutral as the camera gets; the rest is calibrated out by references
# measured under the same light.
WB_TEMPERATURE = 6500  # kelvin, 2800-6500

# Applied in this order: auto modes must be off before their manual values stick.
LOCKED_CONTROLS: list[tuple[str, int]] = [
    ("auto_exposure", 1),  # 1 = manual
    ("exposure_dynamic_framerate", 0),  # don't drop fps to lengthen exposure
    ("exposure_time_absolute", EXPOSURE_TIME),
    ("gain", 0),
    ("white_balance_automatic", 0),
    ("white_balance_temperature", WB_TEMPERATURE),
    ("power_line_frequency", 2),  # 60 Hz (camera shipped set to 50 Hz)
    ("backlight_compensation", 0),
    ("sharpness", 0),  # sharpening adds halos at rod edges
    ("brightness", 0),
    ("contrast", 32),
    ("saturation", 47),
    ("hue", 0),
    ("gamma", 100),
]

WIDTH, HEIGHT = 1280, 960
# YUYV: uncompressed, 5 fps at 1280x960 -> captures. MJPG: 30 fps -> live preview.
FORMATS = ("YUYV", "MJPG")
_SETTLE_FRAMES = 10

# One 120 Hz mains flicker period, in exposure_time_absolute units (100 us).
# Exposing for a whole number of periods keeps room light from banding the
# frame; --sweep only offers multiples so a tuned value is always safe.
_FLICKER_PERIOD = 1e4 / 120
_SWEEP_PERIODS = (2, 4, 6, 8, 10, 14, 20, 26, 30, 40, 50, 60)
_MAX_CLIPPED = 0.25  # percent of pixels at 250+ before rod highlights are gone


def _device_path(device: str | int) -> str:
    return f"/dev/video{device}" if isinstance(device, int) else device


def apply_controls(device: str | int) -> list[str]:
    """Set LOCKED_CONTROLS on the device; return a list of mismatch messages."""
    path = _device_path(device)
    for name, value in LOCKED_CONTROLS:
        result = subprocess.run(
            ["v4l2-ctl", "-d", path, f"--set-ctrl={name}={value}"],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            print(f"camera: could not set {name}={value}: {result.stderr.strip()}",
                  file=sys.stderr)
    return check_controls(device)


def read_controls(device: str | int) -> dict[str, int]:
    names = ",".join(name for name, _ in LOCKED_CONTROLS)
    result = subprocess.run(
        ["v4l2-ctl", "-d", _device_path(device), f"--get-ctrl={names}"],
        capture_output=True, text=True, check=True,
    )
    values: dict[str, int] = {}
    for line in result.stdout.splitlines():
        name, _, value = line.partition(":")
        # Menu controls read back as "1 (Manual Mode)"; keep the number.
        values[name.strip()] = int(value.split()[0])
    return values


def check_controls(device: str | int) -> list[str]:
    actual = read_controls(device)
    return [
        f"{name}: wanted {want}, camera reports {actual.get(name)}"
        for name, want in LOCKED_CONTROLS
        if actual.get(name) != want
    ]


def open_camera(device: str | int, fmt: str = "YUYV") -> cv2.VideoCapture:
    if fmt not in FORMATS:
        raise ValueError(f"fmt must be one of {FORMATS}, got {fmt!r}")
    capture = cv2.VideoCapture(_device_path(device), cv2.CAP_V4L2)
    if not capture.isOpened():
        raise SystemExit(f"Could not open camera {device!r}.")

    capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fmt))
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    # Apply after the format is set, in case a format change resets controls.
    for problem in apply_controls(device):
        print(f"camera: WARNING {problem}", file=sys.stderr)

    w = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if (w, h) != (WIDTH, HEIGHT):
        print(f"camera: WARNING got {w}x{h}, wanted {WIDTH}x{HEIGHT}", file=sys.stderr)

    for _ in range(_SETTLE_FRAMES):
        capture.read()
    return capture


def _sweep(device: str, fmt: str) -> int:
    """Step the exposure under the current light and suggest EXPOSURE_TIME."""
    capture = open_camera(device, fmt)
    print("Point the camera at the empty mat, filling the frame.\n")
    print("  exposure                mean  clipped      B     G     R")

    rows = []
    for periods in _SWEEP_PERIODS:
        value = round(periods * _FLICKER_PERIOD)
        subprocess.run(
            ["v4l2-ctl", "-d", _device_path(device),
             f"--set-ctrl=exposure_time_absolute={value}"],
            capture_output=True, text=True, check=True,
        )
        frame = None
        for _ in range(_SETTLE_FRAMES):
            ok, read = capture.read()
            if ok:
                frame = read
        if frame is None:
            print(f"  {value:5d}  no frames read")
            continue
        mean = float(frame.mean())
        clipped = float((frame.max(axis=2) >= 250).mean()) * 100
        b, g, r = (float(frame[:, :, c].mean()) for c in range(3))
        print(f"  {value:5d} ({value / 10:6.1f} ms) {mean:8.1f} {clipped:7.2f}% "
              f"{b:6.1f}{g:6.1f}{r:6.1f}")
        rows.append((value, mean, clipped))
    capture.release()

    # Restore the committed settings; the sweep left the camera on its last step.
    for problem in apply_controls(device):
        print(f"camera: WARNING {problem}", file=sys.stderr)

    if not rows:
        print("\nFAIL: no frames read at any exposure")
        return 1

    usable = [row for row in rows if row[2] < _MAX_CLIPPED]
    if not usable:
        print(f"\nEvery step blows out past {_MAX_CLIPPED}% of pixels. "
              "Dim the light or stop down the lens.")
        return 1

    # The longest clean exposure: most signal, so the least sensor noise in the
    # dark rods, which are what the color thresholds struggle with.
    value, mean, clipped = usable[-1]
    print(f"\nSuggested EXPOSURE_TIME = {value}  "
          f"({value / 10:.1f} ms, mean {mean:.1f}, clipped {clipped:.2f}%)")
    if mean < 60:
        print("  Even the longest clean step is dim -- add light before tuning "
              "colors against it.")
    frame_time = value / 10
    for name, fps in (("YUYV", 5), ("MJPG", 30)):
        if frame_time > 1000 / fps:
            print(f"  Longer than one {name} frame at {fps} fps; "
                  f"{name} will slow to about {1000 / frame_time:.0f} fps.")
    return 0


def _self_check(device: str, fmt: str, out_path: str | None) -> int:
    capture = open_camera(device, fmt)
    fourcc = int(capture.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode()
    problems = check_controls(device)

    frames = []
    start = time.monotonic()
    for _ in range(20):
        ok, frame = capture.read()
        if ok:
            frames.append(frame)
    elapsed = time.monotonic() - start
    capture.release()
    if not frames:
        print("FAIL: no frames read")
        return 1

    means = [float(f.mean()) for f in frames]
    b, g, r = (float(frames[-1][:, :, c].mean()) for c in range(3))
    print(f"format     {fourcc} {frames[-1].shape[1]}x{frames[-1].shape[0]}")
    print(f"fps        {len(frames) / elapsed:.1f} measured over {len(frames)} frames")
    print(f"brightness mean {sum(means) / len(means):.1f}, "
          f"frame-to-frame spread {max(means) - min(means):.2f} (0-255)")
    print(f"channels   B {b:.1f}  G {g:.1f}  R {r:.1f}")
    for name, value in read_controls(device).items():
        print(f"  {name:28s} {value}")
    if out_path:
        if cv2.imwrite(out_path, frames[-1]):
            print(f"saved      {out_path}")
        else:
            print(f"FAIL: could not write {out_path}")
            return 1
    if problems:
        for problem in problems:
            print(f"MISMATCH   {problem}")
        return 1
    print("OK: all controls locked")
    return 0


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("device", nargs="?", default="/dev/video2")
    parser.add_argument("--format", choices=FORMATS, default="YUYV")
    parser.add_argument("--save", metavar="PATH", help="write the last frame here")
    parser.add_argument("--sweep", action="store_true",
                        help="step the exposure and suggest EXPOSURE_TIME")
    args = parser.parse_args()
    if args.sweep:
        sys.exit(_sweep(args.device, args.format))
    sys.exit(_self_check(args.device, args.format, args.save))

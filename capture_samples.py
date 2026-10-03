"""Record a burst of raw frames while rods are moved around, for offline tuning.

Usage: python capture_samples.py LABEL [COUNT] [INTERVAL_SECONDS]
Frames are saved to captures/LABEL/NN.png.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2

from camera import open_camera

CAMERA_DEVICE = "/dev/video2"
CAPTURE_DIR = Path(__file__).parent / "captures"
WINDOW = "Capture samples"


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    label = sys.argv[1]
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    interval = float(sys.argv[3]) if len(sys.argv) > 3 else 3.0

    out_dir = CAPTURE_DIR / label
    out_dir.mkdir(parents=True, exist_ok=True)
    capture = open_camera(CAMERA_DEVICE)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

    saved = 0
    next_shot = time.monotonic() + interval
    try:
        while saved < count:
            success, frame = capture.read()
            if not success:
                continue
            remaining = next_shot - time.monotonic()
            if remaining <= 0:
                path = out_dir / f"{saved:02d}.png"
                cv2.imwrite(str(path), frame)
                saved += 1
                print(f"Saved {path} ({saved}/{count})", flush=True)
                next_shot = time.monotonic() + interval
                remaining = interval
            preview = frame.copy()
            cv2.putText(
                preview,
                f"{label}  {saved}/{count}  next shot in {max(remaining, 0):.1f}s - move the rods",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),
                3,
                cv2.LINE_AA,
            )
            cv2.imshow(WINDOW, preview)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

"""Make a half-frame-rate copy of a video by keeping every second frame (e.g. 60 fps -> 30 fps).

Needed for P-03, which is written for a 30 fps clip. Uses only OpenCV; writes MJPG in .avi,
which OpenCV can always read back.

    python -m tools.make_clip30 data/videos/IMG_0338.MOV data/videos/clip30.avi
"""
from __future__ import annotations

import sys

import cv2


def halve_fps(src: str, dst: str) -> tuple[float, int]:
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise FileNotFoundError(f"Can't open video: {src}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_fps = fps / 2
    writer = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"MJPG"), out_fps, (w, h))
    kept, i = 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % 2 == 0:
            writer.write(frame)
            kept += 1
        i += 1
    cap.release()
    writer.release()
    return out_fps, kept


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python -m tools.make_clip30 INPUT OUTPUT.avi")
    fps, n = halve_fps(sys.argv[1], sys.argv[2])
    print(f"Wrote {sys.argv[2]}: {n} frames at {fps:.2f} fps")

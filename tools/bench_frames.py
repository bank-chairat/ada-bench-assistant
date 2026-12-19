"""Frame picker for the D57 bench test (K-30). The rule was written in PROGRESS before any frame was seen.

    python -m tools.bench_frames data/bench_v1/videos data/bench_v1/frames

For every video in the folder (sorted by name):
  times 0, 2, 4, ... seconds (one frame every STEP_S), up to the end of the clip;
  if that gives more than CAP frames, keep CAP of them, evenly spread over the list.
No randomness, so the same videos always give the same frames.
Frames are saved full size as PNG: <video stem>_<seconds>.png, plus frames.csv listing them.
Dropping frames with no part visible is done by hand afterwards (listed in K-30), never by a model.
It refuses to write into a folder that already has frames, so a locked set can't be overwritten.
"""
from __future__ import annotations

import argparse
import csv
import os

import cv2

STEP_S, CAP = 2.0, 10
VIDEO_EXT = (".webm", ".ogv", ".ogg", ".mp4", ".mkv", ".mov")


def pick_times(duration: float, step: float = STEP_S, cap: int = CAP) -> list[float]:
    """Grid 0, step, 2*step, ... below duration; thinned evenly to at most cap times."""
    if duration <= 0:
        return []
    grid = []
    t = 0.0
    while t < duration - 1e-6:
        grid.append(round(t, 2))
        t += step
    if len(grid) <= cap:
        return grid
    return [grid[round(k * (len(grid) - 1) / (cap - 1))] for k in range(cap)]


def video_duration(cap) -> float:
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
    return count / fps if fps > 0 and count > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos")
    ap.add_argument("out")
    args = ap.parse_args()
    if os.path.isdir(args.out) and any(f.endswith(".png") for f in os.listdir(args.out)):
        raise SystemExit(f"{args.out} already has frames; refusing to overwrite a picked set.")
    os.makedirs(args.out, exist_ok=True)
    rows = []
    for name in sorted(os.listdir(args.videos)):
        if not name.lower().endswith(VIDEO_EXT):
            continue
        path = os.path.join(args.videos, name)
        cap = cv2.VideoCapture(path)
        dur = video_duration(cap)
        if dur <= 0:
            raise SystemExit(f"could not read {name}; check that ffmpeg/OpenCV can open it")
        stem = os.path.splitext(name)[0]
        saved = 0
        for t in pick_times(dur):
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, img = cap.read()
            if not ok:
                print(f"  {name}: no frame at {t:.2f} s, skipped")
                continue
            fname = f"{stem}_{t:06.2f}.png"
            cv2.imwrite(os.path.join(args.out, fname), img)
            rows.append({"frame": fname, "video": name, "seconds": f"{t:.2f}",
                         "width": img.shape[1], "height": img.shape[0]})
            saved += 1
        print(f"{name}: {dur:.1f} s, {saved} frames")
    with open(os.path.join(args.out, "frames.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["frame", "video", "seconds", "width", "height"])
        w.writeheader()
        w.writerows(rows)
    print(f"total {len(rows)} frames in {args.out}")


if __name__ == "__main__":
    main()

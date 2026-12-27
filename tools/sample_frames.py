"""Take evenly spaced frames from a training video, for labeling (P-25). Never use our 9 test videos.

    python -m tools.sample_frames VIDEO OUT_DIR --n 50

Skips the first and last 3% (titles, end cards). Saves JPEG (quality 90) named <video>_<seconds>.jpg.
Refuses any video listed in experiments/part2_test_set/videos.csv (the test set).
"""
from __future__ import annotations

import argparse
import csv
import os

import cv2

TEST_LIST = "experiments/part2_test_set/videos.csv"
BENCH_LIST = "experiments/bench_test_v1/sources.csv"  # K-30 bench test, never training


def test_videos(paths=(TEST_LIST, BENCH_LIST)):
    names = set()
    for path in paths:
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                names |= {os.path.basename(r["file"]) for r in csv.DictReader(fh)}
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=50)
    args = ap.parse_args()
    if os.path.basename(args.video) in test_videos():
        raise SystemExit("This is a test-set video; training frames must come from other videos.")
    cap = cv2.VideoCapture(args.video)
    fps, count = cap.get(cv2.CAP_PROP_FPS) or 30.0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if count <= 0:
        raise SystemExit("could not read the video")
    first, last = int(count * 0.03), int(count * 0.97)
    os.makedirs(args.out, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.video))[0][:24]
    saved = 0
    for k in range(args.n):
        idx = first + round(k * (last - first) / max(1, args.n - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, img = cap.read()
        if ok:
            cv2.imwrite(os.path.join(args.out, f"{stem}_{idx / fps:07.2f}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            saved += 1
    print(f"saved {saved} frames to {args.out}")


if __name__ == "__main__":
    main()

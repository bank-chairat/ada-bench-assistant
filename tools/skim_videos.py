"""Skim a folder of videos: print their properties and make one contact sheet per video.

A contact sheet is a single picture with N evenly spaced frames from the video, so you can
judge a video in seconds instead of watching it.

    python -m tools.skim_videos data/videos/mit
    python -m tools.skim_videos data/videos/mit --frames 12 --out data/contact_sheets

Prints: file, fps, frames, duration, size, and whether OpenCV could read it.
Writes:  <out>/<video name>.jpg
"""
from __future__ import annotations

import argparse
import os

import cv2
import numpy as np

VIDEO_EXT = (".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".ogv")


def video_info(path: str) -> dict:
    cap = cv2.VideoCapture(path)
    info = {"file": os.path.basename(path), "ok": cap.isOpened()}
    if info["ok"]:
        fps = cap.get(cv2.CAP_PROP_FPS)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        info.update(fps=fps, frames=n, duration_s=n / fps if fps else 0.0,
                    width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                    height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    return info


def contact_sheet(path: str, n: int = 12, cols: int = 4, thumb_w: int = 320) -> np.ndarray | None:
    """n evenly spaced frames in a grid, each labeled with its time in seconds."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        return None
    thumbs = []
    for k in range(n):
        idx = int((k + 0.5) * total / n)
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        h, w = frame.shape[:2]
        th = int(h * thumb_w / w)
        small = cv2.resize(frame, (thumb_w, th), interpolation=cv2.INTER_AREA)
        label = f"{idx / fps:.1f}s"
        cv2.rectangle(small, (0, 0), (8 + 9 * len(label), 20), (0, 0, 0), -1)
        cv2.putText(small, label, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1,
                    cv2.LINE_AA)
        thumbs.append(small)
    cap.release()
    if not thumbs:
        return None
    th = max(t.shape[0] for t in thumbs)
    thumbs = [cv2.copyMakeBorder(t, 0, th - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in thumbs]
    while len(thumbs) % cols:
        thumbs.append(np.zeros_like(thumbs[0]))
    rows = [np.hstack(thumbs[i:i + cols]) for i in range(0, len(thumbs), cols)]
    return np.vstack(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--out", default="data/contact_sheets")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    files = sorted(f for f in os.listdir(args.folder) if f.lower().endswith(VIDEO_EXT))
    print(f"{'file':32s} {'fps':>6s} {'frames':>7s} {'secs':>6s} {'size':>10s}")
    for f in files:
        path = os.path.join(args.folder, f)
        info = video_info(path)
        if not info["ok"]:
            print(f"{f:32s}  can't open")
            continue
        print(f"{f:32s} {info['fps']:6.2f} {info['frames']:7d} {info['duration_s']:6.1f}"
              f" {info['width']:>5d}x{info['height']:<4d}")
        sheet = contact_sheet(path, n=args.frames)
        if sheet is not None:
            cv2.imwrite(os.path.join(args.out, os.path.splitext(f)[0] + ".jpg"), sheet,
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"\nContact sheets in {args.out}/  (open the folder: open {args.out})")


if __name__ == "__main__":
    main()

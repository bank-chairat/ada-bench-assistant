"""Draw a dataset's own labels on a sample of its pictures, as one contact sheet, to judge a download before
using it (are breadboards boxed? are labels tight?). Reads pictures and label text only; runs nothing inside.

    python -I -m tools.label_sheet ~/Downloads/untrusted/NAME data/label_sheets/NAME.jpg --n 16 --seed 0
"""
from __future__ import annotations

import argparse
import glob
import os
import random

import ast

import cv2
import numpy as np

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
COLORS = [(0, 90, 255), (0, 200, 0), (255, 0, 200), (0, 200, 255), (255, 140, 0), (200, 0, 0), (130, 0, 200),
          (0, 160, 160), (90, 90, 255), (60, 180, 60)]


def read_names(path):
    """Class names from a data.yaml without a YAML library: 'names: [a, b]', '- a' lists or '0: a' maps."""
    if not os.path.exists(path):
        return []
    lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    for i, line in enumerate(lines):
        if line.strip().startswith("names:"):
            rest = line.split(":", 1)[1].strip()
            if rest.startswith("["):
                return [str(x) for x in ast.literal_eval(rest)]
            out = []
            for nxt in lines[i + 1:]:
                t = nxt.strip()
                if t.startswith("- "):
                    out.append(t[2:].strip().strip("'\""))
                elif t and t.split(":", 1)[0].strip().isdigit():
                    out.append(t.split(":", 1)[1].strip().strip("'\""))
                elif t:
                    break
            return out
    return []


def label_path(img):
    d, f = os.path.split(img)
    return os.path.join(os.path.dirname(d), "labels", os.path.splitext(f)[0] + ".txt")


def boxes(lp, w, h):
    out = []
    if not os.path.exists(lp):
        return out
    for line in open(lp, encoding="utf-8", errors="replace").read().splitlines():
        v = line.split()
        if len(v) < 5:
            continue
        try:
            c, nums = int(float(v[0])), [float(x) for x in v[1:]]
        except ValueError:
            continue
        if len(nums) == 4:
            cx, cy, bw, bh = nums
            x1, y1, x2, y2 = (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h
        else:  # polygon: enclosing box
            xs, ys = nums[0::2], nums[1::2]
            x1, y1, x2, y2 = min(xs) * w, min(ys) * h, max(xs) * w, max(ys) * h
        out.append((c, int(x1), int(y1), int(x2), int(y2)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    folder = os.path.expanduser(args.folder)
    names = read_names(os.path.join(folder, "data.yaml"))
    imgs = sorted(p for p in glob.glob(os.path.join(folder, "*", "images", "*")) + glob.glob(os.path.join(folder, "images", "*")) if p.lower().endswith(IMG_EXT))
    print(f"{len(imgs)} pictures; classes: {names}")
    random.Random(args.seed).shuffle(imgs)
    tiles = []
    for p in imgs[: args.n]:
        im = cv2.imread(p)
        if im is None:
            continue
        h, w = im.shape[:2]
        for c, x1, y1, x2, y2 in boxes(label_path(p), w, h):
            col = COLORS[c % len(COLORS)]
            t = max(2, w // 300)
            cv2.rectangle(im, (x1, y1), (x2, y2), col, t)
            cv2.putText(im, str(names[c]) if c < len(names) else str(c), (x1, max(15, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, max(0.5, w / 1200), col, t)
        tile = cv2.resize(im, (480, int(480 * h / w)))
        tile = cv2.copyMakeBorder(tile, 0, max(0, 360 - tile.shape[0]), 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))[:360]
        cv2.putText(tile, os.path.basename(p)[:40], (4, 352), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
        tiles.append(tile)
    while len(tiles) % 4:
        tiles.append(np.full((360, 480, 3), 255, np.uint8))
    rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    cv2.imwrite(args.out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

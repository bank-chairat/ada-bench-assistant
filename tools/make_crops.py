"""Add zoomed quarters of the training pictures to a training folder (P-58; idea: Akyon et al. 2022, arXiv 2202.06934).

    python -m tools.make_crops SOURCE OUT        # both hold images/ and labels/ (YOLO text files)

Copies every picture, and adds each quarter (60% of the sides, as in ada/zoom.py) that shows a small part.
"""
from __future__ import annotations

import os
import shutil
import sys

from ada.zoom import quarters


def crop_labels(rows, crop, w, h, visible=0.6):
    """rows: (kind, cx, cy, bw, bh) as shares of the frame. Keeps parts at least 60% visible, cut to the crop."""
    a, b, c, d = crop
    out = []
    for k, cx, cy, bw, bh in rows:
        x1, y1, x2, y2 = (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h
        u1, v1, u2, v2 = max(x1, a), max(y1, b), min(x2, c), min(y2, d)
        if u2 <= u1 or v2 <= v1 or (u2 - u1) * (v2 - v1) < visible * (x2 - x1) * (y2 - y1):
            continue
        out.append((k, ((u1 + u2) / 2 - a) / (c - a), ((v1 + v2) / 2 - b) / (d - b), (u2 - u1) / (c - a), (v2 - v1) / (d - b)))
    return out


def has_small(rows, w, h, limit=32, imgsz=640):
    """A part whose shorter side is under `limit` px when the picture w x h is shown at imgsz."""
    s = imgsz / max(w, h)
    return any(min(r[3] * w, r[4] * h) * s < limit for r in rows)


def main(src, out):
    import cv2
    if os.path.exists(out):
        sys.exit(f"{out} exists already")
    for d in ("images", "labels"):
        os.makedirs(os.path.join(out, d))
    n = 0
    names = sorted(os.listdir(os.path.join(src, "images")))
    for f in names:
        stem = os.path.splitext(f)[0]
        lab = os.path.join(src, "labels", stem + ".txt")
        shutil.copy(os.path.join(src, "images", f), os.path.join(out, "images", f))
        shutil.copy(lab, os.path.join(out, "labels", stem + ".txt"))
        with open(lab) as fh:
            rows = [(int(v[0]), *map(float, v[1:5])) for v in map(str.split, fh) if v]
        img = cv2.imread(os.path.join(src, "images", f))
        h, w = img.shape[:2]
        for i, crop in enumerate(quarters(w, h)):
            a, b, c, d = crop
            r = crop_labels(rows, crop, w, h)
            if not has_small(r, c - a, d - b):
                continue
            cv2.imwrite(os.path.join(out, "images", f"{stem}__q{i}.jpg"), img[b:d, a:c], [cv2.IMWRITE_JPEG_QUALITY, 92])
            with open(os.path.join(out, "labels", f"{stem}__q{i}.txt"), "w") as fh:
                fh.writelines(f"{t[0]} " + " ".join(f"{v:.6f}" for v in t[1:]) + "\n" for t in r)
            n += 1
    print(f"{len(names)} pictures and {n} zoomed quarters in {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

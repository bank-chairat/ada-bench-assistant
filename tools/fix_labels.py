"""Rebuild a downloaded YOLO dataset in our kind numbers, replacing one class's boxes with boxes we drew (K-25).

Used for the Zarina breadboard set, whose breadboard boxes cover only part of the breadboard:

    python -I tools/fix_labels.py ~/Downloads/untrusted/zarina data/zarina_fixed \
        --map 0:14,1:2,2:2,3:4,4:9,5:4 --replace 0 --boxes data/zarina_boxes1.csv data/zarina_boxes2.csv

boxes CSV lines: key,x1,y1,x2,y2 in pixels of the picture (or key alone: checked, none of that class); key is a piece of the file name that matches one
picture. Only pictures with a line in the CSVs are written, so every kept picture has checked boxes.
Writes <out>/images (copies) and <out>/labels, ready for build_train_set --ready.
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil

import cv2

IMG_EXT = (".jpg", ".jpeg", ".png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--map", required=True, help="their:ours pairs, e.g. 0:14,1:2")
    ap.add_argument("--replace", type=int, required=True, help="their class whose boxes we redraw")
    ap.add_argument("--boxes", nargs="+", required=True)
    args = ap.parse_args()
    cmap = {int(a): int(b) for a, b in (p.split(":") for p in args.map.split(","))}
    drawn = {}
    for path in args.boxes:
        for line in open(path, encoding="utf-8").read().splitlines():
            if line.strip():
                k, *v = line.strip().split(",")
                drawn.setdefault(k, [])
                if v:  # a key alone = checked, no breadboard in the picture
                    drawn[k].append([float(x) for x in v])
    imgs = sorted(p for p in glob.glob(os.path.join(os.path.expanduser(args.src), "*", "images", "*"))
                  if p.lower().endswith(IMG_EXT))
    for sub in ("images", "labels"):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)
    used, kept = set(), 0
    for img in imgs:
        keys = [k for k in drawn if k in os.path.basename(img)]
        if len(keys) != 1:
            continue
        key = keys[0]
        used.add(key)
        h, w = cv2.imread(img).shape[:2]
        lp = os.path.join(os.path.dirname(os.path.dirname(img)), "labels", os.path.splitext(os.path.basename(img))[0] + ".txt")
        lines = []
        for line in (open(lp, encoding="utf-8").read().splitlines() if os.path.exists(lp) else []):
            v = line.split()
            if len(v) == 5 and int(v[0]) != args.replace and int(v[0]) in cmap:
                lines.append(" ".join([str(cmap[int(v[0])])] + v[1:]))
        for x1, y1, x2, y2 in drawn[key]:
            x1, x2 = max(0, x1), min(w, x2)
            y1, y2 = max(0, y1), min(h, y2)
            lines.append(f"{cmap[args.replace]} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
        name = os.path.basename(img)
        shutil.copy(img, os.path.join(args.out, "images", name))
        with open(os.path.join(args.out, "labels", os.path.splitext(name)[0] + ".txt"), "w") as fh:
            fh.write("\n".join(lines) + "\n")
        kept += 1
    missing = sorted(set(drawn) - used)
    print(f"{len(imgs)} pictures found, {kept} written with redrawn boxes; CSV keys not matched: {missing or 'none'}")


if __name__ == "__main__":
    main()

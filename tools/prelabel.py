"""Draft labels with our own model, then apply Claude's corrections (B: faster labeling).

1) Draft:   python -I tools/prelabel.py draft data/commons/train runs/pilot_all/weights/epoch10.pt --conf 0.3
   Writes <set>/labels/*.txt (our 17 kind numbers) and <set>/review/*.jpg: each picture with numbered draft
   boxes and a 100 px grid, at the SAME pixel size as the picture, so corrections use its pixels.
2) Fix:     python -I tools/prelabel.py fix data/commons/train fixes_01.txt
   fixes lines (one per change; blank lines and # comments ignored):
     c0003.jpg del 2              delete draft box 2
     c0003.jpg kind 4 LED         rename box 4
     c0003.jpg add resistor 120 340 180 365   add a box (x1 y1 x2 y2 in pixels)
     c0003.jpg addf resistor 0.12 0.34 0.18 0.37   add a box (x1 y1 x2 y2 as fractions of width and height)
     c0003.jpg clear              delete all draft boxes (then add the right ones)
     c0003.jpg ok                 checked, nothing to change
     c0003.jpg drop               leave this picture out
   Pictures with a fix line are marked checked (<set>/checked.txt); only checked pictures go into training.
Only loads weights from our own runs/ folder (D21).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
KINDS = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "catalog", "kinds_model.json")))["classes"]
COLORS = [(0, 140, 255), (200, 0, 200), (255, 0, 200), (0, 0, 220), (0, 220, 220), (0, 120, 0), (0, 0, 160),
          (160, 160, 0), (0, 200, 120), (0, 170, 0), (120, 60, 0), (80, 80, 80), (60, 60, 200), (255, 90, 0),
          (200, 200, 0), (130, 0, 200), (128, 128, 128)]


def read(lp, w, h):
    out = []
    if os.path.exists(lp):
        for line in open(lp).read().splitlines():
            v = line.split()
            if len(v) == 5:
                c, cx, cy, bw, bh = int(v[0]), *map(float, v[1:])
                out.append([c, (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return out


def write(lp, boxes, w, h):
    with open(lp, "w") as fh:
        for c, x1, y1, x2, y2 in boxes:
            fh.write(f"{c} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n")


def review(img_path, boxes, out):
    im = cv2.imread(img_path)
    h, w = im.shape[:2]
    for x in range(0, w, 100):
        cv2.line(im, (x, 0), (x, h), (200, 200, 255), 1)
        cv2.putText(im, str(x), (x + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 255), 1)
    for y in range(0, h, 100):
        cv2.line(im, (0, y), (w, y), (255, 200, 200), 1)
        cv2.putText(im, str(y), (2, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 0, 0), 1)
    for i, (c, x1, y1, x2, y2) in enumerate(boxes):
        col = COLORS[c % len(COLORS)]
        cv2.rectangle(im, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
        cv2.putText(im, f"{i} {KINDS[c]}", (int(x1), max(12, int(y1) - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
    cv2.putText(im, os.path.basename(img_path), (6, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    cv2.imwrite(out, im, [cv2.IMWRITE_JPEG_QUALITY, 85])


def draft(args):
    if not os.path.abspath(args.weights).startswith(os.path.abspath("runs") + os.sep):
        raise SystemExit("D21: our own weights from runs/ only.")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    from ultralytics import YOLO
    model = YOLO(args.weights)
    os.makedirs(os.path.join(args.set, "labels"), exist_ok=True)
    os.makedirs(os.path.join(args.set, "review"), exist_ok=True)
    imgs = sorted(glob.glob(os.path.join(args.set, "images", "*.jpg")))
    for p in imgs:
        r = model.predict(p, conf=args.conf, imgsz=args.imgsz, verbose=False)[0]
        h, w = r.orig_shape
        boxes = [[int(c), *xy] for xy, c in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist()) if KINDS[int(c)] != "hidden"]
        name = os.path.splitext(os.path.basename(p))[0]
        write(os.path.join(args.set, "labels", name + ".txt"), boxes, w, h)
        review(p, boxes, os.path.join(args.set, "review", name + ".jpg"))
    print(f"{len(imgs)} pictures drafted; review pictures in {os.path.join(args.set, 'review')}")


def fix(args):
    checked_path = os.path.join(args.set, "checked.txt")
    checked = set(open(checked_path).read().split()) if os.path.exists(checked_path) else set()
    dropped = set()
    by_pic = {}
    for line in open(args.fixes).read().splitlines():
        line = line.split("#")[0].strip()
        if line:
            pic, *rest = line.split()
            by_pic.setdefault(pic, []).append(rest)
    for pic, ops in by_pic.items():
        img = os.path.join(args.set, "images", pic)
        name = os.path.splitext(pic)[0]
        lp = os.path.join(args.set, "labels", name + ".txt")
        h, w = cv2.imread(img).shape[:2]
        boxes = read(lp, w, h)
        gone = set()
        for op in ops:
            if op[0] == "clear":
                gone.update(range(len(boxes)))
            elif op[0] == "del":
                gone.add(int(op[1]))
            elif op[0] == "kind":
                boxes[int(op[1])][0] = KINDS.index(op[2])
            elif op[0] == "add":
                boxes.append([KINDS.index(op[1]), *map(float, op[2:6])])
            elif op[0] == "addf":
                x1, y1, x2, y2 = map(float, op[2:6])
                boxes.append([KINDS.index(op[1]), x1 * w, y1 * h, x2 * w, y2 * h])
            elif op[0] == "drop":
                dropped.add(pic)
            elif op[0] != "ok":
                raise SystemExit(f"unknown fix: {pic} {' '.join(op)}")
        write(lp, [b for i, b in enumerate(boxes) if i not in gone], w, h)
        review(img, read(lp, w, h), os.path.join(args.set, "review", name + ".jpg"))
        (checked.discard if pic in dropped else checked.add)(pic)
    with open(checked_path, "w") as fh:
        fh.write("\n".join(sorted(checked)) + "\n")
    print(f"applied fixes to {len(by_pic)} pictures; {len(checked)} checked, {len(dropped)} dropped now")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["draft", "fix"])
    ap.add_argument("set")
    ap.add_argument("arg2", help="weights (draft) or fixes file (fix)")
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()
    if args.cmd == "draft":
        args.weights = args.arg2
        draft(args)
    else:
        args.fixes = args.arg2
        fix(args)


if __name__ == "__main__":
    main()

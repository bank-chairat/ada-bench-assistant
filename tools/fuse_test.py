"""Two of our models together (P-62; idea: weighted boxes fusion, arXiv 1910.13302, simplified).

    python -m tools.fuse_test MODEL_640 MODEL_960 FOLDER boxes.json [--at CUTOFF]

Boxes from 0.10 up are stored once in boxes.json; then every cutoff is scored for the 640 px model alone (with zoom) and for both.
"""
from __future__ import annotations

import argparse
import json
import os

from ada.zoom import detect, fuse
from tools.score_detections import add, checked_images, clip_of, kinds_labels, score_frame
from tools.score_folder import line, load


def collect(m640, m960, folder):
    import cv2
    one, two, rows = load(m640), load(m960), []
    for p in checked_images(folder):
        img = cv2.imread(p)
        r = two.predict([img], conf=0.1, imgsz=960, verbose=False)[0].boxes
        rows.append({"path": p, "size": img.shape[:2], "one": detect(one, img, 0.1, 0.1, 640),
                     "two": [list(t) for t in zip(r.conf.tolist(), map(int, r.cls.tolist()), r.xyxy.tolist())]})
    return {"kinds": [one.model.names[i] for i in range(len(one.model.names))], "rows": rows}


def score(data, pick, cut, clips=None):
    total, kinds = {}, data["kinds"]
    for r in data["rows"]:
        h, w = r["size"]
        preds = [{"kind": kinds[k], "box": [b[0], b[1], b[2] - b[0], b[3] - b[1]]} for s, k, b in pick(r)
                 if s >= cut and kinds[k] != "hidden"]
        fr = score_frame(kinds_labels(r["path"], kinds, w, h), preds, h * w)
        add(total, fr)
        if clips is not None:
            add(clips.setdefault(clip_of(r["path"]), {}), fr)
    return total


def main():
    ap = argparse.ArgumentParser()
    for n in ("m640", "m960", "folder", "boxes"):
        ap.add_argument(n)
    ap.add_argument("--at", type=float, default=0.0, help="score both models at this one cutoff only")
    a = ap.parse_args()
    if not os.path.exists(a.boxes):
        json.dump(collect(a.m640, a.m960, a.folder), open(a.boxes, "w", encoding="utf-8"))
    data = json.load(open(a.boxes, encoding="utf-8"))
    ways = {"640 px with zoom": lambda r: r["one"], "960 px": lambda r: r["two"], "both": lambda r: fuse(r["one"], r["two"])}
    if a.at:
        clips = {}
        print(line(f"both at {a.at}", score(data, ways["both"], a.at, clips)))
        for c, t in sorted(clips.items()):
            print(line("  " + c, t))
        return
    for name, pick in ways.items():
        for i in range(3, 16):
            print(line(f"{name} {i / 20:.2f}", score(data, pick, i / 20)))


if __name__ == "__main__":
    main()

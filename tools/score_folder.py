"""Score a model on one checked folder (images/, labels/, checked.txt) without the 9 videos or ElectroCom61 (K-43).

    python -m tools.score_folder weights/commons_s_epoch15_state.pt data/bench_v1 --out experiments/part3_detector/x.json

Same rules as tools/score_detections.py (its own functions do the matching and counting). For machines that do not hold
all the data. The model file is one of ours: numbers only, {"state", "names"}, loaded with weights_only=True (D21).
--list FILE scores only the pictures named in FILE.
"""
from __future__ import annotations

import argparse
import json
import os

from tools.score_detections import add, checked_images, clip_of, kinds_labels, rates, score_frame


def load(path, yaml="yolo11s.yaml"):
    import torch
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    from ultralytics import YOLO
    from ultralytics.nn.tasks import DetectionModel
    ck = torch.load(path, map_location="cpu", weights_only=True)
    net = DetectionModel(yaml, nc=len(ck["names"]), verbose=False)
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["state"].items()})
    net.names = ck["names"]
    model = YOLO(yaml)
    model.model = net.eval()
    return model


def score(model, paths, conf=0.25, imgsz=640, zoom=0.0):
    import cv2
    names = model.model.names
    kinds = [names[i] for i in range(len(names))]
    total, clips, frames = {}, {}, {}
    for p in paths:
        img = cv2.imread(p)
        h, w = img.shape[:2]
        if zoom:
            from ada.zoom import detect
            boxes = [(b, k) for _, k, b in detect(model, img, conf, zoom, imgsz)]
        else:
            r = model.predict([img], conf=conf, imgsz=imgsz, verbose=False)[0]
            boxes = zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist())
        preds = [{"kind": kinds[int(c)], "box": [x1, y1, x2 - x1, y2 - y1]}
                 for (x1, y1, x2, y2), c in boxes if kinds[int(c)] != "hidden"]
        fr = score_frame(kinds_labels(p, kinds, w, h), preds, h * w)
        add(total, fr)
        add(clips.setdefault(clip_of(p), {}), fr)
        frames[os.path.basename(p)] = {k: fr[k] for k in ("parts", "found", "named_right", "invented", "ada_boxes")}
    return total, clips, frames


def line(name, t):
    r = rates(t)
    f = lambda v: "   n/a" if v is None else f"{v:6.1%}"
    return (f"{name:28s} {t['named_right']:>4}/{t['parts']:<4} named right {f(r['named_right'])}  found {f(r['found'])}  "
            f"invented/frame {r['invented_per_frame']:.2f}  precision {f(r['precision'])}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("folder")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--zoom", type=float, default=0.0, help="also look at four zoomed quarters, keeping boxes from this confidence (P-57)")
    ap.add_argument("--list", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    paths = checked_images(a.folder)
    if a.list:
        keep = set(open(a.list, encoding="utf-8").read().split())
        paths = [p for p in paths if os.path.basename(p) in keep]
    total, clips, frames = score(load(a.weights), paths, a.conf, a.imgsz, a.zoom)
    print(line(f"all ({len(paths)} pictures)", total))
    if len(clips) < 10:
        for c, t in sorted(clips.items()):
            print(line("  " + c, t))
    for k, t in sorted(total["per_kind"].items(), key=lambda x: -x[1]["parts"]):
        if t["parts"]:
            print(f"     {k:14s} {t['named_right']:>4}/{t['parts']}")
    if a.out:
        json.dump({"weights": os.path.basename(a.weights), "conf": a.conf, "imgsz": a.imgsz, "zoom": a.zoom, "total": total,
                   "clips": clips, "frames": frames}, open(a.out, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()

"""Simulated clips for two models together, to test averaging over frames with them (P-65).

    python -m tools.evidence_pair MODEL_640 MODEL_960 LABELED_FOLDER clips.json      then: python -m tools.evidence_test clips.json pair

Same clips as tools/shake_test.py, but every third frame (5 per second), since two models with zoom are slow. The boxes are the fused ones
of tools/fuse_test.py, kept from 0.10 up.
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np

from ada.label_mapper import kind_for_model_class
from ada.zoom import detect, fuse
from tools.score_detections import checked_images, kinds_labels
from tools.score_folder import load
from tools.shake_test import FPS, SIDE, clip

EVERY = 3


def main(m640, m960, folder, out):
    one, two = load(m640), load(m960)
    names, clips = [one.model.names[i] for i in range(len(one.model.names))], []
    for p in checked_images(folder):
        img = cv2.imread(p)
        f = min(1.0, SIDE / max(img.shape[:2]))
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
        boxes = [[g["kind"], *g["box"]] for g in kinds_labels(p, names, w, h)]
        rng = np.random.default_rng(len(clips))
        cv2.setRNGSeed(len(clips))
        frames = []
        for i, (fr, true) in enumerate(clip(img, boxes, rng)):
            if i % EVERY:
                continue
            r = two.predict([fr], conf=0.1, imgsz=960, verbose=False)[0].boxes
            b = [(s, int(k), q) for s, k, q in zip(r.conf.tolist(), r.cls.tolist(), r.xyxy.tolist())]
            dets = [[kind_for_model_class(names[k]), q[0], q[1], q[2] - q[0], q[3] - q[1], s]
                    for s, k, q in fuse(detect(one, fr, 0.1, 0.1, 640), b) if s >= 0.1 and kind_for_model_class(names[k])]
            frames.append({"t": i / FPS, "true": true, "dets": dets})
        clips.append({"picture": os.path.basename(p), "frames": frames})
        print(len(clips), os.path.basename(p), flush=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(clips, fh)


if __name__ == "__main__":
    main(*sys.argv[1:5])

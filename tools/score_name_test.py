"""Scores P-67: python -m tools.score_name_test experiments/p67_name BENCH_FOLDER"""
import collections
import csv
import os
import sys

import cv2

from tools.fuse_test import line
from tools.name_test_run import kind_of
from tools.score_detections import add, checked_images, kinds_labels, score_frame

KINDS = ["resistor", "potentiometer", "capacitor", "diode", "LED", "transistor", "chip", "inductor", "fuse", "switch", "battery",
         "buzzer", "motor", "board/module", "breadboard", "other", "hidden"]


def main():
    d, folder = sys.argv[1:3]
    ans = {(r[0], r[1]): kind_of(r[2]) for r in csv.reader(open(os.path.join(d, "answers.csv"), encoding="utf-8"))}
    rows = list(csv.DictReader(open(os.path.join(d, "list.csv"), encoding="utf-8")))
    for part in ("practice", "point"):
        c, t = collections.defaultdict(collections.Counter), 0
        for r in rows:
            if r["part"] == part:
                a = ans[r["id"], "context"]
                c[r["kind"]][a] += 1
                t += a == r["kind"]
        print(part, t, sum(sum(x.values()) for x in c.values()))
        for k, x in sorted(c.items(), key=lambda q: -sum(q[1].values())):
            print(f"   {k:14s} {x[k]:3d}/{sum(x.values()):3d}  {dict(x.most_common(4))}")
    live = collections.defaultdict(list)
    for r in rows:
        if r["part"] == "live":
            live[r["frame"]].append((r["kind"], float(r["conf"]), ans[r["id"], "context"], [float(r[k]) for k in ("x0", "y0", "x1", "y1")]))
    ways = {"detector alone at 0.40": lambda k, s, q: k if s >= .4 else None,
            "RULE: 0.40, or both agree": lambda k, s, q: k if s >= .4 or k == q else None,
            "qwen names every box": lambda k, s, q: None if q == "none" else q}
    for name, f in ways.items():
        tot = {}
        for p in checked_images(folder):
            h, w = cv2.imread(p).shape[:2]
            preds = [{"kind": f(k, s, q), "box": [b[0], b[1], b[2] - b[0], b[3] - b[1]]} for k, s, q, b in live[os.path.basename(p)]]
            add(tot, score_frame(kinds_labels(p, KINDS, w, h), [x for x in preds if x["kind"] not in (None, "hidden")], h * w))
        print(line(name, tot))


if __name__ == "__main__":
    main()

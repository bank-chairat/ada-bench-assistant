"""Pack part pictures for P-67: can qwen name a part better than our detector? No training. Makes ada_name_test.zip for the Mac.

    python -m tools.make_name_test DEV_FOLDER TEST_FOLDER BOXES.json OUT.zip      (BOXES.json from tools.fuse_test)
"""
from __future__ import annotations

import csv
import io
import json
import os
import sys
import zipfile

import cv2

from ada.zoom import fuse
from tools.score_detections import checked_images, kinds_labels

HERE = os.path.dirname(os.path.abspath(__file__))


def crop(img, box, style, side=448):
    """box is x0 y0 x1 y1. Style `tight` = the part with a 15% margin; `context` = twice as wide, part outlined in red."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = box
    m = 0.15 if style == "tight" else 0.5
    mx, my = max(4, (x1 - x0) * m), max(4, (y1 - y0) * m)
    a, b, c, d = max(0, int(x0 - mx)), max(0, int(y0 - my)), min(w, int(x1 + mx) + 1), min(h, int(y1 + my) + 1)
    if c - a < 4 or d - b < 4:
        return None
    s = side / max(c - a, d - b)
    out = cv2.resize(img[b:d, a:c], None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    if style == "context":
        cv2.rectangle(out, (int((x0 - a) * s), int((y0 - b) * s)), (int((x1 - a) * s), int((y1 - b) * s)), (0, 0, 255), 2)
    return cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()


def truth(folder, kinds):
    for p in checked_images(folder):
        img = cv2.imread(p)
        h, w = img.shape[:2]
        for g in kinds_labels(p, kinds, w, h):
            x, y, bw, bh = g["box"]
            if g["kind"] != "ignore":
                yield p, img, g["kind"], [x, y, x + bw, y + bh]


def main():
    dev, test, boxes, out = sys.argv[1:5]
    data = json.load(open(boxes, encoding="utf-8"))
    kinds, rows, z = data["kinds"], [], zipfile.ZipFile(out, "w", zipfile.ZIP_STORED)

    def put(part, img, kind, box, frame, conf=""):
        for style in ("tight", "context"):
            jpg = crop(img, box, style)
            if jpg is None:
                return
            z.writestr(f"ada_name_test/{style}/{len(rows):05d}.jpg", jpg)
        rows.append([f"{len(rows):05d}", part, kind, conf, os.path.basename(frame), *[round(v, 1) for v in box]])

    for part, folder in (("practice", dev), ("point", test)):
        for p, img, kind, box in truth(folder, kinds):
            put(part, img, kind, box, p)
    for r in data["rows"]:
        img = cv2.imread(r["path"])
        for s, k, b in sorted(fuse(r["one"], r["two"]), reverse=True):
            if s >= 0.10:            # also the boxes our model calls hidden: qwen may know them
                put("live", img, kinds[k], b, r["path"], round(s, 4))
    s = io.StringIO()
    csv.writer(s).writerows([["id", "part", "kind", "conf", "frame", "x0", "y0", "x1", "y1"], *rows])
    z.writestr("ada_name_test/list.csv", s.getvalue())
    z.write(os.path.join(HERE, "name_test_run.py"), "ada_name_test/run.py")
    z.close()
    print({p: sum(r[1] == p for r in rows) for p in ("practice", "point", "live")}, os.path.getsize(out) // 1000000, "MB")


if __name__ == "__main__":
    main()

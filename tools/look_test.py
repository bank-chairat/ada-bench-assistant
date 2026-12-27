"""P-42: how well does a look at the picture name boards and chips?

    python -m tools.look_test --weights runs/commons_s/weights/epoch15.pt \\
        --images data/commons/train/images data/commons2/train/images data/commons3/train/images

For every picture: run the detector, crop each board/module or chip it finds (conf at least --conf), and ask the
vision model to pick a name from the identifier's list (ada/identifier.py), exactly as the app does. Writes
data/look_test/looks.csv (picture, kind, conf, name, reply, seconds) and contact sheets look_NN.jpg with each crop
captioned by its number and kind only. The sheets carry no names on purpose: what each crop really is gets judged
from the sheets first, blind, and only then compared with the names in looks.csv.
Train pictures only: the bench test and the Commons test split are never used here.
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import time

import cv2
import numpy as np

from ada.identifier import CHOICES, OllamaVision, crop_jpeg, parse, prompt_for
from ada.records import Frame

TILE, COLS, PER_SHEET = 220, 6, 36


def sheet(tiles, path):
    rows = (len(tiles) + COLS - 1) // COLS
    out = np.full((rows * (TILE + 34), COLS * TILE, 3), 255, np.uint8)
    for i, (img, cap) in enumerate(tiles):
        r, c = divmod(i, COLS)
        s = (TILE - 8) / max(img.shape[:2])
        im = cv2.resize(img, (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))))
        y, x = r * (TILE + 34) + 4, c * TILE + 4
        out[y:y + im.shape[0], x:x + im.shape[1]] = im
        cv2.putText(out, cap, (x, y + TILE + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(path, out, [cv2.IMWRITE_JPEG_QUALITY, 88])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", nargs="+", required=True, help="folders of train pictures")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--llm", default="qwen3.5:4b")
    ap.add_argument("--max", type=int, default=150, help="stop after this many crops")
    ap.add_argument("--out", default="data/look_test")
    a = ap.parse_args(argv)
    for folder in a.images:
        if "test" in os.path.normpath(folder).split(os.sep) or "bench" in folder:
            raise SystemExit(f"{folder}: test pictures are never used here")
    from ada.detector import YoloDetector
    det = YoloDetector(a.weights, conf=a.conf)
    vision = OllamaVision(a.llm)
    os.makedirs(a.out, exist_ok=True)
    pics = sorted(p for f in a.images for p in glob.glob(os.path.join(f, "*.jpg")))
    rows, tiles, n = [], [], 0
    for pic in pics:
        img = cv2.imread(pic)
        if img is None:
            continue
        for d in det.detect(Frame(t=0.0, index=0, image=img)):
            if d.kind not in CHOICES or n >= a.max:
                continue
            jpeg = crop_jpeg(img, d.box)
            if jpeg is None:
                continue
            t = time.monotonic()
            reply = vision.ask(prompt_for(d.kind), jpeg)
            secs = time.monotonic() - t
            name = parse(reply, d.kind)
            n += 1
            rows.append({"n": n, "picture": os.path.relpath(pic), "kind": d.kind, "conf": round(d.conf, 2),
                         "name": name or "", "reply": reply.strip()[:80], "seconds": round(secs, 1)})
            print(f"{n:3d} {d.kind:12s} {d.conf:.2f}  {secs:4.1f} s  {os.path.basename(pic)}")
            crop = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            tiles.append((crop, f"{n} {d.kind}"))        # no name on the sheet: the truth is judged blind
        if n >= a.max:
            break
    with open(os.path.join(a.out, "looks.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["n", "picture", "kind", "conf", "name", "reply", "seconds"])
        w.writeheader()
        w.writerows(rows)
    for i in range(0, len(tiles), PER_SHEET):
        sheet(tiles[i:i + PER_SHEET], os.path.join(a.out, f"look_{i // PER_SHEET + 1:02d}.jpg"))
    secs = [r["seconds"] for r in rows]
    print(f"\n{len(rows)} crops from {len(pics)} pictures (names are in looks.csv; send the sheets first)")
    if secs:
        print(f"look time: mean {sum(secs) / len(secs):.1f} s, max {max(secs):.1f} s (the first includes loading)")
    print(f"Sheets and looks.csv in {a.out}")


if __name__ == "__main__":
    main()

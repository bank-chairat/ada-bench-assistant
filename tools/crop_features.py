"""Cuts parts out of labeled pictures and saves what our detector's inner layers say about each cut-out (P-68).

    python -m tools.crop_features WEIGHTS FOLDER OUT.npz [--boost]     (--boost: a few turned, moved and brighter copies of each part)
"""
import argparse
import glob
import os

import cv2
import numpy as np

from ada.pointer import cut, features


def main():
    from tools.score_folder import load
    ap = argparse.ArgumentParser()
    for n in ("weights", "folder", "out"):
        ap.add_argument(n)
    ap.add_argument("--boost", action="store_true")
    a = ap.parse_args()
    net, rng = load(a.weights).model.float().eval().model, np.random.default_rng(0)
    X, Y, P, B = [], [], [], []
    for p in sorted(glob.glob(os.path.join(a.folder, "images", "*"))):
        lab = os.path.join(a.folder, "labels", os.path.splitext(os.path.basename(p))[0] + ".txt")
        if not os.path.exists(lab):
            continue
        img = cv2.imread(p)
        h, w = img.shape[:2]
        crops = []
        for i, f in enumerate(line.split() for line in open(lab, encoding="utf-8")):
            c, cx, cy, bw, bh = int(f[0]), *map(float, f[1:5])
            if c == 16 or bw * w < 6 or bh * h < 6:
                continue
            b = [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]
            for v in range(4 if a.boost else 1):
                bb, kw = b, {}
                if v:
                    s = max(b[2] - b[0], b[3] - b[1]) * 0.08
                    dx, dy = rng.uniform(-s, s, 2)
                    bb = [b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy]
                    kw = dict(angle=rng.uniform(-180, 180), flip=bool(rng.integers(2)), gain=rng.uniform(0.7, 1.3))
                crops.append(cut(img, bb, 0.15 if not v else rng.uniform(0.05, 0.4), **kw))
                Y.append(c), P.append(os.path.basename(p)), B.append(b)
        for i in range(0, len(crops), 64):
            X.append(features(net, crops[i:i + 64]))
    np.savez(a.out, x=np.concatenate(X).astype(np.float32), y=np.array(Y), p=np.array(P), b=np.array(B))
    print(a.out, len(Y))


if __name__ == "__main__":
    main()

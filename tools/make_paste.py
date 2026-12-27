"""Copy-paste synthetic training pictures (P-31): parts cut from labeled dataset photos, shrunk to video size,
softened, and pasted onto real bench backgrounds, with labels known for free.

Why: on dataset photos the model is 95 to 99% precise, on bench video 48 to 70% (P-30), and the only thing
that clearly helped was bench-like pictures (P-26). This makes thousands of parts at video size in bench scenes.

    python -I tools/make_paste.py data/paste --parts data/kinds_bench2/train --parts-prefix ec61__ \
        --bg data/bench_ready data/zarina_fixed --n 2000 --seed 0

--parts: a built training folder (images/ + labels/ in our kind numbers); only files starting with
--parts-prefix are cut from (the ElectroCom61 TRAIN split, so no test picture is ever used).
--bg: folders with images/ + labels/; only pictures with at least one box are used (real bench scenes); their
own boxes are kept and pastes never cover them. Sizes: parts 0.08 to 1.2% of the frame, boards 1 to 6%.
Writes <out>/images/paste_XXXXX.jpg and <out>/labels/paste_XXXXX.txt, for build_train_set --ready.
"""
from __future__ import annotations

import argparse
import glob
import math
import os
import random

import cv2
import numpy as np

IMG_EXT = (".jpg", ".jpeg", ".png")
SKIP_KINDS = {14, 16}  # breadboard (too big to paste small), hidden
BIG_KINDS = {13}       # board/module: pasted larger


def read_boxes(lp, w, h):
    out = []
    if os.path.exists(lp):
        for line in open(lp, encoding="utf-8").read().splitlines():
            v = line.split()
            if len(v) == 5:
                c, cx, cy, bw, bh = int(v[0]), *map(float, v[1:])
                out.append((c, (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return out


def label_of(img):
    d, f = os.path.split(img)
    return os.path.join(os.path.dirname(d), "labels", os.path.splitext(f)[0] + ".txt")


def overlaps(a, b, pad=4):
    return not (a[2] + pad <= b[0] or b[2] + pad <= a[0] or a[3] + pad <= b[1] or b[3] + pad <= a[1])


def feather_mask(h, w, edge):
    """1 inside, fading to 0 over `edge` px at the border, so pasted rectangles have no hard seam."""
    m = np.ones((h, w), np.float32)
    e = max(1, min(edge, h // 3, w // 3))
    ramp = np.linspace(0.0, 1.0, e, dtype=np.float32)
    m[:e, :] *= ramp[:, None]
    m[-e:, :] *= ramp[::-1][:, None]
    m[:, :e] *= ramp[None, :]
    m[:, -e:] *= ramp[None, ::-1]
    return m


def collect_parts(folder, prefix):
    parts = []
    for img in sorted(glob.glob(os.path.join(folder, "images", "*"))):
        if not os.path.basename(img).startswith(prefix) or not img.lower().endswith(IMG_EXT):
            continue
        im = cv2.imread(img)
        if im is None:
            continue
        h, w = im.shape[:2]
        for c, x1, y1, x2, y2 in read_boxes(label_of(img), w, h):
            if c in SKIP_KINDS or x2 - x1 < 12 or y2 - y1 < 12:
                continue
            parts.append((img, c, (int(x1), int(y1), int(x2), int(y2))))
    return parts


def make_one(rng, bg_path, parts, cache):
    bg = cv2.imread(bg_path)
    H, W = bg.shape[:2]
    keep = read_boxes(label_of(bg_path), W, H)
    taken = [b[1:] for b in keep]
    lines = [f"{c} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}"
             for c, x1, y1, x2, y2 in keep]
    out = bg.astype(np.float32)
    for _ in range(rng.randint(3, 8)):
        src, c, (x1, y1, x2, y2) = rng.choice(parts)
        if src not in cache:
            cache.clear() if len(cache) > 200 else None
            cache[src] = cv2.imread(src)
        crop = cache[src][y1:y2, x1:x2]
        ch, cw = crop.shape[:2]
        # target area as a share of the frame: log-uniform 0.1% to 3% (video median 0.4%, P-12); boards larger
        lo, hi = (0.01, 0.06) if c in BIG_KINDS else (0.0008, 0.012)
        share = math.exp(rng.uniform(math.log(lo), math.log(hi)))
        s = math.sqrt(share * W * H / (cw * ch))
        nw, nh = max(6, int(cw * s)), max(6, int(ch * s))
        if nw >= W or nh >= H:
            continue
        small = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
        if rng.random() < 0.5:
            small = small[:, ::-1]
        k = rng.choice([0, 0, 3, 5])
        if k:
            small = cv2.GaussianBlur(small, (k, k), 0)
        small = np.clip(small.astype(np.float32) * rng.uniform(0.7, 1.2) + rng.uniform(-20, 20), 0, 255)
        for _try in range(20):
            px, py = rng.randint(0, W - nw), rng.randint(0, H - nh)
            box = (px, py, px + nw, py + nh)
            if not any(overlaps(box, t) for t in taken):
                break
        else:
            continue
        m = feather_mask(nh, nw, max(2, min(nw, nh) // 4))[:, :, None]
        out[py:py + nh, px:px + nw] = out[py:py + nh, px:px + nw] * (1 - m) + small * m
        taken.append(box)
        lines.append(f"{c} {(px + nw / 2) / W:.6f} {(py + nh / 2) / H:.6f} {nw / W:.6f} {nh / H:.6f}")
    img = out.astype(np.uint8)
    if rng.random() < 0.5:  # video softness: down then up
        f = rng.uniform(0.4, 0.8)
        img = cv2.resize(cv2.resize(img, (int(W * f), int(H * f)), interpolation=cv2.INTER_AREA), (W, H),
                         interpolation=cv2.INTER_LINEAR)
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(35, 85)])  # compression
    return cv2.imdecode(enc, cv2.IMREAD_COLOR), lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--parts", required=True)
    ap.add_argument("--parts-prefix", default="ec61__")
    ap.add_argument("--bg", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    parts = collect_parts(args.parts, args.parts_prefix)
    bgs = sorted(p for d in args.bg for p in glob.glob(os.path.join(d, "images", "*")) if p.lower().endswith(IMG_EXT))
    # Only real bench scenes (at least one labeled box). Pasting parts onto screens, whiteboards or studio shots
    # would undo the "nothing here" training (P-24) and look nothing like a bench.
    bgs = [p for p in bgs if os.path.exists(label_of(p)) and open(label_of(p), encoding="utf-8").read().strip()]
    if not parts or not bgs:
        raise SystemExit(f"need parts and backgrounds (found {len(parts)} parts, {len(bgs)} backgrounds)")
    by_kind = {}
    for p in parts:
        by_kind[p[1]] = by_kind.get(p[1], 0) + 1
    print(f"{len(parts)} parts to cut from ({len(by_kind)} kinds), {len(bgs)} backgrounds")
    for sub in ("images", "labels"):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)
    cache, boxes = {}, 0
    for i in range(args.n):
        img, lines = make_one(rng, rng.choice(bgs), parts, cache)
        name = f"paste_{i:05d}"
        cv2.imwrite(os.path.join(args.out, "images", name + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        with open(os.path.join(args.out, "labels", name + ".txt"), "w") as fh:
            fh.write("\n".join(lines) + ("\n" if lines else ""))
        boxes += len(lines)
    print(f"wrote {args.n} pictures, {boxes} boxes, to {args.out}")


if __name__ == "__main__":
    main()

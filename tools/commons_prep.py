"""Split the fetched Commons files into train and a locked test set BY AUTHOR, and make working pictures (B).

    python -I tools/commons_prep.py data/commons --test-share 0.3 --seed 0

- Reads data/commons/files/NNNN.<ext> + NNNN.json (license, author).
- Groups files by author; authors go to TEST in a fixed pseudo-random order until about --test-share of the
  files are test. No author is in both. Unknown authors are grouped as one author.
- Photos: resized so the long side is at most 1280 px. Videos: --frames evenly spaced frames each.
- Writes data/commons/{train,test}/images/*.jpg and data/commons/split.csv (picture, source, author, license, split).
The test split is LOCKED: score on it only at milestones (written in PROGRESS before each use).
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import os

import cv2

PHOTO = (".jpg", ".jpeg", ".png")
VIDEO = (".webm", ".ogv", ".ogg")


def author_key(a):
    a = (a or "").lower().split("(")[0].strip()
    return a or "unknown"


def resize(img, long_side=1280):
    h, w = img.shape[:2]
    f = long_side / max(h, w)
    return cv2.resize(img, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA) if f < 1 else img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--test-share", type=float, default=0.3)
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    items = []
    for meta in sorted(glob.glob(os.path.join(args.root, "files", "*.json"))):
        n = os.path.splitext(os.path.basename(meta))[0]
        src = [p for p in glob.glob(os.path.join(args.root, "files", n + ".*")) if not p.endswith(".json")]
        if src:
            items.append((n, src[0], json.load(open(meta, encoding="utf-8"))))
    by_author = {}
    for it in items:
        by_author.setdefault(author_key(it[2].get("artist")), []).append(it)
    order = sorted(by_author, key=lambda a: hashlib.sha1(f"{args.seed}:{a}".encode()).hexdigest())
    test, n_test = set(), 0
    for a in order:
        if n_test >= args.test_share * len(items):
            break
        test.add(a)
        n_test += len(by_author[a])
    rows = []
    for a, its in by_author.items():
        split = "test" if a in test else "train"
        os.makedirs(os.path.join(args.root, split, "images"), exist_ok=True)
        for n, src, meta in its:
            outs = []
            if src.lower().endswith(PHOTO):
                img = cv2.imread(src)
                if img is not None:
                    outs.append((f"c{n}.jpg", resize(img)))
            elif src.lower().endswith(VIDEO):
                cap = cv2.VideoCapture(src)
                count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
                for k in range(args.frames):
                    if count:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, int(count * (0.05 + 0.9 * k / max(1, args.frames - 1))))
                    ok, img = cap.read()
                    if ok:
                        outs.append((f"c{n}_f{k}.jpg", resize(img)))
            for name, img in outs:
                cv2.imwrite(os.path.join(args.root, split, "images", name), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                rows.append({"picture": name, "source": meta.get("page", ""), "author": a,
                             "license": meta.get("license", ""), "split": split})
    with open(os.path.join(args.root, "split.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["picture", "source", "author", "license", "split"])
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["picture"]))
    for s in ("train", "test"):
        pics = [r for r in rows if r["split"] == s]
        print(f"{s}: {len(pics)} pictures from {len({r['author'] for r in pics})} authors")


if __name__ == "__main__":
    main()

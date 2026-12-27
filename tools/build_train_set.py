"""Build the combined training set on our kinds (D44, P-13).

    python -m tools.build_train_set data/kinds_set \
        --electrocom61 data/split \
        --extra ai_breadboard=~/Downloads/untrusted/ai_breadboard \
        --extra resistor_detection=~/Downloads/untrusted/resistor_detection

What it does (reads label .txt files and data.yaml as text; never runs anything from a download):
  - ElectroCom61: our group split (data/split/*.txt). Train, valid and test keep their roles, so
    valid and test stay comparable with scratch_n and pre_n.
  - Extra sources: every image (their train, valid and test folders) goes to TRAIN only.
  - Ready sources (--ready): images/ + labels/ already in our kind numbers (screens from make_screens,
    our own labeled bench frames); TRAIN only. If the folder has a checked.txt (from prelabel.py fix),
    only the pictures listed there are used, so unchecked drafts never reach training.
  - Base set (--base): start from a set built earlier (all its train, valid and test pictures and labels),
    then add the --ready sources. Example, kinds_paste plus the checked Commons pictures 5 times:
        python -m tools.build_train_set data/kinds_commons --base data/kinds_paste \
            --ready commons=data/commons/train --repeat commons=5
    Our 9 videos remain the test that matters.
  - Labels are rewritten with our kind numbers (catalog/kinds_model.json); labels mapped to null
    are dropped. Polygon labels (corner points) become the box around them. Images are not copied: each is a symlink to the original file.
Writes <out>/{train,valid,test}/{images,labels}/, <out>/data.yaml and <out>/report.json.
"""
from __future__ import annotations

import argparse
import json
import os
import re

from ada.label_mapper import CATALOG

IMG_EXT = (".jpg", ".jpeg", ".png")


def load_json(name):
    with open(os.path.join(CATALOG, name), encoding="utf-8") as fh:
        return json.load(fh)


def yaml_names(path):
    """The names: [...] list from a Roboflow/YOLO data.yaml (read as text)."""
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    m = re.search(r"^names:\s*\[(.*?)\]", text, re.M | re.S)
    if not m:
        raise SystemExit(f"no names: [...] list in {path}")
    return [n.strip().strip("'\"") for n in m.group(1).split(",") if n.strip()]


def label_path(img):
    base = os.path.splitext(img.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep))[0]
    return base + ".txt"


def to_box(nums):
    """Label numbers after the class -> (cx, cy, w, h), all 0..1.
    4 numbers: already a box. An even number >= 6: polygon corner points (x1 y1 x2 y2 ...), whose
    enclosing box is used. Anything else: None."""
    if len(nums) == 4:
        return tuple(nums)
    if len(nums) >= 6 and len(nums) % 2 == 0:
        xs, ys = nums[0::2], nums[1::2]
        x1, x2 = max(0.0, min(xs)), min(1.0, max(xs))
        y1, y2 = max(0.0, min(ys)), min(1.0, max(ys))
        if x2 > x1 and y2 > y1:
            return ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)
    return None


def convert(lines, class_to_kindnum):
    """YOLO label lines (boxes or polygons) -> box lines with our kind numbers.
    Returns (lines, dropped_by_class, unreadable)."""
    out, dropped, bad = [], 0, 0
    for line in lines:
        f = line.split()
        if not f:
            continue
        try:
            cls, nums = int(f[0]), [float(x) for x in f[1:]]
        except ValueError:
            bad += 1
            continue
        box = to_box(nums)
        if box is None:
            bad += 1
            continue
        k = class_to_kindnum.get(cls)
        if k is None:
            dropped += 1
            continue
        out.append(f"{k} " + " ".join(f"{v:.6f}" for v in box))
    return out, dropped, bad


def add_image(out_dir, split, source, img, lines, class_to_kindnum, stats, copy=0):
    name = f"{source}{'' if not copy else f'_r{copy}'}__{os.path.basename(img)}"
    for sub in ("images", "labels"):
        os.makedirs(os.path.join(out_dir, split, sub), exist_ok=True)
    link = os.path.join(out_dir, split, "images", name)
    if os.path.lexists(link):
        os.remove(link)
    os.symlink(os.path.abspath(img), link)
    new, dropped, bad = convert(lines, class_to_kindnum)
    with open(os.path.join(out_dir, split, "labels", os.path.splitext(name)[0] + ".txt"), "w") as fh:
        fh.write("\n".join(new) + ("\n" if new else ""))
    s = stats.setdefault(source, {}).setdefault(split, {"images": 0, "boxes": 0, "dropped": 0, "unreadable": 0})
    s["images"] += 1
    s["boxes"] += len(new)
    s["dropped"] += dropped
    s["unreadable"] += bad


def checked_list(folder):
    """Names in <folder>/checked.txt, or None when the folder has no checked.txt (use every picture)."""
    p = os.path.join(folder, "checked.txt")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as fh:
        return set(fh.read().split())


def copy_base(base, out_dir, stats):
    """Link every picture of an earlier set into out_dir and copy its labels (already our kind numbers)."""
    for split in ("train", "valid", "test"):
        img_dir = os.path.join(base, split, "images")
        if not os.path.isdir(img_dir):
            continue
        for sub in ("images", "labels"):
            os.makedirs(os.path.join(out_dir, split, sub), exist_ok=True)
        s = stats.setdefault("base", {}).setdefault(split, {"images": 0, "boxes": 0, "dropped": 0, "unreadable": 0})
        for f in sorted(os.listdir(img_dir)):
            if not f.lower().endswith(IMG_EXT):
                continue
            link = os.path.join(out_dir, split, "images", f)
            if os.path.lexists(link):
                os.remove(link)
            os.symlink(os.path.realpath(os.path.join(img_dir, f)), link)
            lp = label_path(os.path.join(img_dir, f))
            text = open(lp, encoding="utf-8").read() if os.path.exists(lp) else ""
            with open(os.path.join(out_dir, split, "labels", os.path.splitext(f)[0] + ".txt"), "w") as fh:
                fh.write(text)
            s["images"] += 1
            s["boxes"] += sum(1 for l in text.splitlines() if l.strip())


def add_electrocom61(args, knum, stats):
    ec = load_json("electrocom61_to_kind.json")
    ec_map = {i: knum[ec["to_kind"][c] or "hidden"] for i, c in enumerate(ec["classes"])}
    for split, listfile in (("train", "train.txt"), ("valid", "valid.txt"), ("test", "test.txt")):
        for img in [l.strip() for l in open(os.path.join(args.electrocom61, listfile), encoding="utf-8") if l.strip()]:
            lp = label_path(img)
            lines = open(lp, encoding="utf-8").read().splitlines() if os.path.exists(lp) else []
            add_image(args.out, split, "ec61", img, lines, ec_map, stats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--electrocom61", default="data/split")
    ap.add_argument("--base", help="a set built earlier: copy it in instead of ElectroCom61 and --extra")
    ap.add_argument("--extra", action="append", default=[], help="name=folder (name must be in source_to_kind.json)")
    ap.add_argument("--ready", action="append", default=[],
                    help="name=folder with images/ and labels/ already numbered as our kinds (e.g. screens, our own "
                         "bench frames); all go to train; empty label files = nothing here")
    ap.add_argument("--repeat", action="append", default=[],
                    help="name=k: put each image of a --ready source in train k times (oversampling a small source)")
    args = ap.parse_args()

    kinds = load_json("kinds_model.json")["classes"]
    knum = {k: i for i, k in enumerate(kinds)}
    stats = {}

    if args.base:
        if args.extra:
            raise SystemExit("--base already holds its sources; add new ones with --ready only")
        copy_base(args.base, args.out, stats)
    else:
        add_electrocom61(args, knum, stats)

    src_maps = load_json("source_to_kind.json")
    for spec in args.extra:
        name, folder = spec.split("=", 1)
        folder = os.path.expanduser(folder)
        names = yaml_names(os.path.join(folder, "data.yaml"))
        table = src_maps[name]
        missing = [n for n in names if n not in table]
        if missing:
            raise SystemExit(f"{name}: classes not in source_to_kind.json: {missing}")
        cmap = {i: (None if table[n] is None else knum[table[n]]) for i, n in enumerate(names)}
        for d, _, files in sorted(os.walk(folder)):
            if os.path.basename(d) != "images":
                continue
            for f in sorted(files):
                if f.lower().endswith(IMG_EXT):
                    img = os.path.join(d, f)
                    lp = label_path(img)
                    lines = open(lp, encoding="utf-8").read().splitlines() if os.path.exists(lp) else []
                    add_image(args.out, "train", name, img, lines, cmap, stats)

    identity = {i: i for i in range(len(kinds))}
    repeats = {n: int(k) for n, k in (r.split("=", 1) for r in args.repeat)}
    for spec in args.ready:
        name, folder = spec.split("=", 1)
        folder = os.path.expanduser(folder)
        keep = checked_list(folder)
        for f in sorted(os.listdir(os.path.join(folder, "images"))):
            if f.lower().endswith(IMG_EXT) and (keep is None or f in keep):
                img = os.path.join(folder, "images", f)
                lp = label_path(img)
                lines = open(lp, encoding="utf-8").read().splitlines() if os.path.exists(lp) else []
                for copy in range(repeats.get(name, 1)):
                    add_image(args.out, "train", name, img, lines, identity, stats, copy=copy)

    root = os.path.abspath(args.out)
    with open(os.path.join(args.out, "data.yaml"), "w", encoding="utf-8") as fh:
        fh.write(f"path: {root}\ntrain: train/images\nval: valid/images\ntest: test/images\nnc: {len(kinds)}\nnames:\n")
        fh.writelines(f"  {i}: {json.dumps(k)}\n" for i, k in enumerate(kinds))
    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=1)
    for src, splits in stats.items():
        for split, s in splits.items():
            print(f"{src:20} {split:6} {s['images']:>5} images {s['boxes']:>6} boxes   "
                  f"dropped by class {s['dropped']:>5}   unreadable {s['unreadable']}")
    print(f"Wrote {args.out}/data.yaml ({len(kinds)} classes)")


if __name__ == "__main__":
    main()

"""D31: our own group split of ElectroCom61 (whole groups of near-duplicate photos go to one split).

Reads only the dataset's CSV and the image file NAMES. Opens no images, runs nothing from the
download. Standard library only.

Run (from the repo folder, never from inside the download):
      python -m experiments.part3_detector.make_split <dataset_root> <out_dir> [--seed N]

Writes to <out_dir>:
  train.txt, valid.txt, test.txt   image paths, one per line (YOLO reads labels from ../labels/)
  official_test.txt                the download's own test folder (for P-04)
  report.json                      seed, counts, rules, and the leak check

Rules (fixed before running, D31):
  twins  = same set of part types, background, phone, and <= 60 s apart (same rule as P-02)
  groups = chains of twins; a whole group goes to train, valid or test, aiming at 70/20/10
  images we can't place (no timestamp, no CSV row, or several images with the same timestamp):
    - dropped if within 60 s of any valid/test image (they might be duplicates of it)
    - otherwise train only, never valid/test
Check: after the split, test and valid images with a twin in train must be 0.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random

from experiments.p02_leakage import MAX_GAP_S, find_csv, part_types, stamp

TARGET = {"train": 0.70, "valid": 0.20, "test": 0.10}


def list_images(root):
    """[(path, folder_split)] for every image inside a train/valid/test folder."""
    out = []
    for d, _, files in os.walk(root):
        parts = d.split(os.sep)
        split = next((p for p in reversed(parts) if p in ("train", "valid", "test")), None)
        if split is None:
            continue
        for f in sorted(files):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                out.append((os.path.join(d, f), split))
    return sorted(out)


def read_csv(path):
    """timestamp -> list of CSV rows with that timestamp."""
    rows = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            t = stamp(r["IMAGE_NAME"])
            if t is not None:
                rows.setdefault(t, []).append({
                    "types": part_types(r["OBJECT_NAME"]),
                    "bg": r["BACKGROUND"].strip(),
                    "dev": r["DEVICE_NAME"].strip(),
                })
    return rows


def twin(a, b):
    return (a["types"] == b["types"] and a["bg"] == b["bg"] and a["dev"] == b["dev"]
            and abs((a["t"] - b["t"]).total_seconds()) <= MAX_GAP_S)


def make_groups(items):
    """Chains of twins. items: dicts with t, types, bg, dev. Returns list of lists of indices."""
    parent = list(range(len(items)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    by_key = {}
    for i, it in enumerate(items):
        by_key.setdefault((it["types"], it["bg"], it["dev"]), []).append(i)
    for idx in by_key.values():
        idx.sort(key=lambda i: items[i]["t"])
        for a, b in zip(idx, idx[1:]):
            if twin(items[a], items[b]):
                parent[find(b)] = find(a)
    groups = {}
    for i in range(len(items)):
        groups.setdefault(find(i), []).append(i)
    return sorted(groups.values(), key=lambda g: min(items[i]["path"] for i in g))


def assign(groups, seed):
    """Group index -> split, filling the split furthest below its target share."""
    order = list(range(len(groups)))
    random.Random(seed).shuffle(order)
    total = sum(len(g) for g in groups)
    filled = {s: 0 for s in TARGET}
    out = {}
    for gi in order:
        need = {s: TARGET[s] * total - filled[s] for s in TARGET}
        s = max(need, key=lambda k: need[k])
        out[gi] = s
        filled[s] += len(groups[gi])
    return out


def split(images, csv_rows, seed):
    """Returns (split_of_path, report)."""
    stamps = {}
    for path, _ in images:
        t = stamp(os.path.basename(path))
        if t is not None:
            stamps.setdefault(t, []).append(path)

    placed, unsure, no_stamp = [], [], []
    for path, _ in images:
        t = stamp(os.path.basename(path))
        if t is None:
            no_stamp.append(path)
        elif len(stamps[t]) > 1 or len(csv_rows.get(t, [])) != 1:
            unsure.append((path, t))
        else:
            placed.append({"path": path, "t": t, **csv_rows[t][0]})

    groups = make_groups(placed)
    where = assign(groups, seed)
    split_of = {}
    for gi, g in enumerate(groups):
        for i in g:
            split_of[placed[i]["path"]] = where[gi]

    held_out_times = [it["t"] for it in placed if split_of[it["path"]] != "train"]
    dropped = []
    for path, t in unsure:
        if any(abs((t - u).total_seconds()) <= MAX_GAP_S for u in held_out_times):
            dropped.append(path)
        else:
            split_of[path] = "train"
    for path in no_stamp:
        split_of[path] = "train"

    train = [it for it in placed if split_of[it["path"]] == "train"]
    leaks = {s: sum(1 for it in placed if split_of[it["path"]] == s and any(twin(it, tr) for tr in train))
             for s in ("valid", "test")}
    counts = {s: sum(1 for v in split_of.values() if v == s) for s in TARGET}
    report = {
        "seed": seed, "rules": __doc__.split("Rules (fixed before running, D31):")[1].strip(),
        "images": len(images), "placed": len(placed), "groups": len(groups),
        "largest_group": max((len(g) for g in groups), default=0),
        "unsure_to_train": len(unsure) - len(dropped), "unsure_dropped": len(dropped),
        "no_timestamp_to_train": len(no_stamp), "counts": counts,
        "valid_or_test_with_twin_in_train": leaks,
    }
    return split_of, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out_dir")
    ap.add_argument("--seed", type=int, default=20261211)
    args = ap.parse_args()

    images = list_images(args.root)
    split_of, report = split(images, read_csv(find_csv(args.root)), args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    for s in TARGET:
        with open(os.path.join(args.out_dir, f"{s}.txt"), "w") as fh:
            fh.writelines(os.path.abspath(p) + "\n" for p, v in sorted(split_of.items()) if v == s)
    with open(os.path.join(args.out_dir, "official_test.txt"), "w") as fh:
        fh.writelines(os.path.abspath(p) + "\n" for p, s in images if s == "test")
    with open(os.path.join(args.out_dir, "report.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    print(json.dumps({k: v for k, v in report.items() if k != "rules"}, indent=1))
    ok = all(v == 0 for v in report["valid_or_test_with_twin_in_train"].values())
    print("Leak check:", "PASS (0 twins across)" if ok else "FAIL")


if __name__ == "__main__":
    main()

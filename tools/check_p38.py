"""Look, change nothing: is everything P-38 needs on this Mac, and what exactly did the earlier runs train on? (K-42)

    python -I tools/check_p38.py

Run it from the repo folder. Standard library only. It opens label files, reports, settings files and our own zips
as text, never a weights file. Each section prints what it found; the end lists every problem.
  1. new Commons rounds   checked pictures, missing label files, pictures cut short in download
  2. built sets           pictures per source and copy, counted from the folder, next to report.json
  3. earlier runs         the settings commons_s and commons2_s really used, and which weights are here
  4. zips                 what each packed training zip in ~/Downloads holds
  5. bench test v1        still 42 frames and 667 scored parts?
"""
from __future__ import annotations

import collections
import glob
import json
import os
import re
import zipfile

IMG = (".jpg", ".jpeg", ".png")
HIDDEN, N_KINDS = 16, 17
KEYS = ("model", "data", "epochs", "batch", "imgsz", "device", "workers", "seed", "patience", "save_period",
        "pretrained", "amp", "fraction")
problems = []


def problem(text):
    problems.append(text)
    print("   PROBLEM:", text)


def words(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read().split()


def boxes(path):
    """Class numbers in a label file; None when the file is missing."""
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return [int(line.split()[0]) for line in fh if line.strip()]


def cut_short(path):
    """A finished JPEG has the end marker FF D9 near its end; a download that was cut off does not."""
    if not path.lower().endswith((".jpg", ".jpeg")):
        return False
    with open(path, "rb") as fh:
        fh.seek(0, 2)
        fh.seek(max(0, fh.tell() - 4096))
        return b"\xff\xd9" not in fh.read()


def split_name(name):
    """commons_r2__c0002.jpg -> (commons, 2, c0002.jpg)"""
    src, _, rest = name.partition("__")
    m = re.fullmatch(r"(.+?)_r(\d+)", src)
    return (m.group(1), int(m.group(2)), rest) if m else (src, 0, rest)


def by_source(names):
    """{source: (pictures, different pictures)}"""
    total, unique = collections.Counter(), collections.defaultdict(set)
    for n in names:
        s, _, rest = split_name(n)
        total[s] += 1
        unique[s].add(rest)
    return {s: (total[s], len(unique[s])) for s in sorted(total)}


def show(counts):
    return ", ".join(f"{s} {t} ({u} different)" for s, (t, u) in counts.items())


def rounds():
    print("\n1. NEW COMMONS ROUNDS")
    fast = set()
    if os.path.exists("experiments/c2fixes_01.txt"):
        for line in open("experiments/c2fixes_01.txt", encoding="utf-8"):
            f = line.split("#")[0].split()
            if len(f) > 1 and f[1] == "clear":
                fast.add(f[0])
    for name, want in (("commons", 84), ("commons2", 32), ("commons3", 36)):
        d = f"data/{name}/train"
        if not os.path.exists(f"{d}/checked.txt"):
            problem(f"{d}/checked.txt is missing")
            continue
        names = words(f"{d}/checked.txt")
        n_box = 0
        for n in names:
            img = f"{d}/images/{n}"
            b = boxes(f"{d}/labels/{os.path.splitext(n)[0]}.txt")
            if not os.path.exists(img):
                problem(f"{name} {n}: picture is missing")
            elif cut_short(img):
                problem(f"{name} {n}: picture looks cut short")
            if not b:
                problem(f"{name} {n}: no boxes")
            elif max(b) >= N_KINDS:
                problem(f"{name} {n}: class number {max(b)} is not one of ours")
            n_box += len(b or [])
        print(f"   {name}: {len(names)} checked pictures, {n_box} boxes (notebook says {want} pictures)")
        if len(names) != want:
            problem(f"{name}: {len(names)} checked pictures, the notebook says {want}")
        if name == "commons2":
            both = fast & set(names)
            print(f"   commons2: {len(both)} of the {len(fast)} fast pictures of P-37a are still in checked.txt")


def built():
    print("\n2. BUILT SETS (train)")
    for d in sorted(glob.glob("data/kinds_*")):
        img_dir = f"{d}/train/images"
        if not os.path.isdir(img_dir):
            continue
        names = [f for f in os.listdir(img_dir) if f.lower().endswith(IMG)]
        dead = [f for f in names if not os.path.exists(f"{img_dir}/{f}")]
        labels = [boxes(f"{d}/train/labels/{os.path.splitext(f)[0]}.txt") for f in names]
        print(f"   {os.path.basename(d)}: {len(names)} pictures, {sum(len(b or []) for b in labels)} boxes")
        print(f"      {show(by_source(names))}")
        if dead:
            problem(f"{d}: {len(dead)} links point to a missing picture, first {dead[0]}")
        none = sum(b is None for b in labels)
        if none:
            problem(f"{d}: {none} pictures have no label file")
        if os.path.exists(f"{d}/report.json"):
            with open(f"{d}/report.json", encoding="utf-8") as fh:
                rep = json.load(fh)
            said = sum(s.get("train", {}).get("images", 0) for s in rep.values())
            print("      report.json: " + ", ".join(f"{k} {v['train']['images']}" for k, v in rep.items() if "train" in v))
            if said != len(names):
                problem(f"{d}: the folder holds {len(names)} pictures but report.json says {said} "
                        "(two sources overwrote each other, or old files were left in)")
    if not os.path.isdir("data/kinds_commons3/train/images"):
        problem("data/kinds_commons3 is not built")
    print("   data_cloud: " + (", ".join(sorted(os.listdir("data_cloud"))) if os.path.isdir("data_cloud") else "no such folder"))
    if os.path.exists("data_cloud/kinds_commons3.yaml"):
        for line in open("data_cloud/kinds_commons3.yaml", encoding="utf-8"):
            print("      | " + line.rstrip())


def runs():
    print("\n3. EARLIER RUNS")
    for name in ("commons_s", "commons2_s", "yoloe_s", "commons3_s"):
        p = f"runs/{name}/args.yaml"
        if not os.path.exists(p):
            print(f"   {name}: no args.yaml here")
            continue
        found = dict(re.findall(r"^(\w+): (.*)$", open(p, encoding="utf-8").read(), re.M))
        print(f"   {name}: " + ", ".join(f"{k}={found.get(k, '?')}" for k in KEYS))
        print("      weights: " + ", ".join(sorted(os.path.basename(w) for w in glob.glob(f"runs/{name}/weights/*.pt"))))
    pre = sorted(glob.glob("runs/pretrained/*_state.pt"))
    print("   starting weights: " + (", ".join(os.path.basename(p) for p in pre) or "none"))
    if not os.path.exists("runs/pretrained/yolo11s_state.pt"):
        problem("runs/pretrained/yolo11s_state.pt is missing")


def zips():
    print("\n4. TRAINING ZIPS IN DOWNLOADS")
    for z in sorted(glob.glob(os.path.expanduser("~/Downloads/ada_cloud*.zip"))):
        print(f"   {os.path.basename(z)}: {os.path.getsize(z) / 1e6:.0f} MB")
        try:
            with zipfile.ZipFile(z) as f:
                names = f.namelist()
        except (zipfile.BadZipFile, OSError) as e:
            problem(f"{os.path.basename(z)} cannot be opened: {e}")
            continue
        sets = collections.defaultdict(list)
        for n in names:
            m = re.fullmatch(r"ada/data/([^/]+)/train/images/([^/]+)", n)
            if m:
                sets[m.group(1)].append(m.group(2))
        for s, imgs in sorted(sets.items()):
            print(f"      {s}: {len(imgs)} train pictures: {show(by_source(imgs))}")
        print("      starting weights: " + (", ".join(os.path.basename(n) for n in names if n.endswith("_state.pt")) or "none"))


def bench():
    print("\n5. BENCH TEST V1")
    d = "data/bench_v1"
    if not os.path.exists(f"{d}/checked.txt"):
        problem(f"{d}/checked.txt is missing")
        return
    names = words(f"{d}/checked.txt")
    parts = sum(c != HIDDEN for n in names for c in boxes(f"{d}/labels/{os.path.splitext(n)[0]}.txt") or [])
    print(f"   {len(names)} frames, {parts} scored parts (locked: 42 and 667)")
    if (len(names), parts) != (42, 667):
        problem("bench test v1 is not the locked 42 frames and 667 parts")


def main():
    if not os.path.exists("PROGRESS.md"):
        raise SystemExit("Run this from the repo folder (cd ~/ada).")
    print("P-38 check (reads only, changes nothing)")
    for part in (rounds, built, runs, zips, bench):
        part()
    print(f"\n{len(problems)} problem(s)")
    for p in problems:
        print("  - " + p)


if __name__ == "__main__":
    main()

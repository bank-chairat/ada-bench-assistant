"""P-02: does ElectroCom61's test split leak?

Reads only the dataset's CSV and the image file NAMES in its train/valid/test folders.
Opens no images and runs nothing from the download. Standard library only.

Run:  python3 -I p02_leakage.py <dataset_root>
      <dataset_root> = the folder that contains the CSV (search is recursive).

Twin rule (fixed before running):
  two photos are "twins" if they have the same set of part types (counts ignored),
  the same background, the same phone, and were taken <= 60 s apart.
Pass rule (P-02 holds): > 20% of Test images have a twin in Train.
"""
import csv
import os
import re
import sys
from datetime import datetime

MAX_GAP_S = 60
PASS_SHARE = 0.20


def stamp(name):
    """14-digit timestamp from a file name, e.g. IMG_20240219_113620.jpg -> datetime."""
    digits = re.sub(r"\D", "", name.split(".rf.")[0].split("_jpg")[0])
    m = re.search(r"(20\d{12})", digits)
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1), "%Y%m%d%H%M%S")
    except ValueError:
        return None


def part_types(objects):
    """'FilmCapacitor_2 GasSensor_1' -> frozenset({'FilmCapacitor', 'GasSensor'})"""
    return frozenset(re.sub(r"_\d+$", "", o) for o in objects.split())


def find_csv(root):
    for d, _, files in os.walk(root):
        for f in files:
            if f.lower().endswith(".csv"):
                return os.path.join(d, f)
    sys.exit("No CSV found under " + root)


def folder_splits(root):
    """timestamp -> split name, from images in train/valid/test folders."""
    out = {}
    for d, _, files in os.walk(root):
        parts = d.split(os.sep)
        split = next((p for p in reversed(parts) if p in ("train", "valid", "test")), None)
        if split is None:
            continue
        for f in files:
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                t = stamp(f)
                if t is not None:
                    out.setdefault(t, set()).add(split)
    return out


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    root = sys.argv[1]
    csv_path = find_csv(root)
    folders = folder_splits(root)

    rows, unparsed, unmatched, ambiguous = [], 0, 0, 0
    with open(csv_path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            t = stamp(r["IMAGE_NAME"])
            if t is None:
                unparsed += 1
                continue
            fs = folders.get(t)
            if fs is None:
                unmatched += 1
                fsplit = None
            elif len(fs) > 1:
                ambiguous += 1
                fsplit = None
            else:
                fsplit = next(iter(fs))
            rows.append({
                "t": t,
                "types": part_types(r["OBJECT_NAME"]),
                "bg": r["BACKGROUND"].strip(),
                "dev": r["DEVICE_NAME"].strip(),
                "csv_split": r["DATA_TYPE"].strip().lower(),
                "folder_split": fsplit,
            })

    print(f"CSV: {csv_path}")
    print(f"CSV rows used: {len(rows)}  | name without timestamp: {unparsed}")
    print(f"Matched to a folder image: {len(rows) - unmatched - ambiguous}"
          f"  | not found in folders: {unmatched}  | ambiguous: {ambiguous}")

    def twin(a, b):
        return (a["types"] == b["types"] and a["bg"] == b["bg"] and a["dev"] == b["dev"]
                and abs((a["t"] - b["t"]).total_seconds()) <= MAX_GAP_S)

    for key, label in (("folder_split", "Folder split (the one we'd train with)"),
                       ("csv_split", "CSV DATA_TYPE split")):
        have = [r for r in rows if r[key]]
        counts = {}
        for r in have:
            counts[r[key]] = counts.get(r[key], 0) + 1
        train = [r for r in have if r[key] == "train"]
        test = [r for r in have if r[key] == "test"]
        leaked = sum(1 for te in test if any(twin(te, tr) for tr in train))
        share = leaked / len(test) if test else float("nan")
        print(f"\n{label}")
        print(f"  images per split: {dict(sorted(counts.items()))}")
        print(f"  Test images with a twin in Train: {leaked} / {len(test)} = {share:.1%}")
        if test:
            print(f"  P-02 (> {PASS_SHARE:.0%}): {'HELD' if share > PASS_SHARE else 'MISSED'}")

    print(f"\nTwin rule: same part types, background and phone, <= {MAX_GAP_S} s apart.")


if __name__ == "__main__":
    main()

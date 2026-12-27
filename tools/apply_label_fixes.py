"""Write the corrected Commons labels of K-45 into data/commons*/train/labels (originals are kept in labels_before_k45).

    python -I tools/apply_label_fixes.py            # show what would change
    python -I tools/apply_label_fixes.py --write

Labels come from experiments/label_fixes_2026-12-24/labels.json: {"commons2/c0003.jpg": [[class, x, y, w, h], ...]}.
Rebuild the training sets afterwards (tools/build_train_set.py).
"""
import json
import os
import shutil
import sys

SRC = "experiments/label_fixes_2026-12-24/labels.json"


def main():
    write, changed, missing = "--write" in sys.argv, 0, []
    for key, boxes in json.load(open(SRC, encoding="utf-8")).items():
        rnd, pic = key.split("/")
        base = f"data/{rnd}/train"
        path = f"{base}/labels/{os.path.splitext(pic)[0]}.txt"
        if not os.path.exists(path):
            missing.append(path)
            continue
        if write:
            if not os.path.exists(f"{base}/labels_before_k45"):
                shutil.copytree(f"{base}/labels", f"{base}/labels_before_k45")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("".join(" ".join(map(str, b)) + "\n" for b in boxes))
        changed += 1
    print(f"{changed} label files {'written' if write else 'would be written'}; {len(missing)} missing", missing[:3])


if __name__ == "__main__":
    main()

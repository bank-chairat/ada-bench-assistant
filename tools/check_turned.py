"""Are the AI Breadboard pictures turned compared to their labels? (K-54)   python -I tools/check_turned.py ~/ada/data OUT.zip"""
import collections
import glob
import os
import sys
import zipfile

import cv2
from PIL import Image

data, out = os.path.expanduser(sys.argv[1]), os.path.expanduser(sys.argv[2])
seen, count, keep = set(), collections.Counter(), []
for lab in sorted(glob.glob(os.path.join(data, "kinds_*", "train", "labels", "*.txt"))):
    stem = os.path.splitext(os.path.basename(lab))[0]
    if "breadboard" not in stem.split("__")[0].lower() or stem.split("__")[-1] in seen:
        continue
    pics = glob.glob(os.path.join(os.path.dirname(os.path.dirname(lab)), "images", glob.escape(stem) + ".*"))
    if not pics:
        continue
    seen.add(stem.split("__")[-1])
    with Image.open(pics[0]) as im:
        stored, turn = im.size, im.getexif().get(274, 1)
    h, w = cv2.imread(pics[0]).shape[:2]
    count[f"stored {stored}, opened {(w, h)}, turn note {turn}"] += 1
    keep.append((pics[0], lab))
for k, n in count.most_common(12):
    print(n, "pictures:", k)
with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
    for i, (p, lab) in enumerate(keep[::max(1, len(keep) // 8)][:8]):
        z.write(p, f"{i}{os.path.splitext(p)[1]}")
        z.write(lab, f"{i}.txt")
        src = os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(p))), "labels", os.path.splitext(os.path.basename(os.path.realpath(p)))[0] + ".txt")
        if os.path.exists(src):
            z.write(src, f"{i}_original.txt")
print("Done. Results are in:", out)

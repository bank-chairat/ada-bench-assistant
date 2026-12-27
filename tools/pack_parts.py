"""Cut the parts we already have labels for out of the older training sets on the Mac, for the small naming model (P-71).

    python -I tools/pack_parts.py ~/ada/data OUT_FOLDER        writes ada_parts_1.zip, ada_parts_2.zip ... (each under 25 MB)

Reads only TRAIN pictures and label text files. Runs nothing from the datasets. Skips pasted, screen, Commons and bench pictures.
"""
import csv
import glob
import io
import os
import random
import sys
import zipfile

import cv2
import numpy as np

KINDS = ["resistor", "potentiometer", "capacitor", "diode", "LED", "transistor", "chip", "inductor", "fuse", "switch", "battery",
         "buzzer", "motor", "board/module", "breadboard", "other"]
SKIP = ("paste", "commons", "screen", "bench", "zarina", "video", "test")
PER_KIND, SIDE, ZIP_BYTES = 220, 320, 24_000_000


def around(img, box, times=2.8):
    """A square picture around the part, `times` as wide as the part, gray where the picture ends."""
    x0, y0, x1, y1 = box
    s = max(x1 - x0, y1 - y0) * times
    f = min(1.0, SIDE / s)
    n = max(32, int(round(s * f)))
    m = np.float32([[f, 0, n / 2 - f * (x0 + x1) / 2], [0, f, n / 2 - f * (y0 + y1) / 2]])
    if f < 0.5:                                    # soften before shrinking a lot
        k = int(1 / f) | 1
        img = cv2.blur(img, (k, k))
    return cv2.warpAffine(img, m, (n, n), flags=cv2.INTER_LINEAR, borderValue=(114, 114, 114)), f


def main():
    data, out = os.path.expanduser(sys.argv[1]), os.path.expanduser(sys.argv[2])
    found, seen = [[] for _ in KINDS], set()
    for d in sorted(glob.glob(os.path.join(data, "kinds_*", "train", "labels"))):
        for lab in sorted(glob.glob(os.path.join(d, "*.txt"))):
            stem = os.path.splitext(os.path.basename(lab))[0]
            source, _, name = stem.partition("__")
            if not name or name in seen or any(w in source.lower() for w in SKIP):
                continue
            pics = [p for e in (".jpg", ".jpeg", ".png", ".JPG") for p in [os.path.join(os.path.dirname(d), "images", stem + e)] if os.path.exists(p)]
            if not pics:
                continue
            seen.add(name)
            for line in open(lab, encoding="utf-8"):
                f = line.split()
                if len(f) == 5 and int(f[0]) < len(KINDS):
                    found[int(f[0])].append((source, pics[0], *map(float, f[1:])))
    if not seen:
        sys.exit(f"No labeled pictures found in {data}/kinds_*/train.")
    rng, rows = random.Random(0), []
    for k, parts in enumerate(found):
        rng.shuffle(parts)
        rows += [(k, *p) for p in parts[:PER_KIND]]
    rows.sort(key=lambda r: r[2])
    os.makedirs(out, exist_ok=True)
    z, listed, size, made, last, img = None, [], 0, [], None, None

    def close():
        s = io.StringIO()
        csv.writer(s).writerows([["file", "kind", "source", "picture", "part_w", "part_h"], *listed])
        z.writestr("list.csv", s.getvalue())
        z.close()

    for i, (k, source, pic, cx, cy, bw, bh) in enumerate(rows):
        if pic != last:
            img, last = cv2.imread(pic), pic
        if img is None:
            continue
        h, w = img.shape[:2]
        box = [(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]
        if min(bw * w, bh * h) < 8:
            continue
        crop, f = around(img, box)
        jpg = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
        if z is None or size + len(jpg) > ZIP_BYTES:
            if z is not None:
                close()
            made.append(os.path.join(out, f"ada_parts_{len(made) + 1}.zip"))
            z, listed, size = zipfile.ZipFile(made[-1], "w", zipfile.ZIP_STORED), [], 0
        z.writestr(f"{i:05d}.jpg", jpg)
        size += len(jpg)
        listed.append([f"{i:05d}.jpg", KINDS[k], source, os.path.basename(pic), round(bw * w * f, 1), round(bh * h * f, 1)])
        if i % 100 == 0:
            print(f"\r{i} of {len(rows)} parts", end="", flush=True)
    close()
    print("\r" + ", ".join(f"{n} {min(len(p), PER_KIND)}" for n, p in zip(KINDS, found)))
    print("Done. Saved:")
    print("\n".join(made))


if __name__ == "__main__":
    main()

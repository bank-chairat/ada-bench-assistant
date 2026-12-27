"""Collect the AI Breadboard pictures, made smaller, with their labels, so the turned labels can be fixed (K-54).

    python -I tools/pack_breadboard.py ~/ada/data OUT_FOLDER       writes ada_breadboard_1.zip ... (each under 25 MB)
"""
import glob
import os
import sys
import zipfile

import cv2

SIDE, ZIP_BYTES = 1280, 24_000_000


def main():
    data, out = os.path.expanduser(sys.argv[1]), os.path.expanduser(sys.argv[2])
    seen, z, size, made = set(), None, 0, []
    os.makedirs(out, exist_ok=True)
    labels = [p for s in ("train", "valid", "val") for p in sorted(glob.glob(os.path.join(data, "kinds_*", s, "labels", "*.txt")))]
    for lab in labels:
        source, _, name = os.path.splitext(os.path.basename(lab))[0].partition("__")
        folder = os.path.dirname(os.path.dirname(lab))
        pics = glob.glob(os.path.join(folder, "images", glob.escape(f"{source}__{name}") + ".*"))
        if source != "ai_breadboard" or name in seen or not pics:
            continue
        seen.add(name)
        img = cv2.imread(pics[0])
        if img is None:
            continue
        f = min(1.0, SIDE / max(img.shape[:2]))
        if f < 1:
            img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()
        if z is None or size + len(jpg) > ZIP_BYTES:
            if z is not None:
                z.close()
            made.append(os.path.join(out, f"ada_breadboard_{len(made) + 1}.zip"))
            z, size = zipfile.ZipFile(made[-1], "w", zipfile.ZIP_STORED), 0
        n = f"{len(seen):03d}_{os.path.basename(folder)}"
        z.writestr(n + ".jpg", jpg)
        z.write(lab, n + ".txt")
        size += len(jpg)
        print(f"\r{len(seen)} pictures", end="", flush=True)
    if z is None:
        sys.exit("No AI Breadboard pictures found.")
    z.close()
    print("\nDone. Saved:")
    print("\n".join(made))


if __name__ == "__main__":
    main()

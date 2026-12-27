"""How long does Ada need to name a marked part on this computer? (P-76)

    python -m tools.time_point runs/p73/point.pt VIDEO_FOLDER

Takes frames from the videos, marks 12 places by itself, and times our own model and qwen. Only times are printed, nothing is saved.
"""
import glob
import os
import platform
import statistics
import sys
import time

import cv2

from ada.identifier import OllamaVision
from ada.pointer import PROMPT, PartNamer, outlined


def frames(folder, n):
    paths = sorted(p for e in ("mp4", "mov", "m4v", "webm", "mkv") for p in glob.glob(os.path.join(folder, "**", "*." + e), recursive=True))
    out = []
    for p in paths:
        v = cv2.VideoCapture(p)
        total = int(v.get(cv2.CAP_PROP_FRAME_COUNT))
        for share in (0.3, 0.6):
            v.set(cv2.CAP_PROP_POS_FRAMES, int(total * share))
            ok, img = v.read()
            if ok:
                out.append(img)
        v.release()
        if len(out) >= n:
            break
    return out


def line(name, xs):
    print(f"{name}: usually {statistics.median(xs):.2f} s, slowest {max(xs):.2f} s ({len(xs)} looks)")


def main():
    t = time.perf_counter()
    namer = PartNamer(sys.argv[1])
    print(f"{platform.machine()}, start of our model: {time.perf_counter() - t:.1f} s")
    pics = frames(os.path.expanduser(sys.argv[2]), 6)
    if not pics:
        sys.exit("No videos found in " + sys.argv[2])
    marks = []
    for i in range(12):
        img = pics[i % len(pics)]
        h, w = img.shape[:2]
        x, y, s = w * (0.2 + 0.05 * i), h * (0.7 - 0.04 * i), w * (0.04 + 0.01 * (i % 4))
        marks.append((img, [x, y, x + s, y + s]))
    namer.name(*marks[0])
    own = []
    for m in marks:
        t = time.perf_counter()
        namer.name(*m)
        own.append(time.perf_counter() - t)
    line("Our model (all Ada needs when it is sure)", own)
    vision, looks = OllamaVision(), []
    try:
        for i, (img, box) in enumerate(marks):
            t = time.perf_counter()
            vision.ask(PROMPT, outlined(img, box))
            looks.append(time.perf_counter() - t)
            print(f"  qwen look {i + 1} of 12: {looks[-1]:.1f} s", flush=True)
    except OSError as e:
        sys.exit(f"qwen did not answer ({e}). Open the Ollama app, then paste the same command again.")
    print(f"qwen, first look (it may have to load): {looks[0]:.2f} s")
    line("qwen, after that", looks[1:])
    print("Done.")


if __name__ == "__main__":
    main()

"""How long the detector takes per frame, plain and with zoom (P-59).

    python -m tools.time_detector runs/p55/p55_final_state.pt data/bench_v1/images [SECOND_960PX_MODEL]
"""
from __future__ import annotations

import os
import statistics
import sys
import time


def main(weights, folder, second=None, n=30):
    import cv2
    from ada.detector import YoloDetector
    from ada.records import Frame
    names = sorted(f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".png")))[:n]
    imgs = [cv2.imread(os.path.join(folder, f)) for f in names]
    ways = [("whole frame", 0.0, None), ("with zoom", 0.45, None)]
    if second:
        ways += [("two models, no zoom", 0.0, second), ("two models with zoom", 0.45, second)]
    for label, zoom, w2 in ways:
        d = YoloDetector(weights, zoom=zoom, second=w2)
        frames = [Frame(i, 0.0, im) for i, im in enumerate(imgs)]
        for f in frames[:3]:
            d.detect(f)                                     # warm up, not counted
        t = []
        for f in frames:
            a = time.perf_counter()
            d.detect(f)
            t.append(1000 * (time.perf_counter() - a))
        t.sort()
        print(f"{label}: median {statistics.median(t):.0f} ms, slowest {t[-1]:.0f} ms, {len(t)} frames, on {d.device}")


if __name__ == "__main__":
    main(*sys.argv[1:4])

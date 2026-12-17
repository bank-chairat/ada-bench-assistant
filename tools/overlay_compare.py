"""Compare the two overlays on the same logged frames (D46, P-23). Redraws every logged frame with
mode "full" (every part fully labelled) and mode "grouped" (D46), so only the display differs.

    python -m tools.overlay_compare data/logs/run_XXXX.jsonl [--sheet 6]

Prints, per mode: mean labels per frame, mean share of the picture covered by label backgrounds, mean
overlapping label pairs per frame. Saves the busiest frames side by side (full | grouped) to
data/track_vis/<log name>/overlay_compare.jpg.
"""
from __future__ import annotations

import argparse
import os
import statistics as st

import cv2
import numpy as np

from ada.overlay import Overlay
from ada.preprocessor import Preprocessor
from tools.tag_births import load, to_tracks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--sheet", type=int, default=6, help="busiest frames to show side by side")
    args = ap.parse_args()
    start, frame_index, tracks = load(args.log)
    cap = cv2.VideoCapture(start["video"])
    pre = Preprocessor()
    ok, first = cap.read()
    h, w = pre._resize(first).shape[:2]
    blank = np.zeros((h, w, 3), np.uint8)
    modes = {m: Overlay(mode=m) for m in ("full", "grouped")}
    stats = {m: [] for m in modes}
    for e in tracks:
        trs = to_tracks(e["parts"])
        for m, ov in modes.items():
            ov.draw(blank, trs)
            stats[m].append(ov.last_stats)
    print(f"{len(tracks)} frames, {w}x{h}")
    for m, rows in stats.items():
        print(f"  {m:8} labels {st.mean(r['labels'] for r in rows):5.2f}   "
              f"covered {100 * st.mean(r['label_share'] for r in rows):5.2f}%   "
              f"overlapping pairs {st.mean(r['label_overlaps'] for r in rows):5.2f}   per frame")

    busiest = sorted(range(len(tracks)), key=lambda i: -len(tracks[i]["parts"]))
    picked, last_t = [], -99.0
    for i in busiest:  # spread out: at least 5 s apart
        if all(abs(tracks[i]["t"] - tracks[j]["t"]) >= 5 for j in picked):
            picked.append(i)
        if len(picked) == args.sheet:
            break
    rows = []
    for i in sorted(picked):
        e = tracks[i]
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index[e["t"]])
        ok, img = cap.read()
        if not ok:
            continue
        img = pre._resize(img)
        trs = to_tracks(e["parts"])
        pair = [modes[m].draw(img, trs) for m in ("full", "grouped")]
        for p, title in zip(pair, ("full", "grouped (D46)")):
            cv2.rectangle(p, (0, 0), (w, 24), (0, 0, 0), -1)
            cv2.putText(p, f"{title}  t={e['t']:.1f}s  {len(trs)} parts", (6, 17),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        rows.append(np.hstack([pair[0], np.full((h, 6, 3), 255, np.uint8), pair[1]]))
    if rows:
        out_dir = os.path.join("data/track_vis", os.path.splitext(os.path.basename(args.log))[0])
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, "overlay_compare.jpg")
        cv2.imwrite(path, np.vstack([np.vstack([r, np.full((6, r.shape[1], 3), 255, np.uint8)]) for r in rows]),
                    [cv2.IMWRITE_JPEG_QUALITY, 80])
        print("wrote", path)


if __name__ == "__main__":
    main()

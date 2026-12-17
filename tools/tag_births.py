"""Show where Ada's tags change: replay a run log onto its video (M4 analysis).

For every tag that appears after the start (a "birth"), saves the frame just before and the birth frame
side by side, with Ada's boxes and tags drawn as she showed them (held parts dimmed). 8 pairs per sheet.

    python -m tools.tag_births data/logs/run_XXXX.jsonl [--kinds breadboard,board/module] [--max 40]

Writes data/track_vis/<log name>/births_01.jpg, ... Reads the video named in the log.
"""
from __future__ import annotations

import argparse
import json
import os

import cv2
import numpy as np

from ada.overlay import Overlay
from ada.preprocessor import Preprocessor
from ada.records import Box, Track

TILE_W = 640


def load(path):
    start, frames, tracks = None, {}, []
    with open(path, encoding="utf-8") as fh:
        for e in map(json.loads, fh):
            ev = e.get("event")
            if ev == "run_start":
                start = e
            elif ev == "frame":
                frames[e["t"]] = e["index"]
            elif ev == "tracks":
                tracks.append(e)
    return start, frames, tracks


def to_tracks(parts):
    return [Track(tag=p["tag"], kind=p["kind"], cls=p.get("cls", p["kind"]), box=Box(*p["box"]),
                  conf=min(1.0, max(0.0, p.get("conf", 1.0))), first_seen=0.0, last_seen=0.0,
                  held=p.get("held", False)) for p in parts]


def births(tracks, kinds=None):
    """[(index in tracks, tag, kind)] for each tag's first frame, skipping tags present in the first frame."""
    seen, out = set(), []
    for i, e in enumerate(tracks):
        for p in e["parts"]:
            if p["tag"] not in seen:
                seen.add(p["tag"])
                if i > 0 and (not kinds or p["kind"] in kinds):
                    out.append((i, p["tag"], p["kind"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--kinds", default="", help="comma list, e.g. breadboard,board/module")
    ap.add_argument("--max", type=int, default=40)
    args = ap.parse_args()
    start, frame_index, tracks = load(args.log)
    cap = cv2.VideoCapture(start["video"])
    pre, overlay = Preprocessor(), Overlay()
    kinds = set(k for k in args.kinds.split(",") if k)
    found = births(tracks, kinds)[: args.max]
    out_dir = os.path.join("data/track_vis", os.path.splitext(os.path.basename(args.log))[0])
    os.makedirs(out_dir, exist_ok=True)

    def tile(i, title):
        e = tracks[i]
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index[e["t"]])
        ok, img = cap.read()
        if not ok:
            return np.zeros((360, TILE_W, 3), np.uint8)
        img = overlay.draw(pre._resize(img), to_tracks(e["parts"]))
        img = cv2.resize(img, (TILE_W, round(img.shape[0] * TILE_W / img.shape[1])))
        cv2.rectangle(img, (0, 0), (TILE_W, 26), (0, 0, 0), -1)
        cv2.putText(img, f"{title}  t={e['t']:.2f}s", (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        return img

    rows = []
    for n, (i, tag, kind) in enumerate(found, 1):
        a, b = tile(i - 1, "before"), tile(i, f"NEW {tag} ({kind})")
        h = max(a.shape[0], b.shape[0])
        pad = lambda x: np.vstack([x, np.zeros((h - x.shape[0], TILE_W, 3), np.uint8)])
        rows.append(np.hstack([pad(a), np.full((h, 6, 3), 255, np.uint8), pad(b)]))
        if len(rows) == 8 or n == len(found):
            w = max(r.shape[1] for r in rows)
            sheet = np.vstack([np.vstack([r, np.full((6, w, 3), 255, np.uint8)]) for r in rows])
            path = os.path.join(out_dir, f"births_{(n - 1) // 8 + 1:02d}.jpg")
            cv2.imwrite(path, sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])
            print("wrote", path)
            rows = []
    print(f"{len(found)} births shown (of {len(births(tracks, kinds))})")


if __name__ == "__main__":
    main()

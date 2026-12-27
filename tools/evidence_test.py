"""Can confidence add up over frames? (P-61)   python -m tools.evidence_test clips.json   (made by tools/shake_test.py)

"cut" is today's way: the tracker only sees boxes from the cutoff up. "mean" follows weak boxes too, and shows a part while its
average confidence over about one second is at least the cutoff; a frame without the part counts as 0.
"""
from __future__ import annotations

import json
import sys

from ada.records import Box, Detection
from ada.tracker import IouTracker
from tools.score_detections import iou


def shown(frames, cut, low=None, tau=1.0):
    tr, mean, last = IouTracker(alpha=0.4), {}, None
    for f in frames:
        t = f["t"]
        dets = [Detection(k, k, Box(x, y, w, h), s) for k, x, y, w, h, s in f["dets"] if s >= (cut if low is None else low)]
        parts = tr.update(dets, t)
        if low is not None:
            a = min(1.0, (t - last) / tau) if last is not None else 1.0
            for p in parts:
                c = 0.0 if p.held else p.conf
                mean[p.tag] = mean[p.tag] + a * (c - mean[p.tag]) if p.tag in mean else c
            parts = [p for p in parts if mean[p.tag] >= cut]
        last = t
        yield f, parts


def score(clips, **kw):
    right = n = truth = tags = 0
    for c in clips:
        seen = set()
        for f, parts in shown(c["frames"], **kw):
            true = [g for g in f["true"]]
            truth += sum(g[0] != "ignore" for g in true)
            used = set()
            for p in parts:
                seen.add(p.tag)
                v, j = max(((iou([p.box.x, p.box.y, p.box.w, p.box.h], g[1:]), j) for j, g in enumerate(true)
                            if j not in used and g[0] in (p.kind, "ignore")), default=(0, -1))
                if v >= 0.5 and true[j][0] == "ignore":
                    continue
                n += 1
                if v >= 0.5:
                    right += 1
                    used.add(j)
        tags += len(seen)
    minutes = sum(c["frames"][-1]["t"] for c in clips) / 60
    return right / max(1, truth), 1 - right / max(1, n), tags / minutes


def main():
    clips = json.load(open(sys.argv[1], encoding="utf-8"))
    print("way         cutoff  parts covered  wrong shown  tags/min")
    pair = len(sys.argv) > 2                    # fused boxes have lower confidences (P-65)
    ways = (("cut", None), ("mean 0.10", 0.1), ("mean 0.15", 0.15)) if pair else (("cut", None), ("mean 0.15", 0.15), ("mean 0.25", 0.25))
    for name, low in ways:
        for cut in (0.15, 0.2) * pair + (0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7):
            if low is None or cut >= low:
                r, w, g = score(clips, cut=cut, low=low)
                print(f"{name:10s} {cut:6.2f} {r:13.1%} {w:12.1%} {g:9.1f}")


if __name__ == "__main__":
    main()

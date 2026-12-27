"""How steady are Ada's tags? Reads a run log (the "tracks" events) and counts (M4, D45):

  jumps      a tag present in two consecutive processed frames whose box overlaps its previous box
             by IoU < 0.3: the tag moved to a different part
  blinks     a tag that disappears and comes back within BLINK_S seconds of video time
  new tags   distinct tags seen in the run
  shown      mean number of parts on screen per processed frame (held ones included)

All per minute of video time covered by the log.

    python -m tools.track_stats data/logs/run_XXXX.jsonl
"""
from __future__ import annotations

import json
import sys

from tools.score_detections import iou

JUMP_IOU = 0.3
BLINK_S = 1.0


def stats(events):
    """events: the "tracks" log events in order. Returns a dict of counts and rates."""
    prev, last_seen, gone_at = {}, {}, {}
    jumps = blinks = 0
    tags = set()
    times = []
    shown = 0
    for e in events:
        t = e["t"]
        times.append(t)
        now = {p["tag"]: p["box"] for p in e["parts"]}
        shown += len(now)
        for tag, box in now.items():
            tags.add(tag)
            if tag in prev and iou(prev[tag], box) < JUMP_IOU:
                jumps += 1
            if tag not in prev and tag in gone_at and t - gone_at[tag] <= BLINK_S:
                blinks += 1
            last_seen[tag] = t
        for tag in prev:
            if tag not in now:
                gone_at[tag] = t
        prev = now
    minutes = (max(times) - min(times)) / 60 if len(times) > 1 else 0.0
    per = (lambda n: n / minutes) if minutes > 0 else (lambda n: None)
    return {"frames": len(times), "minutes": round(minutes, 2), "jumps": jumps, "blinks": blinks,
            "new_tags": len(tags), "jumps_per_min": per(jumps), "blinks_per_min": per(blinks),
            "new_tags_per_min": per(len(tags)), "shown_per_frame": shown / len(times) if times else None}


def read(path):
    with open(path, encoding="utf-8") as fh:
        return [e for e in map(json.loads, fh) if e.get("event") == "tracks"]


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    s = stats(read(sys.argv[1]))
    print(f"{s['frames']} frames, {s['minutes']} min of video")
    for k in ("jumps", "blinks", "new_tags"):
        r = s[f"{k}_per_min"]
        print(f"  {k:9} {s[k]:>6}   {r:8.1f} per min" if r is not None else f"  {k:9} {s[k]:>6}")
    if s["shown_per_frame"] is not None:
        print(f"  shown     {s['shown_per_frame']:6.2f} parts per frame")


if __name__ == "__main__":
    main()

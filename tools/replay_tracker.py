"""Compare trackers on exactly the same detections (P-50).

    python -m tools.replay_tracker detect our_model.pt video.webm out.json --every 2
    python -m tools.replay_tracker stats out.json [more.json ...]

detect  runs our model once on every N-th frame and keeps all boxes from confidence 0.10 up
stats   replays the stored boxes through several tracker settings and prints tools/track_stats.py's numbers
The model file holds numbers only and is loaded with weights_only=True (tools/score_folder.py, D21).
"""
from __future__ import annotations

import json
import sys

from ada.label_mapper import kind_for_model_class
from ada.records import Box, Detection
from ada.tracker import IouTracker
from tools.track_stats import stats

SHOW = 0.4          # Ada's live cut-off (D49)
SETTINGS = {"now": {}, "weak 0.15": {"start_conf": SHOW, "low": 0.15}, "remember 10s": {"remember_s": 10.0},
            "both": {"start_conf": SHOW, "low": 0.15, "remember_s": 10.0}}


def detect(weights, video, out, every=2, imgsz=640):
    import cv2
    from ada.bars import content_box
    from tools.score_folder import load
    model = load(weights)
    names = model.model.names
    cap = cv2.VideoCapture(video)
    fps, i, frames = cap.get(cv2.CAP_PROP_FPS) or 30.0, 0, []
    fps = fps if 5 <= fps <= 120 else 30.0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i % every == 0:
            ok, img = cap.retrieve()
            x0, y0, x1, y1 = content_box(img)
            r = model.predict(img[y0:y1, x0:x1], conf=0.10, imgsz=imgsz, verbose=False)[0]
            frames.append({"t": i / fps, "dets": [
                [kind_for_model_class(names[int(c)]), a + x0, b + y0, p - a, q - b, s]
                for (a, b, p, q), c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())
                if kind_for_model_class(names[int(c)]) is not None]})
        i += 1
    json.dump({"video": video, "fps": fps, "every": every, "frames": frames}, open(out, "w", encoding="utf-8"))
    print(f"{video}: {len(frames)} frames, {frames[-1]['t'] if frames else 0:.0f} s")


def replay(frames, low=SHOW, **kw):
    """Ada's tracker over stored boxes. Returns events shaped like the run log's "tracks" events."""
    tr, events = IouTracker(alpha=0.4, **kw), []
    for f in frames:
        dets = [Detection(k, k, Box(x, y, w, h), s) for k, x, y, w, h, s in f["dets"] if s >= low]
        parts = tr.update(dets, f["t"])
        events.append({"t": f["t"], "parts": [{"tag": p.tag, "kind": p.kind, "held": p.held,
                                              "box": [p.box.x, p.box.y, p.box.w, p.box.h]} for p in parts]})
    return events


def main():
    if len(sys.argv) > 4 and sys.argv[1] == "detect":
        every = int(sys.argv[sys.argv.index("--every") + 1]) if "--every" in sys.argv else 2
        return detect(*sys.argv[2:5], every=every)
    if len(sys.argv) < 3 or sys.argv[1] != "stats":
        sys.exit(__doc__)
    total = {k: [0, 0.0, 0.0, 0] for k in SETTINGS}
    for path in sys.argv[2:]:
        d = json.load(open(path, encoding="utf-8"))
        print(path)
        for name, kw in SETTINGS.items():
            s = stats(replay(d["frames"], **kw))
            if not s["minutes"]:
                continue
            minutes = d["frames"][-1]["t"] / 60
            print(f"  {name:14s} new tags {s['new_tags']:4d} ({s['new_tags'] / minutes:6.1f}/min)  jumps {s['jumps']:3d}  "
                  f"shown {s['shown_per_frame']:.2f}")
            t = total[name]
            t[0] += s["new_tags"]; t[1] += minutes; t[2] += s["shown_per_frame"] * s["frames"]; t[3] += s["frames"]
    print("ALL VIDEOS")
    for name, (n, m, sh, fr) in total.items():
        if m:
            print(f"  {name:14s} new tags {n:4d} ({n / m:6.1f}/min)  shown {sh / fr:.2f}")


if __name__ == "__main__":
    main()

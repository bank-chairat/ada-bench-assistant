"""Simulated handheld clips from labeled pictures: do tags stay on the same true part? (P-50s)

    python -m tools.shake_test our_model.pt labeled_folder out.json

Each picture becomes a 10 s clip at 15 frames per second: slow shake, zoom and rotation, light changes, noise, JPEG, and
one skin coloured blob crossing the picture. True boxes move with the picture. Boxes are detected once and stored in
out.json; every tracker setting of tools/replay_tracker.py then replays the same boxes. A simulation, not real video.
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np

from ada.label_mapper import kind_for_model_class
from tools.replay_tracker import SETTINGS, replay
from tools.score_detections import checked_images, iou, kinds_labels
from tools.score_folder import load

FPS, SECONDS, SIDE = 15, 10, 1280


def wander(rng, n, size, tau=20):
    """A slow random walk that stays near 0 (mean size about `size`)."""
    x = np.convolve(rng.normal(size=n + 3 * tau), np.hanning(2 * tau), "same")[tau:tau + n]
    return size * x / (np.abs(x).mean() + 1e-9)


def clip(img, boxes, rng):
    """Yields (frame, true boxes) for one picture."""
    h, w = img.shape[:2]
    n = FPS * SECONDS
    dx, dy = wander(rng, n, 0.02 * w), wander(rng, n, 0.02 * h)
    rot, zoom, light = wander(rng, n, 1.0), 1.08 + wander(rng, n, 0.03), wander(rng, n, 12)
    t0, y0 = rng.integers(30, 80), rng.uniform(0.3, 0.7) * h
    for i in range(n):
        m = cv2.getRotationMatrix2D((w / 2, h / 2), rot[i], zoom[i])
        m[:, 2] += dx[i], dy[i]
        f = cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
        k = (i - t0) / 45                                  # the blob crosses in 3 s
        if 0 <= k <= 1:
            cv2.ellipse(f, (int(k * 1.4 * w - 0.2 * w), int(y0)), (int(0.09 * w), int(0.2 * h)), 20, 0, 360, (120, 160, 215), -1)
        noise = np.empty((h, w, 3), np.int8)
        cv2.randn(noise, 0, 6)
        f = cv2.add(cv2.convertScaleAbs(f, alpha=1.0, beta=0) if light[i] == 0 else np.clip(
            f.astype(np.int16) + int(light[i]) + noise, 0, 255).astype(np.uint8), 0)
        f = cv2.imdecode(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 60])[1], 1)
        true = []
        for kind, x, y, bw, bh in boxes:
            c = m @ np.array([[x, x + bw, x + bw, x], [y, y, y + bh, y + bh], [1, 1, 1, 1]], float)
            true.append([kind, *c.min(1).tolist(), *(c.max(1) - c.min(1)).tolist()])
        yield f, true


def build(weights, folder, out):
    model = load(weights)
    names = [model.model.names[i] for i in range(len(model.model.names))]
    clips = []
    for p in checked_images(folder):
        img = cv2.imread(p)
        f = min(1.0, SIDE / max(img.shape[:2]))
        img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
        boxes = [[g["kind"], *g["box"]] for g in kinds_labels(p, names, w, h)]
        rng = np.random.default_rng(len(clips))
        cv2.setRNGSeed(len(clips))
        frames = []
        for i, (fr, true) in enumerate(clip(img, boxes, rng)):
            r = model.predict(fr, conf=0.10, verbose=False)[0]
            frames.append({"t": i / FPS, "true": true, "dets": [
                [kind_for_model_class(names[int(c)]), a, b, q - a, s - b, v]
                for (a, b, q, s), c, v in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())
                if kind_for_model_class(names[int(c)]) is not None]})
        clips.append({"picture": os.path.basename(p), "frames": frames})
        print(f"{len(clips):3d} {os.path.basename(p)}", flush=True)
    json.dump(clips, open(out, "w", encoding="utf-8"))


def score(clips, **kw):
    tags = true_seen = tags_on_true = wrong = shown = frames = right = truth = 0
    for c in clips:
        ev = replay(c["frames"], **kw)
        tags += len({p["tag"] for e in ev for p in e["parts"]})
        on = {}
        for e, f in zip(ev, c["frames"]):
            frames += 1
            truth += sum(g[0] != "ignore" for g in f["true"])
            for p in e["parts"]:
                hit = max(((iou(p["box"], g[1:]), j) for j, g in enumerate(f["true"]) if g[0] in (p["kind"], "ignore")),
                          default=(0, 0))
                if hit[0] >= 0.3 and f["true"][hit[1]][0] == "ignore":
                    continue
                shown += 1
                if hit[0] >= 0.3:
                    right += 1
                    on.setdefault(hit[1], set()).add(p["tag"])
                else:
                    wrong += 1
        true_seen += len(on)
        tags_on_true += sum(len(v) for v in on.values())
    minutes = frames / FPS / 60
    return {"new_tags_per_min": tags / minutes, "tags_per_true_part": tags_on_true / max(1, true_seen),
            "wrong_share": wrong / max(1, shown), "parts_covered": right / max(1, truth), "true_parts_seen": true_seen}


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    if not os.path.exists(sys.argv[3]):
        build(*sys.argv[1:4])
    clips = json.load(open(sys.argv[3], encoding="utf-8"))
    print(f"{'setting':14s} {'new tags/min':>12s} {'tags/true part':>14s} {'wrong shown':>11s} {'time covered':>12s} {'parts seen':>10s}")
    for name, kw in SETTINGS.items():
        s = score(clips, **kw)
        print(f"{name:14s} {s['new_tags_per_min']:12.1f} {s['tags_per_true_part']:14.2f} {s['wrong_share']:11.1%} "
              f"{s['parts_covered']:12.1%} {s['true_parts_seen']:10d}")


if __name__ == "__main__":
    main()

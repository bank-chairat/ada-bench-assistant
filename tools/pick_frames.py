"""Frame picker: chooses which frames of a test video get labeled (D32).

For each video row in experiments/part2_test_set/videos.csv with use = "test":
  15 random times inside the bench stretch(es) (pick = "random_in"); several stretches can be
     given in the "bench" column, e.g. "21-58;61-120"
   3 random times outside the stretch         (pick = "random_out", answer should be "no parts")
   the held_times you listed                  (pick = "held")
Random times are at least MIN_GAP_S apart, avoid the skip segments (title cards, edits),
and come from a seed that is saved, so the choice can be repeated exactly.

    python -m tools.pick_frames experiments/part2_test_set/videos.csv mit_sp3

Writes:
  data/answer_keys/<id>.json        the frame list (labels get added by the labeling tool)
  data/frames/<id>/<time>.png       one picture per chosen frame
It refuses to overwrite an existing answer key, so labels can't be lost by accident.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random

import cv2

N_IN, N_OUT, MIN_GAP_S = 15, 3, 2.0


def parse_ranges(text: str) -> list[tuple[float, float]]:
    """'0-16;200-213' -> [(0, 16), (200, 213)]"""
    out = []
    for part in filter(None, (p.strip() for p in (text or "").split(";"))):
        a, b = part.split("-")
        out.append((float(a), float(b)))
    return out


def parse_times(text: str) -> list[float]:
    return [float(x) for x in (text or "").replace(",", ";").split(";") if x.strip()]


def pick_times(rng: random.Random, n: int, allowed: list[tuple[float, float]],
               taken: list[float], min_gap: float = MIN_GAP_S, tries: int = 10000) -> list[float]:
    """n random times inside the allowed ranges, at least min_gap from each other and from taken."""
    total = sum(b - a for a, b in allowed)
    if total <= 0:
        return []
    chosen: list[float] = []
    for _ in range(tries):
        if len(chosen) == n:
            break
        x = rng.uniform(0, total)
        for a, b in allowed:
            if x <= b - a:
                t = round(a + x, 2)
                break
            x -= b - a
        if all(abs(t - u) >= min_gap for u in chosen + taken):
            chosen.append(t)
    return sorted(chosen)


def subtract(ranges: list[tuple[float, float]], cut: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Ranges with the cut ranges removed."""
    out = list(ranges)
    for c0, c1 in cut:
        nxt = []
        for a, b in out:
            if c1 <= a or c0 >= b:
                nxt.append((a, b))
                continue
            if a < c0:
                nxt.append((a, c0))
            if c1 < b:
                nxt.append((c1, b))
        out = nxt
    return [(a, b) for a, b in out if b - a > 0.1]


def bench_ranges(row: dict) -> list[tuple[float, float]]:
    """The stretches where the bench is on screen: the "bench" column ("21-58;61-120") if filled,
    otherwise bench_start to bench_end."""
    if (row.get("bench") or "").strip():
        return parse_ranges(row["bench"])
    return [(float(row["bench_start"]), float(row["bench_end"]))]


def plan(row: dict, seed: int) -> list[dict]:
    duration = float(row["duration_s"])
    bench = bench_ranges(row)
    skip = parse_ranges(row.get("skip", ""))
    held = parse_times(row.get("held_times", ""))
    rng = random.Random(seed)

    inside = subtract(bench, skip)
    outside = subtract(subtract([(0.0, max(duration - 0.5, 0.0))], bench), skip)
    t_in = pick_times(rng, N_IN, inside, taken=held)
    t_out = pick_times(rng, N_OUT, outside, taken=held + t_in)

    frames = ([{"t": t, "pick": "random_in"} for t in t_in] +
              [{"t": t, "pick": "random_out"} for t in t_out] +
              [{"t": t, "pick": "held"} for t in held])
    return sorted(frames, key=lambda f: f["t"])


def save_frames(video_path: str, frames: list[dict], out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Can't open video: {video_path}")
    for f in frames:
        cap.set(cv2.CAP_PROP_POS_MSEC, f["t"] * 1000)
        ok, img = cap.read()
        if not ok:
            f["missing"] = True
            continue
        f["image"] = os.path.join(out_dir, f"{f['t']:08.2f}.png")
        cv2.imwrite(f["image"], img)
        f["width"], f["height"] = int(img.shape[1]), int(img.shape[0])
    cap.release()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("videos_csv")
    ap.add_argument("video_id")
    ap.add_argument("--seed", type=int, default=None, help="default: a new random seed")
    ap.add_argument("--keys", default="data/answer_keys")
    ap.add_argument("--frames", default="data/frames")
    args = ap.parse_args()

    with open(args.videos_csv, newline="", encoding="utf-8") as fh:
        rows = {r["id"]: r for r in csv.DictReader(fh)}
    if args.video_id not in rows:
        raise SystemExit(f"No row with id {args.video_id} in {args.videos_csv}")
    row = rows[args.video_id]
    key_path = os.path.join(args.keys, f"{args.video_id}.json")
    if os.path.exists(key_path):
        raise SystemExit(f"{key_path} already exists; not overwriting (labels could be lost).")

    seed = args.seed if args.seed is not None else random.SystemRandom().randrange(1, 10**9)
    frames = plan(row, seed)
    save_frames(row["file"], frames, os.path.join(args.frames, args.video_id))
    for f in frames:
        f["parts"] = None  # None = not labeled yet; [] = labeled, no parts

    os.makedirs(args.keys, exist_ok=True)
    with open(key_path, "w", encoding="utf-8") as fh:
        json.dump({"video": args.video_id, "file": row["file"], "seed": seed,
                   "bench": bench_ranges(row),
                   "frames": frames}, fh, indent=1)
    counts = {k: sum(f["pick"] == k for f in frames) for k in ("random_in", "random_out", "held")}
    print(f"{args.video_id}: seed {seed}, {counts}, frames in {args.frames}/{args.video_id}/")
    if counts["random_in"] < N_IN or counts["random_out"] < N_OUT:
        print(f"Warning: fewer random frames than planned ({N_IN} in, {N_OUT} out); the stretch is"
              f" too short for frames {MIN_GAP_S} s apart. Note it in videos.csv.")
    missing = sum(f.get("missing", False) for f in frames)
    if missing:
        print(f"Warning: {missing} frame(s) could not be read from the video.")
    print(f"Answer key started: {key_path}")


if __name__ == "__main__":
    main()

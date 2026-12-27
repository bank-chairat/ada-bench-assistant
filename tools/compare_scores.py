"""Put two scorer runs side by side, per video and per kind (P-24).

    python -m tools.compare_scores experiments/part3_detector/scores_kinds_mix.json experiments/part3_detector/scores_kinds_screens.json
"""
from __future__ import annotations

import argparse
import json


def rate(t, key):
    if key == "invented":
        return t.get("invented", 0) / t["frames"] if t.get("frames") else 0.0
    return 100.0 * t.get(key, 0) / t["parts"] if t.get("parts") else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    args = ap.parse_args()
    a, b = (json.load(open(p, encoding="utf-8")) for p in (args.a, args.b))
    print(f"{'':22s} {'named right %':>17s}   {'invented/frame':>17s}")
    rows = [("All 9 videos", a["videos_all"], b["videos_all"])]
    rows += [(v, a["sources"].get(v, {}), b["sources"][v]) for v in sorted(b["sources"])]
    for name, x, y in rows:
        print(f"{name:22s} {rate(x, 'named_right'):6.1f} -> {rate(y, 'named_right'):5.1f}   "
              f"{rate(x, 'invented'):6.2f} -> {rate(y, 'invented'):5.2f}")
    print("\ninvented boxes per kind, all videos (a -> b):")
    ka, kb = a["videos_all"].get("per_kind", {}), b["videos_all"].get("per_kind", {})
    for k in sorted(set(ka) | set(kb), key=lambda k: -ka.get(k, {}).get("invented", 0)):
        ia, ib = ka.get(k, {}).get("invented", 0), kb.get(k, {}).get("invented", 0)
        if ia or ib:
            print(f"  {k:14s} {ia:4d} -> {ib:4d}")


if __name__ == "__main__":
    main()

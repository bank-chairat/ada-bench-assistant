"""Learning curve on video: score every saved checkpoint of a run (D54).

    python -I tools/score_checkpoints.py runs/pilot_all
    python -m tools.score_checkpoints runs/commons3_s --bench-test data/bench_v1

Scores runs/<name>/weights/epoch*.pt and best.pt with the usual scorer and prints one line each.
Without --bench-test: our 9 videos with --crop-bars (as P-32, P-33 and P-36): named right, invented per frame, precision.
With --bench-test (milestones only): the locked bench test, without --crop-bars (as K-30 and P-37), one column per
clip, plus the old 9 videos and ElectroCom61. The numbers are read from the saved scores_<run>_bench_<checkpoint>.json.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys

OUT = "experiments/part3_detector"


def checkpoints(run):
    cks = sorted(glob.glob(os.path.join(run, "weights", "epoch*.pt")),
                 key=lambda p: int(re.findall(r"\d+", os.path.basename(p))[0]))
    best = os.path.join(run, "weights", "best.pt")
    return cks + ([best] if os.path.exists(best) else [])


def pct(t, top="named_right", bottom="parts"):
    return f"{100 * t.get(top, 0) / t[bottom]:.1f}%" if t.get(bottom) else "n/a"


def bench_row(d):
    """One table row from a saved score file: bench test, its clips, old 9 videos, ElectroCom61."""
    b = d["bench_test"]
    clips = {k.split("_")[0]: pct(v) for k, v in sorted(d["bench_test_clips"].items())}
    return {"bench": pct(b), "found": pct(b, "found"), "inv/fr": f"{b['invented'] / b['frames']:.2f}",
            "precis": pct(b, "named_right", "ada_boxes"), **clips,
            "old9": pct(d["videos_all"]), "EC61": pct(d["electrocom61_test"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--bench-test", default="", help="locked bench test folder; milestones only")
    args = ap.parse_args()
    run = args.run.rstrip("/")
    cks = checkpoints(run)
    if not cks:
        sys.exit(f"no epoch*.pt or best.pt in {run}/weights")
    name = os.path.basename(run)
    if not args.bench_test:
        print(f"{'checkpoint':16s} {'named right':>11s} {'invented/frame':>15s} {'precision':>10s}")
    head = False
    for ck in cks:
        stem = os.path.splitext(os.path.basename(ck))[0]
        tag = f"bench_{stem}" if args.bench_test else f"ck_{name}_{stem}"
        extra = ["--bench-test", args.bench_test] if args.bench_test else ["--crop-bars"]
        r = subprocess.run([sys.executable, "-m", "tools.score_detections", ck, "--draw", "0", "--tag", tag, *extra],
                           capture_output=True, text=True)
        if r.returncode:
            sys.exit(f"scoring {ck} failed:\n{r.stderr[-2000:]}")
        if args.bench_test:
            with open(os.path.join(OUT, f"scores_{name}_{tag}.json"), encoding="utf-8") as fh:
                row = bench_row(json.load(fh))
            if not head:
                print(f"{'checkpoint':10s} " + " ".join(f"{k:>6s}" for k in row), flush=True)
                head = True
            print(f"{stem:10s} " + " ".join(f"{v:>6s}" for v in row.values()), flush=True)
            continue
        line = next((l for l in r.stdout.splitlines() if l.startswith("All 9 videos")), "")
        m = re.search(r"named right\s+([\d.]+)%.*invented/frame ([\d.]+)\s+precision\s+([\d.]+|n/a)", line)
        nr, inv, pr = m.groups() if m else ("?", "?", "?")
        print(f"{os.path.basename(ck):16s} {nr:>10s}% {inv:>15s} {pr:>9s}%", flush=True)


if __name__ == "__main__":
    main()

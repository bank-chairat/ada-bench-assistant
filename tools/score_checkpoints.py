"""Learning curve on video: score every saved checkpoint of a run on our 9 videos (D54).

    python -I tools/score_checkpoints.py runs/pilot_all

Scores runs/<name>/weights/epoch*.pt and best.pt with the usual scorer (--crop-bars) and prints one line each:
epoch, named right, invented per frame, precision. Flat after 20 to 30 epochs = stop the run.
"""
from __future__ import annotations

import glob
import os
import re
import subprocess
import sys


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    run = sys.argv[1].rstrip("/")
    cks = sorted(glob.glob(os.path.join(run, "weights", "epoch*.pt")),
                 key=lambda p: int(re.findall(r"\d+", os.path.basename(p))[0]))
    if os.path.exists(os.path.join(run, "weights", "best.pt")):
        cks.append(os.path.join(run, "weights", "best.pt"))
    print(f"{'checkpoint':16s} {'named right':>11s} {'invented/frame':>15s} {'precision':>10s}")
    for ck in cks:
        tag = "ck_" + os.path.basename(run) + "_" + os.path.splitext(os.path.basename(ck))[0]
        out = subprocess.run([sys.executable, "-m", "tools.score_detections", ck, "--crop-bars", "--draw", "0",
                              "--tag", tag], capture_output=True, text=True).stdout
        line = next((l for l in out.splitlines() if l.startswith("All 9 videos")), "")
        m = re.search(r"named right\s+([\d.]+)%.*invented/frame ([\d.]+)\s+precision\s+([\d.]+|n/a)", line)
        nr, inv, pr = m.groups() if m else ("?", "?", "?")
        print(f"{os.path.basename(ck):16s} {nr:>10s}% {inv:>15s} {pr:>9s}%")


if __name__ == "__main__":
    main()

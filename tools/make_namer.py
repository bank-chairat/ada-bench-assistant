"""Train the small naming model on saved DINOv2 looks and pack it with the DINOv2 numbers into one file (P-73). About 1 minute.

    python -m tools.make_namer LOOKS.npz runs/dino/dinov2_small_half.npz runs/p73/point.pt       (LOOKS.npz from experiments/p71_namer/dinofeat.py)
"""
import os
import sys

import numpy as np
import torch

from tools.part_namer import N, fit
from tools.score_pick import KINDS


def main():
    looks, numbers, out = sys.argv[1:4]
    d = np.load(looks)
    x, own = np.concatenate([d["t"], d["w"]], 1).astype(np.float32), d["src"] == "own"
    times = np.concatenate([np.flatnonzero(own)] * 3 + [np.flatnonzero(~own)])        # our own bench pictures count 3 times
    m = fit(x[times], d["y"][times], seeds=5)
    z = np.load(numbers, allow_pickle=False)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save({"kinds": KINDS[:N], "dino": {k: torch.from_numpy(z[k]) for k in z.files}, "mean": torch.from_numpy(m["mean"]),
                "std": torch.from_numpy(m["std"]), "nets": [n.state_dict() for n in m["nets"]]}, out)
    print(out, len(x), "cut-outs", round(os.path.getsize(out) / 1e6), "MB")


if __name__ == "__main__":
    main()

"""Blend our own models: (1 - a) x old + a x mean of the new ones (P-48, after Wortsman et al., arXiv 2109.01903).

    python -m tools.blend work/base.pt out.pt 0.5 runs/ft640/state_e07.pt runs/ft640/state_e08.pt

Files hold numbers only ({"state", "names"}) and are loaded with weights_only=True (D21). No training.
"""
from __future__ import annotations

import sys


def blend(old, new, a):
    """old: a state_dict; new: a list of state_dicts; a: share of the new ones' mean."""
    out = {}
    for k, v in old.items():
        if v.is_floating_point():
            mean = sum(n[k].float() for n in new) / len(new)
            out[k] = (1 - a) * v.float() + a * mean
        else:
            out[k] = v
    return out


def main():
    import torch
    if len(sys.argv) < 5:
        sys.exit(__doc__)
    old = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
    new = [torch.load(p, map_location="cpu", weights_only=True) for p in sys.argv[4:]]
    if any(n["names"] != old["names"] for n in new):
        sys.exit("the models do not have the same classes")
    state = blend(old["state"], [n["state"] for n in new], float(sys.argv[3]))
    torch.save({"state": {k: v.half() if v.is_floating_point() else v for k, v in state.items()},
                "names": old["names"]}, sys.argv[2])


if __name__ == "__main__":
    main()

"""Check and convert an official pretrained YOLO .pt without running code from it (D42).

    python -m tools.safe_weights ~/Downloads/untrusted/weights/yolo11n.pt runs/pretrained/yolo11n_state.pt

Step 1  list every import the pickle asks for, by reading its opcodes as data (pickletools);
        stop if any import is outside the allowlist below.
Step 2  load it with torch.load(weights_only=True), allowing only those classes, all from the
        torch and ultralytics packages we installed with pip (D21). weights_only=True refuses
        anything else, so the file cannot run its own code.
Step 3  keep only the numbers (the model's state_dict) and save them as our own file.
Prints the file's SHA-256 so it can be compared with the one in PROGRESS.md.
"""
from __future__ import annotations

import hashlib
import pickletools
import sys
import zipfile

ALLOWED_PREFIXES = ("torch.nn.modules.", "ultralytics.nn.modules.", "ultralytics.nn.tasks.DetectionModel",
                    "ultralytics.nn.tasks.YOLOESegModel")  # YOLOE added by D56
ALLOWED_EXACT = {"__builtin__.set", "builtins.set", "collections.OrderedDict", "torch.FloatStorage",
                 "torch.HalfStorage", "torch.LongStorage", "torch.Size", "torch._utils._rebuild_parameter",
                 "torch._utils._rebuild_tensor_v2"}


def pickle_imports(path: str) -> set[str]:
    z = zipfile.ZipFile(path)
    name = next(n for n in z.namelist() if n.endswith("data.pkl"))
    ops = list(pickletools.genops(z.read(name)))
    found = set()
    for i, (op, arg, _) in enumerate(ops):
        if op.name == "GLOBAL":
            found.add(arg.replace(" ", "."))
        elif op.name == "STACK_GLOBAL":
            strs = [a for o, a, _ in ops[max(0, i - 4):i] if "UNICODE" in o.name]
            found.add(".".join(strs[-2:]))
    return found


def check(path: str) -> list[str]:
    return sorted(g for g in pickle_imports(path)
                  if g not in ALLOWED_EXACT and not g.startswith(ALLOWED_PREFIXES))


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, dst = sys.argv[1], sys.argv[2]
    print("sha256", hashlib.sha256(open(src, "rb").read()).hexdigest())
    bad = check(src)
    if bad:
        sys.exit(f"Refused: imports outside the allowlist: {bad}")
    print(f"Step 1 ok: {len(pickle_imports(src))} imports, all on the allowlist")

    import importlib
    import torch
    classes = []
    for g in pickle_imports(src):
        if g.startswith(("torch.nn.modules.", "ultralytics.")):
            mod, _, cls = g.rpartition(".")
            classes.append(getattr(importlib.import_module(mod), cls))
    torch.serialization.add_safe_globals(classes + [set])
    ckpt = torch.load(src, map_location="cpu", weights_only=True)
    model = ckpt.get("ema") or ckpt["model"]
    state = {k: v.float() for k, v in model.state_dict().items()}
    print(f"Step 2 ok: loaded with weights_only=True; {len(state)} tensors, "
          f"{sum(v.numel() for v in state.values()):,} numbers")
    import os
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    torch.save(state, dst)
    torch.load(dst, map_location="cpu", weights_only=True)
    print(f"Step 3 ok: numbers only, saved to {dst} (reloads with plain weights_only=True)")


if __name__ == "__main__":
    main()

"""Download Meta's DINOv2-small (Apache 2.0), check it, and save it at half precision (P-73).

    python -I tools/get_dino.py OUT_FOLDER

Safetensors is a plain list of numbers: nothing in the file can run. It is read here with our own few lines and no outside code.
"""
import hashlib
import json
import os
import subprocess
import sys

import numpy as np

URL = "https://huggingface.co/facebook/dinov2-small/resolve/main/model.safetensors"
SHA256 = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"      # from the official file page


def read_safetensors(path):
    with open(path, "rb") as fh:
        n = int.from_bytes(fh.read(8), "little")
        if n > 10_000_000:
            raise ValueError("this is not a safetensors file")
        head = json.loads(fh.read(n))
        body = fh.read()
    out = {}
    for name, t in head.items():
        if name == "__metadata__":
            continue
        if t["dtype"] != "F32":
            raise ValueError(f"unexpected number type {t['dtype']} in {name}")
        a, b = t["data_offsets"]
        out[name] = np.frombuffer(body[a:b], "<f4").reshape(t["shape"])
    return out


def main():
    out = os.path.expanduser(sys.argv[1])
    os.makedirs(out, exist_ok=True)
    raw, small = os.path.join(out, "model.safetensors"), os.path.join(out, "dinov2_small_half.npz")
    if not os.path.exists(raw):
        subprocess.run(["curl", "-L", "--fail", "--progress-bar", "-o", raw + ".part", URL], check=True)
        os.replace(raw + ".part", raw)
    with open(raw, "rb") as fh:
        got = hashlib.sha256(fh.read()).hexdigest()
    if got != SHA256:
        sys.exit(f"The file is not the official one, so it was not used.\nexpected {SHA256}\ngot      {got}")
    t = read_safetensors(raw)
    np.savez(small, **{k: v.astype(np.float16) for k, v in t.items()})
    print(f"The file is the official one. {len(t)} lists, {sum(v.size for v in t.values()):,} numbers.")
    print("Done. Saved:", small, f"({os.path.getsize(small) / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()

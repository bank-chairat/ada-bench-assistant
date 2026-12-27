"""Pack built training sets plus our code into a zip for a cloud GPU (Kaggle, D54).

    python -I tools/pack_for_cloud.py ~/Downloads/ada_cloud.zip data/kinds_bench2 data/kinds_paste

Includes: <set>/{train,valid}/ (real files, not symlinks), a data.yaml whose path is __ROOT__ (the notebook
fills it in), our code (ada/, experiments/, catalog/, tools/, requirements.txt) and runs/pretrained/*_state.pt.
Never includes: test splits, test videos, answer keys or score frames (those stay on the Mac).
"""
from __future__ import annotations

import os
import sys
import zipfile

CODE = ["ada", "experiments", "catalog", "tools", "requirements.txt"]
SKIP_DIRS = {"__pycache__", ".git", ".venv"}


def add_tree(z, src, arc):
    if os.path.isfile(src):
        z.write(src, arc)
        return 1
    n = 0
    for root, dirs, files in os.walk(src, followlinks=True):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for f in files:
            full = os.path.join(root, f)
            z.write(os.path.realpath(full), os.path.join(arc, os.path.relpath(full, src)))
            n += 1
    return n


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    out, sets = os.path.expanduser(sys.argv[1]), [d.rstrip("/") for d in sys.argv[2:]]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
        for set_dir in sets:
            name = os.path.basename(set_dir)
            yaml = open(os.path.join(set_dir, "data.yaml"), encoding="utf-8").read().splitlines()
            yaml = ["path: __ROOT__" if l.startswith("path:") else l for l in yaml if not l.startswith("test:")]
            counts = {s: add_tree(z, os.path.join(set_dir, s), f"ada/data/{name}/{s}") for s in ("train", "valid")}
            z.writestr(f"ada/data/{name}/data.yaml", "\n".join(yaml) + "\n")
            print(f"{name}: train {counts['train']} files, valid {counts['valid']} files")
        code = sum(add_tree(z, c, f"ada/{c}") for c in CODE if os.path.exists(c))
        pre = 0
        for f in sorted(os.listdir("runs/pretrained")) if os.path.isdir("runs/pretrained") else []:
            if f.endswith("_state.pt"):
                z.write(os.path.join("runs/pretrained", f), f"ada/runs/pretrained/{f}")
                pre += 1
    print(f"{out}: code {code} files, {pre} pretrained state_dicts, {os.path.getsize(out) / 1e6:.0f} MB")


if __name__ == "__main__":
    main()

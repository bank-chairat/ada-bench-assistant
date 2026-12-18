"""Build a zero-shot YOLOE model that names our kinds, with no training on our data (P-35, D56).

    python -m tools.safe_weights ~/Downloads/untrusted/weights/yoloe-26s-seg.pt runs/pretrained/yoloe26s_state.pt
    python -m tools.yoloe_zero runs/pretrained/yoloe26s_state.pt runs/yoloe26s_zero/weights/yoloe26s_zero.pt

Steps
  1  build a fresh YOLOE-26s from Ultralytics' own yaml and copy in our converted numbers (D42 route);
     stop if any tensor is missing or left over.
  2  turn each kind's prompt text (PROMPTS below, fixed in P-35 before the run) into a text embedding.
     The first time, Ultralytics installs its CLIP package and downloads the text encoder (D56); it is
     saved in ~/Downloads/untrusted/weights, not in the repo.
  3  set the model's classes to our kind names with those embeddings and save it as our own file under runs/,
     so tools/score_detections.py scores it like any other model.
`other` and `hidden` get no prompt: they are not things a word can name.
"""
from __future__ import annotations

import os
import sys

PROMPTS = {
    "resistor": "resistor",
    "potentiometer": "potentiometer",
    "capacitor": "capacitor",
    "diode": "diode",
    "LED": "LED",
    "transistor": "transistor",
    "chip": "integrated circuit chip",
    "inductor": "inductor",
    "fuse": "fuse",
    "switch": "push button switch",
    "battery": "battery",
    "buzzer": "buzzer",
    "motor": "electric motor",
    "board/module": "circuit board",
    "breadboard": "breadboard",
}
ENCODER_DIR = os.path.expanduser("~/Downloads/untrusted/weights")


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    state_path, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
    if not out.startswith(os.path.abspath("runs") + os.sep):
        sys.exit("save under runs/ (D21: only our own weights there)")
    import torch
    os.environ.setdefault("YOLO_AUTOINSTALL", "true")  # D56: allows the one-time CLIP install for text prompts
    from ultralytics import YOLOE

    model = YOLOE("yoloe-26s-seg.yaml")
    state = torch.load(state_path, map_location="cpu", weights_only=True)
    r = model.model.load_state_dict(state, strict=False)
    if r.missing_keys or r.unexpected_keys:
        sys.exit(f"numbers do not fit: {len(r.missing_keys)} missing, {len(r.unexpected_keys)} left over; "
                 f"first missing {r.missing_keys[:3]}, first left over {r.unexpected_keys[:3]}")
    print(f"Step 1 ok: {len(state)} tensors copied into a fresh YOLOE-26s")

    names, prompts = list(PROMPTS), list(PROMPTS.values())
    os.makedirs(ENCODER_DIR, exist_ok=True)
    here = os.getcwd()
    os.chdir(ENCODER_DIR)
    try:
        pe = model.get_text_pe(prompts)
    finally:
        os.chdir(here)
    print(f"Step 2 ok: {len(prompts)} prompt embeddings, shape {tuple(pe.shape)}")

    model.set_classes(names, pe)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    model.save(out)
    print(f"Step 3 ok: classes {names}; saved {out}")


if __name__ == "__main__":
    main()

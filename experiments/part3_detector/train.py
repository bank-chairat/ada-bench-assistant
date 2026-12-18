"""M3 task 4: train YOLO from scratch on our group split of ElectroCom61 (D31, D41).

From scratch = built from the model config (yolo11n.yaml); no pretrained weights are downloaded
or loaded (D21, D41). amp=False also skips Ultralytics' AMP check, which would download weights.
--init: start from pretrained numbers made by tools/safe_weights.py (D42): a state_dict of plain
tensors, loaded with weights_only=True. The model is still built from the .yaml.

Run from the repo folder:
  python -m experiments.part3_detector.train --epochs 1 --fraction 0.1 --name smoke   (timing check)

Memory (8 GB Mac): batch 8 (as scratch_n) and workers 0; close VS Code and spare browser tabs first.
  python -m experiments.part3_detector.train --epochs 150 --name scratch_n           (real run)
  python -m experiments.part3_detector.train --epochs 150 --name pre_n --init runs/pretrained/yolo11n_state.pt
  python -m experiments.part3_detector.train --epochs 150 --name kinds_mix --init runs/pretrained/yolo11n_state.pt --data data/kinds_set/data.yaml

YOLOE (D56, P-36): --model yoloe-26s.yaml --init runs/pretrained/yoloe26s_state.pt builds the box-only YOLOE
  from Ultralytics' yaml, copies in the converted seg numbers (the seg-only parts are left over and dropped) and
  fine-tunes every layer with Ultralytics' YOLOEPETrainer. The class names become text embeddings first, so the
  CLIP package and text encoder are installed once (D56). One GPU only (--device 0).
  python -m experiments.part3_detector.train --model yoloe-26s.yaml --init runs/pretrained/yoloe26s_state.pt --data data/kinds_commons/data.yaml --epochs 1 --fraction 0.02 --device cpu --name yoloe_smoke

Cloud (Kaggle, D54): --device 0 --batch 16 --workers 2 --patience 20 --save-period 5.
  Cut-off run: --resume runs/<name>/weights/last.pt

Needs data/split/{train,valid,test}.txt from make_split.py. Results go to runs/<name>/
(weights, results.csv with per-epoch losses and mAP, plots). Our own weights only (D21).
"""
from __future__ import annotations

import argparse
import json
import os

from ada.label_mapper import LabelMapper

SPLIT = "data/split"


def write_data_yaml(path: str) -> str:
    names = LabelMapper().classes
    root = os.path.abspath(SPLIT)
    lines = [f"train: {root}/train.txt", f"val: {root}/valid.txt", f"test: {root}/test.txt",
             f"nc: {len(names)}", "names:"] + [f"  {i}: {json.dumps(n)}" for i, n in enumerate(names)]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11n.yaml", help="a config (.yaml), never a .pt")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=0, help="extra loader processes; each copies memory")
    ap.add_argument("--fraction", type=float, default=1.0, help="share of train images (smoke runs)")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--name", default="scratch_n")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default="", help="our converted state_dict (tools/safe_weights.py), D42")
    ap.add_argument("--patience", type=int, default=100, help="stop after this many epochs without improvement")
    ap.add_argument("--save-period", type=int, default=-1, help="also save weights every N epochs (score them on video)")
    ap.add_argument("--resume", default="", help="our own runs/<name>/weights/last.pt from a cut-off run")
    ap.add_argument("--data", default="", help="a data.yaml from tools/build_train_set.py (D44); default: ElectroCom61 61 classes")
    args = ap.parse_args()
    if args.resume:
        # Our own checkpoint (D21 allows our own weights). Ultralytics restores model, optimizer and epoch.
        if not os.path.abspath(args.resume).startswith(os.path.abspath("runs") + os.sep):
            raise SystemExit("D21: resume only from our own runs/ folder.")
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        from ultralytics import YOLO
        YOLO(args.resume).train(resume=True)
        return
    if not args.model.endswith(".yaml"):
        raise SystemExit("D41: train from a config (.yaml) only, not from downloaded weights.")

    yoloe = "yoloe" in os.path.basename(args.model)
    if yoloe and ("," in args.device or not args.init):
        raise SystemExit("YOLOE (D56): one GPU only, and --init with our converted numbers is required")
    # never pip-install on its own (D21); YOLOE may install Ultralytics' CLIP once for text embeddings (D56)
    os.environ.setdefault("YOLO_AUTOINSTALL", "true" if yoloe else "false")
    from ultralytics import YOLO

    data = args.data or write_data_yaml(os.path.join(SPLIT, "data.yaml"))
    model = YOLO(args.model)
    extra = {}
    if args.init:
        import torch
        state = torch.load(args.init, map_location="cpu", weights_only=True)
        if yoloe:
            r = model.model.load_state_dict(state, strict=False)
            if r.missing_keys:
                raise SystemExit(f"YOLOE numbers do not fit: {len(r.missing_keys)} missing, first {r.missing_keys[:3]}")
            print(f"YOLOE: {len(state) - len(r.unexpected_keys)} tensors copied, "
                  f"{len(r.unexpected_keys)} seg-only tensors dropped")
            from ultralytics.models.yolo.yoloe import YOLOEPETrainer
            extra["trainer"] = YOLOEPETrainer
        else:
            model.model.load_state_dict(state, strict=True)
        model.ckpt = {"init_from": args.init}  # makes Ultralytics carry these numbers into the 61-class model
    model.train(**extra, data=data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                fraction=args.fraction, device=args.device, pretrained=bool(args.init), amp=False,
                project=os.path.abspath("runs"), name=args.name, exist_ok=False,
                seed=args.seed, deterministic=True, workers=args.workers, plots=True,
                patience=args.patience, save_period=args.save_period)


if __name__ == "__main__":
    main()

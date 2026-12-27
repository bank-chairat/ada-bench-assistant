"""Continue training one of our models on a small set, on a machine without a GPU (P-47).

    python -m tools.finetune_small weights/commons_s_epoch15_state.pt work/train.yaml --epochs 12 --imgsz 640 --name ft640

Starts from our own numbers ({"state", "names"}, weights_only=True, D21), trains every layer with a low learning rate
and saves runs/<name>/state_eNN.pt after every epoch (the averaged weights, numbers only, half precision).
"""
from __future__ import annotations

import argparse
import os

from tools.score_folder import load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("data")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--stop-after", type=int, default=0, help="stop after this epoch, keeping the --epochs schedule")
    ap.add_argument("--name", required=True)
    ap.add_argument("--resume", action="store_true", help="go on from runs/<name>/weights/last.pt after an interruption")
    a = ap.parse_args()
    import torch
    last = os.path.abspath(os.path.join("runs", a.name, "weights", "last.pt"))
    if a.resume:
        from ultralytics import YOLO
        model = YOLO(last)                     # our own file, written by this script's earlier start
    else:
        model = load(a.weights)
    for p in model.model.parameters():
        p.requires_grad_(True)
    if not a.resume:
        model.ckpt = {"init_from": a.weights}      # as in train.py: Ultralytics then carries these numbers over
    out = os.path.abspath(os.path.join("runs", a.name))

    def save_state(trainer):
        net = trainer.ema.ema
        state = {k: v.detach().cpu().half() if v.is_floating_point() else v.cpu() for k, v in net.state_dict().items()}
        torch.save({"state": state, "names": dict(net.names)}, os.path.join(out, f"state_e{trainer.epoch + 1:02d}.pt"))
        if a.stop_after and trainer.epoch + 1 >= a.stop_after:
            trainer.stop = True

    model.add_callback("on_train_epoch_end", save_state)
    if a.resume:
        model.train(resume=True)
        return
    model.train(data=os.path.abspath(a.data), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device, workers=2,
                nbs=a.batch, optimizer="AdamW", lr0=a.lr, lrf=0.1, warmup_epochs=1, warmup_bias_lr=a.lr, close_mosaic=3, amp=False,
                seed=0, deterministic=True, pretrained=True, val=False, plots=False, save=True,
                project=os.path.abspath("runs"), name=a.name, exist_ok=False)


if __name__ == "__main__":
    main()

"""Train an official YOLO on our pictures from its official numbers, to compare model families fairly (P-78).

    python -m tools.train_from_official runs/pretrained/yolo26s_state.pt yolo26s.yaml DATA.yaml NAME --epochs 30
"""
import argparse
import os


def build(state_path, yaml, names):
    import torch
    from ultralytics import YOLO
    from ultralytics.nn.tasks import DetectionModel
    ck = torch.load(state_path, map_location="cpu", weights_only=True)
    state = ck["state"] if "state" in ck else ck
    net = DetectionModel(yaml, nc=len(names), verbose=False)
    own = net.state_dict()
    fits = {k: v.float() if v.is_floating_point() else v for k, v in state.items() if k in own and own[k].shape == v.shape}
    net.load_state_dict(fits, strict=False)
    net.names = names
    print(f"{yaml}: {len(fits)} of {len(own)} lists of numbers taken over")
    model = YOLO(yaml)
    model.model = net
    return model


def main():
    ap = argparse.ArgumentParser()
    for n in ("state", "yaml", "data", "name"):
        ap.add_argument(n)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    import torch
    from ultralytics import YOLO
    from ultralytics.utils import YAML
    out = os.path.abspath(os.path.join("runs", a.name))
    if a.resume:
        model = YOLO(os.path.join(out, "weights", "last.pt"))
    else:
        names = YAML.load(a.data)["names"]
        model = build(a.state, a.yaml, {int(k): v for k, v in (names.items() if isinstance(names, dict) else enumerate(names))})
        for p in model.model.parameters():
            p.requires_grad_(True)
        model.ckpt = {"init_from": a.state}

    def save_state(trainer):
        net = trainer.ema.ema
        torch.save({"state": {k: v.detach().cpu().half() if v.is_floating_point() else v.cpu() for k, v in net.state_dict().items()},
                    "names": dict(net.names)}, os.path.join(out, "state_last.pt"))

    model.add_callback("on_train_epoch_end", save_state)
    if a.resume:
        model.train(resume=True)
        return
    model.train(data=os.path.abspath(a.data), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device, workers=2, nbs=a.batch,
                optimizer="AdamW", lr0=a.lr, lrf=0.05, warmup_epochs=2, close_mosaic=6, amp=False, seed=a.seed, deterministic=True,
                pretrained=True, val=False, plots=False, save=True, project=os.path.abspath("runs"), name=a.name, exist_ok=False)


if __name__ == "__main__":
    main()

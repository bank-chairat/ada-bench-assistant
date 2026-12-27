"""Detector: finds parts in a frame (DESIGN.md, Classes).

YoloDetector runs one of our trained YOLO models (M3). FakeDetector returns fixed boxes,
so the whole pipeline can run and be tested without any model.
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Sequence

from ada.bars import content_box
from ada.label_mapper import kind_for_model_class
from ada.records import Box, Detection, Frame


class Detector(ABC):
    @abstractmethod
    def detect(self, frame: Frame) -> list[Detection]:
        """Parts found in this frame."""


DEFAULT_FAKE = (
    Detection("Resistor", "resistor", Box(100, 120, 60, 20), 0.90),
    Detection("IC-Chip", "chip", Box(300, 180, 90, 60), 0.85),
    Detection("LED-Light", "LED", Box(480, 100, 30, 40), 0.80),
)


class FakeDetector(Detector):
    """Always reports the same parts, whatever the picture shows.

    detections  what to report (defaults: one resistor, one chip, one LED)
    delay_ms    pretend to be slow by waiting this long per frame (used for P-03)
    """

    def __init__(self, detections: Sequence[Detection] = DEFAULT_FAKE, delay_ms: float = 0.0) -> None:
        self.detections = list(detections)
        self.delay_ms = delay_ms

    def detect(self, frame: Frame) -> list[Detection]:
        if self.delay_ms > 0:
            time.sleep(self.delay_ms / 1000)
        return list(self.detections)


def load_state(path: str, yaml: str = "yolo11s.yaml"):
    """A YOLO11s from one of our numbers-only files ({"state", "names"}), opened with weights_only=True (D21)."""
    import torch
    from ultralytics import YOLO
    from ultralytics.nn.tasks import DetectionModel
    ck = torch.load(path, map_location="cpu", weights_only=True)
    net = DetectionModel(yaml, nc=len(ck["names"]), verbose=False)
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["state"].items()})
    net.names = ck["names"]
    model = YOLO(yaml)
    model.model = net.eval()
    return model


class YoloDetector(Detector):
    """Runs our own trained YOLO weights (D21: only files under runs/, loaded by Ultralytics).

    conf   boxes below this confidence are dropped (ada.run shows at 0.6, P-60; the scorer uses 0.25)
    device "mps" (M1 GPU) when available, else "cpu". Ultralytics uses the CPU unless told (P-16).
    imgsz  picture size the model sees; use the size it was trained at (640, or 960 for p54_final)
    zoom   0 = off; else also look at four zoomed quarters, keeping boxes from this confidence (P-57: 0.45; five looks per frame)
    second our 960 px model, asked as well; both answers are fused (P-62). conf is then the cutoff after fusing (0.4)
    A file ending in _state.pt is one of our numbers-only files (load_state).
    Hidden classes (pin headers, sockets...) are dropped; the rest get our kind (D44).
    """

    def __init__(self, weights: str, conf: float = 0.4, imgsz: int = 640, device: str | None = None, crop_bars=True, zoom: float = 0.0,
                 second: str | None = None) -> None:
        import os
        runs = os.path.abspath("runs") + os.sep
        if not all(os.path.abspath(w).startswith(runs) for w in (weights, second) if w):
            raise ValueError("D21: only our own weights from runs/ are loaded.")
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        from ultralytics import YOLO
        self.model = load_state(weights) if weights.endswith("_state.pt") else YOLO(weights)
        self.names = self.model.names
        self.second = (load_state(second) if second.endswith("_state.pt") else YOLO(second)) if second else None
        if self.second is not None and dict(self.second.names) != dict(self.names):
            raise ValueError("the two models must know the same kinds")
        self.kinds = {i: kind_for_model_class(n) for i, n in self.names.items()}
        if device is None:
            import torch
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.conf, self.imgsz, self.device = conf, imgsz, device
        self.crop_bars, self.zoom = crop_bars, zoom

    def detect(self, frame: Frame) -> list[Detection]:
        img, ox, oy = frame.image, 0, 0
        if self.crop_bars:  # P-25: black side bars were called "breadboard"
            x0, y0, x1, y1 = content_box(img)
            img, ox, oy = img[y0:y1, x0:x1], x0, y0
        if self.second is not None:
            from ada.zoom import detect, fuse
            r = self.second.predict(img, conf=0.1, imgsz=960, device=self.device, verbose=False)[0]
            two = list(zip(r.boxes.conf.tolist(), map(int, r.boxes.cls.tolist()), r.boxes.xyxy.tolist()))
            one = detect(self.model, img, 0.1, 0.1 if self.zoom > 0 else 0.0, self.imgsz, self.device)
            found = [d for d in fuse(one, two) if d[0] >= self.conf]
        elif self.zoom > 0:
            from ada.zoom import detect
            found = detect(self.model, img, self.conf, self.zoom, self.imgsz, self.device)
        else:
            r = self.model.predict(img, conf=self.conf, imgsz=self.imgsz, device=self.device, verbose=False)[0]
            found = zip(r.boxes.conf.tolist(), r.boxes.cls.tolist(), r.boxes.xyxy.tolist())
        out = []
        for s, c, (x1, y1, x2, y2) in found:
            kind = self.kinds[int(c)]
            if kind is not None:
                out.append(Detection(self.names[int(c)], kind, Box(x1 + ox, y1 + oy, x2 - x1, y2 - y1), float(s)))
        return out

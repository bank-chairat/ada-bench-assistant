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


class YoloDetector(Detector):
    """Runs our own trained YOLO weights (D21: only files under runs/, loaded by Ultralytics).

    conf   boxes below this confidence are dropped (Ada shows at 0.4, D49; the scorer uses 0.25)
    device "mps" (M1 GPU) when available, else "cpu". Ultralytics uses the CPU unless told (P-16).
    Hidden classes (pin headers, sockets...) are dropped; the rest get our kind (D44).
    """

    def __init__(self, weights: str, conf: float = 0.4, imgsz: int = 640, device: str | None = None, crop_bars=True) -> None:
        import os
        runs = os.path.abspath("runs") + os.sep
        if not os.path.abspath(weights).startswith(runs):
            raise ValueError("D21: only our own weights from runs/ are loaded.")
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.names = self.model.names
        self.kinds = {i: kind_for_model_class(n) for i, n in self.names.items()}
        if device is None:
            import torch
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.conf, self.imgsz, self.device = conf, imgsz, device
        self.crop_bars = crop_bars

    def detect(self, frame: Frame) -> list[Detection]:
        img, ox, oy = frame.image, 0, 0
        if self.crop_bars:  # P-25: black side bars were called "breadboard"
            x0, y0, x1, y1 = content_box(img)
            img, ox, oy = img[y0:y1, x0:x1], x0, y0
        r = self.model.predict(img, conf=self.conf, imgsz=self.imgsz, device=self.device, verbose=False)[0]
        out = []
        for (x1, y1, x2, y2), c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            kind = self.kinds[int(c)]
            if kind is not None:
                out.append(Detection(self.names[int(c)], kind, Box(x1 + ox, y1 + oy, x2 - x1, y2 - y1), float(s)))
        return out

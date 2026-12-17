"""Preprocessor: resize each frame and score how steady and how sharp it is (DESIGN.md; D12).

steadiness  1.0 = picture identical to the previous frame, 0.0 = completely different.
            Measured as 1 - (mean absolute difference of small grayscale copies) / 255.
quality     sharpness: variance of the Laplacian of the grayscale image (a common blur
            measure; higher = sharper; blur, shake and focus problems lower it).

Frozen frames (paused video) get steadiness 1.0 and keep the previous quality, so a pause
doesn't look like a new, perfectly still scene being analysed again.
"""
from __future__ import annotations

import dataclasses
import time
from typing import Optional

import cv2
import numpy as np

from ada.records import Frame

SMALL = (64, 48)  # size of the grayscale copy used for steadiness (fast to compare)


class Preprocessor:
    def __init__(self, max_width: int = 640) -> None:
        self.max_width = max_width
        self._prev_small: Optional[np.ndarray] = None
        self._prev_quality: Optional[float] = None
        self.last_ms: dict[str, float] = {}  # time of each part for the last frame (for the log)

    def process(self, frame: Frame) -> Frame:
        t0 = time.perf_counter()
        if frame.frozen:
            out = dataclasses.replace(frame, image=self._resize(frame.image),
                                      steadiness=1.0, quality=self._prev_quality)
            self.last_ms = {"resize": _ms(t0)}
            return out

        image = self._resize(frame.image)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        t1 = time.perf_counter()

        small = cv2.resize(gray, SMALL, interpolation=cv2.INTER_AREA).astype(np.float32)
        if self._prev_small is None:
            steadiness = None
        else:
            change = float(np.mean(np.abs(small - self._prev_small)))
            steadiness = 1.0 - change / 255.0
        self._prev_small = small
        t2 = time.perf_counter()

        quality = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        self._prev_quality = quality
        t3 = time.perf_counter()

        self.last_ms = {"resize": _ms(t0, t1), "steady": _ms(t1, t2), "sharp": _ms(t2, t3)}
        return dataclasses.replace(frame, image=image, steadiness=steadiness, quality=quality)

    def _resize(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        if w <= self.max_width:
            return image
        new_h = round(h * self.max_width / w)
        # INTER_LINEAR: 0.2 ms vs 14.5 ms for INTER_AREA next to the detector on the M1 (P-18), and the
        # same method Ultralytics uses for training and prediction images.
        return cv2.resize(image, (self.max_width, new_h), interpolation=cv2.INTER_LINEAR)


def _ms(start: float, end: Optional[float] = None) -> float:
    return round(((end if end is not None else time.perf_counter()) - start) * 1000, 3)

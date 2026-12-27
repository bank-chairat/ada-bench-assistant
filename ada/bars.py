"""Find black bars around the picture (a 4:3 video shown in a 16:9 frame), so the detector only sees the picture.

Seen 2026-12-15 in falcon_pushbutton: the side bars were called "breadboard" in every drawn frame (P-25).
"""
from __future__ import annotations

import numpy as np


def content_box(image, dark=20, min_bar=0.02, step=4):
    """(x0, y0, x1, y1) of the area inside black bars; the whole image if there are none.

    A bar is a run of rows or columns at an edge whose brightest pixel (99th percentile, to ignore a few
    noisy pixels) is below `dark` out of 255. Bars thinner than `min_bar` of the side are ignored.
    Looks at every `step`-th pixel (full size took 33 ms per 1280x720 frame, too slow next to the detector);
    edges are then accurate to `step` pixels, rounded towards keeping more picture.
    """
    h, w = image.shape[:2]
    small = image[::step, ::step]
    gray = small.mean(axis=2) if small.ndim == 3 else small
    cols = np.percentile(gray, 99, axis=0) >= dark
    rows = np.percentile(gray, 99, axis=1) >= dark
    if not cols.any() or not rows.any():
        return 0, 0, w, h
    x0, x1 = int(np.argmax(cols)) * step, min(w, (len(cols) - int(np.argmax(cols[::-1]))) * step)
    y0, y1 = int(np.argmax(rows)) * step, min(h, (len(rows) - int(np.argmax(rows[::-1]))) * step)
    if x0 < min_bar * w:
        x0 = 0
    if w - x1 < min_bar * w:
        x1 = w
    if y0 < min_bar * h:
        y0 = 0
    if h - y1 < min_bar * h:
        y1 = h
    return x0, y0, x1, y1

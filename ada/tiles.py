"""Look at a frame in overlapping tiles as well as whole, so small parts appear bigger to the detector (P-27).

Each tile still goes to the detector at 640 px, so a tile of 1/3 the width makes a part about 3x wider than
in the whole frame. Large things (boards, breadboards) get cut by tile edges, so the whole frame is also
detected, and boxes from a tile that touch an inner tile edge are dropped (the part may continue in the next
tile). Duplicates are then merged: same kind, IoU >= 0.5, keep the most confident.
"""
from __future__ import annotations


def tile_grid(w, h, n, overlap=0.2):
    """n x n tiles covering w x h, each overlapping its neighbour by `overlap` of a tile."""
    if n <= 1:
        return [(0, 0, w, h)]
    tw = w / (n - (n - 1) * overlap)
    th = h / (n - (n - 1) * overlap)
    out = []
    for r in range(n):
        for c in range(n):
            x0 = round(c * tw * (1 - overlap))
            y0 = round(r * th * (1 - overlap))
            out.append((x0, y0, min(w, round(x0 + tw)), min(h, round(y0 + th))))
    return out


def touches_inner_edge(box, tile, w, h, margin=2):
    """box = (x1, y1, x2, y2) in frame pixels. True if it touches a tile edge that is not the frame edge."""
    x1, y1, x2, y2 = box
    tx0, ty0, tx1, ty1 = tile
    return ((tx0 > 0 and x1 <= tx0 + margin) or (ty0 > 0 and y1 <= ty0 + margin) or
            (tx1 < w and x2 >= tx1 - margin) or (ty1 < h and y2 >= ty1 - margin))


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def merge(dets, min_iou=0.5):
    """dets: list of (kind, (x1, y1, x2, y2), conf). Same-kind duplicates merged, most confident kept."""
    kept = []
    for d in sorted(dets, key=lambda d: -d[2]):
        if all(k[0] != d[0] or iou(k[1], d[1]) < min_iou for k in kept):
            kept.append(d)
    return kept

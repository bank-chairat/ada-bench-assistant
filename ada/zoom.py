"""Whole frame plus four zoomed, overlapping quarters (P-57; idea: Akyon et al. 2022, arXiv 2202.06934)."""
from __future__ import annotations


def quarters(w, h, share=0.6):
    cw, ch = round(w * share), round(h * share)
    return [(x, y, x + cw, y + ch) for y in (0, h - ch) for x in (0, w - cw)]


def keep_from_crop(box, crop, w, h, edge=3, small=0.25):
    """A box in frame pixels: not cut by an inner edge of the crop, and small compared with it."""
    x1, y1, x2, y2 = box
    a, b, c, d = crop
    if (a > 0 and x1 < a + edge) or (b > 0 and y1 < b + edge) or (c < w and x2 > c - edge) or (d < h and y2 > d - edge):
        return False
    return max(x2 - x1, y2 - y1) < small * max(c - a, d - b)


def iou(p, q):
    w, h = min(p[2], q[2]) - max(p[0], q[0]), min(p[3], q[3]) - max(p[1], q[1])
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / ((p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - i)


def merge(dets, limit=0.5):
    """dets: (confidence, class, box). The surer of two overlapping boxes stays."""
    out = []
    for d in sorted(dets, key=lambda d: -d[0]):
        if all(iou(d[2], e[2]) < limit for e in out):
            out.append(d)
    return out


def detect(model, img, conf, zoom_conf, imgsz, device=None):
    h, w = img.shape[:2]

    def run(pic, c, dx=0, dy=0):
        r = model.predict([pic], conf=c, imgsz=imgsz, device=device, verbose=False)[0]
        return [(s, int(k), (x1 + dx, y1 + dy, x2 + dx, y2 + dy))
                for (x1, y1, x2, y2), k, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())]
    found = run(img, conf)
    for crop in quarters(w, h) if zoom_conf else ():
        a, b, c, d = crop
        found += [t for t in run(img[b:d, a:c], zoom_conf, a, b) if keep_from_crop(t[2], crop, w, h)]
    return merge(found)


def fuse(a, b, limit=0.5):
    """Boxes (confidence, class, box) of two models: the mean confidence where both agree on place and class, else half
    (P-62; idea: weighted boxes fusion, arXiv 1910.13302, simplified)."""
    left, out = list(b), []
    for d in sorted(a, key=lambda d: -d[0]):
        m = max((e for e in left if e[1] == d[1]), key=lambda e: iou(d[2], e[2]), default=None)
        if m is not None and iou(d[2], m[2]) >= limit:
            left.remove(m)
            out.append(((d[0] + m[0]) / 2, d[1], max(d, m, key=lambda t: t[0])[2]))
        else:
            out.append((d[0] / 2, d[1], d[2]))
    return merge(out + [(e[0] / 2, e[1], e[2]) for e in left])

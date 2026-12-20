"""Overlay: draws boxes and tags on a frame (DESIGN.md, Classes).

OpenCV's built-in fonts only draw plain ASCII, so the "·" in labels like "R1 · resistor"
is drawn as a space on the image. The browser page shows the full label in the scene log.
"""
from __future__ import annotations

import zlib
from typing import Sequence

import cv2
import numpy as np

from ada.records import Track

FONT = cv2.FONT_HERSHEY_SIMPLEX


def color_for(tag_letter: str) -> tuple[int, int, int]:
    """A fixed, bright BGR color per tag letter, so all resistors share one color."""
    h = zlib.crc32(tag_letter.encode()) % 180
    hsv = np.uint8([[[h, 200, 255]]])
    b, g, r = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


def ascii_label(track: Track) -> str:
    return track.label.replace("·", " ").encode("ascii", "replace").decode()


def _center(tr: Track) -> tuple[float, float]:
    return tr.box.x + tr.box.w / 2, tr.box.y + tr.box.h / 2


def groups_of(tracks: Sequence[Track], near: float = 1.5) -> list[list[Track]]:
    """D46: same-kind parts close together form a group (single linkage). Two parts are close when the
    distance between their centres is at most `near` times the larger side of the bigger box."""
    tracks = list(tracks)
    parent = list(range(len(tracks)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(tracks):
        for j in range(i + 1, len(tracks)):
            b = tracks[j]
            if a.kind != b.kind:
                continue
            (ax, ay), (bx, by) = _center(a), _center(b)
            reach = near * max(a.box.w, a.box.h, b.box.w, b.box.h)
            if ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5 <= reach:
                parent[find(j)] = find(i)
    out: dict[int, list[Track]] = {}
    for i, tr in enumerate(tracks):
        out.setdefault(find(i), []).append(tr)
    return list(out.values())


class Overlay:
    """Draws boxes and tags.

    mode "grouped" (D46, default): every box is drawn; the shown part nearest the centre of the picture
    (boards and breadboards only if nothing else is shown) gets its full label ("R2 resistor"); groups of close same-kind parts get one tag ("R x3"); other parts get just
    their tag ("R2"). Held parts (D45) are drawn dimmer and thinner.
    mode "full": every part gets its full label (the M1 overlay).
    After each draw, last_stats holds: labels drawn, share of the picture covered by label backgrounds, and
    pairs of labels that overlap (P-23).
    """

    def __init__(self, thickness: int = 2, font_scale: float = 0.5, mode: str = "grouped") -> None:
        if mode not in ("grouped", "full"):
            raise ValueError("mode must be 'grouped' or 'full'")
        self.thickness = thickness
        self.font_scale = font_scale
        self.mode = mode
        self.last_stats: dict = {}

    def _labels(self, tracks: Sequence[Track], w: int, h: int) -> list[tuple[str, Track, tuple]]:
        """(text, anchor track, color) for each label to draw."""
        if self.mode == "full":
            return [(ascii_label(tr), tr, None) for tr in tracks]
        shown = [tr for tr in tracks if not tr.held] or list(tracks)
        small = [tr for tr in shown if tr.kind not in ("board/module", "breadboard")]
        shown = small or shown  # a big board's centre is often central: prefer a smaller part as focus
        focus = min(shown, key=lambda tr: (_center(tr)[0] - w / 2) ** 2 + (_center(tr)[1] - h / 2) ** 2,
                    default=None)
        out = []
        for g in groups_of(tracks):
            if focus in g:
                out.append((ascii_label(focus), focus, None))
                g = [tr for tr in g if tr is not focus]
                if not g:
                    continue
            if len(g) == 1:
                out.append((g[0].tag, g[0], None))
            else:
                letter = g[0].tag.rstrip("0123456789")
                top = min(g, key=lambda tr: (tr.box.y, tr.box.x))
                out.append((f"{letter} x{len(g)}", top, None))
        return out

    def draw(self, image: np.ndarray, tracks: Sequence[Track], numbers: dict[str, int] | None = None) -> np.ndarray:
        """A copy of the image with each track's box and the labels. The input is not changed.
        numbers: tag -> part number; each numbered box gets a small white badge with it (K-37), the same number
        the parts strip shows and the number keys use."""
        out = image.copy()
        h, w = out.shape[:2]
        for tr in tracks:
            color = color_for(tr.tag.rstrip("0123456789"))
            if tr.held:  # missed this frame, kept at its last place (D45): dimmer and thinner
                color = tuple(c // 2 for c in color)
            x1, y1 = int(tr.box.x), int(tr.box.y)
            x2, y2 = int(tr.box.x + tr.box.w), int(tr.box.y + tr.box.h)
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 1 if tr.held else self.thickness)

        rects = []
        for text, tr, _ in self._labels(tracks, w, h):
            color = color_for(tr.tag.rstrip("0123456789"))
            if tr.held:
                color = tuple(c // 2 for c in color)
            x1, y1 = int(tr.box.x), int(tr.box.y)
            y2 = int(tr.box.y + tr.box.h)
            (tw, th), base = cv2.getTextSize(text, FONT, self.font_scale, 1)
            ty = y1 - 4 if y1 - th - base - 4 >= 0 else y2 + th + 4
            r = (x1, ty - th - base, x1 + tw + 4, ty + base // 2)
            rects.append(r)
            cv2.rectangle(out, r[:2], r[2:], color, -1)
            cv2.putText(out, text, (x1 + 2, ty - base // 2), FONT, self.font_scale, (0, 0, 0), 1, cv2.LINE_AA)
        self.last_stats = label_stats(rects, w, h)
        for tr in tracks if numbers else ():
            n = numbers.get(tr.tag)
            if n is not None:
                draw_badge(out, str(n), tr)
        return out


def draw_badge(out: np.ndarray, text: str, tr: Track, scale: float = 0.45) -> None:
    """White badge with black digits at the box's top-right corner: inside a big box, just outside a small one (so it
    never covers a small part, nor the colored tag at the top left)."""
    (tw, th), base = cv2.getTextSize(text, FONT, scale, 1)
    pad = 3
    bw, bh = tw + 2 * pad, th + base + pad
    small = tr.box.w < 4 * bw or tr.box.h < 4 * bh
    if small:
        x1, y1 = int(tr.box.x + tr.box.w) + 2, int(tr.box.y)
        x1 = min(x1, out.shape[1] - bw - 1)
    else:
        x1, y1 = int(tr.box.x + tr.box.w) - 2 - bw, int(tr.box.y) + 2
    x2, y2 = x1 + bw, y1 + bh
    color = (255, 255, 255) if not tr.held else (170, 170, 170)
    cv2.rectangle(out, (x1, y1), (x2, y2), color, -1)
    cv2.putText(out, text, (x1 + pad, y2 - base - 1), FONT, scale, (0, 0, 0), 1, cv2.LINE_AA)


def label_stats(rects, w: int, h: int) -> dict:
    """Labels drawn, share of the picture their backgrounds cover (overlaps counted once), overlapping pairs."""
    mask = np.zeros((h, w), np.uint8)
    for x1, y1, x2, y2 in rects:
        mask[max(0, y1):max(0, y2), max(0, x1):max(0, x2)] = 1
    overlaps = sum(1 for i, a in enumerate(rects) for b in rects[i + 1:]
                   if min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1]))
    return {"labels": len(rects), "label_share": round(float(mask.mean()), 4), "label_overlaps": overlaps}

"""Tracker: turns each frame's detections into tracks with steady tags (DESIGN.md; D8, D20).

IouTracker (M4, D45) keeps one tag per physical part by matching boxes between frames.
FakeTracker just numbers parts in the order they arrive, per letter (the M1 stand-in).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

from dataclasses import replace

from ada.records import Box, Detection, Track

# Reference designator letters per kind (D8, IEEE 315 / ASME Y14.44).
# RV, BT, LS, M are from memory and still on the To verify list.
TAG_LETTERS = {
    "resistor": "R", "potentiometer": "RV", "capacitor": "C", "diode": "D", "LED": "D",
    "transistor": "Q", "chip": "U", "inductor": "L", "fuse": "F", "switch": "SW",
    "battery": "BT", "buzzer": "LS", "motor": "M", "board/module": "A",
}


def tag_letter(kind: str) -> str:
    """Letter for a kind; "X" for anything not in the list."""
    return TAG_LETTERS.get(kind, "X")


class Tracker(ABC):
    @abstractmethod
    def update(self, detections: Sequence[Detection], t: float) -> tuple[Track, ...]:
        """Tracks for this frame at video time t."""


class FakeTracker(Tracker):
    """Tags by arrival order: the first resistor is R1, the second R2, and so on.

    Good enough while the detector is fake (same boxes every frame). It does no matching,
    so with a real detector tags would jump; that is the job of the real tracker in M4.
    """

    def __init__(self) -> None:
        self._first_seen: dict[str, float] = {}

    def reset(self) -> None:
        self._first_seen = {}

    def update(self, detections: Sequence[Detection], t: float) -> tuple[Track, ...]:
        counts: dict[str, int] = {}
        tracks = []
        for det in detections:
            letter = tag_letter(det.kind)
            counts[letter] = counts.get(letter, 0) + 1
            tag = f"{letter}{counts[letter]}"
            first = self._first_seen.setdefault(tag, t)
            tracks.append(Track(tag=tag, kind=det.kind, cls=det.cls, box=det.box,
                                conf=det.conf, first_seen=first, last_seen=t))
        return tuple(tracks)


def smooth_box(old: Box, new: Box, alpha: float) -> Box:
    """Move a shown box part of the way toward the new detection (alpha 1.0 = jump, 0.4 = calm). K-31."""
    if alpha >= 1.0:
        return new
    k = lambda a, b: a + alpha * (b - a)
    return Box(k(old.x, new.x), k(old.y, new.y), k(old.w, new.w), k(old.h, new.h))


def box_iou(a: Box, b: Box) -> float:
    iw = max(0.0, min(a.x + a.w, b.x + b.w) - max(a.x, b.x))
    ih = max(0.0, min(a.y + a.h, b.y + b.h) - max(a.y, b.y))
    inter = iw * ih
    union = a.w * a.h + b.w * b.h - inter
    return inter / union if union > 0 else 0.0


def share_inside(a: Box, b: Box) -> float:
    """Share of box a's area that lies inside box b."""
    iw = max(0.0, min(a.x + a.w, b.x + b.w) - max(a.x, b.x))
    ih = max(0.0, min(a.y + a.h, b.y + b.h) - max(a.y, b.y))
    area = a.w * a.h
    return iw * ih / area if area > 0 else 0.0


def merge_nested(detections: Sequence[Detection], inside: float = 0.7) -> list[Detection]:
    """D47: of two same-kind boxes where the smaller lies >= `inside` within the larger, keep the larger
    (with the higher of the two confidences)."""
    dets = sorted(detections, key=lambda d: d.box.w * d.box.h, reverse=True)
    kept: list[Detection] = []
    for d in dets:
        for i, k in enumerate(kept):
            if k.kind == d.kind and share_inside(d.box, k.box) >= inside:
                if d.conf > k.conf:
                    kept[i] = replace(k, conf=d.conf)
                break
        else:
            kept.append(d)
    return kept


def _match(parts, detections, min_iou):
    """Greedy one-to-one matching of same-kind boxes by IoU (best first). Returns {part index: det index}."""
    pairs = sorted(((box_iou(p.box, d.box), pi, di)
                    for pi, p in enumerate(parts) for di, d in enumerate(detections)
                    if p.kind == d.kind), reverse=True)
    used_p, used_d, m = set(), set(), {}
    for v, pi, di in pairs:
        if v < min_iou:
            break
        if pi in used_p or di in used_d:
            continue
        used_p.add(pi)
        used_d.add(di)
        m[pi] = di
    return m


BIG_KINDS = {"board/module", "breadboard"}


def _same_object(part_kind: str, det_kind: str) -> bool:
    """Kinds that may describe the same object: the same kind, or two big kinds (K-20: pieces of an
    Arduino are also called breadboard)."""
    return part_kind == det_kind or (part_kind in BIG_KINDS and det_kind in BIG_KINDS)


class IouTracker(Tracker):
    """D45 + D47 + D50.

    - Same-kind boxes nested inside each other are merged first (D47).
    - A detection continues a part of the same kind whose last box it overlaps by IoU >= min_iou
      (best overlaps first, one to one).
    - A new part is only *candidate* at first: it gets a tag and is shown once it has been seen in
      confirm_hits frames within confirm_s seconds (D47); otherwise it is forgotten.
    - A shown part the detector misses is held at its last place for hold_s seconds, then dropped.
    - D50: a leftover same-kind detection that nests (70%+ either way) with a missed part continues it; a
      leftover detection lying 70%+ inside a shown part of the same object (same kind, or two big kinds)
      is a piece of it and is dropped.
    - Tag numbers go up per letter and are never reused within a run.
    - Shown boxes are smoothed (alpha): the detector's box wobbles a few pixels each frame, so a shown box
      moves only alpha of the way to the new detection. Matching still uses the smoothed box.
    - P-50, off by default: with start_conf > 0, a detection below start_conf may continue a shown part but
      never starts one. With remember_s > 0, a dropped part that returns at the same place within remember_s
      seconds gets its old tag back.
    """

    def __init__(self, min_iou: float = 0.3, hold_s: float = 1.0, confirm_hits: int = 3,
                 confirm_s: float = 1.0, nested: float = 0.7, alpha: float = 1.0,
                 start_conf: float = 0.0, remember_s: float = 0.0) -> None:
        self.alpha = alpha
        self.start_conf, self.remember_s = start_conf, remember_s
        self._lost: list[Track] = []           # dropped parts whose tag may come back (P-50)
        self.min_iou, self.hold_s = min_iou, hold_s
        self.confirm_hits, self.confirm_s, self.nested = confirm_hits, confirm_s, nested
        self._parts: list[Track] = []          # shown parts
        self._cands: list[dict] = []           # candidates: kind, cls, box, conf, first, last, hits
        self._next: dict[str, int] = {}

    def reset(self) -> None:
        """Forget every part and start tag numbers from 1 again (Play again)."""
        self._parts, self._cands, self._next, self._lost = [], [], {}, []

    def _new_tag(self, kind: str) -> str:
        letter = tag_letter(kind)
        n = self._next.get(letter, 1)
        self._next[letter] = n + 1
        return f"{letter}{n}"

    def _tag_for(self, kind: str, box: Box, t: float) -> str:
        """The tag of a part dropped at this place not long ago, else a new one."""
        near = [(box_iou(p.box, box), i) for i, p in enumerate(self._lost)
                if p.kind == kind and t - p.last_seen <= self.remember_s]
        if near and max(near)[0] >= self.min_iou:
            return self._lost.pop(max(near)[1]).tag
        return self._new_tag(kind)

    def _match_parts(self, dets):
        """Strong detections first; weak ones may only continue parts the strong ones left unmatched."""
        strong = [i for i, d in enumerate(dets) if d.conf >= self.start_conf]
        m = {pi: strong[k] for pi, k in _match(self._parts, [dets[i] for i in strong], self.min_iou).items()}
        if len(strong) < len(dets):
            weak = [i for i in range(len(dets)) if i not in set(strong)]
            left = [pi for pi in range(len(self._parts)) if pi not in m]
            m2 = _match([self._parts[pi] for pi in left], [dets[i] for i in weak], self.min_iou)
            m.update({left[a]: weak[b] for a, b in m2.items()})
        return m

    def update(self, detections: Sequence[Detection], t: float) -> tuple[Track, ...]:
        if self.start_conf > 0:                    # weak boxes must not swallow strong ones when merging
            dets = (merge_nested([d for d in detections if d.conf >= self.start_conf], self.nested)
                    + merge_nested([d for d in detections if d.conf < self.start_conf], self.nested))
        else:
            dets = merge_nested(detections, self.nested) if self.nested else list(detections)
        m = self._match_parts(dets)
        out = []
        for pi, di in m.items():
            d = dets[di]
            p = self._parts[pi]
            out.append(replace(p, cls=d.cls, box=smooth_box(p.box, d.box, self.alpha), conf=d.conf, last_seen=t, held=False))
        rest_idx = [di for di in range(len(dets)) if di not in set(m.values())]
        if self.nested:
            for pi, p in enumerate(self._parts):   # D50: nested box continues a missed part
                if pi in m or not 0 <= t - p.last_seen <= self.hold_s:
                    continue
                for di in rest_idx:
                    d = dets[di]
                    if d.kind == p.kind and (share_inside(d.box, p.box) >= self.nested
                                             or share_inside(p.box, d.box) >= self.nested):
                        m[pi] = di
                        rest_idx.remove(di)
                        out.append(replace(p, cls=d.cls, box=smooth_box(p.box, d.box, self.alpha), conf=d.conf,
                                           last_seen=t, held=False))
                        break
        for pi, p in enumerate(self._parts):
            if pi not in m and 0 <= t - p.last_seen <= self.hold_s:
                out.append(replace(p, held=True))
            elif pi not in m and self.remember_s > 0:
                self._lost.append(p)
        self._lost = [p for p in self._lost if 0 <= t - p.last_seen <= self.remember_s]
        rest = [dets[di] for di in rest_idx if dets[di].conf >= self.start_conf]
        if self.nested:                            # D50: pieces of a shown part are dropped
            rest = [d for d in rest if not any(_same_object(p.kind, d.kind)
                                               and share_inside(d.box, p.box) >= self.nested for p in out)]

        self._cands = [c for c in self._cands if 0 <= t - c["first"] <= self.confirm_s]  # too old: forget
        cand_boxes = [Track(tag="?", kind=c["kind"], cls=c["cls"], box=c["box"], conf=c["conf"],
                            first_seen=c["first"], last_seen=c["last"]) for c in self._cands]
        cm = _match(cand_boxes, rest, self.min_iou)
        cands = []
        for ci, di in cm.items():
            c, d = self._cands[ci], rest[di]
            c = dict(c, cls=d.cls, box=d.box, conf=d.conf, last=t, hits=c["hits"] + 1)
            if c["hits"] >= self.confirm_hits:
                out.append(Track(tag=self._tag_for(c["kind"], c["box"], t), kind=c["kind"], cls=c["cls"], box=c["box"],
                                 conf=c["conf"], first_seen=c["first"], last_seen=t))
            else:
                cands.append(c)
        for ci, c in enumerate(self._cands):
            if ci not in cm and 0 <= t - c["first"] <= self.confirm_s:
                cands.append(c)
        for di, d in enumerate(rest):
            if di not in set(cm.values()):
                if self.confirm_hits <= 1:
                    out.append(Track(tag=self._tag_for(d.kind, d.box, t), kind=d.kind, cls=d.cls, box=d.box,
                                     conf=d.conf, first_seen=t, last_seen=t))
                else:
                    cands.append({"kind": d.kind, "cls": d.cls, "box": d.box, "conf": d.conf,
                                  "first": t, "last": t, "hits": 1})
        self._parts = out
        self._cands = [c for c in cands if t - c["first"] <= self.confirm_s]
        return tuple(out)


class EvidenceTracker(IouTracker):
    """P-61, off by default: follows weak boxes too, but shows a part only while its average confidence over about tau
    seconds is at least `cut`. A frame without the part counts as 0. Tag numbers are given when a part is first shown."""

    def __init__(self, cut: float = 0.45, tau: float = 1.0, **kw) -> None:
        super().__init__(**kw)
        self.cut, self.tau = cut, tau
        self._mean: dict[str, float] = {}
        self._name: dict[str, str] = {}
        self._count: dict[str, int] = {}
        self._last: float | None = None

    def reset(self) -> None:
        super().reset()
        self._mean, self._name, self._count, self._last = {}, {}, {}, None

    def update(self, detections: Sequence[Detection], t: float) -> tuple[Track, ...]:
        a = 1.0 if self._last is None else min(1.0, max(0.0, t - self._last) / self.tau)
        self._last, mean, out = t, {}, []
        for p in super().update(detections, t):
            c = 0.0 if p.held else p.conf
            old = self._mean.get(p.tag)
            mean[p.tag] = c if old is None else old + a * (c - old)
            if mean[p.tag] >= self.cut:
                if p.tag not in self._name:
                    letter = tag_letter(p.kind)
                    self._count[letter] = self._count.get(letter, 0) + 1
                    self._name[p.tag] = f"{letter}{self._count[letter]}"
                out.append(replace(p, tag=self._name[p.tag]))
        self._mean = mean
        return tuple(out)

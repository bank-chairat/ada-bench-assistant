"""SceneMemory: what Ada has seen so far, so questions can be about parts that left the frame (D6).

The fast loop calls update() every frame; the slow loop (questions) calls snapshot(). A lock keeps the two apart,
and snapshot() returns copies, so an answer is built from the memory *as it was when the question came in*.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, replace
from typing import Sequence

from ada.records import Box, Track


@dataclass(frozen=True)
class Memory:
    """One part Ada has seen: tag, kind, when, how sure at best, and where it was last."""
    tag: str
    kind: str
    first_seen: float
    last_seen: float
    best_conf: float
    box: Box
    conf: float = 0.0      # how sure in the latest frame: the number the parts strip shows


class SceneMemory:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._parts: dict[str, Memory] = {}
        self.frame_size: tuple[int, int] = (0, 0)   # (width, height) of the frames the boxes are in
        self._image = None                          # the newest frame without overlay, for a look at one part

    def update(self, tracks: Sequence[Track], t: float, frame_size: tuple[int, int] | None = None, image=None) -> None:
        with self._lock:
            if frame_size:
                self.frame_size = frame_size
            if image is not None:
                self._image = image
            for tr in tracks:
                if tr.held:
                    continue
                old = self._parts.get(tr.tag)
                if old is None:
                    self._parts[tr.tag] = Memory(tr.tag, tr.kind, t, t, tr.conf, tr.box, tr.conf)
                else:
                    self._parts[tr.tag] = replace(old, last_seen=t, best_conf=max(old.best_conf, tr.conf), box=tr.box,
                                                  conf=tr.conf)

    def clear(self) -> None:
        with self._lock:
            self._parts = {}
            self._image = None

    def image(self):
        """The newest frame (no boxes drawn), or None."""
        with self._lock:
            return self._image

    def snapshot(self) -> tuple[list[Memory], tuple[int, int]]:
        with self._lock:
            return list(self._parts.values()), self.frame_size

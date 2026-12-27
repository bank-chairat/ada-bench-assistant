"""Data records: plain containers that carry information between Ada's parts (DESIGN.md, Classes).

Records hold data only; they contain no logic about detecting, tracking or drawing.
Detection, Track and Scene are frozen (cannot be changed after creation), so a Scene copied
for the slow loop can never be changed by the fast loop afterwards (D5, snapshot).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class Box:
    """A rectangle in pixels: top-left corner (x, y), width w, height h."""
    x: float
    y: float
    w: float
    h: float

    def __post_init__(self) -> None:
        if self.w < 0 or self.h < 0:
            raise ValueError(f"Box width and height must be >= 0, got w={self.w}, h={self.h}")

    @property
    def area(self) -> float:
        return self.w * self.h

    @property
    def center(self) -> tuple[float, float]:
        return (self.x + self.w / 2, self.y + self.h / 2)


@dataclass(frozen=True)
class Frame:
    """One video frame and what we know about it.

    t          video time in seconds (from the source's clock)
    index      frame number in the source (0, 1, 2, ...)
    image      the picture: a NumPy array, height x width x 3 (OpenCV uses BGR order)
    steadiness how little the picture changed since the last frame (None until measured, D12)
    quality    sharpness score (None until measured, D12)
    frozen     True if this is a repeat of the previous frame (paused video, D12)
    edited     True if the source marked this moment as an edit (jump cut, zoom, overlay, D11)
    """
    t: float
    index: int
    image: np.ndarray = field(repr=False)
    steadiness: Optional[float] = None
    quality: Optional[float] = None
    frozen: bool = False
    edited: bool = False

    def __post_init__(self) -> None:
        if self.t < 0:
            raise ValueError(f"Frame time must be >= 0, got {self.t}")
        if self.image.ndim != 3 or self.image.shape[2] != 3:
            raise ValueError(f"Frame image must be H x W x 3, got shape {self.image.shape}")

    @property
    def height(self) -> int:
        return int(self.image.shape[0])

    @property
    def width(self) -> int:
        return int(self.image.shape[1])


def _check_confidence(conf: float) -> None:
    if not 0.0 <= conf <= 1.0:
        raise ValueError(f"Confidence must be between 0 and 1, got {conf}")


@dataclass(frozen=True)
class Detection:
    """One part found by the Detector in one frame.

    cls   the dataset's class name, e.g. "Resistor" or "Arduino-Uno"
    kind  the catalog kind shown to the user, e.g. "resistor" (from LabelMapper)
    """
    cls: str
    kind: str
    box: Box
    conf: float

    def __post_init__(self) -> None:
        _check_confidence(self.conf)


@dataclass(frozen=True)
class Track:
    """One part followed across frames by the Tracker.

    tag        steady name shown on screen, e.g. "R1" (D8)
    value      e.g. "10k", only when readable (D4); None otherwise
    first_seen video time the part first appeared
    last_seen  video time the part was last seen
    held       True if the detector missed it in this frame and it is kept at its last place (D45)
    """
    tag: str
    kind: str
    cls: str
    box: Box
    conf: float
    first_seen: float
    last_seen: float
    value: Optional[str] = None
    held: bool = False

    def __post_init__(self) -> None:
        _check_confidence(self.conf)
        if self.last_seen < self.first_seen:
            raise ValueError("last_seen must not be earlier than first_seen")

    @property
    def label(self) -> str:
        """Text drawn on screen, e.g. 'R1 · resistor' or 'R1 · resistor 10k'."""
        text = f"{self.tag} · {self.kind}"
        return f"{text} {self.value}" if self.value else text


@dataclass(frozen=True)
class Scene:
    """Everything on screen at one moment: the time and the tracks."""
    t: float
    tracks: tuple[Track, ...] = ()

    def find(self, tag: str) -> Optional[Track]:
        """The track with this tag, or None."""
        return next((tr for tr in self.tracks if tr.tag == tag), None)

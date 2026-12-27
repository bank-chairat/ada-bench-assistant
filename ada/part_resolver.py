"""PartResolver: which part (or kind) a question is about (DESIGN slow loop step 2; D6, D12).

Rules, in order:
  1. A tag in the question ("U5", "r2") -> that part, if Ada has seen it.
  2. "this" / "that" / "it" -> the part on screen now nearest the frame centre (D12), skipping big boards and
     breadboards unless nothing else is on screen.
  3. A kind word ("chip", "LEDs", "resistor") -> that kind (all parts of it).
Returns a Resolution; `reason` says which rule fired, so the log shows why Ada picked a part.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from ada.scene_memory import Memory

KIND_WORDS = {
    "resistor": "resistor", "resistors": "resistor",
    "potentiometer": "potentiometer", "pot": "potentiometer", "trimmer": "potentiometer",
    "capacitor": "capacitor", "capacitors": "capacitor", "cap": "capacitor", "caps": "capacitor",
    "diode": "diode", "diodes": "diode",
    "led": "LED", "leds": "LED", "light": "LED", "lights": "LED",
    "transistor": "transistor", "transistors": "transistor",
    "chip": "chip", "chips": "chip", "ic": "chip", "ics": "chip",
    "inductor": "inductor", "inductors": "inductor", "coil": "inductor",
    "fuse": "fuse", "switch": "switch", "switches": "switch", "button": "switch", "buttons": "switch",
    "battery": "battery", "batteries": "battery", "buzzer": "buzzer", "speaker": "buzzer",
    "motor": "motor", "motors": "motor", "servo": "motor",
    "board": "board/module", "boards": "board/module", "module": "board/module", "arduino": "board/module",
    "breadboard": "breadboard", "breadboards": "breadboard",
}
BIG = {"breadboard", "board/module"}
THIS_WORDS = {"this", "that", "it", "this one", "that one"}


@dataclass
class Resolution:
    tags: list[str] = field(default_factory=list)   # specific parts
    kind: Optional[str] = None                       # a kind, when the question is about a kind
    reason: str = "none"


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9/]+", text.lower())


def resolve(question: str, parts: list[Memory], frame_size: tuple[int, int], now: float,
            on_screen_s: float = 1.0) -> Resolution:
    seen = {p.tag.lower(): p for p in parts}
    ws = words(question)
    tags = [seen[w].tag for w in ws if w in seen]
    if tags:
        return Resolution(tags=tags, reason="tag")
    if any(w in ("this", "that", "it") for w in ws):
        on_screen = [p for p in parts if now - p.last_seen <= on_screen_s]
        small = [p for p in on_screen if p.kind not in BIG] or on_screen
        if small:
            cx, cy = frame_size[0] / 2, frame_size[1] / 2
            best = min(small, key=lambda p: (p.box.x + p.box.w / 2 - cx) ** 2 + (p.box.y + p.box.h / 2 - cy) ** 2)
            return Resolution(tags=[best.tag], reason="nearest_centre")
    for w in ws:
        if w in KIND_WORDS:
            return Resolution(kind=KIND_WORDS[w], reason="kind_word")
    return Resolution()

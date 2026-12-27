"""AnswerWriter, step 1: rule answers about the scene (D13's template writer, kept later as Fake and baseline).

Answers only from what the detector found, and says so: "I can see", never "there is". Questions about what a
part *does* go to the knowledge base (RAG, step 2); until that exists Ada says it has no notes yet.
"""
from __future__ import annotations

from collections import Counter

from ada.part_resolver import BIG, Resolution, words
from ada.scene_memory import Memory

CAVEAT = "I often miss small parts, so there may be more."
PLURAL = {"switch": "switches", "battery": "batteries", "board/module": "boards"}
SINGULAR = {"board/module": "board"}


def plural(kind: str, n: int) -> str:
    return SINGULAR.get(kind, kind) if n == 1 else PLURAL.get(kind, kind + "s")


def say_parts(parts: list[Memory]) -> str:
    c = Counter(p.kind for p in parts)
    order = sorted(c, key=lambda k: (k not in BIG, -c[k], k))
    return ", ".join(f"{c[k]} {plural(k, c[k])}" for k in order)


UNSURE_BELOW = 0.5   # under this the detector is guessing: "might be" instead of "looks like"


def article(word: str) -> str:
    return "an" if word[:1].lower() in "aeiou" or word.upper() == "LED" else "a"


def intro(p: Memory, frame_size: tuple[int, int], gone: bool, name: str | None = None) -> str:
    """The plain opening line about one part, with no percentages (Bank, 2026-12-19: "make it more natural").
    "A1 looks like an Arduino Uno, at the bottom middle." / "R3 might be a resistor, last seen at 12 s." """
    conf = p.conf or p.best_conf
    what = name or plural(p.kind, 1)
    verb = "looks like" if conf >= UNSURE_BELOW or name else "might be"
    place = f", last seen at {p.last_seen:.0f} s" if gone else f", at the {where(p, frame_size)}"
    return f"{p.tag} {verb} {article(what)} {what}{place}."


def where(p: Memory, frame_size: tuple[int, int]) -> str:
    w, h = frame_size
    if not w or not h:
        return ""
    cx, cy = (p.box.x + p.box.w / 2) / w, (p.box.y + p.box.h / 2) / h
    col = "left" if cx < 0.33 else "right" if cx > 0.67 else "middle"
    row = "top" if cy < 0.33 else "bottom" if cy > 0.67 else ""
    return f"{row} {col}".strip() if row or col != "middle" else "centre"


def answer(question: str, res: Resolution, parts: list[Memory], frame_size: tuple[int, int], now: float,
           on_screen_s: float = 1.0) -> dict:
    """Returns {"text", "kind": scene|part|unsure, "tags"}; 'part' questions will go to RAG in step 2."""
    ws = set(words(question))
    on_screen = [p for p in parts if now - p.last_seen <= on_screen_s]
    asks_what_does = bool(ws & {"does", "do", "used", "work", "works", "datasheet", "max", "maximum", "pin", "pins",
                                "voltage", "current", "rating", "value", "how", "why", "which", "leg", "legs",
                                "wire", "connect", "code", "color", "colour", "polarity", "resistor"} - {"many"}) \
        and not ws & {"many", "count", "where", "see", "screen", "bench", "there", "list"}

    if res.tags:
        p = next(m for m in parts if m.tag == res.tags[0])
        gone = now - p.last_seen > on_screen_s
        base = intro(p, frame_size, gone)
        if asks_what_does:
            return {"text": base, "kind": "part", "tags": res.tags}
        return {"text": base, "kind": "scene", "tags": res.tags}

    if res.kind and asks_what_does:
        return {"text": "", "kind": "part", "tags": []}
    if res.kind:
        mine = [p for p in on_screen if p.kind == res.kind]
        if ws & {"many", "count", "number"}:
            n = len(mine)
            return {"text": f"I can see {n} {plural(res.kind, n)} right now. {CAVEAT}", "kind": "scene",
                    "tags": [p.tag for p in mine]}
        if not mine:
            ever = [p for p in parts if p.kind == res.kind]
            if ever:
                last = max(ever, key=lambda p: p.last_seen)
                return {"text": f"I don't see a {plural(res.kind, 1)} right now. I last saw {last.tag} at {last.last_seen:.0f} s.",
                        "kind": "scene", "tags": [last.tag]}
            return {"text": f"I haven't seen a {plural(res.kind, 1)} yet. It may be there and I missed it.", "kind": "unsure",
                    "tags": []}
        places = "; ".join(f"{p.tag} at the {where(p, frame_size)}" for p in mine[:6])
        return {"text": f"I can see {len(mine)} {plural(res.kind, len(mine))}: {places}.", "kind": "scene",
                "tags": [p.tag for p in mine]}

    if asks_what_does:
        return {"text": "", "kind": "part", "tags": []}
    if ws & {"what", "see", "bench", "screen", "there", "list", "parts"}:
        if not on_screen:
            return {"text": "I don't see any parts right now.", "kind": "scene", "tags": []}
        return {"text": f"I can see {say_parts(on_screen)}. {CAVEAT}", "kind": "scene",
                "tags": [p.tag for p in on_screen]}

    if asks_what_does:
        return {"text": "", "kind": "part", "tags": []}
    return {"text": "I'm not sure what you mean. Try 'what do you see?', 'how many LEDs?', 'what is this?' "
                    "or a tag like 'what is U5?'.", "kind": "unsure", "tags": []}

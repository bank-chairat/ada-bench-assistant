"""Look at a part's picture to name it more exactly than the detector's kind (P-42).

The detector only knows kinds: "board/module" covers an Arduino Uno and a sonar module alike, so "what does A1 do?"
got the generic module note. Before searching the notes, Ada crops the part from the frame and asks the vision
model which of a few names it is.

The model picks from a fixed list per kind and may answer "can't tell". Free naming was tried by hand on 2026-12-18:
Qwen 3.5 4B read "TIP31" correctly but also invented "two diodes" that were jumper wire ends. A short list keeps
the answer to names Ada has notes for (or names that tell it to say "not sure"), and anything else counts as no name.
"""
from __future__ import annotations

import base64
import json
import queue
import re
import threading
import urllib.request

import cv2
import numpy as np

from ada.rag_writer import NUM_CTX

# kind -> names the model may choose. The last entries mean "no exact name": the answer then stays generic.
# P-43: P-42 had no place for look-alikes, so a Duemilanove, a Mega, a motor driver and a Raspberry Pi were all called
# "Arduino Uno". The list now has places for them, and the prompt says a wrong name is worse than "can't tell".
CHOICES = {
    "board/module": ["Arduino Uno", "Arduino Nano", "Arduino Mega", "another Arduino board", "ESP32 board",
                     "Raspberry Pi", "sensor, display or driver module", "shield or other board"],
    "chip": ["555 timer", "ATmega328P", "another chip"],
}
# Names Ada may say. P-43: "Arduino Uno" held (5/5 Unos, 0 of 113 other boards), but "Arduino Nano" was right 1 time in
# 8, "ESP32 board" 0 in 4 (ESP8266 modules and others) and "555 timer" 0 in 2 (28-pin chips). Those stay on the list,
# so look-alikes have somewhere to go, but choosing them gives no name. ATmega328P was right 14 times in P-42.
NAMED = {"Arduino Uno", "ATmega328P"}
HINTS = {
    "board/module": ("another Arduino board means an Arduino that is not an Uno, Nano or Mega, such as a Duemilanove, "
                     "Leonardo, Micro or Pro Mini. Pick Arduino Uno only if UNO is printed on it or you are sure."),
    "chip": "Pick a name only if you can read it on the chip.",
}
MARGIN = 0.10      # crop a little around the box, so the board's edge and printing are in the picture
MAX_SIDE = 512     # the vision model does not need more, and smaller is faster


def crop_jpeg(image: np.ndarray, box, margin: float = MARGIN) -> bytes | None:
    """The part's box from the frame, with a margin, at most MAX_SIDE px, as JPEG bytes."""
    if image is None:
        return None
    h, w = image.shape[:2]
    mx, my = box.w * margin, box.h * margin
    x1, y1 = max(0, int(box.x - mx)), max(0, int(box.y - my))
    x2, y2 = min(w, int(box.x + box.w + mx)), min(h, int(box.y + box.h + my))
    if x2 - x1 < 16 or y2 - y1 < 16:
        return None
    crop = image[y1:y2, x1:x2]
    s = MAX_SIDE / max(crop.shape[:2])
    if s < 1:
        crop = cv2.resize(crop, (int(crop.shape[1] * s), int(crop.shape[0] * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes() if ok else None


def prompt_for(kind: str) -> str:
    options = CHOICES[kind] + ["can't tell"]
    listed = "\n".join(f"- {o}" for o in options)
    return (f"This photo shows one electronics part that a detector called a {kind}. Which one of these is it?\n"
            f"{listed}\n{HINTS[kind]} A wrong name is worse than no name. Answer with exactly one line from the "
            f"list and nothing else. If the printing or shape does not make it clear, answer: can't tell")


def parse(reply: str, kind: str) -> str | None:
    """The chosen name, or None for "can't tell", a no-name choice, or anything not on the list."""
    text = reply.strip().lower().strip(" .-*\"'")
    for name in sorted(CHOICES[kind], key=len, reverse=True):     # longest first: "Arduino Uno" before "Arduino"
        if re.search(rf"\b{re.escape(name.lower())}\b", text):
            return name if name in NAMED else None
    return None


class OllamaVision:
    def __init__(self, model: str = "qwen3.5:4b", url: str = "http://127.0.0.1:11434", timeout: float = 120,
                 num_ctx: int | None = NUM_CTX):
        """num_ctx must be the writer's, or Ollama reloads the model between a look and an answer (P-51)."""
        self.model, self.url, self.timeout, self.num_ctx = model, url, timeout, num_ctx

    def ask(self, prompt: str, jpeg: bytes, system: str | None = None) -> str:
        """system is sent before the picture; Ollama can reuse it from the last look, which is faster (P-77)."""
        first = [{"role": "system", "content": system}] if system else []
        body = {"model": self.model, "stream": False, "think": False, "keep_alive": "30m",
                "options": {"temperature": 0.0, "num_predict": 12, **({"num_ctx": self.num_ctx} if self.num_ctx else {})},
                "messages": [*first, {"role": "user", "content": prompt, "images": [base64.b64encode(jpeg).decode()]}]}
        req = urllib.request.Request(f"{self.url}/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())["message"]["content"]


class FakeVision:
    """Answers with a fixed reply (tests)."""

    def __init__(self, reply: str = "can't tell") -> None:
        self.reply, self.calls = reply, 0

    def ask(self, prompt: str, jpeg: bytes) -> str:
        self.calls += 1
        return self.reply


class Identifier:
    """Names a part once per tag and remembers it (a part keeps its tag while it is on screen); cleared on restart.

    Looks can start in the background as soon as a board or chip appears (prelook), so the name is usually ready
    before anyone asks. A question about a part whose look is still running waits for that look instead of asking
    again. A restart bumps the generation, so a look that started before it cannot store a name under a reused tag."""

    WAIT_S = 30.0     # how long a question waits for a look that is already running

    def __init__(self, vision, background: bool = True) -> None:
        self.vision = vision
        self._names: dict[str, str | None] = {}
        self._pending: dict[str, threading.Event] = {}
        self._lock = threading.Lock()
        self._gen = 0
        self._jobs: queue.Queue | None = queue.Queue() if background else None
        if background:
            threading.Thread(target=self._worker, daemon=True).start()

    def known(self, tag: str) -> str | None:
        """The name already found for this tag, if any (no look needed)."""
        with self._lock:
            return self._names.get(tag)

    def wants(self, tag: str, kind: str) -> bool:
        with self._lock:
            return kind in CHOICES and tag not in self._names and tag not in self._pending

    def prelook(self, tag: str, kind: str, image, box) -> bool:
        """Start a look in the background. True if one was started."""
        if self._jobs is None:
            return False
        jpeg = crop_jpeg(image, box)
        with self._lock:
            if jpeg is None or kind not in CHOICES or tag in self._names or tag in self._pending:
                return False
            self._pending[tag] = threading.Event()
            gen = self._gen
        self._jobs.put((tag, kind, jpeg, gen))
        return True

    def _worker(self) -> None:
        while True:
            tag, kind, jpeg, gen = self._jobs.get()
            self._look(tag, kind, jpeg, gen)

    def _look(self, tag, kind, jpeg, gen) -> str:
        try:
            reply = self.vision.ask(prompt_for(kind), jpeg)
            name = parse(reply, kind)
        except Exception as e:           # vision model offline: no name, and a later question may try again
            reply, name = f"error: {e}", None
        with self._lock:
            ev = self._pending.pop(tag, None)
            if gen == self._gen and not reply.startswith("error"):
                self._names[tag] = name
        if ev:
            ev.set()
        return reply

    def name(self, tag: str, kind: str, image, box) -> tuple[str | None, str]:
        """(name or None, how: cached | waited | asked: reply | skipped reason)."""
        if kind not in CHOICES:
            return None, "kind has no list"
        with self._lock:
            if tag in self._names:
                return self._names[tag], "cached"
            ev = self._pending.get(tag)
        if ev is not None:                       # a background look is running: wait for it
            ev.wait(self.WAIT_S)
            with self._lock:
                if tag in self._names:
                    return self._names[tag], "waited"
            return None, "waited, no name"
        jpeg = crop_jpeg(image, box)
        if jpeg is None:
            return None, "no picture"
        with self._lock:
            self._pending[tag] = threading.Event()
            gen = self._gen
        reply = self._look(tag, kind, jpeg, gen)
        if reply.startswith("error"):
            raise OSError(reply)
        with self._lock:
            return self._names.get(tag), f"asked: {reply.strip()[:60]}"

    def clear(self) -> None:
        with self._lock:
            self._gen += 1
            self._names = {}
            for ev in self._pending.values():
                ev.set()
            self._pending = {}

"""QuestionLoop: the slow loop (D5). Runs in its own thread so a slow answer never stalls the video.

ask() is called from the fast loop when the page sends a question; the thread takes a snapshot of the scene
memory *at the moment asked* (D6), resolves which part is meant, writes an answer, sends it to the page and logs
every stage (D10): question -> resolve -> answer.
"""
from __future__ import annotations

import queue
import threading
import time

from ada import answer_writer
from ada.part_resolver import resolve
from ada.scene_memory import SceneMemory


class QuestionLoop:
    def __init__(self, memory: SceneMemory, view, log, threaded: bool = True) -> None:
        self.memory, self.view, self.log = memory, view, log
        self._q: queue.Queue = queue.Queue()
        self._generation = 0          # bumped by flush(); answers from an older generation are thrown away
        self._thread = threading.Thread(target=self._run, daemon=True) if threaded else None
        if self._thread:
            self._thread.start()

    def ask(self, text: str, t: float) -> None:
        parts, size = self.memory.snapshot()           # frozen at the moment asked
        item = (text.strip()[:500], t, parts, size, self._generation)
        if self._thread:
            self._q.put(item)
        else:
            self._answer(*item)

    def flush(self) -> None:
        """Play again: drop waiting questions and any answer still being written."""
        self._generation += 1
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break

    def _run(self) -> None:
        while True:
            self._answer(*self._q.get())

    def _answer(self, text: str, t: float, parts, size, generation: int = 0) -> None:
        start = time.monotonic()
        res = resolve(text, parts, size, t)
        ans = answer_writer.answer(text, res, parts, size, t)
        ms = round((time.monotonic() - start) * 1000, 2)
        if generation != self._generation:
            return
        self.log.log("question", t=round(t, 3), text=text, resolve={"tags": res.tags, "kind": res.kind,
                     "reason": res.reason}, answer=ans, ms=ms)
        self.view.publish_json({"type": "answer", "question": text, "text": ans["text"], "tags": ans["tags"],
                                "t": round(t, 2)})

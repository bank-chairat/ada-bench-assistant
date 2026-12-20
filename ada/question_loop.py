"""QuestionLoop: the slow loop (D5). Runs in its own thread so a slow answer never stalls the video.

ask() is called from the fast loop when the page sends a question; the thread takes a snapshot of the scene
memory *at the moment asked* (D6), resolves which part is meant, writes an answer, sends it to the page and logs
every stage (D10): question -> resolve -> answer.
"""
from __future__ import annotations

import queue
import threading
import time

from ada import answer_writer, colour_code, rag_writer
from ada.part_resolver import resolve
from ada.scene_memory import SceneMemory


def article(name: str) -> str:
    return "an" if name[:1].lower() in "aeiou" else "a"


class QuestionLoop:
    def __init__(self, memory: SceneMemory, view, log, threaded: bool = True, kb=None, writer=None,
                 identifier=None) -> None:
        """kb + writer: step 2 (RAG) for questions about what a part does; without them Ada says it has no notes.
        identifier: looks at a tagged board or chip to name it exactly before searching the notes (P-42)."""
        self.memory, self.view, self.log = memory, view, log
        self.kb, self.writer, self.identifier = kb, writer, identifier
        self._q: queue.Queue = queue.Queue()
        self._generation = 0          # bumped by flush(); answers from an older generation are thrown away
        self._next_qid = 0            # every question gets an id, so a thumbs up/down can be matched to it
        self._thread = threading.Thread(target=self._run, daemon=True) if threaded else None
        if self._thread:
            self._thread.start()

    def ask(self, text: str, t: float) -> None:
        parts, size = self.memory.snapshot()           # frozen at the moment asked
        image = self.memory.image()
        self._next_qid += 1
        item = (text.strip()[:500], t, parts, size, self._generation, self._next_qid, image)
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

    PRELOOK_AFTER_S = 3.0   # K-39: only parts that stay; on a live camera, one-off boxes made the video stutter

    def prelook(self, tracks, image, t: float | None = None) -> None:
        """Boards and chips that have stayed on screen get looked at in the background, before anyone asks."""
        if self.identifier is None or not hasattr(self.identifier, "prelook"):
            return
        for tr in tracks:
            settled = t is None or t - tr.first_seen >= self.PRELOOK_AFTER_S
            if settled and not tr.held and tr.conf >= 0.5 and self.identifier.wants(tr.tag, tr.kind):
                self.identifier.prelook(tr.tag, tr.kind, image, tr.box)

    def forget_names(self) -> None:
        if self.identifier:
            self.identifier.clear()

    def _answer(self, text: str, t: float, parts, size, generation: int = 0, qid: int = 0, image=None) -> None:
        start = time.monotonic()
        res = resolve(text, parts, size, t)
        ans = answer_writer.answer(text, res, parts, size, t)
        rag = None
        decoded = colour_code.decode(text)
        if decoded:                      # colour bands: exact by rule, never by the language model (P-40)
            ans = {"text": decoded, "kind": "rule", "tags": [], "sources": [{"n": 1, "source": colour_code.SOURCE}]}
        elif ans["kind"] == "part":
            if self.kb is not None and self.writer is not None:
                ans, rag = self._rag(text, res, parts, ans, qid, image, t, size)
            elif not ans["text"]:
                ans = dict(ans, text="I have no notes to answer that yet (the knowledge base is off).")
        ms = round((time.monotonic() - start) * 1000, 2)
        if generation != self._generation:
            return
        self.log.log("question", qid=qid, t=round(t, 3), text=text, resolve={"tags": res.tags, "kind": res.kind,
                     "reason": res.reason}, answer=ans, rag=rag, ms=ms)
        self.view.publish_json({"type": "answer", "qid": qid, "question": text, "text": ans["text"], "tags": ans["tags"],
                                "sources": ans.get("sources", []), "t": round(t, 2)})

    def _drafter(self, qid: int):
        """Send the answer-so-far to the page at most every 0.3 s, marked as a draft (not yet checked)."""
        last = [0.0]

        def on_text(text: str) -> None:
            now = time.monotonic()
            if now - last[0] >= 0.3:
                last[0] = now
                self.view.publish_json({"type": "draft", "qid": qid, "text": text})
        return on_text

    def _rag(self, text, res, parts, ans, qid: int = 0, image=None, t: float | None = None, size=(0, 0)):
        """(Look ->) retrieve -> write -> check (D13). Returns the answer and a log record of every stage."""
        kind = res.kind
        part_line = "not identified"
        query = text
        name, look = None, None
        if res.tags:
            p = next(m for m in parts if m.tag == res.tags[0])
            kind = p.kind
            on_screen = t is None or t - p.last_seen <= 1.0
            if self.identifier is not None and on_screen:
                t_look = time.monotonic()
                try:
                    name, how = self.identifier.name(p.tag, p.kind, image, p.box)
                except Exception as e:        # vision model offline: answer without the look
                    name, how = None, f"error: {e}"
                look = {"name": name, "how": how, "ms": round((time.monotonic() - t_look) * 1000, 1)}
            elif self.identifier is not None and hasattr(self.identifier, "known"):
                name = self.identifier.known(p.tag)     # off screen: no new look, but a name found earlier still holds
                look = {"name": name, "how": "known, part off screen", "ms": 0.0}
            what = name or p.kind
            sure = "fairly sure" if (p.conf or p.best_conf) >= answer_writer.UNSURE_BELOW else "not sure"
            part_line = f"{p.tag}, detected as a {p.kind} (the detector is {sure})"
            if name:
                part_line += (f"; a look at the picture says it is {article(name)} {name}, so answer from the "
                              f"{name} passage first")
                ans = dict(ans, text=answer_writer.intro(p, size, not on_screen, name))
            query = text.replace(p.tag, what).replace(p.tag.lower(), what)
        elif kind:
            part_line = f"a {kind} (from the question)"
        rec = {"query": query, "kind": kind, "look": look}
        t0 = time.monotonic()
        try:
            hits = self.kb.search(query, k=3, kind=kind)
        except Exception as e:  # Ollama not running, etc.
            rec["error"] = f"search: {e}"
            return dict(ans, text="My knowledge base is offline (is Ollama running?)."), rec
        rec["retrieved"] = [{"source": c.source, "score": round(s, 3)} for s, c in hits]
        rec["search_ms"] = round((time.monotonic() - t0) * 1000, 1)
        passages = [c.text for _, c in hits]
        asked = text
        if res.tags:
            asked = text.replace(p.tag, f"{p.tag} (the {name or p.kind})", 1)
        prompt = rag_writer.build_prompt(asked, part_line, passages)
        t1 = time.monotonic()
        try:
            wiring = rag_writer.is_wiring(text)
            rec["wiring"] = wiring
            raw = self.writer.write(prompt, on_text=self._drafter(qid), wiring=wiring)
        except Exception as e:
            rec["error"] = f"write: {e}"
            return dict(ans, text="The language model is offline (is Ollama running?)."), rec
        rec["write_ms"] = round((time.monotonic() - t1) * 1000, 1)
        ok, why = rag_writer.check(raw, passages, text)
        rec.update(raw=raw, check=why)
        prefix = f"{ans['text']} " if ans["text"] else ""
        if ok:
            final = prefix + raw
        else:
            final = prefix + "I'm not sure: my draft answer had something my notes don't back up."
        sources = rag_writer.cited_sources(raw if ok else "", [c.source for _, c in hits])
        return dict(ans, text=final, sources=sources), rec

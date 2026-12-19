"""RagWriter: the "G" in RAG, plus D13's AnswerChecker (D58 step 2, slow loop step 4).

The model sees only: what the detector says the part is, and the retrieved passages, numbered [1] [2] [3].
It must answer from them and cite them. AnswerChecker then refuses any number that does not appear in a
passage (a made-up value is the worst kind of wrong answer on a bench) and any answer with no citation.
"""
from __future__ import annotations

import json
import re
import urllib.request

SYSTEM = ("You are Ada, a bench assistant for electronics. Answer the user's question in at most three short "
          "sentences, using ONLY the numbered passages. Cite the passages you used like [1]. If the passages do not "
          "contain the answer, say exactly: I'm not sure, my notes don't cover that. Do not add facts or numbers "
          "that are not in the passages. Short tags such as A1, U5 or D6 are names Ada gave to parts it sees on the "
          "bench: the line 'Part on the bench' says what that tag is, so answer about that kind of part.")


def build_prompt(question: str, part_line: str, passages: list[str]) -> str:
    numbered = "\n".join(f"[{i + 1}] {p}" for i, p in enumerate(passages))
    return f"Part on the bench: {part_line}\n\nPassages:\n{numbered}\n\nQuestion: {question}"


class OllamaWriter:
    def __init__(self, model: str = "qwen3.5:4b", url: str = "http://127.0.0.1:11434", timeout: float = 120):
        self.model, self.url, self.timeout = model, url, timeout

    def write(self, prompt: str) -> str:
        body = {"model": self.model, "stream": False, "think": False, "options": {"temperature": 0.1, "num_ctx": 4096},
                "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]}
        req = urllib.request.Request(f"{self.url}/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.load(r)["message"]["content"].strip()


class FakeWriter:
    """Answers with the first sentence of passage 1 and cites it (tests, and a no-model baseline)."""

    def write(self, prompt: str) -> str:
        m = re.search(r"^\[1\] (.+?[.!?])(\s|$)", prompt, re.M)
        return f"{m.group(1)} [1]" if m else "I'm not sure, my notes don't cover that."


NUM = re.compile(r"\d+(?:[.,]\d+)?")


def check(answer: str, passages: list[str], question: str = "") -> tuple[bool, str]:
    """(ok, reason). Every number in the answer must appear in a passage or the question; a citation is required
    unless the model said it is not sure."""
    if answer.startswith("I'm not sure"):
        return True, "unsure"
    allowed = set(NUM.findall(" ".join(passages) + " " + question))
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    numbers = [n for n in NUM.findall(re.sub(r"\[\d+\]", "", answer))]
    bad = [n for n in numbers if n not in allowed]
    if bad:
        return False, f"numbers not in the passages: {', '.join(bad)}"
    if not cited or any(c < 1 or c > len(passages) for c in cited):
        return False, "no valid citation"
    return True, "ok"

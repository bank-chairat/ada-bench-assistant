"""RagWriter: the "G" in RAG, plus D13's AnswerChecker (D58 step 2, slow loop step 4).

The model sees only: what the detector says the part is, and the retrieved passages, numbered [1] [2] [3].
It must answer from them and cite them. AnswerChecker then refuses any number that does not appear in a
passage (a made-up value is the worst kind of wrong answer on a bench) and any answer with no citation.
"""
from __future__ import annotations

import json
import re
import urllib.request

SYSTEM = ("You are Ada, a bench assistant for electronics. Answer the user's question in one or two short "
          "sentences (the shorter the better at a bench), using ONLY the numbered passages. Cite the passages you used like [1]. If the passages do not "
          "contain the answer, say exactly: I'm not sure, my notes don't cover that. If the question asks for a value of "
          "one exact part (such as the maximum current of a 2N2222) and the passages only describe that kind of part "
          "in general, start with exactly: I'm not sure, that depends on the exact part and my notes don't give it. "
          "Then you may add one cited sentence from the passages that still helps. Do not add facts or numbers "
          "that are not in the passages. Short tags such as A1, U5 or D6 are names Ada gave to parts it sees on the "
          "bench: the line 'Part on the bench' says what that tag is, so answer about that kind of part. The user already sees 'D1 looks like an LED': do not say again what the "
          "part is, start straight with the answer.")


def cited_sources(answer: str, sources: list[str]) -> list[dict]:
    """Only the passages the answer cites, with their own numbers, so [3] in the text still means the third passage.
    A 'not sure' answer (or one the checker refused) cites nothing and gets no sources."""
    used = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer) if 1 <= int(n) <= len(sources)})
    return [{"n": n, "source": sources[n - 1]} for n in used]


def build_prompt(question: str, part_line: str, passages: list[str]) -> str:
    numbered = "\n".join(f"[{i + 1}] {p}" for i, p in enumerate(passages))
    return f"Part on the bench: {part_line}\n\nPassages:\n{numbered}\n\nQuestion: {question}"


# Keep the model in memory between questions; loading it from disk again costs 10 to 40 s on an 8 GB Mac.
KEEP_ALIVE = "30m"
# Writing is most of the wait (about 0.1 s per word piece on an M1 with the 4B), so answers are capped: two short
# sentences fit well inside this.
MAX_TOKENS = 120


class OllamaWriter:
    def __init__(self, model: str = "qwen3.5:4b", url: str = "http://127.0.0.1:11434", timeout: float = 120):
        self.model, self.url, self.timeout = model, url, timeout

    def write(self, prompt: str, on_text=None) -> str:
        """The whole answer. on_text(text_so_far) is called as words arrive (streaming), so the page can show a
        draft while the model is still writing; the checker still sees only the finished answer."""
        body = {"model": self.model, "stream": True, "think": False, "keep_alive": KEEP_ALIVE,
                "options": {"temperature": 0.1, "num_ctx": 2048, "num_predict": MAX_TOKENS},
                "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]}
        req = urllib.request.Request(f"{self.url}/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        text = ""
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            for line in r:                      # one JSON object per line
                if not line.strip():
                    continue
                part = json.loads(line)
                text += part.get("message", {}).get("content", "")
                if on_text and not part.get("done"):
                    on_text(text)
                if part.get("done"):
                    break
        return tidy(text.strip())


UNSURE = "I'm not sure"


def tidy(answer: str) -> str:
    """If the model says it is not sure somewhere after a preamble, move that sentence to the front: the user should
    read "not sure" first, and the checker treats an answer that starts with it as unsure."""
    i = answer.find(UNSURE)
    if i <= 0:
        return answer
    end = answer.find(".", i)
    end = len(answer) if end < 0 else end + 1
    rest = (answer[:i] + answer[end:]).strip()
    return answer[i:end].strip() + (" " + rest if rest else "")


class FakeWriter:
    """Answers with the first sentence of passage 1 and cites it (tests, and a no-model baseline)."""

    def write(self, prompt: str, on_text=None) -> str:
        m = re.search(r"^\[1\] (.+?[.!?])(\s|$)", prompt, re.M)
        return f"{m.group(1)} [1]" if m else "I'm not sure, my notes don't cover that."


NUM = re.compile(r"\d+(?:[.,]\d+)*")


def _nums(text: str) -> list[str]:
    """Numbers in text; thousands separators dropped, so 100,000 and 100000 are the same number."""
    return [n.replace(",", "") if re.fullmatch(r"\d{1,3}(,\d{3})+", n) else n for n in NUM.findall(text)]


def _num(s: str) -> float:
    return float(s.replace(",", "."))


ARITH = re.compile(r"([\d.,()+\-*/x× ]*\d[\d.,()+\-*/x× ]*)\s*(?:=|≈)\s*(\d+(?:[.,]\d+)*)")


def _worked(text: str, allowed: set[str]) -> set[str]:
    """Numbers the answer worked out in the open, like "(9 - 3) / 0.02 = 300": accepted when every number on the
    left is allowed and the sum really gives the right side (within 2%)."""
    out = set()
    for expr, result in ARITH.findall(text):
        expr = expr.strip()
        if "**" in expr or not re.search(r"[+\-*/x×]", expr) or any(n not in allowed and not _scaled(n, allowed) for n in _nums(expr)):
            continue
        try:
            val = eval(re.sub(r"[x×]", "*", expr.replace(",", "")), {"__builtins__": {}}, {})
        except Exception:
            continue
        r = _num(result.replace(",", "") if re.fullmatch(r"\d{1,3}(,\d{3})+", result) else result)
        if isinstance(val, (int, float)) and val and abs(val - r) <= 0.02 * abs(val):
            out.add(result.replace(",", "") if re.fullmatch(r"\d{1,3}(,\d{3})+", result) else result)
    return out


def _scaled(n: str, allowed: set[str]) -> bool:
    """10 nF = 10000 pF, 0.02 A = 20 mA: a factor of 1000 from an allowed number is a unit change, not a new fact."""
    try:
        v = _num(n)
        vals = {_num(a) for a in allowed}
    except ValueError:
        return False
    return any(abs(v - a * f) <= 1e-9 * max(v, 1) for a in vals for f in (1000, 0.001))


def check(answer: str, passages: list[str], question: str = "") -> tuple[bool, str]:
    """(ok, reason). Every number in the answer must appear in a passage or the question, be a unit change of one
    (x1000), or be worked out in the answer from such numbers. A citation is required unless the model said it is not
    sure. An unsure answer may add help, and its numbers are checked too."""
    allowed = set(_nums(" ".join(passages) + " " + question))
    allowed |= _worked(re.sub(r"\[\d+\]", "", answer), allowed)
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    bad = [n for n in _nums(re.sub(r"\[\d+\]", "", answer)) if n not in allowed and not _scaled(n, allowed)]
    if bad:
        return False, f"numbers not in the passages: {', '.join(bad)}"
    if answer.startswith("I'm not sure"):
        return True, "unsure"
    if not cited or any(c < 1 or c > len(passages) for c in cited):
        return False, "no valid citation"
    return True, "ok"

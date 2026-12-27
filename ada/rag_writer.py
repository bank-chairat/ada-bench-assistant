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


# P-45: "one or two short sentences" cut wiring answers off after power and contrast (P-44). Questions about how to
# wire, connect or hook up a part get room for every connection; every other question stays short.
WIRING = re.compile(r"\b(wire|wiring|wired|connect|connecting|connected|hook ?up|hooking up|pinout)\b", re.I)
WIRING_EXTRA = (" This question asks how to wire something: list every connection the passages give (which pin goes "
                "where), in up to five short lines, citing the passages.")
WIRING_TOKENS = 220


def is_wiring(question: str) -> bool:
    return bool(WIRING.search(question))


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
# Every call to this model must ask for the same context size: Ollama reloads a model when a request's num_ctx differs
# from the loaded one (server/sched.go, reloadReason: "runner options changed"). P-51.
NUM_CTX = 2048
# Writing is most of the wait (about 0.1 s per word piece on an M1 with the 4B), so answers are capped: two short
# sentences fit well inside this.
MAX_TOKENS = 120


class OllamaWriter:
    def __init__(self, model: str = "qwen3.5:4b", url: str = "http://127.0.0.1:11434", timeout: float = 120):
        self.model, self.url, self.timeout = model, url, timeout

    def write(self, prompt: str, on_text=None, wiring: bool = False) -> str:
        """The whole answer. on_text(text_so_far) is called as words arrive (streaming), so the page can show a
        draft while the model is still writing; the checker still sees only the finished answer."""
        body = {"model": self.model, "stream": True, "think": False, "keep_alive": KEEP_ALIVE,
                "options": {"temperature": 0.1, "num_ctx": NUM_CTX, "num_predict": WIRING_TOKENS if wiring else MAX_TOKENS},
                "messages": [{"role": "system", "content": SYSTEM + (WIRING_EXTRA if wiring else "")},
                             {"role": "user", "content": prompt}]}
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

    def write(self, prompt: str, on_text=None, wiring: bool = False) -> str:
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


# A number with a unit, like "10 kΩ", "1 kohm", "20 mA", "100 nF". The prefix is what bare number matching misses:
# "10" is in the note's "10 x 100 = 1000 ohm", but "10 kΩ" is not (P-39).
QTY = re.compile(r"(\d+(?:[.,]\d+)*)\s?(p|n|u|µ|μ|m|k|K|M)?\s?(ohms?|Ω|F|V|A|H|Hz|W)(?![A-Za-z])")
PREFIX = {None: 1, "p": 1e-12, "n": 1e-9, "u": 1e-6, "µ": 1e-6, "μ": 1e-6, "m": 1e-3, "k": 1e3, "K": 1e3, "M": 1e6}


def _qtys(text: str) -> list[tuple[str, str | None, str, float]]:
    """(number, prefix, unit, value in base units) for every number with a unit."""
    out = []
    for n, p, u in QTY.findall(text):
        if re.fullmatch(r"\d{1,3}(,\d{3})+", n):     # 100,000 is one hundred thousand, as in _nums
            n = n.replace(",", "")
        unit = "ohm" if u.lower().startswith("ohm") or u == "Ω" else u
        out.append((n, p or None, unit, _num(n) * PREFIX[p or None]))
    return out


def _unit_slips(answer: str, source: str, allowed: set[str]) -> list[str]:
    """Values in the answer whose size is not backed up. A value passes if a passage (or the question) has the same
    value in the same unit, whatever the prefix (1000 ohm = 1 kohm), or if it has no prefix and its bare number is
    allowed (the note lists "330" in a row of values that ends in "ohm"). A prefix that makes a passage number
    1000 times bigger or smaller ("10" to "10 kΩ") is the slip this catches."""
    have = {(u, round(v, 15)) for _, _, u, v in _qtys(source)}
    bad = []
    for n, p, u, v in _qtys(answer):
        if (u, round(v, 15)) in have:
            continue
        if p is None and n.replace(",", ".") in {a.replace(",", ".") for a in allowed}:
            continue
        bad.append(f"{n} {p or ''}{u}".replace("  ", " "))
    return bad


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
    bad_units = _unit_slips(re.sub(r"\[\d+\]", "", answer), " ".join(passages) + " " + question, allowed)
    if bad_units:
        return False, f"values not in the passages: {', '.join(bad_units)}"
    if answer.startswith("I'm not sure"):
        return True, "unsure"
    if not cited or any(c < 1 or c > len(passages) for c in cited):
        return False, "no valid citation"
    return True, "ok"

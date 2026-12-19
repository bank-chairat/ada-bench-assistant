"""Resistor colour codes, decoded by rule (P-40).

P-39 showed both language models decoding colour bands wrongly (red red brown as "10 kΩ"; it is 220 ohm) and the
number checker letting it through. Decoding is arithmetic on a fixed table, so a rule does it exactly, every time.

    decode("red red brown, what value is that?")
    -> "Red red brown: 2, 2, times 10 = 220 ohm. No tolerance band given (gold is 5%, silver 10%) [1]."
"""
from __future__ import annotations

import re

DIGIT = {"black": 0, "brown": 1, "red": 2, "orange": 3, "yellow": 4, "green": 5, "blue": 6, "violet": 7,
         "purple": 7, "grey": 8, "gray": 8, "white": 9}
MULT = dict({c: 10 ** d for c, d in DIGIT.items() if d <= 9}, gold=0.1, silver=0.01)
TOL = {"brown": "1%", "red": "2%", "green": "0.5%", "blue": "0.25%", "violet": "0.1%", "purple": "0.1%",
       "grey": "0.05%", "gray": "0.05%", "gold": "5%", "silver": "10%"}
COLOURS = set(DIGIT) | {"gold", "silver"}
SOURCE = "resistor.md#Colour code"


def bands(text: str) -> list[str]:
    """The longest run of colour words in the text (separators like spaces, commas, dashes and 'then' allowed)."""
    words = re.findall(r"[a-z]+", text.lower())
    best, run = [], []
    for w in words:
        if w in COLOURS:
            run.append(w)
        elif w in {"then", "and"} and run:
            continue
        else:
            best, run = (run if len(run) > len(best) else best), []
    return run if len(run) > len(best) else best


def ohms(v: float) -> str:
    def num(x: float) -> str:
        return f"{x:.2f}".rstrip("0").rstrip(".")
    if v >= 1e6:
        return f"{num(v / 1e6)} Mohm"
    if v >= 1e3:
        return f"{num(v / 1e3)} kohm"
    return f"{num(v)} ohm"


def decode(question: str) -> str | None:
    """An answer when the question holds 3 to 5 colour bands that make a valid resistor, else None."""
    b = bands(question)
    if not 3 <= len(b) <= 5:
        return None
    n_digits = 3 if len(b) == 5 else 2
    digits, mult = b[:n_digits], b[n_digits] if len(b) > n_digits else None
    tol = b[n_digits + 1] if len(b) > n_digits + 1 else None
    if mult is None or any(c not in DIGIT for c in digits) or mult not in MULT or (tol and tol not in TOL):
        return None
    if DIGIT[digits[0]] == 0:          # a resistor never starts with black: probably read from the wrong end
        return None
    base = int("".join(str(DIGIT[c]) for c in digits))
    value = base * MULT[mult]
    times = f"times {MULT[mult]:g}"
    named = " ".join(b).capitalize()
    text = f"{named}: {', '.join(str(DIGIT[c]) for c in digits)}, {times} = {ohms(value)}."
    text += f" Tolerance {TOL[tol]}." if tol else (" No tolerance band given (gold is 5%, silver 10%)." if len(b) == 3 else "")
    return text + " [1]"

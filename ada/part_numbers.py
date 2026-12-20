"""Part numbers shared by the video and the parts strip (K-37).

The number keys and /2 pick parts by number. The numbers used to live only in the page, so the video could not show
them. Now the server keeps them: a part keeps its number while it is tracked, a part that leaves frees its number,
and a new part takes the smallest free one (the rule the page used since 2026-12-19).
"""
from __future__ import annotations

from typing import Iterable


class PartNumbers:
    def __init__(self) -> None:
        self._n: dict[str, int] = {}

    def update(self, tags: Iterable[str]) -> dict[str, int]:
        here = list(dict.fromkeys(tags))
        for tag in [t for t in self._n if t not in here]:
            del self._n[tag]
        used = set(self._n.values())
        for tag in here:
            if tag not in self._n:
                n = 1
                while n in used:
                    n += 1
                self._n[tag] = n
                used.add(n)
        return dict(self._n)

    def get(self) -> dict[str, int]:
        return dict(self._n)

    def clear(self) -> None:
        self._n = {}

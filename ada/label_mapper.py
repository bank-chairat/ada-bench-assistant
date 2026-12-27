"""LabelMapper: detector class name -> the kind shown to the user (D19, M3 task 2)."""
from __future__ import annotations

import json
import os

CATALOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "catalog")


class LabelMapper:
    def __init__(self, path: str = os.path.join(CATALOG, "electrocom61_to_kind.json")):
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        self.classes: list[str] = data["classes"]
        self._to_kind: dict[str, str | None] = data["to_kind"]

    def kind(self, class_name: str) -> str | None:
        """Our kind, or None if the class is hidden (learned but not shown or scored)."""
        return self._to_kind[class_name]

    def kind_of_index(self, index: int) -> str | None:
        return self.kind(self.classes[index])


def kind_for_model_class(name: str) -> str | None:
    """Kind for a class name from any of our models: ElectroCom61 classes (scratch_n, pre_n) or
    our kinds (D44, kinds_mix). None = hidden. Raises KeyError for an unknown name."""
    for path in ("electrocom61_to_kind.json", "kinds_model.json"):
        m = _cached(path)
        if name in m._to_kind:
            return m.kind(name)
    raise KeyError(f"class {name!r} is in neither mapping")


_CACHE: dict[str, LabelMapper] = {}


def _cached(name: str) -> LabelMapper:
    if name not in _CACHE:
        _CACHE[name] = LabelMapper(os.path.join(CATALOG, name))
    return _CACHE[name]

"""EventLog: Ada writes everything she does as JSON Lines (D10).

One JSON object per line, e.g.
  {"event": "frame", "wall": 3.21, "t": 3.0, "index": 180, "ms": {"read": 4.1, "detect": 0.0, ...}}

"wall" is seconds since the log started (real time); "t" is video time.
The Scorer (outside Ada) reads these files; Ada never reads answer keys (D10).

StageTimer measures how many milliseconds each step of one frame takes:

    timer = StageTimer()
    with timer.stage("detect"):
        dets = detector.detect(frame)
    timer.ms   ->  {"detect": 3.2}
"""
from __future__ import annotations

import json
import os
import threading
import time
from contextlib import contextmanager
from typing import Any, Iterator, Optional


class StageTimer:
    def __init__(self) -> None:
        self.ms: dict[str, float] = {}

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            self.ms[name] = round(self.ms.get(name, 0.0) + (time.perf_counter() - start) * 1000, 3)

    @property
    def total(self) -> float:
        return round(sum(self.ms.values()), 3)


class EventLog:
    """Writes events to a .jsonl file. Safe to call from several threads."""

    def __init__(self, path: str) -> None:
        folder = os.path.dirname(path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        self.path = path
        self._file = open(path, "w", encoding="utf-8")
        self._lock = threading.Lock()
        self._start = time.monotonic()
        self._count = 0

    def log(self, event: str, **fields: Any) -> None:
        record = {"event": event, "wall": round(time.monotonic() - self._start, 4), **fields}
        line = json.dumps(record, separators=(",", ":"))
        with self._lock:
            self._file.write(line + "\n")
            self._count += 1
            if self._count % 100 == 0:
                self._file.flush()

    def flush(self) -> None:
        with self._lock:
            if not self._file.closed:
                self._file.flush()

    def close(self) -> None:
        with self._lock:
            if not self._file.closed:
                self._file.flush()
                self._file.close()

    def __enter__(self) -> "EventLog":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


class FakeEventLog:
    """Keeps events in a list instead of a file (for tests)."""

    def __init__(self) -> None:
        self.events: list[dict] = []

    def log(self, event: str, **fields: Any) -> None:
        self.events.append({"event": event, **fields})

    def close(self) -> None: ...


def read_log(path: str, event: Optional[str] = None) -> list[dict]:
    """All events in a log file, optionally only one kind (used by the Scorer)."""
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if event is None or rec.get("event") == event:
                out.append(rec)
    return out

"""Clock: says what time it is on the video's timeline (DESIGN.md, Classes; D11).

Time starts at 0 when the clock is started. Pausing stops time (manual mode, D12);
resuming continues from where it paused.

RealClock follows the computer's real time; FakeClock is moved by hand in tests,
so tests give the same result every time.
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod


class Clock(ABC):
    """The interface: every clock can start, pause, resume and say the time."""

    @abstractmethod
    def start(self) -> None: ...

    @abstractmethod
    def now(self) -> float:
        """Seconds since start, not counting paused time. 0 before start."""

    @abstractmethod
    def pause(self) -> None: ...

    @abstractmethod
    def resume(self) -> None: ...

    @property
    @abstractmethod
    def paused(self) -> bool: ...


class RealClock(Clock):
    """Uses time.monotonic(), which never jumps backwards (unlike the wall clock)."""

    def __init__(self) -> None:
        self._started_at: float | None = None
        self._paused_at: float | None = None
        self._paused_total = 0.0

    def start(self) -> None:
        self._started_at = time.monotonic()
        self._paused_at = None
        self._paused_total = 0.0

    def now(self) -> float:
        if self._started_at is None:
            return 0.0
        end = self._paused_at if self._paused_at is not None else time.monotonic()
        return end - self._started_at - self._paused_total

    def pause(self) -> None:
        if self._started_at is not None and self._paused_at is None:
            self._paused_at = time.monotonic()

    def resume(self) -> None:
        if self._paused_at is not None:
            self._paused_total += time.monotonic() - self._paused_at
            self._paused_at = None

    @property
    def paused(self) -> bool:
        return self._paused_at is not None


class FakeClock(Clock):
    """A clock you move by hand: advance(0.033) moves it one frame at 30 fps."""

    def __init__(self) -> None:
        self._t = 0.0
        self._started = False
        self._paused = False

    def start(self) -> None:
        self._t = 0.0
        self._started = True
        self._paused = False

    def now(self) -> float:
        return self._t if self._started else 0.0

    def advance(self, seconds: float) -> None:
        """Move time forward. Does nothing while paused, like real time on a paused video."""
        if seconds < 0:
            raise ValueError("A clock can't go backwards")
        if self._started and not self._paused:
            self._t += seconds

    def pause(self) -> None:
        self._paused = True

    def resume(self) -> None:
        self._paused = False

    @property
    def paused(self) -> bool:
        return self._paused

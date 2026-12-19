"""VideoSource: hands Ada the newest frame and its time (DESIGN.md, Classes; D11).

Ada only ever asks a source for "the newest frame". She never knows whether it is a file
or a camera. VideoFile imitates a live camera with a replay clock:

- Real-time pacing: the frame returned is the one that belongs to the clock's time now.
- Frame dropping: if Ada was slow, the frames in between are skipped and counted.
- No look-ahead: the file is never read past the frame for the current time.
- Pause: while the clock is paused, the same frame comes back marked frozen (D12).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional, Sequence

import cv2

from ada.clock import Clock
from ada.records import Frame


class VideoSource(ABC):
    """The interface every source follows (VideoFile now, LiveCamera later)."""

    @abstractmethod
    def start(self) -> None: ...

    @abstractmethod
    def newest(self) -> Optional[Frame]:
        """The newest frame, or None if no new frame is ready yet or the source has ended."""

    @property
    @abstractmethod
    def ended(self) -> bool: ...

    @property
    @abstractmethod
    def delivered(self) -> int:
        """How many frames were handed to Ada (repeats while paused not counted)."""

    @property
    @abstractmethod
    def dropped(self) -> int:
        """How many frames were skipped because Ada was busy."""

    @abstractmethod
    def close(self) -> None: ...


class VideoFile(VideoSource):
    """A video file played as if it were a live camera.

    path             the video file
    clock            gives the current video time (RealClock to run, FakeClock to test)
    edited_segments  (start_s, end_s) pairs marked as edits; frames inside get edited=True
    loop             start again from the first frame at the end; time keeps counting up, so the tracker and the
                     scene memory see one long video (for trying questions, not for scoring)
    """

    def __init__(self, path: str, clock: Clock,
                 edited_segments: Sequence[tuple[float, float]] = (), loop: bool = False) -> None:
        self._cap = cv2.VideoCapture(path)
        if not self._cap.isOpened():
            raise FileNotFoundError(f"Can't open video: {path}")
        self.fps = float(self._cap.get(cv2.CAP_PROP_FPS))
        self.frame_count = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if self.fps <= 0:
            raise ValueError(f"Video reports no frame rate: {path}")
        self._clock = clock
        self._edits = list(edited_segments)
        self._last_index = -1
        self._last_frame: Optional[Frame] = None
        self._delivered = 0
        self._dropped = 0
        self._ended = False
        self._loop = loop
        self._offset = 0        # frames played in earlier laps (loop)
        self._local = -1        # frame index inside the file

    def _rewind(self) -> bool:
        """Loop: back to the first frame. False when not looping (the video has ended)."""
        if not self._loop or self._local < 0:
            return False
        self._offset += self._local + 1
        self._local = -1
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        return True

    def start(self) -> None:
        self._clock.start()

    def restart(self) -> None:
        """Play again from the first frame ("Play again" button); counters start over."""
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self._last_index, self._local, self._offset = -1, -1, 0
        self._last_frame, self._ended = None, False
        self._delivered = self._dropped = 0
        self._clock.start()

    def newest(self) -> Optional[Frame]:
        if self._ended:
            return None

        if self._clock.paused:
            if self._last_frame is None:
                return None
            return Frame(self._last_frame.t, self._last_frame.index, self._last_frame.image,
                         frozen=True, edited=self._last_frame.edited)

        # Tiny epsilon so float rounding (e.g. 0.7 * 10 = 6.9999...) doesn't lose a frame.
        target = int(self._clock.now() * self.fps + 1e-9)
        if target <= self._last_index:
            return None
        while True:
            local_target = target - self._offset
            if self.frame_count > 0 and local_target >= self.frame_count:
                if self._rewind():
                    continue
                self._ended = True
                return None
            while self._local < local_target - 1 and self._cap.grab():
                self._local += 1
                self._dropped += 1
            ok, image = (False, None) if self._local < local_target - 1 else self._cap.read()
            if ok:
                break
            if self._rewind():
                continue
            self._ended = True
            return None
        self._local += 1
        self._last_index = self._offset + self._local

        t = self._last_index / self.fps
        frame = Frame(t=t, index=self._last_index, image=image, edited=self._in_edit(t))
        self._last_frame = frame
        self._delivered += 1
        return frame

    def _in_edit(self, t: float) -> bool:
        return any(start <= t < end for start, end in self._edits)

    @property
    def ended(self) -> bool:
        return self._ended

    @property
    def delivered(self) -> int:
        return self._delivered

    @property
    def dropped(self) -> int:
        return self._dropped

    def close(self) -> None:
        self._cap.release()

"""VideoSource: hands Ada the newest frame and its time (DESIGN.md, Classes; D11).

Ada only ever asks a source for "the newest frame". She never knows whether it is a file
or a camera. VideoFile imitates a live camera with a replay clock:

- Real-time pacing: the frame returned is the one that belongs to the clock's time now.
- Frame dropping: if Ada was slow, the frames in between are skipped and counted.
- No look-ahead: the file is never read past the frame for the current time.
- Pause: while the clock is paused, the same frame comes back marked frozen (D12).
"""
from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from typing import Optional, Sequence

import cv2
import numpy as np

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
        self.path = path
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


class LiveCamera(VideoSource):
    """A live camera (D11): a webcam, or an iPhone through Continuity Camera, held over a real bench.

    A background thread reads the camera as fast as it delivers and keeps only the newest picture, so Ada always
    works on "now" and never on a queue of old frames; pictures she had no time for count as dropped. Pause freezes the
    last picture (frozen=True), so a question is about a still. Play again starts the clock and the counts over; the
    camera keeps running.

    Nothing is saved: frames live in memory only, never on disk (D43: no own recordings). The camera is released on
    close().
    """

    LOST_AFTER = 50   # failed reads in a row before the camera counts as lost (ended)

    def __init__(self, index: int, clock: Clock, width: int = 1280, height: int = 720, capture=None) -> None:
        self._clock = clock
        self.index = index
        self._cap = capture if capture is not None else cv2.VideoCapture(index)
        if not self._cap.isOpened():
            raise IOError(f"camera {index} did not open (on a Mac: System Settings > Privacy & Security > Camera, "
                          f"allow Terminal; then try another number with --list-cameras)")
        if capture is None:
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0) or 30.0
        self.frame_count = 0                       # a camera has no end
        self._lock = threading.Lock()
        self._latest: tuple[float, np.ndarray] | None = None
        self._grabbed = self._delivered = 0
        self._last_frame: Frame | None = None
        self._index = -1
        self._ended = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._clock.start()
        if self._thread is None:
            self._thread = threading.Thread(target=self._read_loop, daemon=True)
            self._thread.start()

    def restart(self) -> None:
        with self._lock:
            self._latest, self._last_frame, self._index = None, None, -1
            self._grabbed = self._delivered = 0
        self._clock.start()

    def _read_loop(self) -> None:
        fails = 0
        while not self._stop.is_set():
            ok, image = self._cap.read()
            if not ok or image is None:
                fails += 1
                if fails >= self.LOST_AFTER:
                    self._ended = True
                    return
                time.sleep(0.01)
                continue
            fails = 0
            with self._lock:
                self._latest = (self._clock.now(), image)
                self._grabbed += 1

    def newest(self) -> Optional[Frame]:
        if self._clock.paused:
            if self._last_frame is None:
                return None
            f = self._last_frame
            return Frame(f.t, f.index, f.image, frozen=True)
        with self._lock:
            latest, self._latest = self._latest, None
        if latest is None:
            return None
        t, image = latest
        self._index += 1
        self._delivered += 1
        self._last_frame = Frame(t=t, index=self._index, image=image)
        return self._last_frame

    @property
    def ended(self) -> bool:
        return self._ended

    @property
    def delivered(self) -> int:
        return self._delivered

    @property
    def dropped(self) -> int:
        return max(0, self._grabbed - self._delivered)

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self._cap.release()


def list_cameras(max_index: int = 5) -> list[tuple[int, int, int]]:
    """(index, width, height) of each camera that opens and gives a picture. On a Mac, an iPhone with Continuity
    Camera shows up here as another number."""
    found = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ok, image = cap.read()
            if ok and image is not None:
                found.append((i, image.shape[1], image.shape[0]))
        cap.release()
    return found


class BrowserCamera(VideoSource):
    """A camera the page captures (K-40): the browser lists every camera the Mac has (built in, iPhone through
    Continuity Camera, USB) and sends its pictures to Ada as JPEGs over the page connection.

    Why the browser: OpenCV run from Terminal does not see Continuity Camera on recent macOS (it warns about
    AVCaptureDeviceTypeContinuityCamera and Info.plist), while Chrome does.

    push() is called from the page connection's thread and keeps only the newest picture; newest() decodes it on Ada's
    thread. Pictures Ada had no time for count as dropped. Pause freezes the last picture. Nothing is saved: pictures
    live in memory only, never on disk (D43, D60).
    """

    def __init__(self, clock: Clock, label: str = "Camera") -> None:
        self._clock = clock
        self.label = label
        self.fps = 30.0
        self.frame_count = 0
        self._lock = threading.Lock()
        self._latest: tuple[float, bytes] | None = None
        self._grabbed = self._delivered = self._bad = 0
        self._last_frame: Frame | None = None
        self._index = -1
        self._closed = False

    def start(self) -> None:
        self._clock.start()

    def restart(self) -> None:
        with self._lock:
            self._latest, self._last_frame, self._index = None, None, -1
            self._grabbed = self._delivered = 0
        self._clock.start()

    def push(self, jpeg: bytes) -> None:
        if self._closed:
            return
        with self._lock:
            self._latest = (self._clock.now(), bytes(jpeg))
            self._grabbed += 1

    def newest(self) -> Optional[Frame]:
        if self._clock.paused:
            if self._last_frame is None:
                return None
            f = self._last_frame
            return Frame(f.t, f.index, f.image, frozen=True)
        with self._lock:
            latest, self._latest = self._latest, None
        if latest is None:
            return None
        t, jpeg = latest
        image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            self._bad += 1
            return None
        self._index += 1
        self._delivered += 1
        self._last_frame = Frame(t=t, index=self._index, image=image)
        return self._last_frame

    @property
    def ended(self) -> bool:
        return False

    @property
    def delivered(self) -> int:
        return self._delivered

    @property
    def dropped(self) -> int:
        return max(0, self._grabbed - self._delivered - self._bad)

    def close(self) -> None:
        self._closed = True
        with self._lock:
            self._latest = None


class NoSource(VideoSource):
    """Nothing picked yet: Ada waits until a video or a camera is chosen on the page."""

    fps = 30.0
    frame_count = 0
    label = "No source"

    def start(self) -> None: ...
    def restart(self) -> None: ...

    def newest(self) -> Optional[Frame]:
        return None

    @property
    def ended(self) -> bool:
        return False

    @property
    def delivered(self) -> int:
        return 0

    @property
    def dropped(self) -> int:
        return 0

    def close(self) -> None: ...
